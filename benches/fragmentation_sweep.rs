//! Stochastic fragmentation sweep.
//!
//! This bench measures uniform allocatable capacity after the shared stochastic
//! workload. Each candidate runs the fixed-operation workload once with the
//! paired per-rep seed, then probes every request shape back-to-back at the final
//! quiescent barrier: each probe allocates one shape until exhaustion and frees it
//! before the next, so all shapes see the same live set (probe shapes are
//! multi-frame or huge and bypass the depot's order-0 cache). Workload and probe
//! allocation records are then discarded with the fresh allocator rather than
//! individually freed.
//!
//! Run:
//! ```text
//! FRAG_SWEEP_FORMAT=csv cargo bench --features stats --bench fragmentation_sweep
//! ```
//! Env knobs: `FRAG_SWEEP_POOLS`, `FRAG_SWEEP_UTIL_PEAK`,
//! `FRAG_SWEEP_MIX` ({base,multi,kernel,huge,huge-heavy}; base/multi/huge are
//! isolated single-class primitives), `FRAG_SWEEP_REPS`, `FRAG_SWEEP_OPS_PER_FRAME`,
//! `FRAG_SWEEP_MAX_OPS`, `FRAG_SWEEP_DEATH`,
//! `FRAG_SWEEP_MULTI_ORDERS`, `FRAG_SWEEP_REQUESTS`,
//! `FRAG_SWEEP_ALLOCS` (in-crate cores, plus the opt-in external anchors
//! `llfree` — bare and depot-wrapped — and `ext-buddy`; `all` stays in-crate),
//! `FRAG_SWEEP_INCLUDE_DEPOT`,
//! `FRAG_SWEEP_INCLUDE_REGIONED`, `FRAG_SWEEP_REGIONS`,
//! `FRAG_SWEEP_LAYOUT`. Shared `BENCH_WARMUP_PCT` defaults to `100` and zero
//! disables post-prefill conditioning. Requires `--features stats`.

#[path = "common/extern_buddy.rs"]
mod extern_buddy;
#[path = "common/extern_llfree.rs"]
mod extern_llfree;
#[path = "common/harness.rs"]
mod harness;
#[path = "common/stats.rs"]
mod stats;
#[path = "common/sweep.rs"]
mod sweep;
#[path = "common/workload.rs"]
mod workload;

#[cfg(feature = "stats")]
mod imp {
    use crate::extern_buddy::LockedExternBuddy;
    use crate::extern_llfree::ExternLlfree;
    use crate::harness::{BenchCpuId, CPU, IdentityProv, Region, n, prefault};
    use crate::stats::env_usize;
    use crate::sweep::{
        BASE_SEED, CAP, DEFAULT_RAM_CAP_FRAMES, DEPOT_CAP, SLOTS, bitmap_prefault_bytes,
        build_in_pool, cell_budget, deterministic_shuffle, mk_region, no_reset, order_seed,
        parse_list, snap_in, splitmix64,
    };
    use crate::workload::{
        BASE, BASE_BYTES, FragSnapshot, HUGE_FRAMES, HUGE_ORDER, Knobs, LARGE, MeasureKind, ORDERS,
        RunOptions, warmup_pct,
    };
    use frame_alloc::{
        BitmapBuddyAllocator, DepotAllocator, FreeListAllocator, ListBuddyAllocator,
        NoInterruptControl, PhysRange, PhysicalAllocator, RegionInit, RegionedAllocator,
        SummaryBuddyAllocator,
    };
    use std::cell::Cell;
    use std::time::Duration;

    type Summary = SummaryBuddyAllocator<ORDERS, IdentityProv>;
    type Bitmap = BitmapBuddyAllocator<ORDERS, IdentityProv>;
    type List = ListBuddyAllocator<ORDERS, IdentityProv, NoInterruptControl>;
    type Flist = FreeListAllocator<IdentityProv, NoInterruptControl>;
    type Depot<A> = DepotAllocator<A, BenchCpuId, SLOTS, CAP, DEPOT_CAP>;
    type Regioned<const R: usize, A> = RegionedAllocator<R, A, BenchCpuId>;
    /// Barrier output shared by all request shapes in one workload pass: the stats
    /// snapshot, the workload live-frame count, and one probe success count per
    /// request in `requests` order.
    type ProbeBatch = (Option<FragSnapshot>, usize, Vec<usize>);

    const THREADS: usize = 1;
    const CROSS_CPU: usize = 0;
    const DEFAULT_POOLS: [usize; 7] = [4096, 8192, 16384, 32768, 65536, 262144, 1048576];
    const DEFAULT_UTIL_PEAKS: [usize; 6] = [50, 70, 80, 90, 95, 99];
    const DEFAULT_OPS_PER_FRAME: usize = 3;
    const DEFAULT_MAX_OPS: usize = 3_145_728;
    const DEFAULT_DEATH: usize = 30;
    const MAX_FINAL_FILL_ERROR_PP: f64 = 3.0;
    const MIN_OPERATION_SUCCESS_PCT: f64 = 95.0;
    // Region-carving granularity: the 2 MiB huge block (512 frames), not the
    // buddy's max block (`1 << (ORDERS - 1)` = 8 MiB). Pools are carved in 2 MiB
    // units regardless of the buddy tree's headroom above the huge page.
    const MAX_BLOCK: usize = HUGE_FRAMES;
    const SUPPORTED_REGIONS: [usize; 5] = [1, 2, 4, 8, 16];

    const CSV_HEADER: &str = "alloc,wrapper,pool_frames,threads,mix,util_peak_pct,\
                              request_kind,request_frames,rep,seed,status,\
                              prefill_fill_pct,mean_fill_pct,p50_fill_pct,p95_fill_pct,\
                              peak_fill_pct,final_fill_pct,\
                              free_frames,live_frames,int_frag_bytes,int_frag_ratio,\
                              probe_successes,usable_frames,usable_pct_free,usable_pct_pool,\
                              base_alloc_attempts,base_alloc_successes,\
                              multi_alloc_attempts,multi_alloc_successes,\
                              huge_alloc_attempts,huge_alloc_successes,\
                              hp_success_pct,alloc_fail,operation_success_pct,fill_error_pp";

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum RequestKind {
        Base,
        Huge,
    }

    impl RequestKind {
        fn as_str(self) -> &'static str {
            match self {
                Self::Base => "base",
                Self::Huge => "huge",
            }
        }
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct Request {
        kind: RequestKind,
        frames: usize,
    }

    impl Request {
        fn default_requests() -> Vec<Self> {
            [4, 5, 16, 24, 64, 96, 256]
                .into_iter()
                .map(|frames| Self {
                    kind: RequestKind::Base,
                    frames,
                })
                .chain(std::iter::once(Self {
                    kind: RequestKind::Huge,
                    frames: HUGE_FRAMES,
                }))
                .collect()
        }

        fn allocate<A: PhysicalAllocator>(self, a: &A) -> Result<usize, frame_alloc::AllocError> {
            match self.kind {
                RequestKind::Base => a.allocate_physical(BASE, n(self.frames)),
                RequestKind::Huge => a.allocate_physical(LARGE, n(1)),
            }
        }

        /// # Safety
        ///
        /// `addr` must have come from [`Self::allocate`] on `a` for this same
        /// request shape and not been freed since.
        unsafe fn deallocate<A: PhysicalAllocator>(self, a: &A, addr: usize) {
            match self.kind {
                // SAFETY: forwarded from the caller's contract above.
                RequestKind::Base => unsafe { a.deallocate_physical(BASE, n(self.frames), addr) },
                RequestKind::Huge => unsafe { a.deallocate_physical(LARGE, n(1), addr) },
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Mix {
        name: &'static str,
        multi_per_mille: usize,
        huge_per_mille: usize,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Layout {
        Equal,
        Asym,
    }

    impl Layout {
        fn tag(self) -> &'static str {
            match self {
                Self::Equal => "equal",
                Self::Asym => "asym",
            }
        }
    }

    #[derive(Clone, Copy)]
    struct ProbeResult {
        /// Stats snapshot at the quiescent barrier; `None` for candidates without
        /// comparable counters (external anchors). The probe columns never need it.
        snap: Option<FragSnapshot>,
        /// The workload's own live-frame count at the barrier.
        live_frames: usize,
        probe_successes: usize,
        usable_frames: usize,
    }

    struct Row<'a> {
        alloc: &'a str,
        wrapper: &'a str,
        pool: usize,
        mix: &'a str,
        util_peak: usize,
        request: Request,
        rep: usize,
        seed: u64,
        status: &'a str,
        prefill_fill: f64,
        mean_fill: f64,
        p50_fill: f64,
        p95_fill: f64,
        peak_fill: f64,
        final_fill: f64,
        result: ProbeResult,
        alloc_attempts: [u64; 3],
        alloc_successes: [u64; 3],
        hp_success_pct: String,
        alloc_fail: u64,
        operation_success_pct: f64,
        fill_error_pp: f64,
    }

    impl Row<'_> {
        fn write(&self) {
            let live_frames = self.result.live_frames;
            // Stats-derived columns stay blank for candidates without a snapshot.
            let (free_frames, int_frag, int_frag_ratio) = match &self.result.snap {
                Some(snap) => (
                    Some(snap.free_bytes / BASE_BYTES),
                    snap.internal_frag_bytes().to_string(),
                    format!("{:.4}", snap.internal_frag_ratio()),
                ),
                None => (None, String::new(), String::new()),
            };
            let usable_pct_free = match free_frames {
                Some(free) if free > 0 => format!(
                    "{:.1}",
                    100.0 * self.result.usable_frames as f64 / free as f64
                ),
                _ => String::new(),
            };
            let free_frames = free_frames.map_or_else(String::new, |v| v.to_string());
            let usable_pct_pool = 100.0 * self.result.usable_frames as f64 / self.pool as f64;
            println!(
                "{alloc},{wrapper},{pool},{threads},{mix},{util_peak},{kind},{request_frames},\
                 {rep},{seed},{status},\
                 {prefill_fill:.1},{mean_fill:.1},{p50_fill:.1},{p95_fill:.1},\
                 {peak_fill:.1},{final_fill:.1},\
                 {free_frames},{live_frames},{int_frag},{int_frag_ratio},\
                 {probe_successes},{usable_frames},{usable_pct_free},{usable_pct_pool:.1},\
                 {ba},{bs},{ma},{ms},{ha},{hs},{hp},{alloc_fail},{op_success:.1},{fill_error:.1}",
                alloc = self.alloc,
                wrapper = self.wrapper,
                pool = self.pool,
                threads = THREADS,
                mix = self.mix,
                util_peak = self.util_peak,
                kind = self.request.kind.as_str(),
                request_frames = self.request.frames,
                rep = self.rep,
                seed = self.seed,
                status = self.status,
                prefill_fill = self.prefill_fill,
                mean_fill = self.mean_fill,
                p50_fill = self.p50_fill,
                p95_fill = self.p95_fill,
                peak_fill = self.peak_fill,
                final_fill = self.final_fill,
                free_frames = free_frames,
                live_frames = live_frames,
                int_frag = int_frag,
                int_frag_ratio = int_frag_ratio,
                probe_successes = self.result.probe_successes,
                usable_frames = self.result.usable_frames,
                usable_pct_free = usable_pct_free,
                usable_pct_pool = usable_pct_pool,
                ba = self.alloc_attempts[0],
                bs = self.alloc_successes[0],
                ma = self.alloc_attempts[1],
                ms = self.alloc_successes[1],
                ha = self.alloc_attempts[2],
                hs = self.alloc_successes[2],
                hp = self.hp_success_pct.as_str(),
                alloc_fail = self.alloc_fail,
                op_success = self.operation_success_pct,
                fill_error = self.fill_error_pp,
            );
        }
    }

    fn parse_requests() -> Vec<Request> {
        let Ok(spec) = std::env::var("FRAG_SWEEP_REQUESTS") else {
            return Request::default_requests();
        };
        let mut out = Vec::new();
        for token in spec.split(',') {
            let token = token.trim();
            let req = if token.eq_ignore_ascii_case("huge") {
                Request {
                    kind: RequestKind::Huge,
                    frames: HUGE_FRAMES,
                }
            } else {
                Request {
                    kind: RequestKind::Base,
                    frames: token.parse::<usize>().unwrap_or_else(|_| {
                        panic!("FRAG_SWEEP_REQUESTS contains invalid value {token:?}")
                    }),
                }
            };
            assert!(req.frames > 0, "FRAG_SWEEP_REQUESTS values must be > 0");
            assert!(
                !out.contains(&req),
                "FRAG_SWEEP_REQUESTS contains duplicate value {token:?}"
            );
            out.push(req);
        }
        assert!(!out.is_empty(), "FRAG_SWEEP_REQUESTS must not be empty");
        out
    }

    fn parse_multi_orders() -> (usize, usize) {
        let spec = std::env::var("FRAG_SWEEP_MULTI_ORDERS").unwrap_or_else(|_| "1-3".to_string());
        let token = spec.trim();
        let (lo, hi) = token.split_once('-').unwrap_or_else(|| {
            panic!("FRAG_SWEEP_MULTI_ORDERS value {token:?} is not a min-max range")
        });
        let lo: usize = lo
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("FRAG_SWEEP_MULTI_ORDERS min {lo:?} is not an integer"));
        let hi: usize = hi
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("FRAG_SWEEP_MULTI_ORDERS max {hi:?} is not an integer"));
        assert!(
            lo >= 1 && lo <= hi,
            "FRAG_SWEEP_MULTI_ORDERS must satisfy 1 <= min <= max"
        );
        assert!(
            hi < HUGE_ORDER,
            "FRAG_SWEEP_MULTI_ORDERS max {hi} must be < huge order {HUGE_ORDER}"
        );
        (lo, hi)
    }

    fn parse_mixes() -> Vec<Mix> {
        let spec =
            std::env::var("FRAG_SWEEP_MIX").unwrap_or_else(|_| "base,kernel,huge-heavy".into());
        let mut out = Vec::new();
        for token in spec.split(',') {
            let token = token.trim();
            let mix = match token {
                "base" => Mix {
                    name: "base",
                    multi_per_mille: 0,
                    huge_per_mille: 0,
                },
                "multi" => Mix {
                    name: "multi",
                    multi_per_mille: 1000,
                    huge_per_mille: 0,
                },
                "kernel" => Mix {
                    name: "kernel",
                    multi_per_mille: 150,
                    huge_per_mille: 20,
                },
                "huge" => Mix {
                    name: "huge",
                    multi_per_mille: 0,
                    huge_per_mille: 1000,
                },
                "huge-heavy" => Mix {
                    name: "huge-heavy",
                    multi_per_mille: 150,
                    huge_per_mille: 100,
                },
                _ => panic!("FRAG_SWEEP_MIX contains unsupported value {token:?}"),
            };
            assert!(
                out.iter().all(|m: &Mix| m.name != mix.name),
                "FRAG_SWEEP_MIX contains duplicate value {token}"
            );
            out.push(mix);
        }
        assert!(!out.is_empty(), "FRAG_SWEEP_MIX must not be empty");
        out
    }

    fn parse_allocs() -> Vec<&'static str> {
        let spec = std::env::var("FRAG_SWEEP_ALLOCS")
            .unwrap_or_else(|_| "bitmap,summary,list,freelist".into());
        if spec.trim() == "all" {
            return vec!["bitmap", "summary", "list", "freelist"];
        }
        let mut out = Vec::new();
        for token in spec.split(',') {
            let token = token.trim();
            let alloc = match token {
                "bitmap" => "bitmap",
                "summary" => "summary",
                "list" => "list",
                "freelist" => "freelist",
                "llfree" => "llfree",
                "ext-buddy" => "ext-buddy",
                "all" => panic!("FRAG_SWEEP_ALLOCS=all must be used by itself"),
                _ => panic!("FRAG_SWEEP_ALLOCS contains unsupported value {token:?}"),
            };
            assert!(
                !out.contains(&alloc),
                "FRAG_SWEEP_ALLOCS contains duplicate value {token}"
            );
            out.push(alloc);
        }
        assert!(!out.is_empty(), "FRAG_SWEEP_ALLOCS must not be empty");
        out
    }

    fn parse_layouts() -> Vec<Layout> {
        let spec = std::env::var("FRAG_SWEEP_LAYOUT").unwrap_or_else(|_| "equal".into());
        let mut out = Vec::new();
        for token in spec.split(',') {
            let token = token.trim();
            let layout = match token {
                "equal" => Layout::Equal,
                "asym" => Layout::Asym,
                _ => panic!("FRAG_SWEEP_LAYOUT contains unsupported value {token:?}"),
            };
            assert!(
                !out.contains(&layout),
                "FRAG_SWEEP_LAYOUT contains duplicate value {token}"
            );
            out.push(layout);
        }
        assert!(!out.is_empty(), "FRAG_SWEEP_LAYOUT must not be empty");
        out
    }

    fn env_flag(key: &str, default: bool) -> bool {
        match std::env::var(key).as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            Ok(v) => panic!("{key} must be 0 or 1, got {v:?}"),
            Err(_) => default,
        }
    }

    fn fill_pct(frames: usize, pool: usize) -> f64 {
        100.0 * frames as f64 / pool as f64
    }

    fn success_pct(successes: u64, attempts: u64) -> Option<f64> {
        if attempts == 0 {
            None
        } else {
            Some(100.0 * successes as f64 / attempts as f64)
        }
    }

    fn alloc_active(allocs: &[&str], name: &str) -> bool {
        allocs.contains(&name)
    }

    /// Carve `pool` frames into max-block-aligned region spans while keeping total
    /// usable capacity fixed across region counts.
    fn region_spans(pool: usize, r: usize, layout: Layout) -> Vec<usize> {
        assert_eq!(
            pool % MAX_BLOCK,
            0,
            "FRAG_SWEEP_POOLS value {pool} must be a multiple of the 2 MiB max block ({MAX_BLOCK} frames)"
        );
        let blocks = pool / MAX_BLOCK;
        assert!(
            blocks >= r,
            "pool {pool} too small: need at least one 2 MiB block per region (regions={r})"
        );
        let blocks_per_region = if r == 1 {
            vec![blocks]
        } else {
            match layout {
                Layout::Equal => {
                    let base = blocks / r;
                    let rem = blocks % r;
                    (0..r).map(|i| base + usize::from(i >= r - rem)).collect()
                }
                Layout::Asym => {
                    let small = (blocks / r / 2).max(1).min(blocks - (r - 1));
                    let rest = blocks - small;
                    let base = rest / (r - 1);
                    let rem = rest % (r - 1);
                    let mut v = vec![small];
                    v.extend((0..r - 1).map(|i| base + usize::from(i >= (r - 1) - rem)));
                    v
                }
            }
        };
        debug_assert_eq!(blocks_per_region.iter().sum::<usize>(), blocks);
        debug_assert_eq!(blocks_per_region.len(), r);
        blocks_per_region.iter().map(|b| b * MAX_BLOCK).collect()
    }

    fn build_regioned<const R: usize, A: RegionInit>(
        region_bytes: usize,
        committed: bool,
        spans: &[usize],
        make: impl Fn() -> A,
    ) -> (Regioned<R, A>, Region) {
        assert_eq!(spans.len(), R);
        let r = mk_region(region_bytes, committed);
        let a: Regioned<R, A> = RegionedAllocator::new(BASE, std::array::from_fn(|_| make()));
        let mut off_frames = 0usize;
        for (i, &span) in spans.iter().enumerate() {
            let off_bytes = off_frames * BASE_BYTES;
            let span_bytes = span * BASE_BYTES;
            let phys = r.addr() + off_bytes;
            // SAFETY: sub-spans are disjoint max-block-aligned partitions of the
            // owned backing region.
            let virt = unsafe { r.ptr().add(off_bytes) };
            let usable = [PhysRange {
                base: phys,
                len: span_bytes,
            }];
            // SAFETY: the sub-span is exclusively owned and exactly matches the
            // single usable range handed to the inner allocator.
            unsafe { a.init_at(i, phys, span_bytes, &usable) };
            if !committed {
                prefault(virt, bitmap_prefault_bytes(span, span_bytes));
            }
            off_frames += span;
        }
        (a, r)
    }

    /// Allocate `request`-shaped chunks until exhaustion, then free them all back
    /// to the allocator. The frames are handed back (not just dropped as raw
    /// addresses), so this restores the backend to its pre-probe capacity and
    /// several shapes can be probed back-to-back at a single barrier - probe shapes
    /// are multi-frame or huge and bypass the depot's order-0 cache.
    fn probe_capacity<A: PhysicalAllocator>(a: &A, request: Request) -> usize {
        let mut held = Vec::new();
        while let Ok(addr) = request.allocate(a) {
            held.push(addr);
        }
        let successes = held.len();
        for addr in held {
            // SAFETY: `addr` was just returned by `request.allocate(a)` for this
            // same shape and has not been freed.
            unsafe { request.deallocate(a, addr) };
        }
        successes
    }

    #[allow(clippy::too_many_arguments)]
    fn run_candidate<A, Build, Snap, Reset>(
        csv: bool,
        alloc: &str,
        wrapper: &str,
        pool: usize,
        mix: &Mix,
        util_peak: usize,
        rep: usize,
        seed: u64,
        k: Knobs,
        requests: &[Request],
        build: Build,
        snap: Snap,
        reset: Reset,
    ) where
        A: PhysicalAllocator + Sync,
        Build: FnOnce() -> (A, Region),
        Snap: Fn(&A, usize) -> Option<FragSnapshot>,
        Reset: Fn(&A),
    {
        let (a, region) = build();
        // One workload pass serves every request shape. The pass is identical
        // across shapes - seed, knobs, and `build` do not depend on the request -
        // so we run it once and probe every shape at the shared quiescent barrier.
        // `probed` carries the shared snapshot, the live-frame count, and one
        // success count per request in `requests` order.
        let probed: Cell<Option<ProbeBatch>> = Cell::new(None);
        let options = RunOptions {
            kind: MeasureKind::Fragmentation,
            min_runtime: Duration::ZERO,
            reservoir_cap: 0,
        };
        let (samples, _wall, fill, prefill_frames, aborted) = crate::workload::run_config_with(
            &a,
            THREADS,
            k,
            pool,
            seed,
            options,
            cell_budget(),
            None,
            &reset,
            |al, live| {
                CPU.set(0);
                let snapshot = snap(al, live);
                let counts = requests
                    .iter()
                    .map(|&req| probe_capacity(al, req))
                    .collect();
                probed.set(Some((snapshot, live, counts)));
            },
        );
        drop(a);
        drop(region);

        let (snapshot, live_frames, probe_counts) = probed
            .take()
            .unwrap_or_else(|| (None, fill.final_frames, Vec::new()));
        let prefill_fill = fill_pct(prefill_frames, pool);
        let prefill_ok = prefill_fill + 1.0 >= util_peak as f64;
        let final_fill = fill_pct(fill.final_frames, pool);
        let fill_error_pp = final_fill - util_peak as f64;
        let fill_ok = fill_error_pp.abs() <= MAX_FINAL_FILL_ERROR_PP;
        let attempted_ops = samples.attempted_ops();
        let operation_success_pct =
            success_pct(samples.successful_ops(), attempted_ops).unwrap_or(100.0);
        let alloc_classes_ok = samples
            .alloc_attempts
            .iter()
            .zip(samples.alloc_successes)
            .all(|(&attempts, successes)| {
                success_pct(successes, attempts).is_none_or(|pct| pct >= MIN_OPERATION_SUCCESS_PCT)
            });
        let progress_ok = operation_success_pct >= MIN_OPERATION_SUCCESS_PCT && alloc_classes_ok;
        let status = if aborted {
            "fragmentation-timeout"
        } else if !prefill_ok {
            "prefill-failed"
        } else if !progress_ok {
            "saturated"
        } else if !fill_ok {
            "fill-drift"
        } else {
            "ok"
        };
        let hp_success_pct =
            if let Some(pct) = success_pct(samples.alloc_successes[2], samples.alloc_attempts[2]) {
                format!("{pct:.1}")
            } else {
                String::new()
            };

        let mean_fill = 100.0 * fill.mean_frames / pool as f64;
        let p50_fill = fill_pct(fill.p50_frames, pool);
        let p95_fill = fill_pct(fill.p95_frames, pool);
        let peak_fill = fill_pct(fill.max_frames, pool);
        let alloc_attempts = samples.alloc_attempts;
        let alloc_successes = samples.alloc_successes;
        let alloc_fail = samples.non_huge_alloc_failures();

        // One row per request shape; only the probe columns differ.
        for (idx, &request) in requests.iter().enumerate() {
            let probe_successes = probe_counts.get(idx).copied().unwrap_or(0);
            let result = ProbeResult {
                snap: snapshot,
                live_frames,
                probe_successes,
                usable_frames: probe_successes * request.frames,
            };
            if csv {
                Row {
                    alloc,
                    wrapper,
                    pool,
                    mix: mix.name,
                    util_peak,
                    request,
                    rep,
                    seed,
                    status,
                    prefill_fill,
                    mean_fill,
                    p50_fill,
                    p95_fill,
                    peak_fill,
                    final_fill,
                    result,
                    alloc_attempts,
                    alloc_successes,
                    hp_success_pct: hp_success_pct.clone(),
                    alloc_fail,
                    operation_success_pct,
                    fill_error_pp,
                }
                .write();
            } else {
                let free_frames = result
                    .snap
                    .map_or_else(|| "-".into(), |s| (s.free_bytes / BASE_BYTES).to_string());
                eprintln!(
                    "    {alloc:>8}/{wrapper:<21} rep={rep} req={kind}:{frames:<4} \
                     fill={fill:.1}% free={free_frames} usable={usable} status={status}",
                    kind = request.kind.as_str(),
                    frames = request.frames,
                    fill = fill_pct(fill.final_frames, pool),
                    usable = result.usable_frames,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_regioned_candidates<const R: usize>(
        csv: bool,
        pool: usize,
        mix: &Mix,
        util_peak: usize,
        rep: usize,
        seed: u64,
        k: Knobs,
        requests: &[Request],
        region_bytes: usize,
        committed: bool,
        layout: Layout,
        include_depot: bool,
    ) {
        let spans = region_spans(pool, R, layout);
        let summary_wrap = format!("regioned-r{R}-{}", layout.tag());
        run_candidate::<Regioned<R, Summary>, _, _, _>(
            csv,
            "summary",
            &summary_wrap,
            pool,
            mix,
            util_peak,
            rep,
            seed,
            k,
            requests,
            || build_regioned::<R, Summary>(region_bytes, committed, &spans, || Summary::new(BASE)),
            snap_in,
            no_reset,
        );
        if include_depot {
            let depot_wrap = format!("regioned-r{R}-{}+depot", layout.tag());
            run_candidate::<Regioned<R, Depot<Summary>>, _, _, _>(
                csv,
                "summary",
                &depot_wrap,
                pool,
                mix,
                util_peak,
                rep,
                seed,
                k,
                requests,
                || {
                    build_regioned::<R, Depot<Summary>>(region_bytes, committed, &spans, || {
                        DepotAllocator::new(BASE, Summary::new(BASE))
                    })
                },
                snap_in,
                |a: &Regioned<R, Depot<Summary>>| a.reset_activity_stats(),
            );
        }
    }

    pub fn run(csv: bool) {
        let mut pools = parse_list("FRAG_SWEEP_POOLS", &DEFAULT_POOLS, false);
        let mut util_peaks = parse_list("FRAG_SWEEP_UTIL_PEAK", &DEFAULT_UTIL_PEAKS, false);
        let mut mixes = parse_mixes();
        let mut requests = parse_requests();
        let allocs = parse_allocs();
        let reps = env_usize("FRAG_SWEEP_REPS", 7);
        let ops_per_frame = env_usize("FRAG_SWEEP_OPS_PER_FRAME", DEFAULT_OPS_PER_FRAME);
        let max_ops = env_usize("FRAG_SWEEP_MAX_OPS", DEFAULT_MAX_OPS);
        let death = env_usize("FRAG_SWEEP_DEATH", DEFAULT_DEATH);
        let (multi_min_order, multi_max_order) = parse_multi_orders();
        let include_depot = env_flag("FRAG_SWEEP_INCLUDE_DEPOT", true);
        let include_regioned = env_flag("FRAG_SWEEP_INCLUDE_REGIONED", false);
        let mut region_counts = if include_regioned {
            parse_list("FRAG_SWEEP_REGIONS", &[4, 8], false)
        } else {
            Vec::new()
        };
        let mut layouts = if include_regioned {
            parse_layouts()
        } else {
            Vec::new()
        };
        let depot_wrapper = format!("depot-c{CAP}-d{DEPOT_CAP}");

        assert!(reps > 0, "FRAG_SWEEP_REPS must be > 0");
        assert!(ops_per_frame > 0, "FRAG_SWEEP_OPS_PER_FRAME must be > 0");
        assert!(max_ops > 0, "FRAG_SWEEP_MAX_OPS must be > 0");
        assert!(death <= 100, "FRAG_SWEEP_DEATH must be <= 100");
        assert!(
            util_peaks.iter().all(|&v| v <= 100),
            "FRAG_SWEEP_UTIL_PEAK values must be <= 100"
        );
        if include_regioned {
            assert!(
                alloc_active(&allocs, "summary"),
                "FRAG_SWEEP_INCLUDE_REGIONED=1 requires FRAG_SWEEP_ALLOCS to include summary"
            );
            assert!(
                region_counts.iter().all(|v| SUPPORTED_REGIONS.contains(v)),
                "FRAG_SWEEP_REGIONS values must be a subset of {SUPPORTED_REGIONS:?}"
            );
            assert!(
                pools.iter().all(|&p| p.is_multiple_of(MAX_BLOCK)),
                "FRAG_SWEEP_POOLS values must be multiples of the 2 MiB max block ({MAX_BLOCK} frames)"
            );
        }

        let schedule_seed = order_seed();
        deterministic_shuffle(&mut pools, schedule_seed ^ 0x31);
        deterministic_shuffle(&mut util_peaks, schedule_seed ^ 0x32);
        deterministic_shuffle(&mut mixes, schedule_seed ^ 0x33);
        deterministic_shuffle(&mut requests, schedule_seed ^ 0x34);
        deterministic_shuffle(&mut region_counts, schedule_seed ^ 0x35);
        deterministic_shuffle(&mut layouts, schedule_seed ^ 0x36);

        eprintln!(
            "fragmentation sweep - pools={pools:?} threads={THREADS} cross={CROSS_CPU} \
             mixes={mix_names:?} util={util_peaks:?} requests={requests:?} \
             reps={reps} ops/frame={ops_per_frame} max_ops={max_ops} death={death} \
             orders={multi_min_order}-{multi_max_order} allocs={allocs:?} depot={include_depot} \
             regioned={include_regioned} regions={region_counts:?} layouts={layout_names:?} \
             warmup={warmup}%",
            mix_names = mixes.iter().map(|m| m.name).collect::<Vec<_>>(),
            layout_names = layouts.iter().map(|l| l.tag()).collect::<Vec<_>>(),
            warmup = warmup_pct(),
        );
        if csv {
            println!("{CSV_HEADER}");
        }

        let total_cells = pools.len() * mixes.len() * util_peaks.len();
        let mut cell_idx = 0usize;
        for &pool in &pools {
            let committed = pool <= DEFAULT_RAM_CAP_FRAMES;
            let region_bytes = pool
                .checked_mul(BASE_BYTES)
                .expect("pool byte size overflow");
            let ops = pool.saturating_mul(ops_per_frame).min(max_ops).max(1);
            for mix in &mixes {
                for &util_peak in &util_peaks {
                    let k = Knobs {
                        ops,
                        cross_cpu_pct: CROSS_CPU,
                        multi_per_mille: mix.multi_per_mille,
                        huge_per_mille: mix.huge_per_mille,
                        death_pct: death,
                        multi_min_order,
                        multi_max_order,
                        util_floor_pct: 50,
                        util_peak_pct: util_peak,
                        util_cycles: 0,
                        ..Knobs::default()
                    };
                    cell_idx += 1;
                    eprintln!(
                        "[cell {cell_idx}/{total_cells}] pool={pool} mix={mix} \
                         util={util_peak} reqs={nreq} ops={ops}",
                        mix = mix.name,
                        nreq = requests.len(),
                    );
                    for rep in 0..reps {
                        let seed = splitmix64(BASE_SEED.wrapping_add(rep as u64));

                        macro_rules! candidate {
                            ($alloc:literal, $ty:ty, $buddy:literal, $run:expr) => {{
                                if $run && alloc_active(&allocs, $alloc) {
                                    run_candidate::<$ty, _, _, _>(
                                        csv,
                                        $alloc,
                                        "bare",
                                        pool,
                                        mix,
                                        util_peak,
                                        rep,
                                        seed,
                                        k,
                                        &requests,
                                        || {
                                            build_in_pool::<$ty>(
                                                pool,
                                                region_bytes,
                                                committed,
                                                $buddy,
                                                || <$ty>::new(BASE),
                                            )
                                        },
                                        snap_in,
                                        no_reset,
                                    );
                                    if include_depot {
                                        run_candidate::<Depot<$ty>, _, _, _>(
                                            csv,
                                            $alloc,
                                            &depot_wrapper,
                                            pool,
                                            mix,
                                            util_peak,
                                            rep,
                                            seed,
                                            k,
                                            &requests,
                                            || {
                                                build_in_pool::<Depot<$ty>>(
                                                    pool,
                                                    region_bytes,
                                                    committed,
                                                    $buddy,
                                                    || DepotAllocator::new(BASE, <$ty>::new(BASE)),
                                                )
                                            },
                                            snap_in,
                                            |a: &Depot<$ty>| a.reset_activity_stats(),
                                        );
                                    }
                                }
                            }};
                        }

                        candidate!("bitmap", Bitmap, true, true);
                        candidate!("summary", Summary, true, true);
                        candidate!("list", List, false, committed);
                        candidate!("freelist", Flist, false, committed);

                        // External anchors, opt-in through FRAG_SWEEP_ALLOCS.
                        if alloc_active(&allocs, "llfree") {
                            // LLFree's own quiescent free-frame counters stand in
                            // for `AllocatorStats`: rounding on live blocks is
                            // already reflected, so `int_frag*` stays comparable.
                            let llfree_snap = move |a: &ExternLlfree, live: usize| {
                                Some(FragSnapshot {
                                    total_bytes: pool * BASE_BYTES,
                                    free_bytes: a.free_bytes(),
                                    largest_free_bytes: 0,
                                    exact_largest_free: false,
                                    live_frames: live,
                                    huge_free: None,
                                    depot_occ_pct: None,
                                    sequestered_frames: None,
                                    frag_index: None,
                                    fragmentation_index: None,
                                })
                            };
                            run_candidate::<ExternLlfree, _, _, _>(
                                csv,
                                "llfree",
                                "bare",
                                pool,
                                mix,
                                util_peak,
                                rep,
                                seed,
                                k,
                                &requests,
                                || {
                                    let r = mk_region(region_bytes, committed);
                                    let a = ExternLlfree::new(r.addr(), BASE, pool);
                                    (a, r)
                                },
                                llfree_snap,
                                no_reset,
                            );
                            if include_depot {
                                run_candidate::<Depot<ExternLlfree>, _, _, _>(
                                    csv,
                                    "llfree",
                                    &depot_wrapper,
                                    pool,
                                    mix,
                                    util_peak,
                                    rep,
                                    seed,
                                    k,
                                    &requests,
                                    || {
                                        let r = mk_region(region_bytes, committed);
                                        let a: Depot<ExternLlfree> = DepotAllocator::new(
                                            BASE,
                                            ExternLlfree::new(r.addr(), BASE, pool),
                                        );
                                        (a, r)
                                    },
                                    // The wrapper hides the backend counters; the
                                    // probe columns stay complete regardless.
                                    |_a: &Depot<ExternLlfree>, _live| None,
                                    |a: &Depot<ExternLlfree>| a.reset_activity_stats(),
                                );
                            }
                        }
                        if alloc_active(&allocs, "ext-buddy") {
                            run_candidate::<LockedExternBuddy<ORDERS>, _, _, _>(
                                csv,
                                "ext-buddy",
                                "bare",
                                pool,
                                mix,
                                util_peak,
                                rep,
                                seed,
                                k,
                                &requests,
                                || {
                                    let r = mk_region(region_bytes, committed);
                                    let a = LockedExternBuddy::<ORDERS>::new(r.addr(), BASE);
                                    a.add_frames(pool);
                                    (a, r)
                                },
                                // No comparable counters (BTreeSet heap metadata).
                                |_a: &LockedExternBuddy<ORDERS>, _live| None,
                                no_reset,
                            );
                        }

                        if include_regioned {
                            for &regions in &region_counts {
                                for &layout in &layouts {
                                    if regions == 1 && layout == Layout::Asym {
                                        continue;
                                    }
                                    macro_rules! go {
                                        ($r:literal) => {
                                            run_regioned_candidates::<$r>(
                                                csv,
                                                pool,
                                                mix,
                                                util_peak,
                                                rep,
                                                seed,
                                                k,
                                                &requests,
                                                region_bytes,
                                                committed,
                                                layout,
                                                include_depot,
                                            )
                                        };
                                    }
                                    match regions {
                                        1 => go!(1),
                                        2 => go!(2),
                                        4 => go!(4),
                                        8 => go!(8),
                                        16 => go!(16),
                                        _ => unreachable!(),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let csv = std::env::var("FRAG_SWEEP_FORMAT").as_deref() == Ok("csv");
    #[cfg(not(feature = "stats"))]
    {
        let _ = csv;
        eprintln!(
            "fragmentation_sweep: build with `--features stats` - the comparable \
             capacity snapshot is stats-gated."
        );
    }
    #[cfg(feature = "stats")]
    imp::run(csv);
}
