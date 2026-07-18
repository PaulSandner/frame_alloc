//! Front-end sweep (depot, magazine).
//!
//! ## What it measures
//!
//! Every front-end tier on the **same** curves (CSV grouped by `alloc`):
//! `bare`, `mag-c<CAP>`, `depot-{lazy,full}-c<CAP>-d<DCAP>`. `CAP` and `DEPOT_CAP`
//! are first-class axes. The `depot_occ_pct` column is the peak shared-depot fill
//! diagnostic. Primary backend `summary`; `freelist` and `bitmap` are opt-in contrasts
//! via `DEP_BACKENDS`.
//!
//! Run:
//! ```text
//! DEP_FORMAT=csv cargo bench --features stats --bench depot_sweep > depot_sweep.csv
//! # quick smoke:
//! DEP_OPS=2000 DEP_REPS=1 DEP_POOLS=65536 DEP_THREADS=1,4 \
//!   cargo bench --features stats --bench depot_sweep
//! ```
//! Every grid axis defaults to a representative subset and is overridden via
//! its own `DEP_*` env var. Env knobs: `DEP_FORMAT`, `DEP_OPS`, `DEP_OPS_PER_FRAME`,
//! `DEP_MIN_OPS`, `DEP_MAX_OPS`, `DEP_REPS`, `DEP_DEATH`, `DEP_RAM_CAP`, `DEP_POOLS`,
//! `DEP_THREADS`, `DEP_CAPS` (subset of {64,128,256,512}), `DEP_DCAPS` (subset of
//! {256,512,1024, 2048}), `DEP_MIX` ({base,multi,kernel,huge,huge-heavy}), `DEP_FLOWS`
//! ({directional,symmetric}), `DEP_HANDOFF` (directional hand-off %),
//! `DEP_SYM` (symmetric cross %), `DEP_UTIL_PEAK`, `DEP_UTIL_FLOOR` (triangle floor,
//! default 50; must not exceed any swept peak), `DEP_UTIL_CYCLES` (occupancy cycles,
//! default 0, fixed global fill), `DEP_PRODUCERS` (producer
//! per-mille, default 500), `DEP_BACKENDS`. Shared: `BENCH_MAX_THREADS`,
//! `BENCH_CELL_BUDGET_S`, `BENCH_IMPRACTICAL_SKIP`.
//!
//! Build with `--features stats` to populate the fragmentation, `flush_per_huge`
//! and `depot_occ_pct` columns. `flush_per_huge` is the total number of frames
//! reclaimed from all wrapper tiers, normalized by huge-allocation attempts; it
//! is not restricted to frames formerly held in the shared depot. Throughput runs
//! are uninstrumented; fresh latency runs bracket each call with `Instant::now()`
//! (~20–40 ns floor), so read p99/p99.9 rather than p50. The floor is emitted as
//! `instant_floor_ns=<n>`.

use frame_alloc::{
    BitmapBuddyAllocator, DepotAllocator, FreeListAllocator, FullFlush, LazyFlush,
    MagazineAllocator, NoInterruptControl, SummaryBuddyAllocator,
};
use std::time::Instant;

#[path = "common/harness.rs"]
mod harness;
#[path = "common/stats.rs"]
mod stats;
#[path = "common/sweep.rs"]
mod sweep;
#[path = "common/workload.rs"]
mod workload;

use harness::{BenchCpuId, IdentityProv};
use stats::env_usize;
use sweep::{
    Agg, Cell, DEFAULT_RAM_CAP_FRAMES, MAX_OPS_TOTAL, SLOTS, build_in_pool, deterministic_shuffle,
    measure, no_flush, order_seed, parse_list, parse_threads, snap_in,
};
use workload::{BASE, BASE_BYTES, CLASS_NAMES, Knobs, ORDERS};

type Summary = SummaryBuddyAllocator<ORDERS, IdentityProv>;
type Bitmap = BitmapBuddyAllocator<ORDERS, IdentityProv>;
type Flist = FreeListAllocator<IdentityProv, NoInterruptControl>;

/// Per-CPU magazine over backend `A` at the swept depth `C` (`SLOTS` fixed).
type MagT<A, const C: usize> = MagazineAllocator<A, BenchCpuId, SLOTS, C>;
/// Magazine + shared depot over backend `A`: magazine depth `C`, depot depth `D`,
/// flush policy `P`.
type DepotT<A, const C: usize, const D: usize, P> =
    DepotAllocator<A, BenchCpuId, SLOTS, C, D, NoInterruptControl, P>;

/// CSV header for this study. Mirrors `sweep::CSV_HEADER` but replaces the single
/// `cross_cpu` column with `flow` + `handoff_pct`, and appends `depot_occ_pct`
/// and `util_peak_pct`.
const DEP_CSV_HEADER: &str = "alloc,wrapper,pool_frames,threads,mix,flow,handoff_pct,handoff_actual_pct,free_handoffs,free_decisions,class,\
                              rep,seed,status,observed,samples,p50_ns,p99_ns,p999_ns,max_ns,\
                              attempt_mops,success_mops,workload_iter_mops,\
                              base_alloc_attempts,base_alloc_successes,multi_alloc_attempts,multi_alloc_successes,\
                              huge_alloc_attempts,huge_alloc_successes,\
                              hp_success_pct,alloc_fail,prefill_fill_pct,mean_fill_pct,p50_fill_pct,p95_fill_pct,peak_fill_pct,final_fill_pct,\
                              int_frag_bytes,ext_frag_ratio,flush_per_huge,depot_occ_pct,\
                              util_peak_pct,int_frag_ratio,seq_frames";

/// `emit` for [`measure`]: one row per size class in [`DEP_CSV_HEADER`] order.
/// `flow`/`handoff_pct` come from the cell's knobs; `CAP`/`DEPOT_CAP`/flush are in
/// the `wrapper` label.
fn depot_emit(cell: &Cell, alloc: &str, wrapper: &str, agg: &Agg) {
    let flow = if cell.k.directional {
        "directional"
    } else {
        "symmetric"
    };
    for (c, q) in agg.per_class.iter().enumerate() {
        let csv_u64 = |v: Option<u64>| v.map(|n| n.to_string()).unwrap_or_default();
        println!(
            "{alloc},{wrapper},{pool},{threads},{mix},{flow},{handoff},{handoff_actual},{free_handoffs},{free_decisions},{class},\
             {rep},{seed},{status},{observed},{samples},{p50},{p99},{p999},{max},\
             {attempt:.3},{success:.3},{workload_iter:.3},\
             {ba},{bs},{ma},{ms},{ha},{hs},{hp},{afail},{prefill:.1},{mean_fill:.1},{p50_fill:.1},{p95_fill:.1},{fill:.1},{final_fill:.1},{intf},{extf},{flush},{docc},{upk},\
             {intfr},{seq}",
            pool = cell.pool,
            threads = cell.threads,
            mix = cell.mix,
            handoff = cell.cross,
            handoff_actual = agg.handoff_actual,
            free_handoffs = agg.free_handoffs,
            free_decisions = agg.free_decisions,
            class = CLASS_NAMES[c],
            rep = agg.rep,
            seed = agg.seed,
            status = agg.status,
            observed = q.observed,
            samples = q.samples,
            p50 = csv_u64(q.p50),
            p99 = csv_u64(q.p99),
            p999 = csv_u64(q.p999),
            max = csv_u64(q.max),
            attempt = agg.attempt,
            success = agg.success,
            workload_iter = agg.workload_iter,
            ba = agg.alloc_attempts[0],
            bs = agg.alloc_successes[0],
            ma = agg.alloc_attempts[1],
            ms = agg.alloc_successes[1],
            ha = agg.alloc_attempts[2],
            hs = agg.alloc_successes[2],
            hp = agg.hp,
            afail = agg.afail,
            prefill = agg.prefill_fill,
            mean_fill = agg.mean_fill,
            p50_fill = agg.p50_fill,
            p95_fill = agg.p95_fill,
            fill = agg.peak_fill,
            final_fill = agg.final_fill,
            intf = agg.int_frag,
            extf = agg.ext_frag,
            flush = agg.flush,
            docc = agg.depot_occ,
            upk = cell.k.util_peak_pct,
            intfr = agg.int_frag_ratio,
            seq = agg.seq_frames,
        );
    }
}

fn validate_names(key: &str, spec: &str, allowed: &[&str]) {
    let mut seen = Vec::new();
    for value in spec.split(',').map(str::trim) {
        assert!(
            allowed.contains(&value),
            "{key} contains unsupported value {value:?}"
        );
        assert!(
            !seen.contains(&value),
            "{key} contains duplicate value {value}"
        );
        seen.push(value);
    }
    assert!(!seen.is_empty(), "{key} must not be empty");
}

fn main() {
    let csv = std::env::var("DEP_FORMAT").as_deref() == Ok("csv");

    let fixed_ops = std::env::var("DEP_OPS").ok().map(|value| {
        let value = value
            .parse::<usize>()
            .unwrap_or_else(|_| panic!("DEP_OPS contains invalid value {value:?}"));
        assert!(value > 0, "DEP_OPS must be > 0");
        value
    });
    let ops_per_frame = env_usize("DEP_OPS_PER_FRAME", 2);
    let min_ops = env_usize("DEP_MIN_OPS", 0);
    let max_ops = env_usize("DEP_MAX_OPS", MAX_OPS_TOTAL);
    let reps = env_usize("DEP_REPS", 7);
    let death = env_usize("DEP_DEATH", 30);
    let ram_cap = env_usize("DEP_RAM_CAP", DEFAULT_RAM_CAP_FRAMES);
    let producers = env_usize("DEP_PRODUCERS", 500);
    let util_floor = env_usize("DEP_UTIL_FLOOR", 50);
    let util_cycles = env_usize("DEP_UTIL_CYCLES", 0);

    let default_pools: Vec<usize> = vec![
        DEFAULT_RAM_CAP_FRAMES / 64,
        DEFAULT_RAM_CAP_FRAMES / 16,
        DEFAULT_RAM_CAP_FRAMES / 4,
    ];
    let mut pools = parse_list("DEP_POOLS", &default_pools, false);

    let mut threads_list = parse_threads("DEP_THREADS");

    // Per-CPU magazine depth and shared depot depth.
    let default_caps: Vec<usize> = vec![64, 128, 256, 512];
    let caps = parse_list("DEP_CAPS", &default_caps, false);
    let default_dcaps: Vec<usize> = vec![256, 512, 1024, 2048];
    let dcaps = parse_list("DEP_DCAPS", &default_dcaps, false);

    // (label, multi_per_mille, huge_per_mille). `base`/`multi`/`huge` are the
    // isolated single-class primitives (every alloc is that class); `kernel` is
    // the one illustrative realistic mix.
    let mut mixes: [(&str, usize, usize); 5] = [
        ("base", 0, 0),
        ("multi", 1000, 0),
        ("kernel", 150, 20),
        ("huge", 0, 1000),
        ("huge-heavy", 150, 100),
    ];
    let mix_sel = std::env::var("DEP_MIX").unwrap_or_else(|_| "kernel".to_string());
    let mix_active = |m: &str| mix_sel.split(',').map(str::trim).any(|x| x == m);

    // Flow shapes and their hand-off / cross points.
    let flow_sel =
        std::env::var("DEP_FLOWS").unwrap_or_else(|_| "directional,symmetric".to_string());
    let flow_active = |f: &str| flow_sel.split(',').map(str::trim).any(|x| x == f);
    let default_handoff: Vec<usize> = vec![50];
    let dir_handoff = parse_list("DEP_HANDOFF", &default_handoff, true);
    let default_sym: &[usize] = &[20];
    let sym_handoff = parse_list("DEP_SYM", default_sym, true);

    // (directional, handoff%, flow label) cells, in run order.
    let mut flow_cells: Vec<(bool, usize, &str)> = Vec::new();
    if flow_active("directional") {
        for &h in &dir_handoff {
            flow_cells.push((true, h, "directional"));
        }
    }
    if flow_active("symmetric") {
        for &h in &sym_handoff {
            flow_cells.push((false, h, "symmetric"));
        }
    }

    let default_util: Vec<usize> = vec![90];
    let mut util_peaks = parse_list("DEP_UTIL_PEAK", &default_util, false);

    let backend_sel = std::env::var("DEP_BACKENDS").unwrap_or_else(|_| "summary".to_string());
    let want = |b: &str| backend_sel.split(',').map(str::trim).any(|x| x == b);

    assert!(reps > 0, "DEP_REPS must be > 0");
    assert!(ops_per_frame > 0, "DEP_OPS_PER_FRAME must be > 0");
    assert!(max_ops > 0, "DEP_MAX_OPS must be > 0");
    assert!(
        min_ops <= max_ops,
        "DEP_MIN_OPS must not exceed DEP_MAX_OPS"
    );
    assert!(death <= 100, "DEP_DEATH must be <= 100");
    assert!(producers <= 1000, "DEP_PRODUCERS must be <= 1000");
    assert!(util_floor <= 100, "DEP_UTIL_FLOOR must be <= 100");
    assert!(
        caps.iter().all(|v| [64, 128, 256, 512].contains(v)),
        "DEP_CAPS contains an unsupported capacity"
    );
    assert!(
        dcaps.iter().all(|v| [256, 512, 1024, 2048].contains(v)),
        "DEP_DCAPS contains an unsupported capacity"
    );
    assert!(
        dir_handoff.iter().chain(&sym_handoff).all(|&v| v <= 100),
        "handoff percentages must be <= 100"
    );
    assert!(
        util_peaks.iter().all(|&v| v <= 100),
        "DEP_UTIL_PEAK values must be <= 100"
    );
    if util_cycles > 0 {
        assert!(
            util_peaks.iter().all(|&v| util_floor <= v),
            "DEP_UTIL_FLOOR must not exceed a swept peak"
        );
    }
    validate_names(
        "DEP_MIX",
        &mix_sel,
        &["base", "multi", "kernel", "huge", "huge-heavy"],
    );
    validate_names("DEP_FLOWS", &flow_sel, &["directional", "symmetric"]);
    validate_names(
        "DEP_BACKENDS",
        &backend_sel,
        &["summary", "bitmap", "freelist"],
    );

    let schedule_seed = order_seed();
    deterministic_shuffle(&mut pools, schedule_seed ^ 0x11);
    deterministic_shuffle(&mut threads_list, schedule_seed ^ 0x12);
    deterministic_shuffle(&mut mixes, schedule_seed ^ 0x13);
    deterministic_shuffle(&mut flow_cells, schedule_seed ^ 0x14);
    deterministic_shuffle(&mut util_peaks, schedule_seed ^ 0x15);

    let floor_ns = stats::report_floor_ns();
    eprintln!(
        "depot-sweep — pools={pools:?} threads={threads_list:?} \
         caps={caps:?} dcaps={dcaps:?} flows={flow_cells:?} util={util_peaks:?} \
         mix={mix_sel} backends={backend_sel} producers={producers}‰ reps={reps} \
         ops/frame={ops_per_frame} min_ops={min_ops} max_ops={max_ops} floor={floor_ns}ns"
    );
    if csv {
        println!("{DEP_CSV_HEADER}");
    }

    let n_mix = mixes.iter().filter(|(m, _, _)| mix_active(m)).count();
    let total = pools.len() * threads_list.len() * flow_cells.len() * n_mix * util_peaks.len();
    let t0 = Instant::now();
    let mut cell_idx = 0usize;

    for &pool in &pools {
        let committed = pool <= ram_cap;
        let region_bytes = pool
            .checked_mul(BASE_BYTES)
            .expect("pool byte size overflow");
        for &threads in &threads_list {
            let ops = match fixed_ops {
                Some(f) => f,
                None => {
                    (ops_per_frame.saturating_mul(pool).clamp(min_ops, max_ops) / threads).max(1)
                }
            };
            for &(mix, multi, huge) in &mixes {
                if !mix_active(mix) {
                    continue;
                }
                for &util_peak in &util_peaks {
                    for &(directional, handoff, flow) in &flow_cells {
                        let k = Knobs {
                            ops,
                            cross_cpu_pct: handoff,
                            directional,
                            producer_per_mille: producers,
                            multi_per_mille: multi,
                            huge_per_mille: huge,
                            death_pct: death,
                            util_floor_pct: util_floor,
                            util_peak_pct: util_peak,
                            util_cycles,
                            ..Knobs::default()
                        };
                        let ctx = Cell {
                            pool,
                            threads,
                            mix,
                            cross: handoff,
                            k,
                            reps,
                            csv,
                            fragmentation_only: false,
                        };
                        cell_idx += 1;
                        let el = t0.elapsed().as_secs_f64();
                        let eta = if cell_idx > 1 {
                            el / (cell_idx - 1) as f64 * (total - cell_idx + 1) as f64
                        } else {
                            0.0
                        };
                        eprintln!(
                            "[cell {cell_idx}/{total} elapsed {el:.0}s eta ~{eta:.0}s] \
                             pool={pool} threads={threads} mix={mix} flow={flow} \
                             handoff={handoff} util={util_peak} ops/thr={ops}"
                        );

                        // One depot variant: backend `$bty` (named `$alloc`), magazine
                        // depth `$cap`, depot depth `$dcap`, flush policy `$pol`
                        // (tag ``). The peak `depot_occ_pct` and total wrapper
                        // reclamation counter behind `flush_per_huge` both need the concrete type,
                        // so the snap/flush closures are annotated via `DepotT`.
                        macro_rules! depot_one {
                            ($alloc:literal, $bty:ty, $buddy:literal, $cap:literal, $dcap:literal, $pol:ty, $tag:literal) => {{
                                measure(
                                    &ctx,
                                    $alloc,
                                    concat!(
                                        "depot-",
                                        $tag,
                                        "-c",
                                        stringify!($cap),
                                        "-d",
                                        stringify!($dcap)
                                    ),
                                    || {
                                        build_in_pool::<DepotT<$bty, $cap, $dcap, $pol>>(
                                            pool,
                                            region_bytes,
                                            committed,
                                            $buddy,
                                            || DepotAllocator::new(BASE, <$bty>::new(BASE)),
                                        )
                                    },
                                    |_a: &DepotT<$bty, $cap, $dcap, $pol>, _live: usize| {
                                        #[cfg(feature = "stats")]
                                        {
                                            snap_in(_a, _live).map(|mut f| {
                                                f.depot_occ_pct = Some(
                                                    _a.peak_depot_len() as f64 / $dcap as f64
                                                        * 100.0,
                                                );
                                                f.sequestered_frames = Some(_a.cached_frames());
                                                f
                                            })
                                        }
                                        #[cfg(not(feature = "stats"))]
                                        {
                                            None
                                        }
                                    },
                                    |_a: &DepotT<$bty, $cap, $dcap, $pol>| -> Option<usize> {
                                        #[cfg(feature = "stats")]
                                        {
                                            Some(_a.frames_flushed())
                                        }
                                        #[cfg(not(feature = "stats"))]
                                        {
                                            None
                                        }
                                    },
                                    depot_emit,
                                );
                            }};
                        }

                        // Both flush policies over one (cap, dcap).
                        macro_rules! depot_pair {
                            ($alloc:literal, $bty:ty, $buddy:literal, $cap:literal, $dcap:literal, $reverse:expr) => {{
                                if $reverse {
                                    depot_one!(
                                        $alloc, $bty, $buddy, $cap, $dcap, FullFlush, "full"
                                    );
                                    depot_one!(
                                        $alloc, $bty, $buddy, $cap, $dcap, LazyFlush, "lazy"
                                    );
                                } else {
                                    depot_one!(
                                        $alloc, $bty, $buddy, $cap, $dcap, LazyFlush, "lazy"
                                    );
                                    depot_one!(
                                        $alloc, $bty, $buddy, $cap, $dcap, FullFlush, "full"
                                    );
                                }
                            }};
                        }

                        // For one (backend, cap): the magazine, then every selected
                        // depot cap under both flush policies. Caps/dcaps are
                        // compile-time literals gated by the runtime lists.
                        macro_rules! per_cap {
                            ($alloc:literal, $bty:ty, $buddy:literal, $cap:literal, $reverse:expr) => {{
                                if caps.contains(&$cap) {
                                    macro_rules! mag {
                                        () => {
                                            measure(
                                                &ctx,
                                                $alloc,
                                                concat!("mag-c", stringify!($cap)),
                                                || {
                                                    build_in_pool::<MagT<$bty, $cap>>(
                                                        pool,
                                                        region_bytes,
                                                        committed,
                                                        $buddy,
                                                        || {
                                                            MagazineAllocator::new(
                                                                BASE,
                                                                <$bty>::new(BASE),
                                                            )
                                                        },
                                                    )
                                                },
                                                |_a: &MagT<$bty, $cap>, _live: usize| {
                                                    #[cfg(feature = "stats")]
                                                    {
                                                        snap_in(_a, _live).map(|mut f| {
                                                            f.sequestered_frames =
                                                                Some(_a.cached_frames());
                                                            f
                                                        })
                                                    }
                                                    #[cfg(not(feature = "stats"))]
                                                    {
                                                        let _ = (_a, _live);
                                                        None
                                                    }
                                                },
                                                no_flush,
                                                depot_emit,
                                            )
                                        };
                                    }
                                    if $reverse {
                                        if dcaps.contains(&2048) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 2048, $reverse);
                                        }
                                        if dcaps.contains(&1024) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 1024, $reverse);
                                        }
                                        if dcaps.contains(&512) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 512, $reverse);
                                        }
                                        if dcaps.contains(&256) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 256, $reverse);
                                        }
                                        mag!();
                                    } else {
                                        mag!();
                                        if dcaps.contains(&256) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 256, $reverse);
                                        }
                                        if dcaps.contains(&512) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 512, $reverse);
                                        }
                                        if dcaps.contains(&1024) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 1024, $reverse);
                                        }
                                        if dcaps.contains(&2048) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 2048, $reverse);
                                        }
                                    }
                                }
                            }};
                        }

                        // One backend: `bare`, then the cap × dcap × flush factorial.
                        macro_rules! sweep_backend {
                            ($alloc:literal, $bty:ty, $buddy:literal, $run:expr, $reverse:expr) => {{
                                if $run {
                                    macro_rules! bare {
                                        () => {
                                            measure(
                                                &ctx,
                                                $alloc,
                                                "bare",
                                                || {
                                                    build_in_pool::<$bty>(
                                                        pool,
                                                        region_bytes,
                                                        committed,
                                                        $buddy,
                                                        || <$bty>::new(BASE),
                                                    )
                                                },
                                                snap_in,
                                                no_flush,
                                                depot_emit,
                                            )
                                        };
                                    }
                                    if $reverse {
                                        per_cap!($alloc, $bty, $buddy, 512, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 256, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 128, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 64, $reverse);
                                        bare!();
                                    } else {
                                        bare!();
                                        per_cap!($alloc, $bty, $buddy, 64, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 128, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 256, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 512, $reverse);
                                    }
                                }
                            }};
                        }

                        let reverse_order = cell_idx.is_multiple_of(2);
                        let mut backend_order = [0usize, 1, 2];
                        let blen = backend_order.len();
                        backend_order.rotate_left(cell_idx % blen);
                        if reverse_order {
                            backend_order.reverse();
                        }
                        for backend in backend_order {
                            match backend {
                                0 => sweep_backend!(
                                    "summary",
                                    Summary,
                                    true,
                                    want("summary"),
                                    reverse_order
                                ),
                                1 => sweep_backend!(
                                    "bitmap",
                                    Bitmap,
                                    true,
                                    want("bitmap"),
                                    reverse_order
                                ),
                                2 => sweep_backend!(
                                    "freelist",
                                    Flist,
                                    false,
                                    want("freelist") && committed,
                                    reverse_order
                                ),
                                _ => unreachable!(),
                            }
                        }
                    }
                }
            }
        }
    }
}
