//! Front-end sweep (depot, magazine).
//!
//! ## What it measures
//!
//! Every front-end tier on the **same** curves (CSV grouped by `alloc`):
//! `bare`, `mag-c<CAP>`, `depot-{lazy,full}-c<CAP>-d<DCAP>`. `CAP` and `DEPOT_CAP`
//! are first-class axes. The `depot_occ_pct` column is the *did-the-depot-fill*
//! diagnostic. Primary backend `summary`; `freelist` and `bitmap` are opt-in contrasts
//! via `DEP_BACKENDS`.
//!
//! Run:
//! ```text
//! DEP_FORMAT=csv cargo bench --features stats --bench depot_sweep > depot_sweep.csv
//! # quick smoke:
//! DEP_PROFILE=smoke cargo bench --features stats --bench depot_sweep
//! ```
//! `DEP_PROFILE ∈ {smoke, default, full}` presets the grid; any explicit `DEP_*`
//! env overrides. Env knobs: `DEP_FORMAT`, `DEP_OPS`, `DEP_OPS_PER_FRAME`,
//! `DEP_MAX_OPS`, `DEP_REPS`, `DEP_DEATH`, `DEP_RAM_CAP`, `DEP_POOLS`,
//! `DEP_THREADS`, `DEP_CAPS` (subset of {32,64,128, 256}), `DEP_DCAPS` (subset of
//! {512,2048,8192}), `DEP_MIX` ({kernel,huge}), `DEP_FLOWS`
//! ({directional,symmetric}), `DEP_HANDOFF` (directional hand-off %),
//! `DEP_SYM` (symmetric cross %), `DEP_UTIL_PEAK`, `DEP_UTIL_FLOOR` (triangle floor,
//! default 50; must not exceed any swept peak), `DEP_UTIL_CYCLES` (occupancy cycles,
//! default 0, fixed global fill), `DEP_PRODUCERS` (producer
//! per-mille, default 500), `DEP_BACKENDS`. Shared: `BENCH_MAX_THREADS`,
//! `BENCH_CELL_BUDGET_S`, `BENCH_IMPRACTICAL_SKIP`.
//!
//! Build with `--features stats` to populate the fragmentation, `flush_per_huge`
//! and `depot_occ_pct` columns. Throughput runs are uninstrumented; fresh latency
//! runs bracket each call with `Instant::now()` (~20–40 ns floor), so read
//! p99/p99.9 rather than p50. The floor is emitted as `instant_floor_ns=<n>`.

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
    Agg, Cell, DEFAULT_RAM_CAP_FRAMES, MAX_OPS_TOTAL, MIN_OPS_TOTAL, SLOTS, SLOW_POOL_CAP,
    build_in_pool, deterministic_shuffle, max_threads, measure, no_flush, order_seed, parse_list,
    parse_threads, snap_in,
};
use workload::{BASE, BASE_BYTES, CLASS_NAMES, Knobs, ORDERS};

type Summary = SummaryBuddyAllocator<ORDERS>;
type Bitmap = BitmapBuddyAllocator<ORDERS>;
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
const DEP_CSV_HEADER: &str = "alloc,wrapper,pool_frames,threads,mix,flow,handoff_pct,class,\
                              rep,seed,status,observed,samples,p50_ns,p99_ns,p99_min_ns,p99_max_ns,p999_ns,p999_min_ns,p999_max_ns,max_ns,\
                              attempt_mops,attempt_min_mops,attempt_max_mops,\
                              success_mops,success_min_mops,success_max_mops,\
                              workload_iter_mops,workload_iter_min_mops,workload_iter_max_mops,\
                              base_alloc_attempts,base_alloc_successes,multi_alloc_attempts,multi_alloc_successes,\
                              huge_alloc_attempts,huge_alloc_successes,\
                              hp_success_pct,alloc_fail,prefill_fill_pct,mean_fill_pct,p50_fill_pct,p95_fill_pct,peak_fill_pct,final_fill_pct,\
                              int_frag_bytes,ext_frag_ratio,flush_per_huge,depot_occ_pct,\
                              util_peak_pct,int_frag_ratio,frag_index,seq_frames";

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
            "{alloc},{wrapper},{pool},{threads},{mix},{flow},{handoff},{class},\
             {rep},{seed},{status},{observed},{samples},{p50},{p99},{p99min},{p99max},{p999},{p999min},{p999max},{max},\
             {attempt:.3},{attempt_min:.3},{attempt_max:.3},\
             {success:.3},{success_min:.3},{success_max:.3},\
             {workload_iter:.3},{workload_iter_min:.3},{workload_iter_max:.3},\
             {ba},{bs},{ma},{ms},{ha},{hs},{hp},{afail},{prefill:.1},{mean_fill:.1},{p50_fill:.1},{p95_fill:.1},{fill:.1},{final_fill:.1},{intf},{extf},{flush},{docc},{upk},\
             {intfr},{fragix},{seq}",
            pool = cell.pool,
            threads = cell.threads,
            mix = cell.mix,
            handoff = cell.cross,
            class = CLASS_NAMES[c],
            rep = agg.rep,
            seed = agg.seed,
            status = agg.status,
            observed = q.observed,
            samples = q.samples,
            p50 = csv_u64(q.p50),
            p99 = csv_u64(q.p99),
            p99min = csv_u64(q.p99_min),
            p99max = csv_u64(q.p99_max),
            p999 = csv_u64(q.p999),
            p999min = csv_u64(q.p999_min),
            p999max = csv_u64(q.p999_max),
            max = csv_u64(q.max),
            attempt = agg.attempt,
            attempt_min = agg.attempt_min,
            attempt_max = agg.attempt_max,
            success = agg.success,
            success_min = agg.success_min,
            success_max = agg.success_max,
            workload_iter = agg.workload_iter,
            workload_iter_min = agg.workload_iter_min,
            workload_iter_max = agg.workload_iter_max,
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
            fragix = agg.frag_index,
            seq = agg.seq_frames,
        );
    }
}

fn main() {
    let csv = std::env::var("DEP_FORMAT").as_deref() == Ok("csv");
    let profile = std::env::var("DEP_PROFILE").unwrap_or_else(|_| "default".to_string());
    let smoke = profile == "smoke";
    let full = profile == "full";

    let fixed_ops = std::env::var("DEP_OPS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0);
    let ops_per_frame = env_usize("DEP_OPS_PER_FRAME", 2);
    let max_ops = env_usize("DEP_MAX_OPS", MAX_OPS_TOTAL);
    let reps = env_usize("DEP_REPS", if smoke { 1 } else { 7 });
    let death = env_usize("DEP_DEATH", 30);
    let ram_cap = env_usize("DEP_RAM_CAP", DEFAULT_RAM_CAP_FRAMES);
    let producers = env_usize("DEP_PRODUCERS", 500);
    let util_floor = env_usize("DEP_UTIL_FLOOR", 50);
    let util_cycles = env_usize("DEP_UTIL_CYCLES", 0);

    let default_pools: Vec<usize> = if smoke {
        vec![SLOW_POOL_CAP]
    } else {
        vec![SLOW_POOL_CAP / 4, SLOW_POOL_CAP, SLOW_POOL_CAP * 4]
    };
    let mut pools = parse_list("DEP_POOLS", &default_pools, false);

    let mut threads_list = match std::env::var("DEP_THREADS") {
        Ok(_) => parse_threads("DEP_THREADS"),
        Err(_) if smoke => [1usize, 4]
            .into_iter()
            .filter(|&t| t <= max_threads())
            .collect(),
        Err(_) => parse_threads("DEP_THREADS"),
    };

    // Per-CPU magazine depth and shared depot depth.
    let default_caps: Vec<usize> = if smoke {
        vec![64]
    } else if full {
        vec![32, 64, 128, 256]
    } else {
        vec![64, 128, 256]
    };
    let caps = parse_list("DEP_CAPS", &default_caps, false);
    let default_dcaps: Vec<usize> = if smoke {
        vec![512, 8192]
    } else {
        vec![512, 2048, 8192]
    };
    let dcaps = parse_list("DEP_DCAPS", &default_dcaps, false);

    // (label, multi_per_mille, huge_per_mille). Both carry huge traffic so the
    // contiguous flush path the depot pays for is exercised.
    let mut mixes: [(&str, usize, usize); 2] = [("kernel", 150, 20), ("huge", 150, 100)];
    let default_mix = if smoke { "kernel" } else { "kernel,huge" };
    let mix_sel = std::env::var("DEP_MIX").unwrap_or_else(|_| default_mix.to_string());
    let mix_active = |m: &str| mix_sel.split(',').map(str::trim).any(|x| x == m);

    // Flow shapes and their hand-off / cross points.
    let flow_sel =
        std::env::var("DEP_FLOWS").unwrap_or_else(|_| "directional,symmetric".to_string());
    let flow_active = |f: &str| flow_sel.split(',').map(str::trim).any(|x| x == f);
    let default_handoff: Vec<usize> = if smoke {
        vec![50, 100]
    } else if full {
        vec![25, 50, 100]
    } else {
        vec![50]
    };
    let dir_handoff = parse_list("DEP_HANDOFF", &default_handoff, true);
    let default_sym: &[usize] = if full { &[0, 20, 50] } else { &[20] };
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

    let default_util: Vec<usize> = if full { vec![80, 90] } else { vec![90] };
    let mut util_peaks = parse_list("DEP_UTIL_PEAK", &default_util, false);

    let default_backends = if full {
        "summary,freelist,bitmap"
    } else {
        "summary"
    };
    let backend_sel =
        std::env::var("DEP_BACKENDS").unwrap_or_else(|_| default_backends.to_string());
    let want = |b: &str| backend_sel.split(',').map(str::trim).any(|x| x == b);

    let schedule_seed = order_seed();
    deterministic_shuffle(&mut pools, schedule_seed ^ 0x11);
    deterministic_shuffle(&mut threads_list, schedule_seed ^ 0x12);
    deterministic_shuffle(&mut mixes, schedule_seed ^ 0x13);
    deterministic_shuffle(&mut flow_cells, schedule_seed ^ 0x14);
    deterministic_shuffle(&mut util_peaks, schedule_seed ^ 0x15);

    let floor_ns = stats::report_floor_ns();
    eprintln!(
        "depot-sweep [{profile}] — pools={pools:?} threads={threads_list:?} \
         caps={caps:?} dcaps={dcaps:?} flows={flow_cells:?} util={util_peaks:?} \
         mix={mix_sel} backends={backend_sel} producers={producers}‰ reps={reps} \
         ops/frame={ops_per_frame} max_ops={max_ops} floor={floor_ns}ns"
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
        let slow_ok = pool <= SLOW_POOL_CAP;
        let region_bytes = pool * BASE_BYTES;
        for &threads in &threads_list {
            let ops = match fixed_ops {
                Some(f) => f,
                None => (ops_per_frame
                    .saturating_mul(pool)
                    .clamp(MIN_OPS_TOTAL, max_ops)
                    / threads)
                    .max(1),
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
                        // (tag `$tag`). The `depot_occ_pct` snapshot (depot fill / cap)
                        // and the `flush_per_huge` counter both need the concrete type,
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
                                                    _a.depot_len() as f64 / $dcap as f64 * 100.0,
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
                                        if dcaps.contains(&8192) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 8192, $reverse);
                                        }
                                        if dcaps.contains(&2048) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 2048, $reverse);
                                        }
                                        if dcaps.contains(&512) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 512, $reverse);
                                        }
                                        mag!();
                                    } else {
                                        mag!();
                                        if dcaps.contains(&512) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 512, $reverse);
                                        }
                                        if dcaps.contains(&2048) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 2048, $reverse);
                                        }
                                        if dcaps.contains(&8192) {
                                            depot_pair!($alloc, $bty, $buddy, $cap, 8192, $reverse);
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
                                        per_cap!($alloc, $bty, $buddy, 256, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 128, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 64, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 32, $reverse);
                                        bare!();
                                    } else {
                                        bare!();
                                        per_cap!($alloc, $bty, $buddy, 32, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 64, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 128, $reverse);
                                        per_cap!($alloc, $bty, $buddy, 256, $reverse);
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
                                    want("freelist") && slow_ok,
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
