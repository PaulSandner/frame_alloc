//! Production-allocator **selection sweep**.
//!
//! Every candidate is driven through the *same* phased multi-tenant workload
//! over a grid of **pool × threads × size-mix × cross-CPU**, with a
//! **paired per-rep seed**
//!
//! ## Candidates
//!
//! Backends `bitmap` (`BitmapBuddy`), `summary` (`SummaryBuddy`), `list`
//! (`ListBuddy`), `freelist` (`FreeList`), each measured with:
//!
//! * `bare` - the raw backend.
//! * `depot-c<C>-d<N>` - magazine + shared depot tier at the fixed grid
//!   capacities `CAP`/`DEPOT_CAP`.
//!
//! External baselines: two single-lock structural anchors - `LockedExternBuddy`
//! (heap-metadata buddy) and `LockedExternTlsf` (O(1) TLSF) - plus `ExternLlfree`,
//! the lock-free multicore page-frame allocator LLFree (USENIX ATC'23), measured
//! both bare and under the same depot wrapper as the in-crate backends, so the
//! magazine tier's contribution is attributable independently of the backend.
//!
//! ## First-touch fairness & the sparse pool
//!
//! Pools that fit host RAM (`≤ SEL_RAM_CAP` frames) use a **committed** region
//! that is **prefaulted in full for every candidate**, so timed latency excludes
//! first-touch page faults. Pools larger than RAM use a sparse `mmap(MAP_NORESERVE)`
//! region - sound **only** for allocators whose metadata never touches handed-out
//! frames, so at those sizes only `bitmap`/`summary`/`ext-buddy`/`llfree` run.
//! The intrusive (`freelist`/`list`) candidates run when the logical pool fits
//! `SEL_RAM_CAP`; TLSF runs when its doubled backing region fits that same cap.
//!
//! Run:
//! ```text
//! SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep > sweep.csv
//! # quick smoke:
//! SEL_OPS=2000 SEL_REPS=1 SEL_POOLS=4096,65536 SEL_THREADS=1,4 \
//!   cargo bench --features stats --bench selection_sweep
//! ```
//! Env knobs: `SEL_FORMAT`, `SEL_OPS`, `SEL_OPS_PER_FRAME`, `SEL_MAX_OPS`,
//! `SEL_REPS`, `SEL_POOLS`, `SEL_THREADS`, `SEL_CROSS`, `SEL_UTIL_PEAK`
//! (actual global-pool fill, default `70`), `SEL_UTIL_FLOOR` (triangle floor,
//! default `50`), `SEL_UTIL_CYCLES` (default `0`, fixed target), `SEL_DEATH`
//! (comma list, default `30`), `SEL_MULTI_ORDERS` (comma list of inclusive
//! `min-max` buddy-order ranges for multi-frame requests, default `1-3`),
//! `SEL_RAM_CAP`, `SEL_MIX`, `SEL_INCLUDE_BARE`, `SEL_NO_ANCHORS`,
//! `SEL_FRAG_ONLY` (single untimed fixed-operation pass with a final snapshot).
//! Latency uses the same fixed per-cell iteration count as the paired workload;
//! `BENCH_LATENCY_SAMPLES` only caps the retained reservoir per class and worker.
//! `BENCH_WARMUP_PCT` (shared, default `100`; `0` disables) controls unmeasured
//! post-prefill churn. `BENCH_CELL_BUDGET_S` (shared, default 90s; `0` disables)
//! is a soft per-pass workload budget covering prefill, warmup, inbox draining,
//! and measured work; throughput and latency receive separate allowances.
//! `BENCH_IMPRACTICAL_SKIP` (shared, default `2`; `0` disables): after this many
//! reps of a candidate time out within one cell, its remaining reps there are
//! short-circuited to the sentinel without running; other cells are unaffected.
//!
//! Build with `--features stats` to populate the fragmentation and
//! `flush_per_huge` columns. The latter counts frames reclaimed from all wrapper
//! cache tiers, normalized by huge-allocation attempts. Throughput runs contain
//! no per-call clock reads; separate latency runs bracket each call with
//! `Instant::now()` (~20–40 ns floor), so read p99/p99.9 rather than p50. The
//! floor is emitted as `instant_floor_ns=<n>` on stderr.

use frame_alloc::{
    BitmapBuddyAllocator, DepotAllocator, FreeListAllocator, ListBuddyAllocator,
    NoInterruptControl, SummaryBuddyAllocator,
};
use std::thread;
use std::time::Instant;

#[path = "common/extern_buddy.rs"]
mod extern_buddy;
#[path = "common/extern_llfree.rs"]
mod extern_llfree;
#[path = "common/extern_tlsf.rs"]
mod extern_tlsf;
#[path = "common/harness.rs"]
mod harness;
#[path = "common/stats.rs"]
mod stats;
#[path = "common/sweep.rs"]
mod sweep;
#[path = "common/workload.rs"]
mod workload;

use extern_buddy::LockedExternBuddy;
use extern_llfree::ExternLlfree;
use extern_tlsf::LockedExternTlsf;
use harness::{BenchCpuId, IdentityProv};
use stats::env_usize;
#[cfg(feature = "stats")]
use sweep::snap_in;
use sweep::{
    CAP, CSV_HEADER, Cell, DEFAULT_RAM_CAP_FRAMES, DEPOT_CAP, MAX_OPS_TOTAL, MIN_OPS_TOTAL, SLOTS,
    build_in_pool, deterministic_shuffle, emit_rows, measure, mk_region, no_flush, no_reset,
    order_seed, parse_list, parse_threads, snap_in_exact, snap_in_frag, snap_none,
};
use workload::{BASE, BASE_BYTES, HUGE_ORDER, Knobs, ORDERS, warmup_pct};

type Summary = SummaryBuddyAllocator<ORDERS, IdentityProv>;
type Bitmap = BitmapBuddyAllocator<ORDERS, IdentityProv>;
type List = ListBuddyAllocator<ORDERS, IdentityProv, NoInterruptControl>;
type Flist = FreeListAllocator<IdentityProv, NoInterruptControl>;
type Depot<A> = DepotAllocator<A, BenchCpuId, SLOTS, CAP, DEPOT_CAP>;

/// TLSF anchor at a compile-time `FLLEN` (first-level depth) sized for the cell's
/// pool. Always committed; the caller only runs TLSF when `2 * pool <= SEL_RAM_CAP`.
///
/// TLSF is given a region **twice** the logical `pool` size. It is a byte-granular
/// heap, not a frame allocator: each request pays a `GRANULARITY/2` header plus up
/// to `BASE_BYTES - GRANULARITY/2` of leading padding to meet the frame-alignment
/// contract, so a single-base-frame allocation costs ~2 base frames of pool (see
/// `common/extern_tlsf.rs`). Doubling the region lets TLSF reach the same *logical*
/// fill as the frame allocators, so its throughput/latency is comparable; the
/// `pool_frames` denominator stays the logical `pool`, so the ~2× space cost is
/// inherent to the candidate and not hidden.
fn run_tlsf<const FLLEN: usize>(cell: &Cell) {
    let pool = cell.pool;
    let region_frames = pool
        .checked_mul(2)
        .expect("tlsf region frame count overflow");
    measure(
        cell,
        "tlsf",
        "lk",
        || {
            let bytes = region_frames * BASE_BYTES;
            let r = mk_region(bytes, true);
            let a = LockedExternTlsf::<FLLEN>::new(r.addr(), BASE);
            a.add_frames(region_frames, BASE);
            (a, r)
        },
        snap_none,
        no_reset,
        no_flush,
        emit_rows,
    );
}

/// Default pool sizes in 4 KiB base frames: 16 MiB, 256 MiB, 1 GiB, 4 GiB, 64 GiB.
const DEFAULT_POOLS: [usize; 5] = [1 << 12, 1 << 16, 1 << 18, 1 << 20, 1 << 24];

/// Fail fast on an unknown or duplicate name in a comma-list knob.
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

/// Parse `SEL_MULTI_ORDERS` - a comma list of inclusive `min-max` buddy-order
/// ranges for multi-frame requests (e.g. `1-3,3-5`), default `1-3`. Each `max`
/// must sit strictly below the huge order so the multi class never collides with
/// the huge class.
fn parse_multi_orders() -> Vec<(usize, usize)> {
    let Ok(spec) = std::env::var("SEL_MULTI_ORDERS") else {
        return vec![(1, 3)];
    };
    let mut out = Vec::new();
    for token in spec.split(',') {
        let token = token.trim();
        let (lo, hi) = token
            .split_once('-')
            .unwrap_or_else(|| panic!("SEL_MULTI_ORDERS token {token:?} is not a min-max range"));
        let lo: usize = lo
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("SEL_MULTI_ORDERS min {lo:?} is not an integer"));
        let hi: usize = hi
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("SEL_MULTI_ORDERS max {hi:?} is not an integer"));
        assert!(
            lo >= 1 && lo <= hi,
            "SEL_MULTI_ORDERS range {token:?} must satisfy 1 <= min <= max"
        );
        assert!(
            hi < HUGE_ORDER,
            "SEL_MULTI_ORDERS max {hi} must be < huge order {HUGE_ORDER}"
        );
        assert!(
            !out.contains(&(lo, hi)),
            "SEL_MULTI_ORDERS contains duplicate range {token:?}"
        );
        out.push((lo, hi));
    }
    assert!(!out.is_empty(), "SEL_MULTI_ORDERS must not be empty");
    out
}

#[allow(clippy::collapsible_match)]
fn main() {
    let csv = std::env::var("SEL_FORMAT").as_deref() == Ok("csv");
    let fixed_ops = std::env::var("SEL_OPS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0);
    let ops_per_frame = env_usize("SEL_OPS_PER_FRAME", 2);
    let max_ops = env_usize("SEL_MAX_OPS", MAX_OPS_TOTAL);
    let reps = env_usize("SEL_REPS", 7);
    let ram_cap = env_usize("SEL_RAM_CAP", DEFAULT_RAM_CAP_FRAMES);
    let anchors = std::env::var("SEL_NO_ANCHORS").is_err();
    let include_bare = std::env::var("SEL_INCLUDE_BARE").as_deref() == Ok("1");
    let fragmentation_only = std::env::var("SEL_FRAG_ONLY").as_deref() == Ok("1");
    let depot_wrapper = format!("depot-c{CAP}-d{DEPOT_CAP}");
    let floor = if fragmentation_only {
        "disabled".to_string()
    } else {
        format!("{}ns", stats::report_floor_ns())
    };

    let mut pools = parse_list("SEL_POOLS", &DEFAULT_POOLS, false);
    let host = thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(8);
    let mut threads_list = parse_threads("SEL_THREADS");
    let mut cross_list = parse_list("SEL_CROSS", &[20], true);
    let mut util_peaks = parse_list("SEL_UTIL_PEAK", &[70], false);
    let mut deaths = parse_list("SEL_DEATH", &[30], true);
    let mut multi_orders = parse_multi_orders();
    let util_floor = env_usize("SEL_UTIL_FLOOR", 50);
    let util_cycles = env_usize("SEL_UTIL_CYCLES", 0);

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
    // Optional comma-list filter; compared by slice.
    let mix_filter = std::env::var("SEL_MIX").unwrap_or_else(|_| "kernel".to_string());
    let active = |m: &str| mix_filter.split(',').map(str::trim).any(|x| x == m);

    assert!(reps > 0, "SEL_REPS must be > 0");
    assert!(ops_per_frame > 0, "SEL_OPS_PER_FRAME must be > 0");
    assert!(max_ops > 0, "SEL_MAX_OPS must be > 0");
    assert!(
        deaths.iter().all(|&v| v <= 100),
        "SEL_DEATH values must be <= 100"
    );
    assert!(util_floor <= 100, "SEL_UTIL_FLOOR must be <= 100");
    assert!(
        cross_list.iter().all(|&v| v <= 100),
        "SEL_CROSS values must be <= 100"
    );
    assert!(
        util_peaks.iter().all(|&v| v <= 100),
        "SEL_UTIL_PEAK values must be <= 100"
    );
    if util_cycles > 0 {
        assert!(
            util_peaks.iter().all(|&v| util_floor <= v),
            "SEL_UTIL_FLOOR must not exceed a swept SEL_UTIL_PEAK"
        );
    }
    validate_names(
        "SEL_MIX",
        &mix_filter,
        &["base", "multi", "kernel", "huge", "huge-heavy"],
    );

    let schedule_seed = order_seed();
    deterministic_shuffle(&mut pools, schedule_seed ^ 0x01);
    deterministic_shuffle(&mut threads_list, schedule_seed ^ 0x02);
    deterministic_shuffle(&mut mixes, schedule_seed ^ 0x03);
    deterministic_shuffle(&mut cross_list, schedule_seed ^ 0x04);
    deterministic_shuffle(&mut util_peaks, schedule_seed ^ 0x05);
    deterministic_shuffle(&mut deaths, schedule_seed ^ 0x06);
    deterministic_shuffle(&mut multi_orders, schedule_seed ^ 0x07);

    eprintln!(
        "selection sweep - pools={pools:?} threads={threads_list:?} cross={cross_list:?} \
         util={util_peaks:?} death={deaths:?} orders={multi_orders:?} (host {host}) \
         ops/frame={ops_per_frame} max_ops={max_ops} \
         reps={reps} ram_cap={ram_cap} bare={include_bare} anchors={anchors} \
         frag_only={fragmentation_only} warmup={warmup}% floor={floor}",
        warmup = warmup_pct(),
    );
    if csv {
        println!("{CSV_HEADER}");
    }

    let n_mix = mixes.iter().filter(|(m, _, _)| active(m)).count();
    let total = pools.len()
        * threads_list.len()
        * cross_list.len()
        * util_peaks.len()
        * n_mix
        * deaths.len()
        * multi_orders.len();
    let t0 = Instant::now();
    let mut cell_idx = 0usize;

    for &pool in &pools {
        let committed = pool <= ram_cap;
        let tlsf_committed = pool.checked_mul(2).is_some_and(|frames| frames <= ram_cap);
        let region_bytes = pool
            .checked_mul(BASE_BYTES)
            .expect("pool byte size overflow");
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
                if !active(mix) {
                    continue;
                }
                for &util_peak in &util_peaks {
                    for &cross in &cross_list {
                        for &death in &deaths {
                            for &(mo_min, mo_max) in &multi_orders {
                                let k = Knobs {
                                    ops,
                                    cross_cpu_pct: cross,
                                    multi_per_mille: multi,
                                    huge_per_mille: huge,
                                    death_pct: death,
                                    multi_min_order: mo_min,
                                    multi_max_order: mo_max,
                                    util_floor_pct: util_floor,
                                    util_peak_pct: util_peak,
                                    util_cycles,
                                    ..Knobs::default()
                                };
                                let ctx = Cell {
                                    pool,
                                    threads,
                                    mix,
                                    cross,
                                    k,
                                    reps,
                                    csv,
                                    fragmentation_only,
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
                                    pool={pool} threads={threads} mix={mix} cross={cross} ops/thr={ops}"
                                );

                                // `bare` and `depot` over one backend. `$buddy` gates the sparse
                                // bitmap prefault; `$run` gates the whole backend.
                                macro_rules! sweep_backend {
                                    ($alloc:literal, $bty:ty, $buddy:literal, $bare_snap:path, $run:expr) => {{
                                        if $run {
                                            if include_bare {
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
                                                    $bare_snap,
                                                    no_reset,
                                                    no_flush,
                                                    emit_rows,
                                                );
                                            }
                                            measure(
                                                &ctx,
                                                $alloc,
                                                &depot_wrapper,
                                                || {
                                                    build_in_pool::<Depot<$bty>>(
                                                        pool,
                                                        region_bytes,
                                                        committed,
                                                        $buddy,
                                                        || {
                                                            DepotAllocator::new(
                                                                BASE,
                                                                <$bty>::new(BASE),
                                                            )
                                                        },
                                                    )
                                                },
                                                |_a: &Depot<$bty>, _live: usize| {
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
                                                |_a: &Depot<$bty>| {
                                                    #[cfg(feature = "stats")]
                                                    _a.reset_activity_stats();
                                                },
                                                |_a: &Depot<$bty>| -> Option<usize> {
                                                    #[cfg(feature = "stats")]
                                                    {
                                                        Some(_a.frames_flushed())
                                                    }
                                                    #[cfg(not(feature = "stats"))]
                                                    {
                                                        None
                                                    }
                                                },
                                                emit_rows,
                                            );
                                        }
                                    }};
                                }

                                // In-crate backends × bare/depot. The bitmap/summary buddies
                                // run at every pool, while the intrusive-metadata backends
                                // (list buddy, freelist) run only when the logical pool is
                                // committed by SEL_RAM_CAP.
                                let mut order = [0usize, 1, 2, 3, 4, 5, 6, 7];
                                let olen = order.len();
                                order.rotate_left(cell_idx % olen);
                                if cell_idx.is_multiple_of(2) {
                                    order.reverse();
                                }
                                for id in order {
                                    match id {
                                        0 => sweep_backend!(
                                            "bitmap",
                                            Bitmap,
                                            true,
                                            snap_in_frag,
                                            true
                                        ),
                                        1 => sweep_backend!(
                                            "summary",
                                            Summary,
                                            true,
                                            snap_in_frag,
                                            true
                                        ),
                                        2 => sweep_backend!(
                                            "list",
                                            List,
                                            false,
                                            snap_in_frag,
                                            committed
                                        ),
                                        3 => {
                                            sweep_backend!(
                                                "freelist",
                                                Flist,
                                                false,
                                                snap_in_exact,
                                                committed
                                            )
                                        }
                                        4 if anchors => measure(
                                            &ctx,
                                            "ext-buddy",
                                            "lk",
                                            || {
                                                let r = mk_region(region_bytes, committed);
                                                let a = LockedExternBuddy::<ORDERS>::new(
                                                    r.addr(),
                                                    BASE,
                                                );
                                                a.add_frames(pool);
                                                (a, r)
                                            },
                                            snap_none,
                                            no_reset,
                                            no_flush,
                                            emit_rows,
                                        ),
                                        5 if anchors && tlsf_committed => {
                                            if pool <= 4096 {
                                                run_tlsf::<20>(&ctx);
                                            } else {
                                                run_tlsf::<24>(&ctx);
                                            }
                                        }
                                        6 if anchors => measure(
                                            &ctx,
                                            "llfree",
                                            "lf",
                                            || {
                                                let r = mk_region(region_bytes, committed);
                                                let a = ExternLlfree::new(r.addr(), BASE, pool);
                                                (a, r)
                                            },
                                            snap_none,
                                            no_reset,
                                            no_flush,
                                            emit_rows,
                                        ),
                                        // LLFree under the same depot wrapper as the in-crate
                                        // backends.
                                        7 if anchors => measure(
                                            &ctx,
                                            "llfree",
                                            &depot_wrapper,
                                            || {
                                                let r = mk_region(region_bytes, committed);
                                                let a: Depot<ExternLlfree> = DepotAllocator::new(
                                                    BASE,
                                                    ExternLlfree::new(r.addr(), BASE, pool),
                                                );
                                                (a, r)
                                            },
                                            snap_none,
                                            |_a: &Depot<ExternLlfree>| {
                                                #[cfg(feature = "stats")]
                                                _a.reset_activity_stats();
                                            },
                                            |_a: &Depot<ExternLlfree>| -> Option<usize> {
                                                #[cfg(feature = "stats")]
                                                {
                                                    Some(_a.frames_flushed())
                                                }
                                                #[cfg(not(feature = "stats"))]
                                                {
                                                    None
                                                }
                                            },
                                            emit_rows,
                                        ),
                                        _ => {}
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
