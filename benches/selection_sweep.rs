//! Production-allocator **selection sweep**.
//!
//! Every candidate is driven through the *same* phased multi-tenant workload
//! over a grid of **pool × threads × size-mix × cross-CPU**, with a
//! **paired per-rep seed**
//!
//! ## Candidates
//!
//! Backends `bitmap` (`BitmapBuddy`), `summary` (`SummaryBuddy`), `list`
//! (`ListBuddy`), `freelist` (`FreeList`), each measured across **four cache
//! tiers** so the CSV grouped by `alloc` compares them on identical curves:
//!
//! * `bare` — the raw backend.
//! * `mag` — per-CPU magazine front-end.
//! * `depot-lazy-d<N>` — magazine + shared depot tier at the fixed grid capacity
//!   `DEPOT_CAP`, under the depot's default `LazyFlush` policy. The depot carries
//!   the `flush_per_huge` work-asymmetry metric.
//!
//! External anchors: `LockedExternBuddy` (heap-metadata buddy) and
//! `LockedExternTlsf` (O(1) TLSF).
//!
//! ## First-touch fairness & the sparse pool
//!
//! Pools that fit host RAM (`≤ SEL_RAM_CAP` frames) use a **committed** region
//! that is **prefaulted in full for every candidate**, so timed latency excludes
//! first-touch page faults. Pools larger than RAM use a sparse `mmap(MAP_NORESERVE)`
//! region — sound **only** for allocators whose metadata never touches handed-out
//! frames, so at those sizes only `bitmap`/`summary`/`ext-buddy` run. The intrusive
//! (`freelist`/`list`) and in-pool-header (`tlsf`) candidates are capped at `SLOW_POOL_CAP`.
//!
//! Run:
//! ```text
//! SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep > sweep.csv
//! # quick smoke:
//! SEL_OPS=2000 SEL_REPS=1 SEL_POOLS=4096,65536 SEL_THREADS=1,4 \
//!   cargo bench --features stats --bench selection_sweep
//! ```
//! Env knobs: `SEL_FORMAT`, `SEL_OPS`, `SEL_OPS_PER_FRAME`, `SEL_MAX_OPS`,
//! `SEL_REPS`, `SEL_POOLS`, `SEL_THREADS`, `SEL_CROSS`, `SEL_DEATH`,
//! `SEL_RAM_CAP`, `SEL_MIX`, `SEL_NO_ANCHORS`.
//! `BENCH_CELL_BUDGET_S` (shared, default 90s; `0` disables):
//! per-rep wall-time cap; a candidate that exceeds it is recorded as impractical
//! (out-of-range latency, zero throughput).
//! `BENCH_IMPRACTICAL_SKIP` (shared, default 3; `0` disables): after a curve is ruled
//! impractical this many times at a pool, its remaining same-pool cells are
//! short-circuited to the sentinel without running.
//!
//! Build with `--features stats` to populate the fragmentation and
//! `flush_per_huge` columns. Each op is bracketed by two `Instant::now()` calls
//! (~20–40 ns floor) — read p99/p99.9, not p50.

use frame_alloc::{
    BitmapBuddyAllocator, DepotAllocator, FreeListAllocator, ListBuddyAllocator, MagazineAllocator,
    NoInterruptControl, SummaryBuddyAllocator,
};
use std::thread;
use std::time::Instant;

#[path = "common/extern_buddy.rs"]
mod extern_buddy;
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
use extern_tlsf::LockedExternTlsf;
use harness::{BenchCpuId, IdentityProv};
use stats::env_usize;
use sweep::{
    CAP, CSV_HEADER, Cell, DEFAULT_RAM_CAP_FRAMES, DEPOT_CAP, MAX_OPS_TOTAL, MIN_OPS_TOTAL, SLOTS,
    SLOW_POOL_CAP, build_in_pool, emit_rows, measure, mk_region, no_flush, parse_list, snap_in,
    snap_none,
};
use workload::{BASE, BASE_BYTES, Knobs, ORDERS};

type Summary = SummaryBuddyAllocator<ORDERS>;
type Bitmap = BitmapBuddyAllocator<ORDERS>;
type List = ListBuddyAllocator<ORDERS, IdentityProv, NoInterruptControl>;
type Flist = FreeListAllocator<IdentityProv, NoInterruptControl>;
type Mag<A> = MagazineAllocator<A, BenchCpuId, SLOTS, CAP>;
type Depot<A> = DepotAllocator<A, BenchCpuId, SLOTS, CAP, DEPOT_CAP>;

/// TLSF anchor at a compile-time `FLLEN` (first-level depth) sized for the cell's
/// pool. Always committed (it is capped at `SLOW_POOL_CAP`).
fn run_tlsf<const FLLEN: usize>(cell: &Cell) {
    let pool = cell.pool;
    measure(
        cell,
        "tlsf",
        "lk",
        || {
            let bytes = pool * BASE_BYTES;
            let r = mk_region(bytes, true);
            let a = LockedExternTlsf::<FLLEN>::new(r.addr(), BASE);
            a.add_frames(pool, BASE);
            (a, r)
        },
        snap_none,
        no_flush,
        emit_rows,
    );
}

/// Default pool sizes in 4 KiB base frames: 16 MiB, 256 MiB, 1 GiB, 4 GiB, 64 GiB.
const DEFAULT_POOLS: [usize; 5] = [1 << 12, 1 << 16, 1 << 18, 1 << 20, 1 << 24];

/// Default concurrency ladder (clamped to the host's logical CPUs and `SLOTS`).
const DEFAULT_THREADS: [usize; 4] = [1, 2, 4, 8];

fn main() {
    let csv = std::env::var("SEL_FORMAT").as_deref() == Ok("csv");
    let fixed_ops = std::env::var("SEL_OPS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0);
    let ops_per_frame = env_usize("SEL_OPS_PER_FRAME", 2);
    let max_ops = env_usize("SEL_MAX_OPS", MAX_OPS_TOTAL);
    let reps = env_usize("SEL_REPS", 5);
    let death = env_usize("SEL_DEATH", 30);
    let ram_cap = env_usize("SEL_RAM_CAP", DEFAULT_RAM_CAP_FRAMES);
    let anchors = std::env::var("SEL_NO_ANCHORS").is_err();
    // Wrapper label for the depot tier — fixed grid cap, default LazyFlush policy.
    let depot_wrapper = format!("depot-lazy-d{DEPOT_CAP}");

    let pools = parse_list("SEL_POOLS", &DEFAULT_POOLS, false);
    let host = thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(8);
    let threads_list: Vec<usize> = parse_list("SEL_THREADS", &DEFAULT_THREADS, false)
        .into_iter()
        .filter(|&t| t <= host.min(SLOTS))
        .collect();
    let cross_list = parse_list("SEL_CROSS", &[20], true);

    // (label, multi_per_mille, huge_per_mille): all-base / kernel-typical / huge-heavy.
    let mixes: [(&str, usize, usize); 3] =
        [("base", 0, 0), ("kernel", 150, 20), ("huge", 150, 100)];
    // Optional comma-list filter (e.g. `SEL_MIX=kernel,huge`); compared by slice, no
    // per-name allocation.
    let mix_filter = std::env::var("SEL_MIX").ok();
    let active = |m: &str| {
        mix_filter
            .as_deref()
            .is_none_or(|s| s.split(',').map(str::trim).any(|x| x == m))
    };

    eprintln!(
        "selection sweep — pools={pools:?} threads={threads_list:?} cross={cross_list:?} \
         (host {host}) ops/frame={ops_per_frame} max_ops={max_ops} reps={reps} \
         ram_cap={ram_cap} anchors={anchors}"
    );
    if csv {
        println!("{CSV_HEADER}");
    }

    let n_mix = mixes.iter().filter(|(m, _, _)| active(m)).count();
    let total = pools.len() * threads_list.len() * cross_list.len() * n_mix;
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
                if !active(mix) {
                    continue;
                }
                for &cross in &cross_list {
                    let k = Knobs {
                        ops,
                        cross_cpu_pct: cross,
                        multi_per_mille: multi,
                        huge_per_mille: huge,
                        death_pct: death,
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

                    // All cache tiers over one backend: `bare`, `mag`, and `depot`. `$buddy`
                    // gates the sparse bitmap prefault; `$run` gates the whole backend.
                    macro_rules! sweep_backend {
                        ($alloc:literal, $bty:ty, $buddy:literal, $run:expr) => {{
                            if $run {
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
                                    emit_rows,
                                );
                                measure(
                                    &ctx,
                                    $alloc,
                                    "mag",
                                    || {
                                        build_in_pool::<Mag<$bty>>(
                                            pool,
                                            region_bytes,
                                            committed,
                                            $buddy,
                                            || MagazineAllocator::new(BASE, <$bty>::new(BASE)),
                                        )
                                    },
                                    snap_in,
                                    no_flush,
                                    emit_rows,
                                );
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
                                            || DepotAllocator::new(BASE, <$bty>::new(BASE)),
                                        )
                                    },
                                    snap_in,
                                    |_a: &Depot<$bty>, _att: u64| -> Option<f64> {
                                        #[cfg(feature = "stats")]
                                        {
                                            Some(if _att == 0 {
                                                0.0
                                            } else {
                                                _a.frames_flushed() as f64 / _att as f64
                                            })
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

                    // In-crate backends × all cache tiers (bare/mag/depot). Buddies
                    // run at every pool; intrusive backends only within SLOW_POOL_CAP.
                    sweep_backend!("bitmap", Bitmap, true, true);
                    sweep_backend!("summary", Summary, true, true);
                    sweep_backend!("list", List, false, slow_ok);
                    sweep_backend!("freelist", Flist, false, slow_ok);

                    // External anchors.
                    if anchors {
                        measure(
                            &ctx,
                            "ext-buddy",
                            "lk",
                            || {
                                // Heap-side metadata: frames untouched, so sparse needs no prefault.
                                let r = mk_region(region_bytes, committed);
                                let a = LockedExternBuddy::<ORDERS>::new(r.addr(), BASE);
                                a.add_frames(pool);
                                (a, r)
                            },
                            snap_none,
                            no_flush,
                            emit_rows,
                        );
                        if slow_ok {
                            // FLLEN sized so the pool fits in one TLSF first-level span.
                            if pool <= 4096 {
                                run_tlsf::<20>(&ctx);
                            } else {
                                run_tlsf::<24>(&ctx);
                            }
                        }
                    }
                }
            }
        }
    }
}
