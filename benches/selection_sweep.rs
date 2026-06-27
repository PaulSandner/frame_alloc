//! Production-allocator **selection sweep**.
//!
//! Every candidate is driven through the *same* phased multi-tenant workload
//! (`common/workload.rs`) over a grid of **pool × threads × size-mix ×
//! cross-CPU**, with a **paired per-rep seed** (identical across candidates
//! within a rep, decorrelated across reps via a SplitMix64 finaliser) so a
//! ranking must hold over several realisations.
//! Output is one CSV row per `(alloc, wrapper, pool, threads, mix, cross,
//! op-class)`; the gates → dominance → score → sensitivity analysis runs
//! off-line on the CSV.
//!
//! ## Candidates
//!
//! Backends `bitmap` (`BitmapBuddy`), `summary` (`SummaryBuddy`), `list`
//! (`ListBuddy`), `freelist` (`FreeList`), each measured across **four cache
//! tiers** so the CSV grouped by `alloc` compares them on identical curves:
//!
//! * `bare` — the raw backend.
//! * `mag` — per-CPU magazine front-end.
//! * `depot-lazy-d<N>` / `depot-full-d<N>` — magazine + shared depot tier at the
//!   fixed grid capacity `SEL_DEPOT_CAP` (`N`), under each flush policy. The depot
//!   carries the `flush_per_huge` work-asymmetry metric. `DEPOT_CAP` is a tuning
//!   knob, not a candidate, so only one cap rides the grid; calibrating that cap
//!   (all caps × policies over the representative point) is a separate study —
//!   `benches/depot_cap.rs` — run before this sweep to choose `SEL_DEPOT_CAP`.
//!
//! External anchors: `LockedExternBuddy` (heap-metadata buddy) and
//! `LockedExternTlsf` (O(1) TLSF).
//!
//! ## First-touch fairness & the sparse pool (decision: prefault-all in-RAM)
//!
//! Pools that fit host RAM (`≤ SEL_RAM_CAP` frames) use a **committed** region
//! that is **prefaulted in full for every candidate**, so timed latency excludes
//! first-touch page faults (`harness.rs:104` calls those an artifact). Pools
//! larger than RAM use a sparse `mmap(MAP_NORESERVE)` region — sound **only** for
//! allocators whose metadata never touches handed-out frames, so at those sizes
//! only `bitmap`/`summary`/`ext-buddy` run (their bitmap is prefaulted; the heap
//! buddy needs nothing). The intrusive (`freelist`/`list`) and in-pool-header
//! (`tlsf`) candidates are capped at `SLOW_POOL_CAP` — both for that soundness
//! and because their per-op cost explodes on large pools; they are fully
//! characterised at the cap.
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
//! `SEL_RAM_CAP`, `SEL_MIX`, `SEL_NO_ANCHORS`, `SEL_NO_DEPOT`, `SEL_DEPOT_CAP`
//! (512/2048/8192). `BENCH_CELL_BUDGET_S` (shared, default 90s; `0` disables):
//! per-rep wall-time cap; a candidate that exceeds it is recorded as impractical
//! (out-of-range latency, zero throughput) so one slow backend at a large pool cannot
//! stall the grid. Inert on every healthy cell (the slowest legit one is the
//! intrusive `list` at its 65536 cap under 8-thread contention, ~40s/rep).
//!
//! Build with `--features stats` to populate the fragmentation and
//! `flush_per_huge` columns (they are emitted empty otherwise). Each op is
//! bracketed by two `Instant::now()` calls (~20–40 ns floor) — read p99/p99.9,
//! not p50.

use frame_alloc::{
    BitmapBuddyAllocator, DepotAllocator, FreeListAllocator, FullFlush, LazyFlush,
    ListBuddyAllocator, MagazineAllocator, NoInterruptControl, RegionInit, SummaryBuddyAllocator,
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
use harness::{BenchCpuId, IdentityProv, prefault};
use stats::env_usize;
use sweep::{
    CAP, MAX_OPS_TOTAL, MIN_OPS_TOTAL, SLOTS, SLOW_POOL_CAP, bitmap_prefault_bytes, measure,
    mk_region, no_flush, parse_list, snap_in, snap_none,
};
use workload::{BASE, BASE_BYTES, Knobs, ORDERS};

type Summary = SummaryBuddyAllocator<ORDERS>;
type Bitmap = BitmapBuddyAllocator<ORDERS>;
type List = ListBuddyAllocator<ORDERS, IdentityProv, NoInterruptControl>;
type Flist = FreeListAllocator<IdentityProv, NoInterruptControl>;
type Mag<A> = MagazineAllocator<A, BenchCpuId, SLOTS, CAP>;

/// TLSF anchor at a compile-time `FLLEN` (first-level depth) sized for `pool`.
/// Always committed (it is capped at `SLOW_POOL_CAP`).
#[allow(clippy::too_many_arguments)]
fn run_tlsf<const FLLEN: usize>(
    pool: usize,
    threads: usize,
    mix: &str,
    cross: usize,
    k: Knobs,
    reps: usize,
    ops: usize,
    csv: bool,
) {
    measure(
        "tlsf",
        "lk",
        pool,
        threads,
        mix,
        cross,
        k,
        reps,
        ops,
        csv,
        || {
            let bytes = pool * BASE_BYTES;
            let r = mk_region(bytes, true);
            let a = LockedExternTlsf::<FLLEN>::new(r.addr(), BASE);
            a.add_frames(pool, BASE);
            (a, r)
        },
        snap_none,
        no_flush,
    );
}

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
    let ram_cap = env_usize("SEL_RAM_CAP", 1 << 20);
    let anchors = std::env::var("SEL_NO_ANCHORS").is_err();
    let depot_on = std::env::var("SEL_NO_DEPOT").is_err();
    let depot_cap = env_usize("SEL_DEPOT_CAP", 2048); // one of {512, 2048, 8192}

    let pools = parse_list(
        "SEL_POOLS",
        &[4096, 65536, 1 << 18, 1 << 20, 1 << 24],
        false,
    );
    let host = thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(8);
    let threads_list: Vec<usize> = parse_list("SEL_THREADS", &[1, 2, 4, 8], false)
        .into_iter()
        .filter(|&t| t <= host.min(SLOTS))
        .collect();
    let cross_list = parse_list("SEL_CROSS", &[20], true);

    // (label, multi_per_mille, huge_per_mille): all-base / kernel-typical / huge-heavy.
    let mixes: [(&str, usize, usize); 3] =
        [("base", 0, 0), ("kernel", 150, 20), ("huge", 150, 100)];
    let mix_filter: Option<Vec<String>> = std::env::var("SEL_MIX")
        .ok()
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect());
    let active = |m: &str| {
        mix_filter
            .as_ref()
            .map_or(true, |a| a.iter().any(|x| x == m))
    };

    eprintln!(
        "selection sweep — pools={pools:?} threads={threads_list:?} cross={cross_list:?} \
         (host {host}) ops/frame={ops_per_frame} max_ops={max_ops} reps={reps} \
         ram_cap={ram_cap} anchors={anchors} depot={depot_on}"
    );
    if csv {
        println!(
            "alloc,wrapper,pool_frames,threads,mix,cross_cpu,class,\
             p50_ns,p99_ns,p999_ns,p999_min_ns,p999_max_ns,max_ns,\
             thrpt_mops,hp_success_pct,alloc_fail,peak_fill_pct,int_frag_bytes,ext_frag_ratio,flush_per_huge"
        );
    }

    let n_mix = mixes.iter().filter(|(m, _, _)| active(m)).count();
    let total = pools.len() * threads_list.len() * cross_list.len() * n_mix;
    let t0 = Instant::now();
    let mut cell = 0usize;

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
                    cell += 1;
                    let el = t0.elapsed().as_secs_f64();
                    let eta = if cell > 1 {
                        el / (cell - 1) as f64 * (total - cell + 1) as f64
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[cell {cell}/{total} elapsed {el:.0}s eta ~{eta:.0}s] \
                         pool={pool} threads={threads} mix={mix} cross={cross} ops/thr={ops}"
                    );

                    // One depot variant (fixed cap `$d`, policy `$pol`) over backend
                    // `$bty` named `$alloc`; `$buddy` gates the sparse bitmap prefault.
                    macro_rules! depot_one {
                        ($alloc:literal, $bty:ty, $d:literal, $pol:ty, $buddy:literal, $tag:literal) => {{
                            measure(
                                $alloc,
                                $tag,
                                pool,
                                threads,
                                mix,
                                cross,
                                k,
                                reps,
                                ops,
                                csv,
                                || {
                                    let r = mk_region(region_bytes, committed);
                                    let a: DepotAllocator<
                                        $bty,
                                        BenchCpuId,
                                        SLOTS,
                                        CAP,
                                        $d,
                                        NoInterruptControl,
                                        $pol,
                                    > = DepotAllocator::new(BASE, <$bty>::new(BASE));
                                    unsafe { a.init_region(r.addr(), r.ptr(), region_bytes) };
                                    if !committed && $buddy {
                                        prefault(
                                            r.ptr(),
                                            bitmap_prefault_bytes(pool, region_bytes),
                                        );
                                    }
                                    (a, r)
                                },
                                snap_in,
                                |_a: &DepotAllocator<
                                    $bty,
                                    BenchCpuId,
                                    SLOTS,
                                    CAP,
                                    $d,
                                    NoInterruptControl,
                                    $pol,
                                >,
                                 _att: u64|
                                 -> Option<f64> {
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
                            );
                        }};
                    }

                    // All cache tiers over one backend: `bare`, `mag`, and (when
                    // `depot_on`) `depot-{lazy,full}` at the fixed grid cap — so the
                    // CSV grouped by `alloc` yields bare/mag/depot-lazy/depot-full on
                    // identical curves. `$run` gates the whole backend.
                    macro_rules! sweep_backend {
                        ($alloc:literal, $bty:ty, $buddy:literal, $run:expr) => {{
                            if $run {
                                measure(
                                    $alloc,
                                    "bare",
                                    pool,
                                    threads,
                                    mix,
                                    cross,
                                    k,
                                    reps,
                                    ops,
                                    csv,
                                    || {
                                        let r = mk_region(region_bytes, committed);
                                        let a = <$bty>::new(BASE);
                                        unsafe { a.init_region(r.addr(), r.ptr(), region_bytes) };
                                        if !committed && $buddy {
                                            prefault(
                                                r.ptr(),
                                                bitmap_prefault_bytes(pool, region_bytes),
                                            );
                                        }
                                        (a, r)
                                    },
                                    snap_in,
                                    no_flush,
                                );
                                measure(
                                    $alloc,
                                    "mag",
                                    pool,
                                    threads,
                                    mix,
                                    cross,
                                    k,
                                    reps,
                                    ops,
                                    csv,
                                    || {
                                        let r = mk_region(region_bytes, committed);
                                        let a: Mag<$bty> =
                                            MagazineAllocator::new(BASE, <$bty>::new(BASE));
                                        unsafe { a.init_region(r.addr(), r.ptr(), region_bytes) };
                                        if !committed && $buddy {
                                            prefault(
                                                r.ptr(),
                                                bitmap_prefault_bytes(pool, region_bytes),
                                            );
                                        }
                                        (a, r)
                                    },
                                    snap_in,
                                    no_flush,
                                );
                                if depot_on {
                                    match depot_cap {
                                        512 => {
                                            depot_one!(
                                                $alloc,
                                                $bty,
                                                512,
                                                LazyFlush,
                                                $buddy,
                                                "depot-lazy-d512"
                                            );
                                            depot_one!(
                                                $alloc,
                                                $bty,
                                                512,
                                                FullFlush,
                                                $buddy,
                                                "depot-full-d512"
                                            );
                                        }
                                        8192 => {
                                            depot_one!(
                                                $alloc,
                                                $bty,
                                                8192,
                                                LazyFlush,
                                                $buddy,
                                                "depot-lazy-d8192"
                                            );
                                            depot_one!(
                                                $alloc,
                                                $bty,
                                                8192,
                                                FullFlush,
                                                $buddy,
                                                "depot-full-d8192"
                                            );
                                        }
                                        _ => {
                                            depot_one!(
                                                $alloc,
                                                $bty,
                                                2048,
                                                LazyFlush,
                                                $buddy,
                                                "depot-lazy-d2048"
                                            );
                                            depot_one!(
                                                $alloc,
                                                $bty,
                                                2048,
                                                FullFlush,
                                                $buddy,
                                                "depot-full-d2048"
                                            );
                                        }
                                    }
                                }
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
                            "ext-buddy",
                            "lk",
                            pool,
                            threads,
                            mix,
                            cross,
                            k,
                            reps,
                            ops,
                            csv,
                            || {
                                // Heap-side metadata: frames untouched, so sparse needs no prefault.
                                let r = mk_region(region_bytes, committed);
                                let a = LockedExternBuddy::<ORDERS>::new(r.addr(), BASE);
                                a.add_frames(pool);
                                (a, r)
                            },
                            snap_none,
                            no_flush,
                        );
                        if slow_ok {
                            // FLLEN sized so the pool fits in one TLSF first-level span.
                            if pool <= 4096 {
                                run_tlsf::<20>(pool, threads, mix, cross, k, reps, ops, csv);
                            } else {
                                run_tlsf::<24>(pool, threads, mix, cross, k, reps, ops, csv);
                            }
                        }
                    }
                }
            }
        }
    }
}
