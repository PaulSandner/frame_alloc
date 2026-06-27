//! Depot **cap-tuning** calibration sweep.
//!
//! Calibrates the two `DepotAllocator` knobs that are *not* candidates in the
//! production selection (`selection_sweep.rs`), but tuning parameters:
//!
//! * `DEPOT_CAP` — the shared depot tier's capacity in frames.
//! * the flush policy — `LazyFlush` (drain on demand) vs `FullFlush` (drain the
//!   whole depot up front) on the contiguous path.
//!
//! It rides the *same* phased multi-tenant workload (`common/workload.rs`) and the
//! *same* paired-seed methodology as the selection sweep, so numbers are directly
//! comparable; it just pins the candidate (one backend, the depot tier) and sweeps
//! the cap instead. This is the depot analogue of `summary_gate.rs` (which
//! calibrates the summary scan gates) and must be run **before** `selection_sweep`,
//! whose grid bakes in a single chosen cap (`SEL_DEPOT_CAP`).
//!
//! ## Why these axes
//!
//! The cap is a trade: a larger depot offloads more single-frame traffic from the
//! backend, but the contiguous path must **flush** it back (the `flush_per_huge`
//! work-asymmetry metric), and a deeper flush costs more. The knee of that trade
//! moves with:
//!
//! * **cross-CPU %** — the depot only earns its keep when frees land on a different
//!   CPU than the alloc; at `cross=0` the per-CPU magazines absorb everything and
//!   the depot (any cap) adds nothing. This is the primary axis.
//! * **threads** — contention on the single shared depot lock.
//! * **mix** — the huge fraction drives the flush path.
//!
//! ## Why the backend axis (default: `summary` only)
//!
//! The depot itself is backend-agnostic, but its *cost* side is a backend
//! single-frame free: behind a buddy (`summary`) every flushed frame coalesces
//! (bitmap RMW + summary resync), behind a `freelist` it is an O(1) push. So a
//! deeper cap costs far more per huge alloc on a buddy, which shifts both the cap
//! knee and the Lazy/Full crossover. `summary` (the production candidate) is the
//! default; `freelist` is the cheap-flush contrast (opt in via `DCAP_BACKENDS`) to
//! bound how backend-sensitive the chosen cap is — useful input for a future
//! library default on `DEPOT_CAP`. `freelist` is intrusive, so it is capped at
//! `SLOW_POOL_CAP` (the representative pool sits exactly there).
//!
//! Run:
//! ```text
//! DCAP_FORMAT=csv cargo bench --features stats --bench depot_cap > depot_cap.csv
//! # quick smoke:
//! DCAP_OPS=2000 DCAP_REPS=1 DCAP_THREADS=1,4 DCAP_CROSS=0,50 \
//!   cargo bench --features stats --bench depot_cap
//! ```
//! Env knobs: `DCAP_FORMAT`, `DCAP_OPS`, `DCAP_OPS_PER_FRAME`, `DCAP_MAX_OPS`,
//! `DCAP_REPS`, `DCAP_POOLS` (default brackets `16384,65536,262144` — the cap is an
//! absolute frame count, so its knee is pool-relative), `DCAP_THREADS` (powers of two
//! up to the logical-CPU count by default; an explicit list is clamped to that count,
//! honoring `BENCH_MAX_THREADS` — the sweep never oversubscribes), `DCAP_CROSS`,
//! `DCAP_MIX`, `DCAP_DEATH`, `DCAP_RAM_CAP`,
//! `DCAP_CAPS` (subset of {512,1024,2048,4096,8192}),
//! `DCAP_BACKENDS` (`summary`,`freelist`).
//!
//! Build with `--features stats` to populate the fragmentation and
//! `flush_per_huge` columns (the deciding signal); they are emitted empty
//! otherwise. Each op is bracketed by two `Instant::now()` calls (~20–40 ns
//! floor) — read p99/p99.9, not p50.

use frame_alloc::{
    DepotAllocator, FreeListAllocator, FullFlush, LazyFlush, NoInterruptControl, RegionInit,
    SummaryBuddyAllocator,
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

use harness::{BenchCpuId, IdentityProv, prefault};
use stats::env_usize;
use sweep::{
    CAP, MAX_OPS_TOTAL, MIN_OPS_TOTAL, SLOTS, SLOW_POOL_CAP, bitmap_prefault_bytes, measure,
    mk_region, parse_list, parse_threads, snap_in,
};
use workload::{BASE, BASE_BYTES, Knobs, ORDERS};

type Summary = SummaryBuddyAllocator<ORDERS>;
type Flist = FreeListAllocator<IdentityProv, NoInterruptControl>;

fn main() {
    let csv = std::env::var("DCAP_FORMAT").as_deref() == Ok("csv");
    let fixed_ops = std::env::var("DCAP_OPS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0);
    let ops_per_frame = env_usize("DCAP_OPS_PER_FRAME", 2);
    let max_ops = env_usize("DCAP_MAX_OPS", MAX_OPS_TOTAL);
    let reps = env_usize("DCAP_REPS", 5);
    let death = env_usize("DCAP_DEATH", 30);
    let ram_cap = env_usize("DCAP_RAM_CAP", 1 << 20);

    // The cap is an *absolute* frame count, so its knee is pool-relative: a ×4 bracket
    // around the representative pool (cap = 50%..3% of the pool across the three)
    // instead of pinning one. The large point (`*4`) exceeds `SLOW_POOL_CAP`, so
    // `freelist` is skipped there (gated below); summary runs at all three.
    let pools = parse_list(
        "DCAP_POOLS",
        &[SLOW_POOL_CAP / 4, SLOW_POOL_CAP, SLOW_POOL_CAP * 4],
        false,
    );
    let threads_list = parse_threads("DCAP_THREADS");
    let cross_list = parse_list("DCAP_CROSS", &[0, 20, 50], true);

    // Compile-time cap menu; `DCAP_CAPS` selects a runtime subset. Default omits the
    // intermediate 1024/4096 (finer-curve opt-in) to keep the default run lean.
    let caps = parse_list("DCAP_CAPS", &[512, 2048, 8192], false);

    // (label, multi_per_mille, huge_per_mille). `kernel` (some huge traffic) is the
    // default since the huge fraction drives the flush path the cap pays for.
    let mixes: [(&str, usize, usize); 3] =
        [("base", 0, 0), ("kernel", 150, 20), ("huge", 150, 100)];
    let mix_filter: Vec<String> = std::env::var("DCAP_MIX")
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_else(|_| vec!["kernel".to_string()]);
    let active = |m: &str| mix_filter.iter().any(|x| x == m);

    let backends: Vec<String> = std::env::var("DCAP_BACKENDS")
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_else(|_| vec!["summary".to_string()]);
    let want = |b: &str| backends.iter().any(|x| x == b);

    eprintln!(
        "depot-cap sweep — pools={pools:?} threads={threads_list:?} cross={cross_list:?} \
         caps={caps:?} backends={backends:?} ops/frame={ops_per_frame} max_ops={max_ops} \
         reps={reps} ram_cap={ram_cap}"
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

                    // One depot variant: backend `$bty` (named `$alloc`), fixed cap
                    // `$d`, policy `$pol`; `$buddy` gates the sparse bitmap prefault.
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
                                // Per-attempt depot flush volume (the
                                // `flush_per_huge` work-asymmetry metric).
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

                    // For one backend, run every selected cap under both flush
                    // policies. Caps are compile-time literals; `caps.contains`
                    // gates each at runtime.
                    macro_rules! sweep_caps {
                        ($alloc:literal, $bty:ty, $buddy:literal, $run:expr) => {{
                            if $run {
                                if caps.contains(&512) {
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
                                if caps.contains(&1024) {
                                    depot_one!(
                                        $alloc,
                                        $bty,
                                        1024,
                                        LazyFlush,
                                        $buddy,
                                        "depot-lazy-d1024"
                                    );
                                    depot_one!(
                                        $alloc,
                                        $bty,
                                        1024,
                                        FullFlush,
                                        $buddy,
                                        "depot-full-d1024"
                                    );
                                }
                                if caps.contains(&2048) {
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
                                if caps.contains(&4096) {
                                    depot_one!(
                                        $alloc,
                                        $bty,
                                        4096,
                                        LazyFlush,
                                        $buddy,
                                        "depot-lazy-d4096"
                                    );
                                    depot_one!(
                                        $alloc,
                                        $bty,
                                        4096,
                                        FullFlush,
                                        $buddy,
                                        "depot-full-d4096"
                                    );
                                }
                                if caps.contains(&8192) {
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
                            }
                        }};
                    }

                    sweep_caps!("summary", Summary, true, want("summary"));
                    sweep_caps!("freelist", Flist, false, want("freelist") && slow_ok);
                }
            }
        }
    }
}
