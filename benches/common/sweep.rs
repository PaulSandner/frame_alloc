//! Shared driver for the workload-based sweeps.
#![allow(dead_code)]

use crate::harness::Region;
use crate::stats::{Runs, spread_f};
use crate::workload::{
    BASE_BYTES, CLASS_NAMES, FragSnapshot, Knobs, N_CLASS, ORDERS, run_config_with,
};
use frame_alloc::PhysicalAllocator;
use std::cell::Cell;

/// Magazine/depot per-CPU front-end geometry, fixed across
/// both sweeps so only the candidate / depot cap varies.
pub const SLOTS: usize = 64;
pub const CAP: usize = 64;

/// Paired-seed base; `seed_r = splitmix64(BASE_SEED + r)`. Shared so a rep's
/// workload realisation matches across the two benches.
pub const BASE_SEED: u64 = 0x2948_00D2_C991_ED32;

/// Auto-scaled ops-per-run bounds. These size the **work** (op count) of every
/// measurement — hence its sample count (quantile stability), its reproducible
/// paired-seed realisation, and the occupancy a pool reaches — independently of
/// wall-time. The floor keeps small pools statistically meaningful. The ceiling is
/// *not* a tractability guard (that job now belongs to the per-rep wall-time budget,
/// [`cell_budget`], which is per-candidate and adaptive); it only caps oversampling
/// and the occupancy-fill effort on the largest pools. With the default grid the
/// ceiling binds **only** at the 16 M-frame pool — every pool ≤ 1 M runs its natural
/// `ops_per_frame × pool` (≤ ~2.1 M) ops uncapped, so they reach 78–93 % fill. The
/// 16 M pool cannot reach high fill cheaply (that needs tens of millions of ops), so
/// it is deliberately a moderate-fill **scaling probe**: 4 M ops ≈ 24 % fill / 4 M
/// live frames — a large enough occupied span to expose scan-vs-tree per-op scaling —
/// while the budget guillotines whichever backends cannot keep up there.
pub const MIN_OPS_TOTAL: usize = 200_000;
pub const MAX_OPS_TOTAL: usize = 4_000_000;

/// Intrusive/in-header allocators (`freelist`/`list`/`tlsf`) run only at or below
/// this pool: sparse-pool soundness + per-op cost that explodes beyond it.
pub const SLOW_POOL_CAP: usize = 65536;

/// Sentinel latency (ns) stamped on every op-class of a candidate ruled
/// *impractical* by the per-rep time budget — a deliberately out-of-range value so
/// the off-line latency/throughput gates reject it as failing at that grid point
/// (which is the correct datum: "this backend does not scale to this pool"), rather
/// than it being read as a real measurement. Paired with `thrpt_mops = 0`.
pub const IMPRACTICAL_NS: u64 = 9_999_999_999;

/// Per-rep wall-time budget for a single [`measure`] candidate, from
/// `BENCH_CELL_BUDGET_S` (seconds). When a rep exceeds it the run aborts and the whole
/// candidate is recorded as impractical ([`IMPRACTICAL_NS`]), so one pathologically
/// slow backend cannot stall the grid. A slow candidate then costs ~one budget (reps
/// stop on the first trip).
///
/// Defaults to [`DEFAULT_CELL_BUDGET_S`] (set `BENCH_CELL_BUDGET_S=0` to disable). The
/// default is a pure safety net sized by two constraints, both measured on the
/// reference machine:
/// * **Floor** — it must clear the slowest *legitimate* cell with margin so nothing
///   real is false-aborted. That is **not** a large-pool buddy cell but the intrusive
///   `list` backend at its 65 536-frame cap under 8-thread lock contention: ~40 s/rep.
///   90 s leaves ~2.3× headroom.
/// * **Ceiling** — it must sit below the impractical 16 M backends. There an O(n)-scan
///   buddy needs 200 s+/rep, while the best-scaling backends (summary/ext-buddy) clear
///   a [`MAX_OPS_TOTAL`] rep in ~1 s at the probe's moderate fill — so at least one
///   candidate always passes the slowest cell, with enormous margin.
///
/// Sized against `MAX_OPS_TOTAL` only through the floor: the `list` cap cell runs the
/// `MIN_OPS_TOTAL` floor, so the budget tracks the *minimum* op count, not the ceiling.
pub const DEFAULT_CELL_BUDGET_S: u64 = 90;

pub fn cell_budget() -> Option<std::time::Duration> {
    let secs = std::env::var("BENCH_CELL_BUDGET_S")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(DEFAULT_CELL_BUDGET_S);
    (secs > 0).then(|| std::time::Duration::from_secs(secs))
}

/// SplitMix64 finaliser: decorrelates consecutive per-rep seeds.
pub fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// 2 MiB max-block alignment every buddy pool requires.
pub fn align_bytes() -> usize {
    BASE_BYTES << (ORDERS - 1)
}

/// Build the backing region. Committed pools are prefaulted in full (so no
/// candidate pays first-touch faults in its timed window); sparse pools commit
/// lazily and are prefaulted per-candidate by the caller (bitmap only).
pub fn mk_region(bytes: usize, committed: bool) -> Region {
    if committed {
        let r = Region::new(bytes, align_bytes());
        r.prefault_all();
        r
    } else {
        Region::new_sparse(bytes, align_bytes())
    }
}

/// Generous upper bound on a buddy's in-pool bitmap span (≈ frames/4 bytes across
/// all orders + summary), prefaulted on the sparse path so the bitmap scan does
/// not pay lazy faults. Over-touching a few leading frames is harmless (RMW
/// preserves their contents).
pub fn bitmap_prefault_bytes(pool: usize, region_bytes: usize) -> usize {
    (pool / 4 + 65536).min(region_bytes)
}

/// Reads `AllocatorStats` at the workload's quiescent barrier (all allocations
/// live, no worker mutating). Needs the `stats` feature for the trait; without it,
/// and for the externs (no stats impl), the frag columns stay empty.
#[cfg(feature = "stats")]
pub fn snap_in<A: frame_alloc::AllocatorStats>(a: &A, live: usize) -> Option<FragSnapshot> {
    Some(FragSnapshot {
        total_bytes: a.total_bytes(),
        free_bytes: a.free_bytes(),
        largest_free_bytes: a.largest_free_bytes(),
        live_frames: live,
    })
}

#[cfg(not(feature = "stats"))]
pub fn snap_in<A>(_a: &A, _live: usize) -> Option<FragSnapshot> {
    None
}

/// Frag snapshot for candidates without a stats impl (the externs).
pub fn snap_none<A>(_a: &A, _live: usize) -> Option<FragSnapshot> {
    None
}

/// Flush metric for candidates without a depot tier.
pub fn no_flush<A>(_a: &A, _att: u64) -> Option<f64> {
    None
}

/// Parse a comma list from `key`, else `default`. `allow_zero` keeps `0` (valid
/// for `cross_cpu`: the pure per-CPU baseline where depot adds nothing); pool and
/// thread lists pass `false` since `0` is meaningless there.
pub fn parse_list(key: &str, default: &[usize], allow_zero: bool) -> Vec<usize> {
    match std::env::var(key) {
        Ok(s) => s
            .split(',')
            .filter_map(|t| t.trim().parse::<usize>().ok())
            .filter(|&v| allow_zero || v > 0)
            .collect(),
        Err(_) => default.to_vec(),
    }
}

/// Hard ceiling for any thread sweep: the machine's logical-CPU count, optionally
/// *lowered* by `BENCH_MAX_THREADS`.
pub fn max_threads() -> usize {
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    std::env::var("BENCH_MAX_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .map_or(hw, |c| c.min(hw))
}

/// Default concurrency ladder: powers of two from 1 up to [`max_threads`].
pub fn thread_counts() -> Vec<usize> {
    let cap = max_threads();
    let mut v = vec![1usize];
    while v.last().unwrap() * 2 <= cap {
        v.push(v.last().unwrap() * 2);
    }
    v
}

/// Thread ladder for a sweep: an explicit `key` override (comma list) clamped to
/// [`max_threads`] — any oversubscribing entry is dropped with a warning — else the
/// default [`thread_counts`] ladder. Guarantees the sweep never runs more threads
/// than the machine has logical CPUs.
pub fn parse_threads(key: &str) -> Vec<usize> {
    let cap = max_threads();
    match std::env::var(key) {
        Ok(s) => {
            let mut out = Vec::new();
            let mut dropped = Vec::new();
            for t in s
                .split(',')
                .filter_map(|t| t.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
            {
                if t <= cap {
                    out.push(t);
                } else {
                    dropped.push(t);
                }
            }
            if !dropped.is_empty() {
                eprintln!(
                    "[{key}] dropping oversubscribing thread counts {dropped:?} (> {cap} logical CPUs)"
                );
            }
            if out.is_empty() {
                out = thread_counts();
            }
            out
        }
        Err(_) => thread_counts(),
    }
}

/// Record a candidate ruled impractical by the time budget: a progress note plus, in
/// CSV mode, one [`IMPRACTICAL_NS`] / zero-throughput row per op-class (mirroring the
/// column layout of the normal rows so the file stays uniform). The frag/hp/flush
/// columns are left blank — they were never measured.
#[allow(clippy::too_many_arguments)]
fn emit_impractical(
    alloc: &str,
    wrapper: &str,
    pool: usize,
    threads: usize,
    mix: &str,
    cross: usize,
    csv: bool,
    budget: Option<std::time::Duration>,
) {
    let secs = budget.map_or(0, |b| b.as_secs());
    eprintln!(
        "    {alloc:>9}/{wrapper:<14} IMPRACTICAL — per-rep wall budget {secs}s exceeded \
         (recorded as out-of-range)"
    );
    if csv {
        let s = IMPRACTICAL_NS;
        for name in CLASS_NAMES.iter() {
            // class, p50, p99, p999, p999_min, p999_max, max, thrpt, hp, afail,
            // peak_fill, int_frag, ext_frag, flush
            println!(
                "{alloc},{wrapper},{pool},{threads},{mix},{cross},{name},\
                 {s},{s},{s},{s},{s},{s},0.000,,0,0.0,,,"
            );
        }
    }
}

/// Drive one candidate through `reps` paired-seed reps and emit its per-class CSV
/// rows. `build` returns a fresh allocator + its backing region (kept alive for the
/// run); `snap`/`flush` read the frag snapshot and depot flush volume (both `None`
/// where unavailable). `ops` is per-thread. The `eprintln!` progress line carries a
/// `flush=` field that is blank for non-depot tiers.
///
/// If a rep's wall time exceeds the per-rep budget ([`cell_budget`], default-on), the
/// run aborts and the candidate is emitted as impractical ([`emit_impractical`])
/// instead of its measured rows — one slow backend cannot stall the grid.
#[allow(clippy::too_many_arguments)]
pub fn measure<A, B, Snap, Flush>(
    alloc: &str,
    wrapper: &str,
    pool: usize,
    threads: usize,
    mix: &str,
    cross: usize,
    k: Knobs,
    reps: usize,
    ops: usize,
    csv: bool,
    build: B,
    snap: Snap,
    flush: Flush,
) where
    A: PhysicalAllocator + Sync,
    B: Fn() -> (A, Region),
    Snap: Fn(&A, usize) -> Option<FragSnapshot>,
    Flush: Fn(&A, u64) -> Option<f64>,
{
    let mut cls: [Runs; N_CLASS] = core::array::from_fn(|_| Runs::new());
    let mut thrpt: Vec<f64> = Vec::with_capacity(reps);
    let mut hp: Vec<f64> = Vec::new();
    let mut fill: Vec<f64> = Vec::with_capacity(reps);
    let mut intf: Vec<f64> = Vec::new();
    let mut extf: Vec<f64> = Vec::new();
    let mut flushv: Vec<f64> = Vec::new();
    let mut afail: u64 = 0;

    let budget = cell_budget();
    for rep in 0..reps {
        let seed = splitmix64(BASE_SEED.wrapping_add(rep as u64));
        let (a, region) = build();
        let frag: Cell<Option<FragSnapshot>> = Cell::new(None);
        let (mut s, wall, peak, rep_aborted) =
            run_config_with(&a, threads, k, pool, seed, budget, |al, live| {
                frag.set(snap(al, live))
            });
        if rep_aborted {
            // Budget tripped: discard this rep's partial (low-fill, flatteringly fast)
            // samples and stop — the candidate is impractical at this grid point. `a`
            // and `region` drop here, releasing the pool.
            emit_impractical(alloc, wrapper, pool, threads, mix, cross, csv, budget);
            return;
        }
        for (c, run) in cls.iter_mut().enumerate() {
            run.push(std::mem::take(&mut s.lat[c]));
        }
        thrpt.push((threads * ops) as f64 / wall / 1e6); // Mops/s wall
        fill.push(peak as f64 / pool as f64 * 100.0); // peak global fill reached
        let att = s.hp_ok + s.hp_fail;
        if att > 0 {
            hp.push(100.0 * s.hp_ok as f64 / att as f64);
        }
        if let Some(fr) = frag.get() {
            intf.push(fr.internal_frag_bytes() as f64);
            extf.push(fr.external_frag_ratio());
        }
        if let Some(f) = flush(&a, att) {
            flushv.push(f);
        }
        afail += s.alloc_fail;
        drop(a);
        drop(region);
    }

    let thr = spread_f(&mut thrpt).median;
    let pf = spread_f(&mut fill).median;
    let opt = |v: &mut Vec<f64>, prec: usize| -> String {
        if v.is_empty() {
            String::new()
        } else if prec == 0 {
            format!("{}", spread_f(v).median as u64)
        } else {
            format!("{:.*}", prec, spread_f(v).median)
        }
    };
    let hp_s = opt(&mut hp, 1);
    let intf_s = opt(&mut intf, 0);
    let extf_s = opt(&mut extf, 4);
    let flush_s = opt(&mut flushv, 1);

    // Progress glance only (the CSV carries all N_CLASS classes): the three alloc
    // tails by size, plus base-free as a representative free latency.
    let p999 = |c: usize| cls[c].quantile(0.999).median;
    eprintln!(
        "    {alloc:>9}/{wrapper:<14} thr={thr:>7.2}M hp={hp_s:>5} fill={pf:>3.0}% \
         flush={flush_s:>5} afail={afail:>5} p999 alloc[b/m/h]={}/{}/{} free[b]={}",
        p999(0),
        p999(1),
        p999(2),
        p999(3),
    );

    if csv {
        for (c, run) in cls.iter().enumerate() {
            let p50 = run.quantile(0.5).median;
            let p99 = run.quantile(0.99).median;
            let q = run.quantile(0.999);
            let pmax = run.quantile(1.0).median;
            println!(
                "{alloc},{wrapper},{pool},{threads},{mix},{cross},{},{p50},{p99},{},{},{},{pmax},\
                 {thr:.3},{hp_s},{afail},{pf:.1},{intf_s},{extf_s},{flush_s}",
                CLASS_NAMES[c], q.median, q.min, q.max,
            );
        }
    }
}
