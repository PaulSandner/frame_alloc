//! Shared driver for the workload-based sweeps.
#![allow(dead_code)]

use crate::harness::{Region, prefault};
use crate::stats::{Runs, spread_f};
use crate::workload::{
    BASE_BYTES, CLASS_NAMES, FragSnapshot, Knobs, N_CLASS, ORDERS, run_config_with,
};
use frame_alloc::{PhysicalAllocator, RegionInit};
use std::cell::{Cell as StdCell, RefCell};
use std::collections::HashMap;

/// Magazine/depot per-CPU front-end geometry.
pub const SLOTS: usize = 64;
pub const CAP: usize = 64;
pub const DEPOT_CAP: usize = 2048;

/// Paired-seed base; `seed_r = splitmix64(BASE_SEED + r)`. Shared so a rep's
/// workload realisation matches across the two benches.
pub const BASE_SEED: u64 = 0x2948_00D2_C991_ED32;

/// Auto-scaled ops-per-run bounds. These size the **work** (op count) of every
/// measurement — hence its sample count (quantile stability), its reproducible
/// paired-seed realisation, and the occupancy a pool reaches — independently of
/// wall-time. The floor keeps small pools statistically meaningful.
pub const MIN_OPS_TOTAL: usize = 200_000;
pub const MAX_OPS_TOTAL: usize = 4_000_000;

/// Intrusive/in-header allocators (`freelist`/`list`/`tlsf`) run only at or below
/// this pool: sparse-pool soundness + per-op cost that explodes beyond it.
pub const SLOW_POOL_CAP: usize = 65536;

/// Default RAM cap in frames, shared by the sweeps: pools at or below this are
/// committed + fully prefaulted (4 GiB at the 4 KiB base frame); larger pools fall
/// back to the sparse `mmap(MAP_NORESERVE)` path.
pub const DEFAULT_RAM_CAP_FRAMES: usize = 1 << 20;

/// Sentinel latency (ns) stamped on every op-class of a candidate ruled
/// *impractical* by the per-rep time budget. Paired with `thrpt_mops = 0`.
pub const IMPRACTICAL_NS: u64 = 9_999_999_999;

/// Per-rep wall-time budget for a single [`measure`] candidate, from. When a rep exceeds
/// it the run aborts and the whole candidate is recorded as impractical ([`IMPRACTICAL_NS`]).
///
/// From `BENCH_CELL_BUDGET_S`, defaults to [`DEFAULT_CELL_BUDGET_S`] (set `0` to disable).
pub const DEFAULT_CELL_BUDGET_S: u64 = 90;

pub fn cell_budget() -> Option<std::time::Duration> {
    let secs = std::env::var("BENCH_CELL_BUDGET_S")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(DEFAULT_CELL_BUDGET_S);
    (secs > 0).then(|| std::time::Duration::from_secs(secs))
}

/// After a candidate **curve** (`alloc/wrapper`) has been ruled impractical at a given
/// pool this many times, [`measure`] stops running it there and emits the sentinel
/// directly.
///
/// From `BENCH_IMPRACTICAL_SKIP` (default [`DEFAULT_IMPRACTICAL_SKIP`]; `0` disables).
/// Keyed per `(alloc, wrapper, pool)`.
pub const DEFAULT_IMPRACTICAL_SKIP: usize = 3;

fn impractical_skip_threshold() -> usize {
    std::env::var("BENCH_IMPRACTICAL_SKIP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(DEFAULT_IMPRACTICAL_SKIP)
}

thread_local! {
    /// `"alloc/wrapper/pool"` -> count of cells already ruled impractical.
    static IMPRACTICAL_HITS: RefCell<HashMap<String, usize>> = RefCell::new(HashMap::new());
}

/// Per-curve-per-pool key for the impractical-skip tracker.
fn impractical_key(alloc: &str, wrapper: &str, pool: usize) -> String {
    format!("{alloc}/{wrapper}/{pool}")
}

/// True once this `(alloc, wrapper, pool)` curve has reached the skip threshold (`> 0`).
fn impractical_short_circuit(alloc: &str, wrapper: &str, pool: usize) -> bool {
    let thresh = impractical_skip_threshold();
    thresh > 0
        && IMPRACTICAL_HITS.with(|m| {
            m.borrow()
                .get(&impractical_key(alloc, wrapper, pool))
                .copied()
                .unwrap_or(0)
        }) >= thresh
}

/// Record one impractical cell for this `(alloc, wrapper, pool)` curve.
fn note_impractical(alloc: &str, wrapper: &str, pool: usize) {
    IMPRACTICAL_HITS.with(|m| {
        *m.borrow_mut()
            .entry(impractical_key(alloc, wrapper, pool))
            .or_insert(0) += 1
    });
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
/// lazily and are prefaulted per-candidate by the caller.
pub fn mk_region(bytes: usize, committed: bool) -> Region {
    if committed {
        let r = Region::new(bytes, align_bytes());
        r.prefault_all();
        r
    } else {
        Region::new_sparse(bytes, align_bytes())
    }
}

/// Generous upper bound on a buddy's in-pool bitmap span, prefaulted on the
/// sparse path so the bitmap scan does not pay lazy faults.
pub fn bitmap_prefault_bytes(pool: usize, region_bytes: usize) -> usize {
    (pool / 4 + 65536).min(region_bytes)
}

/// Grid-cell context shared by every candidate measured at that point: the
/// invariant `(pool, threads, mix, cross, knobs, reps, output-mode)` tuple.
#[derive(Clone, Copy)]
pub struct Cell<'a> {
    pub pool: usize,
    pub threads: usize,
    pub mix: &'a str,
    pub cross: usize,
    pub k: Knobs,
    pub reps: usize,
    pub csv: bool,
}

/// Canonical CSV column order. Emitted once as the header ([`CSV_HEADER`]) and once
/// per data row by [`Row::write`].
pub const CSV_HEADER: &str = "alloc,wrapper,pool_frames,threads,mix,cross_cpu,class,\
                              p50_ns,p99_ns,p999_ns,p999_min_ns,p999_max_ns,max_ns,\
                              thrpt_mops,hp_success_pct,alloc_fail,peak_fill_pct,\
                              int_frag_bytes,ext_frag_ratio,flush_per_huge";

/// One CSV data row in [`CSV_HEADER`] column order. The pre-formatted string fields
/// (`hp`/`int_frag`/`ext_frag`/`flush`) carry an empty string where the metric was
/// not measured.
pub struct Row<'a> {
    pub alloc: &'a str,
    pub wrapper: &'a str,
    pub pool: usize,
    pub threads: usize,
    pub mix: &'a str,
    pub cross: usize,
    pub class: &'a str,
    pub p50: u64,
    pub p99: u64,
    pub p999: u64,
    pub p999_min: u64,
    pub p999_max: u64,
    pub max: u64,
    pub thrpt: f64,
    pub hp: &'a str,
    pub afail: u64,
    pub peak_fill: f64,
    pub int_frag: &'a str,
    pub ext_frag: &'a str,
    pub flush: &'a str,
}

impl Row<'_> {
    pub fn write(&self) {
        println!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{},{},{:.1},{},{},{}",
            self.alloc,
            self.wrapper,
            self.pool,
            self.threads,
            self.mix,
            self.cross,
            self.class,
            self.p50,
            self.p99,
            self.p999,
            self.p999_min,
            self.p999_max,
            self.max,
            self.thrpt,
            self.hp,
            self.afail,
            self.peak_fill,
            self.int_frag,
            self.ext_frag,
            self.flush,
        );
    }
}

/// Build a fresh in-pool allocator over its own backing region: construct via
/// `make`, initialise the region over the whole span, and — on the sparse path only,
/// for buddy backends (`buddy == true`) — prefault the leading bitmap span so the
/// metadata scan does not pay lazy faults in the timed window.
pub fn build_in_pool<A: RegionInit>(
    pool: usize,
    region_bytes: usize,
    committed: bool,
    buddy: bool,
    make: impl FnOnce() -> A,
) -> (A, Region) {
    let r = mk_region(region_bytes, committed);
    let a = make();
    unsafe { a.init_region(r.addr(), r.ptr(), region_bytes) };
    if !committed && buddy {
        prefault(r.ptr(), bitmap_prefault_bytes(pool, region_bytes));
    }
    (a, r)
}

/// Reads `AllocatorStats` at the workload's quiescent barrier.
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

/// Frag snapshot for candidates without a stats impl.
pub fn snap_none<A>(_a: &A, _live: usize) -> Option<FragSnapshot> {
    None
}

/// Flush metric for candidates without a depot tier.
pub fn no_flush<A>(_a: &A, _att: u64) -> Option<f64> {
    None
}

/// Parse a comma list from `key`, else `default`. `allow_zero` keeps `0`.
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

/// Default concurrency: powers of two from 1 up to [`max_threads`].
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
/// default [`thread_counts`] ladder.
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

/// Record a candidate ruled impractical: a progress note plus, in CSV mode, one
/// [`IMPRACTICAL_NS`] / zero-throughput [`Row`] per op-class. The frag/hp/flush
/// columns are left blank — they were never measured. `budget` is `Some` when
/// this rep tripped the wall-timebudget, `None` when the curve was short-circuited
/// from a prior verdict.
fn emit_impractical(cell: &Cell, alloc: &str, wrapper: &str, budget: Option<std::time::Duration>) {
    let reason = match budget {
        Some(b) => format!("per-rep wall budget {}s exceeded", b.as_secs()),
        None => "skipped — curve already ruled impractical at this pool".to_string(),
    };
    eprintln!("    {alloc:>9}/{wrapper:<14} IMPRACTICAL — {reason} (recorded as out-of-range)");
    if cell.csv {
        let s = IMPRACTICAL_NS;
        for &name in CLASS_NAMES.iter() {
            Row {
                alloc,
                wrapper,
                pool: cell.pool,
                threads: cell.threads,
                mix: cell.mix,
                cross: cell.cross,
                class: name,
                p50: s,
                p99: s,
                p999: s,
                p999_min: s,
                p999_max: s,
                max: s,
                thrpt: 0.0,
                hp: "",
                afail: 0,
                peak_fill: 0.0,
                int_frag: "",
                ext_frag: "",
                flush: "",
            }
            .write();
        }
    }
}

/// Drive one candidate (`alloc`/`wrapper`) through `cell.reps` paired-seed reps over
/// the grid-cell context `cell` and emit its per-class CSV rows. `build` returns a
/// fresh allocator + its backing region (kept alive for the run); `snap`/`flush` read
/// the frag snapshot and depot flush volume (both `None` where unavailable).
///
/// If a rep's wall time exceeds the per-rep budget ([`cell_budget`], default-on), the
/// run aborts and the candidate is emitted as impractical ([`emit_impractical`])
/// instead of its measured rows. Once a curve has been ruled impractical at a pool
/// [`DEFAULT_IMPRACTICAL_SKIP`]-many times it is short-circuited for that pool's remaining
/// cells.
pub fn measure<A, B, Snap, Flush>(
    cell: &Cell,
    alloc: &str,
    wrapper: &str,
    build: B,
    snap: Snap,
    flush: Flush,
) where
    A: PhysicalAllocator + Sync,
    B: Fn() -> (A, Region),
    Snap: Fn(&A, usize) -> Option<FragSnapshot>,
    Flush: Fn(&A, u64) -> Option<f64>,
{
    let Cell {
        pool,
        threads,
        mix,
        cross,
        k,
        reps,
        csv,
    } = *cell;
    let ops = k.ops; // per-thread; throughput numerator
    let mut cls: [Runs; N_CLASS] = core::array::from_fn(|_| Runs::new());
    let mut thrpt: Vec<f64> = Vec::with_capacity(reps);
    let mut hp: Vec<f64> = Vec::new();
    let mut fill: Vec<f64> = Vec::with_capacity(reps);
    let mut intf: Vec<f64> = Vec::new();
    let mut extf: Vec<f64> = Vec::new();
    let mut flushv: Vec<f64> = Vec::new();
    let mut afail: u64 = 0;

    if impractical_short_circuit(alloc, wrapper, pool) {
        emit_impractical(cell, alloc, wrapper, None);
        return;
    }

    let budget = cell_budget();
    for rep in 0..reps {
        let seed = splitmix64(BASE_SEED.wrapping_add(rep as u64));
        let (a, region) = build();
        let frag: StdCell<Option<FragSnapshot>> = StdCell::new(None);
        let (mut s, wall, peak, rep_aborted) =
            run_config_with(&a, threads, k, pool, seed, budget, |al, live| {
                frag.set(snap(al, live))
            });
        if rep_aborted {
            note_impractical(alloc, wrapper, pool);
            emit_impractical(cell, alloc, wrapper, budget);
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

    // Progress glance.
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
            let q = run.quantile(0.999);
            Row {
                alloc,
                wrapper,
                pool,
                threads,
                mix,
                cross,
                class: CLASS_NAMES[c],
                p50: run.quantile(0.5).median,
                p99: run.quantile(0.99).median,
                p999: q.median,
                p999_min: q.min,
                p999_max: q.max,
                max: run.quantile(1.0).median,
                thrpt: thr,
                hp: &hp_s,
                afail,
                peak_fill: pf,
                int_frag: &intf_s,
                ext_frag: &extf_s,
                flush: &flush_s,
            }
            .write();
        }
    }
}
