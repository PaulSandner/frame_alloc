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
pub const CAP: usize = 128;
pub const DEPOT_CAP: usize = 2048;

/// Paired-seed base; `seed_r = splitmix64(BASE_SEED + r)`. Shared so a rep's
/// workload realisation matches across the two benches.
pub const BASE_SEED: u64 = 0x2948_00D2_C991_ED32;

/// Auto-scaled ops-per-run bounds. These size the **work** (op count) of every
/// measurement — hence its sample count (quantile stability), its reproducible
/// paired-seed realisation, and the occupancy a pool reaches — independently of
/// wall-time.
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

/// Per-rep wall-time budget for a single [`measure`] candidate. When a rep exceeds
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
/// From `BENCH_IMPRACTICAL_SKIP` (default `0` (disabled)).
/// Keyed per `(alloc, wrapper, pool)`.
pub const DEFAULT_IMPRACTICAL_SKIP: usize = 0;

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
                              p50_ns,p99_ns,p99_min_ns,p99_max_ns,p999_ns,p999_min_ns,p999_max_ns,max_ns,\
                              thrpt_mops,thrpt_min_mops,thrpt_max_mops,hp_success_pct,alloc_fail,peak_fill_pct,\
                              int_frag_bytes,ext_frag_ratio,flush_per_huge,util_peak_pct,\
                              int_frag_ratio,frag_index,seq_frames";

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
    pub p99_min: u64,
    pub p99_max: u64,
    pub p999: u64,
    pub p999_min: u64,
    pub p999_max: u64,
    pub max: u64,
    pub thrpt: f64,
    pub thrpt_min: f64,
    pub thrpt_max: f64,
    pub hp: &'a str,
    pub afail: u64,
    pub peak_fill: f64,
    pub int_frag: &'a str,
    pub ext_frag: &'a str,
    pub flush: &'a str,
    pub util_peak: usize,
    pub int_frag_ratio: &'a str,
    pub frag_index: &'a str,
    pub seq_frames: &'a str,
}

impl Row<'_> {
    pub fn write(&self) {
        println!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{},{:.1},{},{},{},{},{},{},{}",
            self.alloc,
            self.wrapper,
            self.pool,
            self.threads,
            self.mix,
            self.cross,
            self.class,
            self.p50,
            self.p99,
            self.p99_min,
            self.p99_max,
            self.p999,
            self.p999_min,
            self.p999_max,
            self.max,
            self.thrpt,
            self.thrpt_min,
            self.thrpt_max,
            self.hp,
            self.afail,
            self.peak_fill,
            self.int_frag,
            self.ext_frag,
            self.flush,
            self.util_peak,
            self.int_frag_ratio,
            self.frag_index,
            self.seq_frames,
        );
    }
}

/// Per-class latency quantiles aggregated across a candidate's reps (each value is
/// the median over reps; `p99_min`/`p99_max` and `p999_min`/`p999_max` are the rep
/// spread of the p99 / p99.9).
#[derive(Clone, Copy)]
pub struct ClassQ {
    pub p50: u64,
    pub p99: u64,
    pub p99_min: u64,
    pub p99_max: u64,
    pub p999: u64,
    pub p999_min: u64,
    pub p999_max: u64,
    pub max: u64,
}

/// Everything [`measure`] aggregates for one candidate, handed to a per-bench
/// `emit` closure that lays it out in that bench's CSV schema. The pre-formatted
/// string fields carry an empty string where the metric was not measured.
pub struct Agg {
    pub per_class: [ClassQ; N_CLASS],
    /// Throughput (Mops/s): median over reps, plus the rep spread (`thr_min`/`thr_max`).
    pub thr: f64,
    pub thr_min: f64,
    pub thr_max: f64,
    pub peak_fill: f64,
    pub hp: String,
    pub afail: u64,
    pub int_frag: String,
    pub ext_frag: String,
    pub flush: String,
    /// Median shared-depot fill (% of `DEPOT_CAP`) over reps; empty for non-depot
    /// candidates.
    pub depot_occ: String,
    /// Median internal fragmentation as a fraction of occupied bytes.
    pub int_frag_ratio: String,
    /// Median external-fragmentation index (free bytes below huge order / free
    /// bytes); empty for candidates without per-order free counts.
    pub frag_index: String,
    /// Median wrapper-sequestered base frames; empty for bare backends.
    pub seq_frames: String,
}

impl Agg {
    /// Sentinel aggregate for a candidate ruled impractical: every class stamped
    /// [`IMPRACTICAL_NS`], zero throughput, blank derived metrics.
    fn impractical() -> Self {
        let s = IMPRACTICAL_NS;
        Agg {
            per_class: core::array::from_fn(|_| ClassQ {
                p50: s,
                p99: s,
                p99_min: s,
                p99_max: s,
                p999: s,
                p999_min: s,
                p999_max: s,
                max: s,
            }),
            thr: 0.0,
            thr_min: 0.0,
            thr_max: 0.0,
            peak_fill: 0.0,
            hp: String::new(),
            afail: 0,
            int_frag: String::new(),
            ext_frag: String::new(),
            flush: String::new(),
            depot_occ: String::new(),
            int_frag_ratio: String::new(),
            frag_index: String::new(),
            seq_frames: String::new(),
        }
    }
}

/// Default `emit` for the canonical [`CSV_HEADER`] schema: one [`Row`] per
/// size class.
pub fn emit_rows(cell: &Cell, alloc: &str, wrapper: &str, agg: &Agg) {
    for (c, q) in agg.per_class.iter().enumerate() {
        Row {
            alloc,
            wrapper,
            pool: cell.pool,
            threads: cell.threads,
            mix: cell.mix,
            cross: cell.cross,
            class: CLASS_NAMES[c],
            p50: q.p50,
            p99: q.p99,
            p99_min: q.p99_min,
            p99_max: q.p99_max,
            p999: q.p999,
            p999_min: q.p999_min,
            p999_max: q.p999_max,
            max: q.max,
            thrpt: agg.thr,
            thrpt_min: agg.thr_min,
            thrpt_max: agg.thr_max,
            hp: &agg.hp,
            afail: agg.afail,
            peak_fill: agg.peak_fill,
            int_frag: &agg.int_frag,
            ext_frag: &agg.ext_frag,
            flush: &agg.flush,
            util_peak: cell.k.util_peak_pct,
            int_frag_ratio: &agg.int_frag_ratio,
            frag_index: &agg.frag_index,
            seq_frames: &agg.seq_frames,
        }
        .write();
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

/// Reads `AllocatorStats` at the workload's quiescent barrier. `frag_index` and
/// `sequestered_frames` are left `None`; a candidate whose concrete type exposes
/// them fills them in its own snap closure (see [`snap_in_frag`] and the depot
/// snaps in the sweep binaries).
#[cfg(feature = "stats")]
pub fn snap_in<A: frame_alloc::AllocatorStats>(a: &A, live: usize) -> Option<FragSnapshot> {
    Some(FragSnapshot {
        total_bytes: a.total_bytes(),
        free_bytes: a.free_bytes(),
        largest_free_bytes: a.largest_free_bytes(),
        live_frames: live,
        depot_occ_pct: None,
        sequestered_frames: None,
        frag_index: None,
    })
}

#[cfg(not(feature = "stats"))]
pub fn snap_in<A>(_a: &A, _live: usize) -> Option<FragSnapshot> {
    None
}

/// Bench-local: buddy backends that can report their free-block count per order,
/// so the external-fragmentation index can be computed. Implemented for the
/// in-crate buddies that expose `free_stats`.
#[cfg(feature = "stats")]
pub trait FreeByOrder {
    fn free_by_order(&self) -> Vec<usize>;
}

#[cfg(feature = "stats")]
impl<const ORDERS: usize> FreeByOrder for frame_alloc::BitmapBuddyAllocator<ORDERS> {
    fn free_by_order(&self) -> Vec<usize> {
        self.free_stats().to_vec()
    }
}

#[cfg(feature = "stats")]
impl<const ORDERS: usize, G: frame_alloc::GateConfig> FreeByOrder
    for frame_alloc::SummaryBuddyAllocator<ORDERS, G>
{
    fn free_by_order(&self) -> Vec<usize> {
        self.free_stats().to_vec()
    }
}

#[cfg(feature = "stats")]
impl<const ORDERS: usize, P: frame_alloc::Provenance, I: frame_alloc::InterruptControl> FreeByOrder
    for frame_alloc::ListBuddyAllocator<ORDERS, P, I>
{
    fn free_by_order(&self) -> Vec<usize> {
        self.free_stats().to_vec()
    }
}

/// Like [`snap_in`], additionally filling `frag_index` from the backend's per-order
/// free counts. Use for bare buddy candidates; the threshold is [`HUGE_ORDER`].
#[cfg(feature = "stats")]
pub fn snap_in_frag<A: frame_alloc::AllocatorStats + FreeByOrder>(
    a: &A,
    live: usize,
) -> Option<FragSnapshot> {
    let mut s = snap_in(a, live)?;
    s.frag_index = Some(crate::workload::frag_index_from_free(
        &a.free_by_order(),
        BASE_BYTES,
        crate::workload::HUGE_ORDER,
    ));
    Some(s)
}

#[cfg(not(feature = "stats"))]
pub fn snap_in_frag<A>(_a: &A, _live: usize) -> Option<FragSnapshot> {
    None
}

/// Frag snapshot for candidates without a stats impl.
pub fn snap_none<A>(_a: &A, _live: usize) -> Option<FragSnapshot> {
    None
}

/// Flush metric for candidates without a depot tier.
pub fn no_flush<A>(_a: &A) -> Option<usize> {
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

/// Progress note for a candidate ruled impractical. The CSV row(s) are emitted
/// separately by the caller via the `emit` closure with [`Agg::impractical`], so
/// the schema stays the bench's concern. `budget` is `Some` when this rep tripped
/// the wall-time budget, `None` when the curve was short-circuited from a prior
/// verdict.
fn report_impractical(alloc: &str, wrapper: &str, budget: Option<std::time::Duration>) {
    let reason = match budget {
        Some(b) => format!("per-rep wall budget {}s exceeded", b.as_secs()),
        None => "skipped — curve already ruled impractical at this pool".to_string(),
    };
    eprintln!("    {alloc:>9}/{wrapper:<14} IMPRACTICAL — {reason} (recorded as out-of-range)");
}

/// Drive one candidate (`alloc`/`wrapper`) through `cell.reps` paired-seed reps over
/// the grid-cell context `cell`, then hand the aggregated [`Agg`] to `emit` (in CSV
/// mode) for the bench's own column layout. `build` returns a fresh allocator + its
/// backing region (kept alive for the run); `snap`/`flush` are both read at the
/// quiescent "done issuing" barrier — the frag snapshot (incl. the optional
/// `depot_occ_pct`) and the cumulative depot flush count (both `None` where
/// unavailable) — so neither picks up the untimed teardown drain. `measure` divides
/// the flush count by the timed huge-page attempts to form `flush_per_huge`. Use
/// [`emit_rows`] for the canonical [`CSV_HEADER`] schema.
///
/// If a rep's wall time exceeds the per-rep budget ([`cell_budget`], default-on), the
/// run aborts and the candidate is emitted as impractical ([`Agg::impractical`])
/// instead of its measured rows. Once a curve has been ruled impractical at a pool
/// [`DEFAULT_IMPRACTICAL_SKIP`]-many times it is short-circuited for that pool's remaining
/// cells.
pub fn measure<A, B, Snap, Flush, Emit>(
    cell: &Cell,
    alloc: &str,
    wrapper: &str,
    build: B,
    snap: Snap,
    flush: Flush,
    emit: Emit,
) where
    A: PhysicalAllocator + Sync,
    B: Fn() -> (A, Region),
    Snap: Fn(&A, usize) -> Option<FragSnapshot>,
    Flush: Fn(&A) -> Option<usize>,
    Emit: Fn(&Cell, &str, &str, &Agg),
{
    let Cell {
        pool,
        threads,
        k,
        reps,
        csv,
        ..
    } = *cell;
    let ops = k.ops; // per-thread; throughput numerator
    let mut cls: [Runs; N_CLASS] = core::array::from_fn(|_| Runs::new());
    let mut thrpt: Vec<f64> = Vec::with_capacity(reps);
    let mut hp: Vec<f64> = Vec::new();
    let mut fill: Vec<f64> = Vec::with_capacity(reps);
    let mut intf: Vec<f64> = Vec::new();
    let mut extf: Vec<f64> = Vec::new();
    let mut flushv: Vec<f64> = Vec::new();
    let mut docc: Vec<f64> = Vec::new();
    let mut intfr: Vec<f64> = Vec::new();
    let mut fragix: Vec<f64> = Vec::new();
    let mut seqf: Vec<f64> = Vec::new();
    let mut afail: u64 = 0;

    if impractical_short_circuit(alloc, wrapper, pool) {
        report_impractical(alloc, wrapper, None);
        if csv {
            emit(cell, alloc, wrapper, &Agg::impractical());
        }
        return;
    }

    let budget = cell_budget();
    for rep in 0..reps {
        let seed = splitmix64(BASE_SEED.wrapping_add(rep as u64));
        let (a, region) = build();
        let frag: StdCell<Option<FragSnapshot>> = StdCell::new(None);
        let flushed: StdCell<Option<usize>> = StdCell::new(None);
        let (mut s, wall, peak, rep_aborted) =
            run_config_with(&a, threads, k, pool, seed, budget, |al, live| {
                frag.set(snap(al, live));
                flushed.set(flush(al));
            });
        if rep_aborted {
            note_impractical(alloc, wrapper, pool);
            report_impractical(alloc, wrapper, budget);
            if csv {
                emit(cell, alloc, wrapper, &Agg::impractical());
            }
            return;
        }
        for (c, run) in cls.iter_mut().enumerate() {
            run.push(std::mem::take(&mut s.lat[c]));
        }
        thrpt.push((threads * ops) as f64 / wall / 1e6);
        fill.push(peak as f64 / pool as f64 * 100.0);
        let att = s.hp_ok + s.hp_fail;
        if att > 0 {
            hp.push(100.0 * s.hp_ok as f64 / att as f64);
        }
        if let Some(fr) = frag.get() {
            intf.push(fr.internal_frag_bytes() as f64);
            extf.push(fr.external_frag_ratio());
            intfr.push(fr.internal_frag_ratio());
            if let Some(occ) = fr.depot_occ_pct {
                docc.push(occ);
            }
            if let Some(fi) = fr.frag_index {
                fragix.push(fi);
            }
            if let Some(seq) = fr.sequestered_frames {
                seqf.push(seq as f64);
            }
        }
        if let Some(fl) = flushed.get() {
            flushv.push(if att == 0 {
                0.0
            } else {
                fl as f64 / att as f64
            });
        }
        afail += s.alloc_fail;
        drop(a);
        drop(region);
    }

    let thr_spread = spread_f(&mut thrpt);
    let thr = thr_spread.median;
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
    let docc_s = opt(&mut docc, 1);
    let intfr_s = opt(&mut intfr, 4);
    let fragix_s = opt(&mut fragix, 4);
    let seqf_s = opt(&mut seqf, 0);

    let per_class: [ClassQ; N_CLASS] = core::array::from_fn(|c| {
        let run = &cls[c];
        let q99 = run.quantile(0.99);
        let q = run.quantile(0.999);
        ClassQ {
            p50: run.quantile(0.5).median,
            p99: q99.median,
            p99_min: q99.min,
            p99_max: q99.max,
            p999: q.median,
            p999_min: q.min,
            p999_max: q.max,
            max: run.quantile(1.0).median,
        }
    });

    // Progress glance.
    eprintln!(
        "    {alloc:>9}/{wrapper:<14} thr={thr:>7.2}M hp={hp_s:>5} fill={pf:>3.0}% \
         flush={flush_s:>5} docc={docc_s:>5} afail={afail:>5} p999 alloc[b/m/h]={}/{}/{} free[b]={}",
        per_class[0].p999, per_class[1].p999, per_class[2].p999, per_class[3].p999,
    );

    if csv {
        let agg = Agg {
            per_class,
            thr,
            thr_min: thr_spread.min,
            thr_max: thr_spread.max,
            peak_fill: pf,
            hp: hp_s,
            afail,
            int_frag: intf_s,
            ext_frag: extf_s,
            flush: flush_s,
            depot_occ: docc_s,
            int_frag_ratio: intfr_s,
            frag_index: fragix_s,
            seq_frames: seqf_s,
        };
        emit(cell, alloc, wrapper, &agg);
    }
}
