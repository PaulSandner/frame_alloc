//! Shared driver for the workload-based sweeps.
#![allow(dead_code)]

use crate::harness::{Region, prefault};
use crate::stats::{env_usize, quantile};
use crate::workload::{
    BASE_BYTES, CLASS_NAMES, FILL_SAMPLE_INTERVAL, FragSnapshot, Knobs, MeasureKind, N_ALLOC_CLASS,
    N_CLASS, ORDERS, Probe, RunOptions, run_config_with,
};
use frame_alloc::{PhysicalAllocator, RegionInit};
use std::cell::Cell as StdCell;
use std::sync::Mutex;

/// Magazine/depot per-CPU wrapper geometry.
pub const SLOTS: usize = 64;
pub const CAP: usize = 128;
pub const DEPOT_CAP: usize = 512;

/// Paired-seed base; `seed_r = splitmix64(BASE_SEED + r)`.
pub const BASE_SEED: u64 = 0x2948_00D2_C991_ED32;

/// Auto-scaled ops-per-run bounds. These size the **work** (op count) of every
/// measurement.
pub const MIN_OPS_TOTAL: usize = 200_000;
pub const MAX_OPS_TOTAL: usize = 4_000_000;

/// Target number of mid-run fragmentation snapshots across the sampling window
/// (the last third of a frag-only run).
const FRAG_WINDOW_SAMPLES: usize = 24;

/// Default RAM cap in frames, shared by the sweeps: pools at or below this are
/// committed + fully prefaulted (4 GiB at the 4 KiB base frame); larger pools fall
/// back to the sparse `mmap(MAP_NORESERVE)` path.
pub const DEFAULT_RAM_CAP_FRAMES: usize = 1 << 20;

pub const IMPRACTICAL_NS: u64 = 9_999_999_999;

/// Soft per-pass workload budget for a single [`measure`] candidate. Prefill,
/// warmup, inbox draining, and measurement count; allocator construction,
/// prefaulting, final diagnostics, and one-shot state discard do not. Throughput
/// and latency are separate fresh passes with separate allowances. Cooperative
/// checks may overrun by one allocator operation/check interval.
///
/// From `BENCH_CELL_BUDGET_S`, defaults to [`DEFAULT_CELL_BUDGET_S`] (set `0` to disable).
pub const DEFAULT_CELL_BUDGET_S: u64 = 90;

fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

pub fn cell_budget() -> Option<std::time::Duration> {
    let secs = env_u64("BENCH_CELL_BUDGET_S", DEFAULT_CELL_BUDGET_S);
    (secs > 0).then(|| std::time::Duration::from_secs(secs))
}

/// After this many reps of one [`measure`] call have tripped the workload budget,
/// the candidate's remaining reps in that cell are emitted as the sentinel directly.
///
/// From `BENCH_IMPRACTICAL_SKIP` (default `2`; `0` disables — every rep runs). Scoped
/// to a single `measure` call, so a verdict never leaks into other cells.
pub const DEFAULT_IMPRACTICAL_SKIP: usize = 2;

fn impractical_skip_threshold() -> usize {
    env_usize("BENCH_IMPRACTICAL_SKIP", DEFAULT_IMPRACTICAL_SKIP)
}

/// SplitMix64 finaliser: decorrelates consecutive per-rep seeds.
pub fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Reproducibly shuffle an axis.
pub fn deterministic_shuffle<T>(values: &mut [T], mut seed: u64) {
    for i in (1..values.len()).rev() {
        seed = splitmix64(seed.wrapping_add(i as u64));
        values.swap(i, seed as usize % (i + 1));
    }
}

pub fn order_seed() -> u64 {
    env_u64("BENCH_ORDER_SEED", BASE_SEED)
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

/// Generous upper bound on a buddy's in-pool bitmap span.
pub fn bitmap_prefault_bytes(pool: usize, region_bytes: usize) -> usize {
    (pool / 4 + 65536).min(region_bytes)
}

/// Grid-cell context shared by every candidate measured at that point.
#[derive(Clone, Copy)]
pub struct Cell<'a> {
    pub pool: usize,
    pub threads: usize,
    pub mix: &'a str,
    pub cross: usize,
    pub k: Knobs,
    pub reps: usize,
    pub csv: bool,
    /// Run one untimed, fixed-operation workload and snapshot instead of the
    /// usual separate throughput and latency workloads.
    pub fragmentation_only: bool,
}

pub const CSV_HEADER: &str = "alloc,wrapper,pool_frames,threads,mix,cross_cpu,handoff_actual_pct,free_handoffs,free_decisions,class,rep,seed,status,observed,samples,\
                              p50_ns,p99_ns,p999_ns,max_ns,\
                              attempt_mops,success_mops,workload_iter_mops,\
                              base_alloc_attempts,base_alloc_successes,multi_alloc_attempts,multi_alloc_successes,\
                              huge_alloc_attempts,huge_alloc_successes,\
                              hp_success_pct,alloc_fail,prefill_fill_pct,mean_fill_pct,p50_fill_pct,p95_fill_pct,peak_fill_pct,final_fill_pct,\
                              int_frag_bytes,ext_frag_ratio,flush_per_huge,util_peak_pct,\
                              int_frag_ratio,frag_index,seq_frames,fragmentation_index,huge_free,\
                              death_pct,multi_min_order,multi_max_order";

/// One CSV data row in [`CSV_HEADER`] column order.
pub struct Row<'a> {
    pub alloc: &'a str,
    pub wrapper: &'a str,
    pub pool: usize,
    pub threads: usize,
    pub mix: &'a str,
    pub cross: usize,
    pub handoff_actual: &'a str,
    pub free_handoffs: u64,
    pub free_decisions: u64,
    pub class: &'a str,
    pub rep: usize,
    pub seed: u64,
    pub status: &'a str,
    pub observed: u64,
    pub samples: usize,
    pub p50: Option<u64>,
    pub p99: Option<u64>,
    pub p999: Option<u64>,
    pub max: Option<u64>,
    pub attempt: f64,
    pub success: f64,
    pub workload_iter: f64,
    pub alloc_attempts: [u64; N_ALLOC_CLASS],
    pub alloc_successes: [u64; N_ALLOC_CLASS],
    pub hp: &'a str,
    pub afail: u64,
    pub prefill_fill: f64,
    pub mean_fill: f64,
    pub p50_fill: f64,
    pub p95_fill: f64,
    pub peak_fill: f64,
    pub final_fill: f64,
    pub int_frag: &'a str,
    pub ext_frag: &'a str,
    pub flush: &'a str,
    pub util_peak: usize,
    pub int_frag_ratio: &'a str,
    pub frag_index: &'a str,
    pub seq_frames: &'a str,
    pub fragmentation_index: &'a str,
    pub huge_free: &'a str,
    /// Lifetime/size knobs; identical across every candidate in a cell.
    pub death_pct: usize,
    pub multi_min_order: usize,
    pub multi_max_order: usize,
}

impl Row<'_> {
    pub fn write(&self) {
        let csv_u64 = |v: Option<u64>| v.map(|n| n.to_string()).unwrap_or_default();
        println!(
            "{alloc},{wrapper},{pool},{threads},{mix},{cross},{handoff_actual},{free_handoffs},{free_decisions},{class},{rep},{seed},{status},{observed},{samples},\
             {p50},{p99},{p999},{max},\
             {attempt:.3},{success:.3},{workload_iter:.3},\
             {ba},{bs},{ma},{ms},{ha},{hs},{hp},{afail},{prefill_fill:.1},{mean_fill:.1},{p50_fill:.1},{p95_fill:.1},{fill:.1},{final_fill:.1},\
             {int_frag},{ext_frag},{flush},{util_peak},{int_frag_ratio},{frag_index},{seq_frames},{fragmentation_index},{huge_free},\
             {death_pct},{multi_min_order},{multi_max_order}",
            alloc = self.alloc,
            wrapper = self.wrapper,
            pool = self.pool,
            threads = self.threads,
            mix = self.mix,
            cross = self.cross,
            handoff_actual = self.handoff_actual,
            free_handoffs = self.free_handoffs,
            free_decisions = self.free_decisions,
            class = self.class,
            rep = self.rep,
            seed = self.seed,
            status = self.status,
            observed = self.observed,
            samples = self.samples,
            p50 = csv_u64(self.p50),
            p99 = csv_u64(self.p99),
            p999 = csv_u64(self.p999),
            max = csv_u64(self.max),
            attempt = self.attempt,
            success = self.success,
            workload_iter = self.workload_iter,
            ba = self.alloc_attempts[0],
            bs = self.alloc_successes[0],
            ma = self.alloc_attempts[1],
            ms = self.alloc_successes[1],
            ha = self.alloc_attempts[2],
            hs = self.alloc_successes[2],
            hp = self.hp,
            afail = self.afail,
            prefill_fill = self.prefill_fill,
            mean_fill = self.mean_fill,
            p50_fill = self.p50_fill,
            p95_fill = self.p95_fill,
            fill = self.peak_fill,
            final_fill = self.final_fill,
            int_frag = self.int_frag,
            ext_frag = self.ext_frag,
            flush = self.flush,
            util_peak = self.util_peak,
            int_frag_ratio = self.int_frag_ratio,
            frag_index = self.frag_index,
            seq_frames = self.seq_frames,
            fragmentation_index = self.fragmentation_index,
            huge_free = self.huge_free,
            death_pct = self.death_pct,
            multi_min_order = self.multi_min_order,
            multi_max_order = self.multi_max_order,
        );
    }
}

/// Per-class latency quantiles for one repetition.
#[derive(Clone, Copy)]
pub struct ClassQ {
    pub p50: Option<u64>,
    pub p99: Option<u64>,
    pub p999: Option<u64>,
    pub max: Option<u64>,
    pub observed: u64,
    pub samples: usize,
}

/// Everything [`measure`] records for one candidate repetition. The pre-formatted
/// string fields carry an empty string where the metric was not measured.
pub struct Agg {
    pub per_class: [ClassQ; N_CLASS],
    pub rep: usize,
    pub seed: u64,
    pub status: &'static str,
    /// Actual allocator call rates (million calls/s). Attempts include failed
    /// allocations; successes exclude them. Deallocations count in both.
    pub attempt: f64,
    pub success: f64,
    /// Worker-loop iterations/s. An iteration may execute zero, one, or several
    /// allocator calls.
    pub workload_iter: f64,
    pub alloc_attempts: [u64; N_ALLOC_CLASS],
    pub alloc_successes: [u64; N_ALLOC_CLASS],
    pub handoff_actual: String,
    pub free_handoffs: u64,
    pub free_decisions: u64,
    pub peak_fill: f64,
    pub prefill_fill: f64,
    pub mean_fill: f64,
    pub p50_fill: f64,
    pub p95_fill: f64,
    pub final_fill: f64,
    pub hp: String,
    pub afail: u64,
    pub int_frag: String,
    pub ext_frag: String,
    pub flush: String,
    /// Peak shared-depot fill (% of `DEPOT_CAP`) during this repetition; empty
    /// for non-depot candidates.
    pub depot_occ: String,
    /// Internal fragmentation as a fraction of occupied bytes at the snapshot.
    pub int_frag_ratio: String,
    /// External-fragmentation index (free bytes below huge order / free
    /// bytes); empty for candidates without per-order free counts.
    pub frag_index: String,
    /// Wrapper-sequestered base frames at the snapshot; empty for bare backends.
    pub seq_frames: String,
    /// Linux external-fragmentation index at the huge order; empty when a huge block
    /// is still available or the backend exposes no per-order counts.
    pub fragmentation_index: String,
    /// Huge (2 MiB) pages formable from free memory at the snapshot; empty for
    /// backends without per-order free counts.
    pub huge_free: String,
}

impl Agg {
    fn impractical(rep: usize, seed: u64, status: &'static str) -> Self {
        let s = IMPRACTICAL_NS;
        Agg {
            per_class: core::array::from_fn(|_| ClassQ {
                p50: Some(s),
                p99: Some(s),
                p999: Some(s),
                max: Some(s),
                observed: 0,
                samples: 0,
            }),
            rep,
            seed,
            status,
            attempt: 0.0,
            success: 0.0,
            workload_iter: 0.0,
            alloc_attempts: [0; N_ALLOC_CLASS],
            alloc_successes: [0; N_ALLOC_CLASS],
            handoff_actual: String::new(),
            free_handoffs: 0,
            free_decisions: 0,
            peak_fill: 0.0,
            prefill_fill: 0.0,
            mean_fill: 0.0,
            p50_fill: 0.0,
            p95_fill: 0.0,
            final_fill: 0.0,
            hp: String::new(),
            afail: 0,
            int_frag: String::new(),
            ext_frag: String::new(),
            flush: String::new(),
            depot_occ: String::new(),
            int_frag_ratio: String::new(),
            frag_index: String::new(),
            seq_frames: String::new(),
            fragmentation_index: String::new(),
            huge_free: String::new(),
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
            handoff_actual: &agg.handoff_actual,
            free_handoffs: agg.free_handoffs,
            free_decisions: agg.free_decisions,
            class: CLASS_NAMES[c],
            rep: agg.rep,
            seed: agg.seed,
            status: agg.status,
            observed: q.observed,
            samples: q.samples,
            p50: q.p50,
            p99: q.p99,
            p999: q.p999,
            max: q.max,
            attempt: agg.attempt,
            success: agg.success,
            workload_iter: agg.workload_iter,
            alloc_attempts: agg.alloc_attempts,
            alloc_successes: agg.alloc_successes,
            hp: &agg.hp,
            afail: agg.afail,
            prefill_fill: agg.prefill_fill,
            mean_fill: agg.mean_fill,
            p50_fill: agg.p50_fill,
            p95_fill: agg.p95_fill,
            peak_fill: agg.peak_fill,
            final_fill: agg.final_fill,
            int_frag: &agg.int_frag,
            ext_frag: &agg.ext_frag,
            flush: &agg.flush,
            util_peak: cell.k.util_peak_pct,
            int_frag_ratio: &agg.int_frag_ratio,
            frag_index: &agg.frag_index,
            seq_frames: &agg.seq_frames,
            fragmentation_index: &agg.fragmentation_index,
            huge_free: &agg.huge_free,
            death_pct: cell.k.death_pct,
            multi_min_order: cell.k.multi_min_order,
            multi_max_order: cell.k.multi_max_order,
        }
        .write();
    }
}

/// Build a fresh in-pool allocator over its own backing region: construct via
/// `make` and initialise the region over the whole span.
pub fn build_in_pool<A: RegionInit>(
    pool: usize,
    region_bytes: usize,
    committed: bool,
    buddy: bool,
    make: impl FnOnce() -> A,
) -> (A, Region) {
    let r = mk_region(region_bytes, committed);
    let a = make();
    unsafe { a.init_region(r.addr(), region_bytes) };
    if !committed && buddy {
        prefault(r.ptr(), bitmap_prefault_bytes(pool, region_bytes));
    }
    (a, r)
}

/// Reads `AllocatorStats` at the workload's quiescent barrier. `frag_index` and
/// `sequestered_frames` are left `None`; a candidate whose concrete type exposes
/// them fills them in its own snap closure.
#[cfg(feature = "stats")]
pub fn snap_in<A: frame_alloc::AllocatorStats>(a: &A, live: usize) -> Option<FragSnapshot> {
    Some(FragSnapshot {
        total_bytes: a.total_bytes(),
        free_bytes: a.free_bytes(),
        largest_free_bytes: a.largest_free_bytes(),
        exact_largest_free: false,
        live_frames: live,
        huge_free: None,
        depot_occ_pct: None,
        sequestered_frames: None,
        frag_index: None,
        fragmentation_index: None,
    })
}

#[cfg(not(feature = "stats"))]
pub fn snap_in<A>(_a: &A, _live: usize) -> Option<FragSnapshot> {
    None
}

/// Like [`snap_in`], but marks `largest_free_bytes` as an exact contiguous run so
/// [`FragSnapshot::external_frag_ratio`] is reported. Use for the intrusive free list,
/// whose largest run is not clamped to a buddy max order.
#[cfg(feature = "stats")]
pub fn snap_in_exact<A: frame_alloc::AllocatorStats>(a: &A, live: usize) -> Option<FragSnapshot> {
    let mut s = snap_in(a, live)?;
    s.exact_largest_free = true;
    Some(s)
}

#[cfg(not(feature = "stats"))]
pub fn snap_in_exact<A>(_a: &A, _live: usize) -> Option<FragSnapshot> {
    None
}

/// Bench-local: trait for the buddies `free_stats` diagnostic.
#[cfg(feature = "stats")]
pub trait FreeByOrder {
    fn free_by_order(&self) -> Vec<usize>;
}

#[cfg(feature = "stats")]
impl<const ORDERS: usize, P: frame_alloc::Provenance> FreeByOrder
    for frame_alloc::BitmapBuddyAllocator<ORDERS, P>
{
    fn free_by_order(&self) -> Vec<usize> {
        self.free_stats().to_vec()
    }
}

#[cfg(feature = "stats")]
impl<const ORDERS: usize, P: frame_alloc::Provenance, G: frame_alloc::GateConfig> FreeByOrder
    for frame_alloc::SummaryBuddyAllocator<ORDERS, P, G>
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

/// Like [`snap_in`], additionally filling `frag_index` from the allocator's per-order
/// free counts.
#[cfg(feature = "stats")]
pub fn snap_in_frag<A: frame_alloc::AllocatorStats + FreeByOrder>(
    a: &A,
    live: usize,
) -> Option<FragSnapshot> {
    let mut s = snap_in(a, live)?;
    let free_by_order = a.free_by_order();
    s.huge_free = Some(crate::workload::huge_pages_free(
        &free_by_order,
        crate::workload::HUGE_ORDER,
    ));
    if s.free_bytes >= crate::workload::HUGE_BYTES {
        s.frag_index = Some(crate::workload::frag_index_from_free(
            &free_by_order,
            BASE_BYTES,
            crate::workload::HUGE_ORDER,
        ));
        s.fragmentation_index = crate::workload::fragmentation_index_from_free(
            &free_by_order,
            crate::workload::HUGE_ORDER,
        );
    }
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

/// Post-warmup diagnostic reset for candidates without activity counters.
pub fn no_reset<A>(_a: &A) {}

/// Parse a comma list from `key`, else `default`. Invalid, empty, and
/// duplicate values fail.
pub fn parse_list(key: &str, default: &[usize], allow_zero: bool) -> Vec<usize> {
    let Ok(spec) = std::env::var(key) else {
        return default.to_vec();
    };
    let mut out = Vec::new();
    for token in spec.split(',') {
        let token = token.trim();
        let value = token
            .parse::<usize>()
            .unwrap_or_else(|_| panic!("{key} contains invalid value {token:?}"));
        assert!(allow_zero || value > 0, "{key} values must be > 0");
        assert!(
            !out.contains(&value),
            "{key} contains duplicate value {value}"
        );
        out.push(value);
    }
    assert!(!out.is_empty(), "{key} must not be empty");
    out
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

/// Thread ladder for a sweep: an explicit `key` override (comma list),
/// validated against [`max_threads`], else the default [`thread_counts`] ladder.
pub fn parse_threads(key: &str) -> Vec<usize> {
    let cap = max_threads();
    let Ok(spec) = std::env::var(key) else {
        return thread_counts();
    };
    let mut out = Vec::new();
    for token in spec.split(',') {
        let token = token.trim();
        let value = token
            .parse::<usize>()
            .unwrap_or_else(|_| panic!("{key} contains invalid value {token:?}"));
        assert!(value > 0, "{key} values must be > 0");
        assert!(
            value <= cap,
            "{key} value {value} exceeds {cap} logical CPUs"
        );
        assert!(
            !out.contains(&value),
            "{key} contains duplicate value {value}"
        );
        out.push(value);
    }
    assert!(!out.is_empty(), "{key} must not be empty");
    out
}

/// Progress note for a candidate ruled impractical (the CSV rows are emitted
/// separately). `budget` is `Some` when this pass tripped the workload budget,
/// `None` when the rep was short-circuited from prior timeouts in this cell.
fn report_impractical(alloc: &str, wrapper: &str, budget: Option<std::time::Duration>) {
    let reason = match budget {
        Some(b) => format!("per-pass workload budget {}s exceeded", b.as_secs()),
        None => "skipped - candidate already ruled impractical in this cell".to_string(),
    };
    eprintln!("    {alloc:>9}/{wrapper:<14} IMPRACTICAL - {reason} (recorded as out-of-range)");
}

/// Drive one candidate (`alloc`/`wrapper`) through `cell.reps` paired-seed reps over
/// the grid-cell context `cell`, handing each repetition's [`Agg`] to `emit` (in CSV
/// mode) for the bench's own column layout. `build` returns a fresh allocator + its
/// backing region (kept alive for the run); `reset` runs at the quiescent
/// post-warmup boundary, while `snap`/`flush` are read at the quiescent "done
/// issuing" barrier. Frag-only single-threaded runs additionally
/// sample `snap` across the last third of the run and report the sample at the
/// median fill (with `final_fill` paired to that sample's fill). Use [`emit_rows`]
/// for the canonical [`CSV_HEADER`] schema.
///
/// If a pass exceeds the soft per-pass workload budget ([`cell_budget`],
/// default-on), the run aborts and the rep is emitted as impractical
/// ([`Agg::impractical`]) instead of its measured rows. Throughput and latency use
/// separate fresh allocators and receive separate allowances. After
/// [`DEFAULT_IMPRACTICAL_SKIP`]-many reps time out, the
/// candidate's remaining reps in this cell are short-circuited to the sentinel; other
/// cells (thread counts, mixes, pools) are unaffected.
#[allow(clippy::too_many_arguments)]
pub fn measure<A, B, Snap, Reset, Flush, Emit>(
    cell: &Cell,
    alloc: &str,
    wrapper: &str,
    build: B,
    snap: Snap,
    reset: Reset,
    flush: Flush,
    emit: Emit,
) where
    A: PhysicalAllocator + Sync,
    B: Fn() -> (A, Region),
    Snap: Fn(&A, usize) -> Option<FragSnapshot> + Sync,
    Reset: Fn(&A),
    Flush: Fn(&A) -> Option<usize>,
    Emit: Fn(&Cell, &str, &str, &Agg),
{
    let Cell {
        pool,
        threads,
        k,
        reps,
        csv,
        fragmentation_only,
        ..
    } = *cell;
    let budget = cell_budget();
    let min_runtime = std::time::Duration::from_millis(env_u64("BENCH_MIN_RUNTIME_MS", 500));
    let reservoir_cap = env_usize("BENCH_LATENCY_SAMPLES", 10_000);
    let skip_threshold = impractical_skip_threshold();
    let mut timed_out = 0usize;

    for rep in 0..reps {
        let seed = splitmix64(BASE_SEED.wrapping_add(rep as u64));
        if skip_threshold > 0 && timed_out >= skip_threshold {
            report_impractical(alloc, wrapper, None);
            if csv {
                emit(
                    cell,
                    alloc,
                    wrapper,
                    &Agg::impractical(rep, seed, "skipped"),
                );
            }
            continue;
        }

        let throughput = if fragmentation_only {
            None
        } else {
            let (ta, tregion) = build();
            let tp_options = RunOptions {
                kind: MeasureKind::Throughput,
                min_runtime,
                reservoir_cap: 0,
            };
            let (tp, tp_wall, _tp_fill, tp_prefill, tp_aborted) = run_config_with(
                &ta,
                threads,
                k,
                pool,
                seed,
                tp_options,
                budget,
                None,
                &reset,
                |_, _| {},
            );
            drop(ta);
            drop(tregion);
            if tp_aborted {
                timed_out += 1;
                report_impractical(alloc, wrapper, budget);
                if csv {
                    emit(
                        cell,
                        alloc,
                        wrapper,
                        &Agg::impractical(rep, seed, "throughput-timeout"),
                    );
                }
                continue;
            }
            Some((tp, tp_wall, tp_prefill))
        };

        let (ma, mregion) = build();
        let frag: StdCell<Option<FragSnapshot>> = StdCell::new(None);
        let flushed: StdCell<Option<usize>> = StdCell::new(None);
        let measured_options = RunOptions {
            kind: if fragmentation_only {
                MeasureKind::Fragmentation
            } else {
                MeasureKind::Latency
            },
            min_runtime: std::time::Duration::ZERO,
            reservoir_cap: if fragmentation_only { 0 } else { reservoir_cap },
        };
        let mids: Mutex<Vec<FragSnapshot>> = Mutex::new(Vec::new());
        let probe_fn = |al: &A, live: usize| {
            if let Some(s) = snap(al, live) {
                mids.lock().unwrap().push(s);
            }
        };
        let window = k.ops / 3;
        let probe = fragmentation_only.then_some(Probe {
            f: &probe_fn,
            start_op: k.ops - window,
            interval: (window / FRAG_WINDOW_SAMPLES)
                .max(1)
                .next_multiple_of(FILL_SAMPLE_INTERVAL),
        });
        let (mut measured, _measured_wall, fill, measured_prefill, measured_aborted) =
            run_config_with(
                &ma,
                threads,
                k,
                pool,
                seed,
                measured_options,
                budget,
                probe.as_ref(),
                &reset,
                |al, live| {
                    frag.set(snap(al, live));
                    flushed.set(flush(al));
                },
            );
        drop(ma);
        drop(mregion);
        if measured_aborted {
            timed_out += 1;
            report_impractical(alloc, wrapper, budget);
            if csv {
                let timeout = if fragmentation_only {
                    "fragmentation-timeout"
                } else {
                    "latency-timeout"
                };
                emit(cell, alloc, wrapper, &Agg::impractical(rep, seed, timeout));
            }
            continue;
        }

        let start_pct = if k.util_cycles == 0 {
            k.util_peak_pct
        } else {
            k.util_floor_pct
        } as f64;
        let prefill_fill = 100.0 * measured_prefill as f64 / pool as f64;
        let throughput_prefill_ok = throughput
            .as_ref()
            .map(|(_, _, frames)| 100.0 * *frames as f64 / pool as f64 + 1.0 >= start_pct)
            .unwrap_or(true);
        let prefill_ok = prefill_fill + 1.0 >= start_pct && throughput_prefill_ok;
        let status = if prefill_ok { "ok" } else { "prefill-failed" };

        let per_class: [ClassQ; N_CLASS] = if fragmentation_only {
            core::array::from_fn(|_| ClassQ {
                p50: None,
                p99: None,
                p999: None,
                max: None,
                observed: 0,
                samples: 0,
            })
        } else {
            core::array::from_fn(|c| {
                measured.lat[c].sort_unstable();
                let samples = measured.lat[c].len();
                let observed = measured.seen[c];
                let has_samples = samples > 0;
                let p50 = has_samples.then(|| quantile(&measured.lat[c], 0.5));
                let p99 = has_samples.then(|| quantile(&measured.lat[c], 0.99));
                let p999 = has_samples.then(|| quantile(&measured.lat[c], 0.999));
                ClassQ {
                    p50,
                    p99,
                    p999,
                    max: (observed > 0).then_some(measured.max_ns[c]),
                    observed,
                    samples,
                }
            })
        };

        // Fold the windowed snapshots (plus the final one) into the sample at
        // the median fill. Timed passes and multi-threaded runs have an empty
        // window, leaving the final barrier snapshot.
        let frag = {
            let mut snaps = mids.into_inner().unwrap();
            snaps.extend(frag.get());
            snaps.sort_by_key(|s| s.live_frames);
            (!snaps.is_empty()).then(|| snaps[snaps.len() / 2])
        };
        let fmt = |v: Option<f64>, precision: usize| {
            v.map_or_else(String::new, |x| format!("{x:.precision$}"))
        };
        let counts = throughput
            .as_ref()
            .map(|(samples, _, _)| samples)
            .unwrap_or(&measured);
        let handoff_actual = if counts.free_decisions == 0 {
            String::new()
        } else {
            format!(
                "{:.1}",
                100.0 * counts.free_handoffs as f64 / counts.free_decisions as f64
            )
        };
        let huge_attempts = measured.alloc_attempts[2];
        let hp = if counts.alloc_attempts[2] == 0 {
            String::new()
        } else {
            format!(
                "{:.1}",
                100.0 * counts.alloc_successes[2] as f64 / counts.alloc_attempts[2] as f64
            )
        };
        let flush = flushed.get().map(|n| {
            if huge_attempts == 0 {
                "0.0".to_string()
            } else {
                format!("{:.1}", n as f64 / huge_attempts as f64)
            }
        });
        let (attempt, success, workload_iter) = throughput
            .as_ref()
            .map(|(tp, wall, _)| {
                (
                    tp.attempted_ops() as f64 / wall / 1e6,
                    tp.successful_ops() as f64 / wall / 1e6,
                    tp.workload_iterations as f64 / wall / 1e6,
                )
            })
            .unwrap_or((0.0, 0.0, 0.0));
        let agg = Agg {
            per_class,
            rep,
            seed,
            status,
            attempt,
            success,
            workload_iter,
            alloc_attempts: counts.alloc_attempts,
            alloc_successes: counts.alloc_successes,
            handoff_actual,
            free_handoffs: counts.free_handoffs,
            free_decisions: counts.free_decisions,
            peak_fill: 100.0 * fill.max_frames as f64 / pool as f64,
            prefill_fill,
            mean_fill: 100.0 * fill.mean_frames / pool as f64,
            p50_fill: 100.0 * fill.p50_frames as f64 / pool as f64,
            p95_fill: 100.0 * fill.p95_frames as f64 / pool as f64,
            // The fill the reported frag snapshot was taken at; identical to
            // the last fill sample whenever the snapshot is the final one.
            final_fill: 100.0 * frag.map_or(fill.final_frames, |f| f.live_frames) as f64
                / pool as f64,
            hp,
            afail: counts.non_huge_alloc_failures(),
            int_frag: frag
                .map(|f| f.internal_frag_bytes().to_string())
                .unwrap_or_default(),
            ext_frag: fmt(frag.and_then(|f| f.external_frag_ratio()), 4),
            flush: flush.unwrap_or_default(),
            depot_occ: fmt(frag.and_then(|f| f.depot_occ_pct), 1),
            int_frag_ratio: fmt(frag.map(|f| f.internal_frag_ratio()), 4),
            frag_index: fmt(frag.and_then(|f| f.frag_index), 4),
            seq_frames: frag
                .and_then(|f| f.sequestered_frames)
                .map(|n| n.to_string())
                .unwrap_or_default(),
            fragmentation_index: fmt(frag.and_then(|f| f.fragmentation_index), 4),
            huge_free: frag
                .and_then(|f| f.huge_free)
                .map(|n| n.to_string())
                .unwrap_or_default(),
        };

        if fragmentation_only {
            eprintln!(
                "    {alloc:>9}/{wrapper:<20} r{rep} {status:<14} \
                 calls={calls:<8} fill={fill:>5.1}% hp={hp}",
                calls = counts.attempted_ops(),
                fill = agg.peak_fill,
                hp = if agg.hp.is_empty() { "-" } else { &agg.hp },
            );
        } else {
            eprintln!(
                "    {alloc:>9}/{wrapper:<20} r{rep} {status:<14} \
                 Mops try/ok={attempt:.2}/{success:.2} fill={fill:>5.1}% n[b/m/h]={}/{}/{}",
                agg.per_class[0].samples,
                agg.per_class[1].samples,
                agg.per_class[2].samples,
                fill = agg.peak_fill,
            );
        }
        if csv {
            emit(cell, alloc, wrapper, &agg);
        }
    }
}
