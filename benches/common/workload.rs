#![allow(dead_code)]

use crate::harness::{CPU, CachePad, n, pin_to_core, xorshift};
use core::sync::atomic::{
    AtomicBool, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use crossbeam_queue::SegQueue;
use frame_alloc::{PageSize, PhysicalAllocator};
use std::sync::{Barrier, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

pub const BASE: PageSize = PageSize::from_log2(12); // 4 KiB base frame
pub const LARGE: PageSize = PageSize::from_log2(21); // 2 MiB huge page
pub const BASE_BYTES: usize = 1 << 12;

/// Buddy order (in base-frame units) of the largest *requestable* page (2 MiB).
pub const HUGE_ORDER: usize = (LARGE.log2() - BASE.log2()) as usize; // 9
pub const HUGE_FRAMES: usize = 1 << HUGE_ORDER; // 512 base frames per 2 MiB page
pub const HUGE_BYTES: usize = HUGE_FRAMES * BASE_BYTES; // 2 MiB, one huge page

/// Extra buddy orders kept *above* `HUGE_ORDER`. With headroom the 2 MiB page is
/// an *interior* buddy order.
pub const HUGE_HEADROOM: usize = 1;
/// Buddy size classes: order `0` = one base frame, order `ORDERS - 1` = the max
/// block (`BASE_BYTES << (ORDERS - 1)` = 8 MiB). Decoupled from `HUGE_ORDER` so
/// the huge page is not pinned to the top order.
pub const ORDERS: usize = HUGE_ORDER + 1 + HUGE_HEADROOM;

pub const UTIL_FLOOR_PCT: usize = 50;
pub const UTIL_PEAK_PCT: usize = 99;
pub const UTIL_CYCLES: usize = 0;
/// Default size-mix knobs (kernel-typical). The sweep overrides via [`Knobs`].
pub const DEFAULT_MULTI_PER_MILLE: usize = 150;
pub const DEFAULT_HUGE_PER_MILLE: usize = 20;
/// Post-prefill churn iterations as a percentage of the measured per-worker
/// operation budget. Set `BENCH_WARMUP_PCT=0` to disable conditioning.
pub const DEFAULT_WARMUP_PCT: usize = 100;

pub fn warmup_pct() -> usize {
    std::env::var("BENCH_WARMUP_PCT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_WARMUP_PCT)
}

/// Tunable workload knobs.
#[derive(Clone, Copy)]
pub struct Knobs {
    /// Minimum measurement-loop iterations issued per worker.
    pub ops: usize,
    /// Fraction of frees routed to another CPU.
    pub cross_cpu_pct: usize,
    /// Cross-CPU flow shape. `false` (default) keeps the symmetric any->any
    /// routing. `true` splits workers into producers and consumers.
    pub directional: bool,
    /// Share of workers that are producers under `directional` per thousand workers
    /// (Ignored when `directional == false`).
    pub producer_per_mille: usize,
    pub multi_per_mille: usize,
    pub huge_per_mille: usize,
    pub death_pct: usize,
    /// Inclusive buddy-order range for multi-frame requests. Each request draws an
    /// order `o` in this range and a frame count in `(2^(o-1), 2^o]`.
    pub multi_min_order: usize,
    pub multi_max_order: usize,
    /// Target global-pool occupancy band and shape. The workload prefills to the
    /// starting level before measurement. `util_cycles == 0` controls around
    /// `util_peak_pct`; otherwise it runs `floor -> peak -> floor`, `util_cycles` times.
    pub util_floor_pct: usize,
    pub util_peak_pct: usize,
    pub util_cycles: usize,
    /// Pin each worker to a physical core (`tid % available_parallelism`).
    pub pin: bool,
}

impl Default for Knobs {
    fn default() -> Self {
        Self {
            ops: 1 << 20,
            cross_cpu_pct: 0,
            directional: false,
            producer_per_mille: 500,
            multi_per_mille: DEFAULT_MULTI_PER_MILLE,
            huge_per_mille: DEFAULT_HUGE_PER_MILLE,
            death_pct: 10,
            multi_min_order: 1,
            multi_max_order: 3,
            util_floor_pct: UTIL_FLOOR_PCT,
            util_peak_pct: UTIL_PEAK_PCT,
            util_cycles: UTIL_CYCLES,
            pin: true,
        }
    }
}

/// One live allocation: physical address + the exact `(page-size, count)` it was
/// requested with.
#[derive(Clone, Copy)]
pub struct Alloc {
    pub addr: usize,
    pub ps: PageSize,
    pub count: usize,
    pub frames: usize, // base frames consumed (occupancy accounting)
}

/// Latency classes. Allocs and frees are both split by size class.
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Class {
    Base = 0,
    Multi = 1,
    Huge = 2,
    FreeBase = 3,
    FreeMulti = 4,
    FreeHuge = 5,
    FailBase = 6,
    FailMulti = 7,
    FailHuge = 8,
}

pub const N_CLASS: usize = 9;
pub const N_ALLOC_CLASS: usize = 3;
pub const FILL_SAMPLE_INTERVAL: usize = 256;
pub const CLASS_NAMES: [&str; N_CLASS] = [
    "base alloc",
    "multi alloc",
    "huge alloc",
    "base free",
    "multi free",
    "huge free",
    "base alloc fail",
    "multi alloc fail",
    "huge alloc fail",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MeasureKind {
    Throughput,
    Latency,
    /// Fixed-operation workload with occupancy sampling and a final snapshot,
    /// without per-call clocks.
    Fragmentation,
}

impl MeasureKind {
    #[inline]
    fn records_latency(self) -> bool {
        self == Self::Latency
    }

    #[inline]
    fn fixed_ops(self) -> bool {
        self != Self::Throughput
    }

    #[inline]
    fn records_fill(self) -> bool {
        self != Self::Throughput
    }
}

#[derive(Clone, Copy)]
pub struct RunOptions {
    pub kind: MeasureKind,
    /// Throughput runs continue until every worker has run for at least this
    /// long, even if `Knobs::ops` was reached sooner.
    pub min_runtime: Duration,
    /// Maximum retained latency samples per worker and operation class.
    pub reservoir_cap: usize,
}

/// Mid-run fragmentation probe for the untimed [`MeasureKind::Fragmentation`]
/// pass. `f` fires on worker 0 inside the existing fill-sample branch every
/// `interval` ops once `start_op` is reached.
pub struct Probe<'a, A: ?Sized> {
    pub f: &'a (dyn Fn(&A, usize) + Sync),
    pub start_op: usize,
    pub interval: usize,
}

/// Free latency class for `al`.
#[inline]
fn free_class(al: &Alloc) -> Class {
    if al.ps == LARGE {
        Class::FreeHuge
    } else if al.count > 1 {
        Class::FreeMulti
    } else {
        Class::FreeBase
    }
}

#[derive(Default)]
pub struct Samples {
    /// Bounded reservoir of latency samples per class (see [`Samples::record_sample`]).
    pub lat: [Vec<u64>; N_CLASS],
    /// Total samples observed per class. May exceed `lat[c].len()`.
    pub seen: [u64; N_CLASS],
    /// Exact maximum observed latency per class.
    pub max_ns: [u64; N_CLASS],
    /// Allocation calls made during the measured window.
    pub alloc_attempts: [u64; N_ALLOC_CLASS],
    pub alloc_successes: [u64; N_ALLOC_CLASS],
    /// Deallocation calls cannot fail (on correct usage) -> they count as successful
    /// operations.
    free_ops: u64,
    /// Free-routing decisions and those that became cross-CPU handoffs (separate
    /// from `free_ops`).
    pub free_decisions: u64,
    pub free_handoffs: u64,
    pub workload_iterations: u64,
}

impl Samples {
    /// Record a latency sample into class `c`'s bounded reservoir (algorithm R,
    /// size `cap`). `rng` is a **dedicated** sampling PRNG.
    #[inline]
    fn record_sample(&mut self, c: Class, ns: u64, cap: usize, rng: &mut u64) {
        let i = c as usize;
        self.max_ns[i] = self.max_ns[i].max(ns);
        let seen = self.seen[i];
        if self.lat[i].len() < cap {
            self.lat[i].push(ns);
        } else if cap > 0 {
            let j = (xorshift(rng) % (seen + 1)) as usize;
            if j < cap {
                self.lat[i][j] = ns;
            }
        }
        self.seen[i] = seen + 1;
    }

    pub fn merge(&mut self, other: Samples) {
        for i in 0..N_CLASS {
            self.lat[i].extend_from_slice(&other.lat[i]);
            self.seen[i] += other.seen[i];
            self.max_ns[i] = self.max_ns[i].max(other.max_ns[i]);
        }
        for i in 0..N_ALLOC_CLASS {
            self.alloc_attempts[i] += other.alloc_attempts[i];
            self.alloc_successes[i] += other.alloc_successes[i];
        }
        self.free_ops += other.free_ops;
        self.free_decisions += other.free_decisions;
        self.free_handoffs += other.free_handoffs;
        self.workload_iterations += other.workload_iterations;
    }

    #[inline]
    fn record_alloc(&mut self, class: Class, success: bool) {
        let i = class as usize;
        debug_assert!(i < N_ALLOC_CLASS);
        self.alloc_attempts[i] += 1;
        self.alloc_successes[i] += u64::from(success);
    }

    #[inline]
    fn record_free(&mut self) {
        self.free_ops += 1;
    }

    /// Actual allocator calls made in the full wall-time window.
    pub fn attempted_ops(&self) -> u64 {
        self.alloc_attempts.iter().sum::<u64>() + self.free_ops
    }

    /// Successful allocator calls in the full wall-time window.
    pub fn successful_ops(&self) -> u64 {
        self.alloc_successes.iter().sum::<u64>() + self.free_ops
    }

    pub fn non_huge_alloc_failures(&self) -> u64 {
        (0..2)
            .map(|i| self.alloc_attempts[i] - self.alloc_successes[i])
            .sum()
    }
}

/// Snapshot of allocator occupancy. The caller fills this from `AllocatorStats`
/// (which is non-linearizable, so this has to be taken in a quiescent state).
#[derive(Clone, Copy, Default)]
pub struct FragSnapshot {
    pub total_bytes: usize,
    pub free_bytes: usize,
    pub largest_free_bytes: usize,
    /// `true` when `largest_free_bytes` is the allocator's true largest contiguous
    /// free run. `false` when it is the largest **allocatable** free run (for buddies
    /// clamped to their max order), which makes [`external_frag_ratio`](Self::external_frag_ratio)
    /// degenerate.
    pub exact_largest_free: bool,
    /// The workload's own count of allocated base frames, so
    /// `internal_frag = (total - free) - live_frames * BASE_BYTES`.
    pub live_frames: usize,
    /// Huge (2 MiB) pages currently formable from free memory.
    pub huge_free: Option<usize>,
    /// Peak shared-depot fill as a percent of `DEPOT_CAP`.
    pub depot_occ_pct: Option<f64>,
    /// Base frames a wrapper is holding in its per-CPU magazines + shared depot at
    /// the snapshot.
    pub sequestered_frames: Option<usize>,
    /// External-fragmentation index: fraction of free bytes sitting in blocks *too
    /// small* to satisfy a huge-page request. `Some` only for the buddy backends,
    /// also `None` when `free_bytes < HUGE_BYTES`.
    pub frag_index: Option<f64>,
    /// Linux-style external-fragmentation index at the huge-page order (see
    /// [`fragmentation_index_from_free`]).
    pub fragmentation_index: Option<f64>,
}

impl FragSnapshot {
    /// Buddy rounding waste (+ any wrapper sequestration).
    pub fn internal_frag_bytes(&self) -> usize {
        let occupied = self.total_bytes.saturating_sub(self.free_bytes);
        occupied.saturating_sub(self.live_frames * BASE_BYTES)
    }

    /// Internal fragmentation as a fraction of *occupied* bytes. 0.0 when nothing is occupied.
    pub fn internal_frag_ratio(&self) -> f64 {
        let occupied = self.total_bytes.saturating_sub(self.free_bytes);
        if occupied == 0 {
            return 0.0;
        }
        self.internal_frag_bytes() as f64 / occupied as f64
    }

    /// External fragmentation: fraction of free memory *not* in the largest run.
    /// `None` unless `largest_free_bytes` is an exact contiguous run
    /// ([`exact_largest_free`](Self::exact_largest_free)).
    pub fn external_frag_ratio(&self) -> Option<f64> {
        if !self.exact_largest_free {
            return None;
        }
        if self.free_bytes == 0 {
            return Some(0.0);
        }
        Some(1.0 - self.largest_free_bytes as f64 / self.free_bytes as f64)
    }
}

/// Huge (2 MiB) pages formable *right now* from a buddy's per-order free counts.
pub fn huge_pages_free(free_by_order: &[usize], huge_order: usize) -> usize {
    free_by_order
        .iter()
        .enumerate()
        .filter(|&(k, _)| k >= huge_order)
        .map(|(k, &count)| count << (k - huge_order))
        .sum()
}

/// External-fragmentation index from a buddy's per-order free-block counts. Returns the
/// fraction of total free bytes held in blocks *below* `huge_order`. 0.0 when no free
/// memory sits below `huge_order` or when nothing is free.
pub fn frag_index_from_free(free_by_order: &[usize], base_bytes: usize, huge_order: usize) -> f64 {
    let mut free = 0u128;
    let mut unusable = 0u128;
    for (k, &count) in free_by_order.iter().enumerate() {
        let bytes = (count as u128) * ((base_bytes as u128) << k);
        free += bytes;
        if k < huge_order {
            unusable += bytes;
        }
    }
    if free == 0 {
        return 0.0;
    }
    unusable as f64 / free as f64
}

/// Linux's external-fragmentation index (`mm/vmstat.c:__fragmentation_index`) at
/// `huge_order`, from per-order free-block counts. It attributes a *failing*
/// huge-page request to its cause:
///
/// * `-> 0.0` - failure would be from lack of free memory.
/// * `-> 1.0` - failure would be from fragmentation.
///
/// Returns `None` when a block of `huge_order` or larger is still available or when
/// nothing is free at all.
pub fn fragmentation_index_from_free(free_by_order: &[usize], huge_order: usize) -> Option<f64> {
    let requested = 1u128 << huge_order;
    let mut free_blocks_total = 0u128;
    let mut free_pages = 0u128;
    let mut suitable = false;
    for (k, &count) in free_by_order.iter().enumerate() {
        free_blocks_total += count as u128;
        free_pages += (count as u128) << k;
        if k >= huge_order && count > 0 {
            suitable = true;
        }
    }
    if free_blocks_total == 0 || suitable {
        return None;
    }
    let index = 1.0 - (1.0 + free_pages as f64 / requested as f64) / free_blocks_total as f64;
    Some(index.clamp(0.0, 1.0))
}

/// Achieved live-frame occupancy sampled from the exact per-worker ownership
/// counters during latency and fragmentation passes.
#[derive(Clone, Copy, Default)]
pub struct FillStats {
    pub mean_frames: f64,
    pub p50_frames: usize,
    pub p95_frames: usize,
    pub max_frames: usize,
    pub final_frames: usize,
}

impl FillStats {
    fn from_samples(mut samples: Vec<usize>) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let final_frames = *samples.last().unwrap();
        samples.sort_unstable();
        let quantile = |q: f64| {
            let i = ((samples.len() - 1) as f64 * q).round() as usize;
            samples[i]
        };
        Self {
            mean_frames: samples.iter().sum::<usize>() as f64 / samples.len() as f64,
            p50_frames: quantile(0.50),
            p95_frames: quantile(0.95),
            max_frames: *samples.last().unwrap(),
            final_frames,
        }
    }
}

/// Triangle-wave (or fixed) occupancy target in frames. `cycles == 0` => control around
/// `peak`; otherwise sweep `floor -> peak -> floor`, `cycles` times across the run.
#[inline]
fn target_frames(
    op_idx: usize,
    ops: usize,
    cap: usize,
    floor: usize,
    peak: usize,
    cycles: usize,
) -> usize {
    if cycles == 0 {
        return cap * peak / 100;
    }
    let phase = (op_idx * cycles) as f64 / ops as f64;
    let frac = phase.fract();
    let tri = if frac < 0.5 {
        2.0 * frac
    } else {
        2.0 * (1.0 - frac)
    };
    let pct = floor as f64 + (peak as f64 - floor as f64) * tri;
    (cap as f64 * pct / 100.0) as usize
}

/// Heavy-tailed working-set size (frames) for the next task.
#[inline]
fn draw_working_set(rng: &mut u64) -> usize {
    let small = 4 + (xorshift(rng) as usize % 28);
    if xorshift(rng).is_multiple_of(10) {
        small * (2 + xorshift(rng) as usize % 8)
    } else {
        small
    }
}

/// Per-worker batched view of the shared occupancy counter.
struct OccAcc<'a> {
    global: &'a AtomicUsize,
    delta: isize,
    batch: isize,
}

impl<'a> OccAcc<'a> {
    fn new(global: &'a AtomicUsize, batch: isize) -> Self {
        Self {
            global,
            delta: 0,
            batch,
        }
    }

    /// Best estimate of current global occupancy.
    #[inline]
    fn estimate(&self) -> usize {
        (self.global.load(Relaxed) as isize + self.delta).max(0) as usize
    }

    /// Charge `frames` for a pending allocation; fold once the batch is reached.
    #[inline]
    fn charge(&mut self, frames: usize) {
        self.delta += frames as isize;
        if self.delta >= self.batch {
            self.flush();
        }
    }

    /// Discharge `frames` for a free, or to roll back a failed allocation.
    #[inline]
    fn discharge(&mut self, frames: usize) {
        self.delta -= frames as isize;
        if self.delta <= -self.batch {
            self.flush();
        }
    }

    /// Fold the accumulated delta into the shared approximate controller state.
    fn flush(&mut self) {
        if self.delta > 0 {
            self.global.fetch_add(self.delta as usize, Relaxed);
        } else if self.delta < 0 {
            self.global.fetch_sub((-self.delta) as usize, Relaxed);
        }
        self.delta = 0;
    }
}

// Lock-free MPSC transport for cross-CPU frees.
pub type Inbox = SegQueue<Alloc>;

/// One worker = one CPU. Drives its own tasks against the shared allocator, timing
/// every op by class; routes a fraction of frees to other CPUs' inboxes and drains
/// its own.
#[allow(clippy::too_many_arguments)]
fn worker<A: PhysicalAllocator + Sync>(
    a: &A,
    tid: usize,
    n_threads: usize,
    pool_frames: usize,
    k: Knobs,
    rep_seed: u64,
    inboxes: &[CachePad<Inbox>],
    barrier: &Barrier,
    occ: &[CachePad<AtomicUsize>],
    global_occ: &AtomicUsize,
    fill_samples: &Mutex<Vec<usize>>,
    options: RunOptions,
    deadline: &OnceLock<Option<Instant>>,
    probe: Option<&Probe<A>>,
    aborted: &AtomicBool,
    issuing: &AtomicUsize,
) -> Samples {
    CPU.set(tid);
    if k.pin {
        pin_to_core(tid);
    }
    let mut rng =
        0x1357_9bdf_2468_ace0u64 ^ (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ rep_seed;
    let mut sample_rng =
        rep_seed ^ (tid as u64 + 1).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ 0x9E37_79B9_7F4A_7C15;
    let mut route_rng =
        rep_seed ^ (tid as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0xA076_1D64_78BD_642F;
    let reservoir_cap = options.reservoir_cap.max(1);
    let mut s = Samples::default();
    let occ_batch = (pool_frames / (128 * n_threads.max(1))).max(1) as isize;
    let mut occ_acc = OccAcc::new(global_occ, occ_batch);
    let mut tasks: Vec<Vec<Alloc>> = vec![Vec::new()];
    let mut task_cap = draw_working_set(&mut rng);

    // Directional flow: tids `[0, n_prod)` are producers, `[n_prod, n_threads)`
    // consumers.
    let n_prod = (n_threads.saturating_mul(k.producer_per_mille) / 1000).min(n_threads);
    let n_cons = n_threads - n_prod;
    let is_producer = tid < n_prod;

    barrier.wait(); // workers ready; setup/pinning is outside the workload budget
    barrier.wait(); // #1 release prefill
    let deadline = *deadline
        .get()
        .expect("main thread must publish the workload deadline before prefill");
    let start_pct = if k.util_cycles == 0 {
        k.util_peak_pct
    } else {
        k.util_floor_pct
    };
    let global_start = pool_frames * start_pct / 100;
    let local_start = global_start / n_threads + usize::from(tid < global_start % n_threads);
    let prefill_limit = local_start.saturating_mul(4).max(10_000);
    for prefill_op in 0..prefill_limit {
        if aborted.load(Relaxed) {
            break;
        }
        if prefill_op & 0x3FF == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            aborted.store(true, Relaxed);
            break;
        }
        let held = occ[tid].load(Relaxed);
        if held >= local_start {
            break;
        }
        let remaining = local_start - held;
        let r = xorshift(&mut rng) as usize % 1000;
        let (ps, count, frames) = if r < k.huge_per_mille && HUGE_FRAMES <= remaining {
            (LARGE, 1, HUGE_FRAMES)
        } else if r < k.huge_per_mille + k.multi_per_mille && remaining > 1 {
            let span = k.multi_max_order - k.multi_min_order + 1;
            let o = k.multi_min_order + (xorshift(&mut rng) as usize % span);
            let lo = 1usize << o.saturating_sub(1);
            let count = (lo + 1 + (xorshift(&mut rng) as usize % lo)).min(remaining);
            (BASE, count, count)
        } else {
            (BASE, 1, 1)
        };
        if let Ok(addr) = a.allocate_physical(ps, n(count)) {
            tasks.last_mut().unwrap().push(Alloc {
                addr,
                ps,
                count,
                frames,
            });
            occ[tid].fetch_add(frames, Relaxed);
            occ_acc.charge(frames);
            if tasks.last().unwrap().len() >= task_cap {
                tasks.push(Vec::new());
                task_cap = draw_working_set(&mut rng);
            }
        }
    }

    // Free `al`: a cross-CPU route hands it to another inbox; otherwise free locally.
    //
    // Routing depends on the flow shape. Symmetric: any worker routes `cross_cpu_pct`%
    // to a random other CPU. Directional: only producers route, and only to a random
    // consumer; consumers always free locally.
    //
    // The occupancy controller is settled at routing time: a handoff discharges the
    // routing thread's accumulator exactly like a local free, and the receiver frees
    // the frame without a second discharge.
    let free_alloc = |al: Alloc,
                      s: &mut Samples,
                      route_rng: &mut u64,
                      sample_rng: &mut u64,
                      occ_acc: &mut OccAcc,
                      record: bool| {
        if record {
            s.free_decisions += 1;
        }
        let dst = if n_threads <= 1 {
            None
        } else if k.directional {
            if is_producer && n_cons > 0 && (xorshift(route_rng) as usize % 100) < k.cross_cpu_pct {
                Some(n_prod + xorshift(route_rng) as usize % n_cons)
            } else {
                None
            }
        } else if (xorshift(route_rng) as usize % 100) < k.cross_cpu_pct {
            let mut d = xorshift(route_rng) as usize % n_threads;
            if d == tid {
                d = (d + 1) % n_threads;
            }
            Some(d)
        } else {
            None
        };

        match dst {
            Some(dst) => {
                if record {
                    s.free_handoffs += 1;
                }
                occ[tid].fetch_sub(al.frames, Relaxed);
                occ[dst].fetch_add(al.frames, Relaxed);
                occ_acc.discharge(al.frames);
                inboxes[dst].push(al);
            }
            None => {
                occ[tid].fetch_sub(al.frames, Relaxed);
                occ_acc.discharge(al.frames);
                let elapsed = if record && options.kind.records_latency() {
                    let t0 = Instant::now();
                    unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                    Some(t0.elapsed().as_nanos() as u64)
                } else {
                    unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                    None
                };
                if record {
                    s.record_free();
                }
                if let Some(ns) = elapsed {
                    s.record_sample(free_class(&al), ns, reservoir_cap, sample_rng);
                }
            }
        }
    };

    occ_acc.flush(); // publish prefill occupancy before the main thread reads it
    barrier.wait(); // #2 prefill complete
    barrier.wait(); // #3 prefill recorded; release warmup
    let warmup_ops =
        ((k.ops as u128 * warmup_pct() as u128) / 100).min(usize::MAX as u128) as usize;
    let mut measuring = false;
    let mut measured_start = None;
    let mut op = 0usize;
    loop {
        if !measuring && (op >= warmup_ops || aborted.load(Relaxed)) {
            occ_acc.flush();
            barrier.wait(); // #4 warmup issuing complete

            // No producer can enqueue after #4. Empty this worker's inbox before
            // the quiescent diagnostic reset and measured phase.
            let mut drained = 0usize;
            while !aborted.load(Relaxed) {
                let Some(al) = inboxes[tid].pop() else {
                    break;
                };
                occ[tid].fetch_sub(al.frames, Relaxed);
                // Occupancy was already discharged by the routing thread.
                unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                drained += 1;
                if drained & 0x3FF == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                    aborted.store(true, Relaxed);
                    break;
                }
            }
            occ_acc.flush();
            barrier.wait(); // #5 warmup inboxes drained
            barrier.wait(); // #6 diagnostics reset; release measured window
            measuring = true;
            measured_start = Some(Instant::now());
            op = 0;
            s = Samples::default();
        }

        if aborted.load(Relaxed) {
            if measuring {
                break;
            }
            continue;
        }
        // Cooperative soft deadline: allocator calls themselves are not
        // interruptible, so a pass may overrun by one call/check interval.
        if op & 0x3FF == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            aborted.store(true, Relaxed);
            if measuring {
                break;
            }
            continue;
        }

        // Sample actual successful live allocations at low frequency in the
        // fixed-operation latency/fragmentation passes.
        if measuring
            && options.kind.records_fill()
            && tid == 0
            && op.is_multiple_of(FILL_SAMPLE_INTERVAL)
        {
            let live = occ.iter().map(|v| v.load(Relaxed)).sum();
            fill_samples.lock().unwrap().push(live);
            if let Some(p) = probe
                && op >= p.start_op
                && op.is_multiple_of(p.interval)
            {
                (p.f)(a, live);
            }
        }
        if measuring && options.kind.fixed_ops() && op >= k.ops {
            break;
        }
        if measuring
            && options.kind == MeasureKind::Throughput
            && op >= k.ops
            && op & 0x3FF == 0
            && measured_start.unwrap().elapsed() >= options.min_runtime
        {
            break;
        }
        let current_op = op;
        op += 1;
        if measuring {
            s.workload_iterations += 1;
        }

        // Drain inbound cross-CPU frees. Occupancy was already discharged by the
        // routing threads, so frames sitting in the inbox are invisible to the
        // controller.
        while let Some(al) = inboxes[tid].pop() {
            occ[tid].fetch_sub(al.frames, Relaxed);
            let elapsed = if measuring && options.kind.records_latency() {
                let t0 = Instant::now();
                unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                Some(t0.elapsed().as_nanos() as u64)
            } else {
                unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                None
            };
            if measuring {
                s.record_free();
            }
            if let Some(ns) = elapsed {
                s.record_sample(free_class(&al), ns, reservoir_cap, &mut sample_rng);
            }
        }

        let tgt = if measuring {
            let phase_op = if k.ops == 0 { 0 } else { current_op % k.ops };
            target_frames(
                phase_op,
                k.ops,
                pool_frames,
                k.util_floor_pct,
                k.util_peak_pct,
                k.util_cycles,
            )
        } else {
            global_start
        };

        if occ_acc.estimate() < tgt {
            let r = xorshift(&mut rng) as usize % 1000;
            if r < k.huge_per_mille {
                occ_acc.charge(HUGE_FRAMES);
                let (res, elapsed) = if measuring && options.kind.records_latency() {
                    let t0 = Instant::now();
                    let res = a.allocate_physical(LARGE, n(1));
                    (res, Some(t0.elapsed().as_nanos() as u64))
                } else {
                    (a.allocate_physical(LARGE, n(1)), None)
                };
                if measuring {
                    s.record_alloc(Class::Huge, res.is_ok());
                }
                match res {
                    Ok(addr) => {
                        if let Some(ns) = elapsed {
                            s.record_sample(Class::Huge, ns, reservoir_cap, &mut sample_rng);
                        }
                        tasks.last_mut().unwrap().push(Alloc {
                            addr,
                            ps: LARGE,
                            count: 1,
                            frames: HUGE_FRAMES,
                        });
                        occ[tid].fetch_add(HUGE_FRAMES, Relaxed);
                    }
                    Err(_) => {
                        occ_acc.discharge(HUGE_FRAMES);
                        if let Some(ns) = elapsed {
                            s.record_sample(Class::FailHuge, ns, reservoir_cap, &mut sample_rng);
                        }
                    }
                }
            } else if r < k.huge_per_mille + k.multi_per_mille {
                let span = k.multi_max_order - k.multi_min_order + 1;
                let o = k.multi_min_order + (xorshift(&mut rng) as usize % span);
                let lo = 1usize << o.saturating_sub(1);
                let cnt = lo + 1 + (xorshift(&mut rng) as usize % lo);
                occ_acc.charge(cnt);
                let (res, elapsed) = if measuring && options.kind.records_latency() {
                    let t0 = Instant::now();
                    let res = a.allocate_physical(BASE, n(cnt));
                    (res, Some(t0.elapsed().as_nanos() as u64))
                } else {
                    (a.allocate_physical(BASE, n(cnt)), None)
                };
                if measuring {
                    s.record_alloc(Class::Multi, res.is_ok());
                }
                match res {
                    Ok(addr) => {
                        if let Some(ns) = elapsed {
                            s.record_sample(Class::Multi, ns, reservoir_cap, &mut sample_rng);
                        }
                        tasks.last_mut().unwrap().push(Alloc {
                            addr,
                            ps: BASE,
                            count: cnt,
                            frames: cnt,
                        });
                        occ[tid].fetch_add(cnt, Relaxed);
                    }
                    Err(_) => {
                        occ_acc.discharge(cnt);
                        if let Some(ns) = elapsed {
                            s.record_sample(Class::FailMulti, ns, reservoir_cap, &mut sample_rng);
                        }
                    }
                }
            } else {
                occ_acc.charge(1);
                let (res, elapsed) = if measuring && options.kind.records_latency() {
                    let t0 = Instant::now();
                    let res = a.allocate_physical(BASE, n(1));
                    (res, Some(t0.elapsed().as_nanos() as u64))
                } else {
                    (a.allocate_physical(BASE, n(1)), None)
                };
                if measuring {
                    s.record_alloc(Class::Base, res.is_ok());
                }
                match res {
                    Ok(addr) => {
                        if let Some(ns) = elapsed {
                            s.record_sample(Class::Base, ns, reservoir_cap, &mut sample_rng);
                        }
                        tasks.last_mut().unwrap().push(Alloc {
                            addr,
                            ps: BASE,
                            count: 1,
                            frames: 1,
                        });
                        occ[tid].fetch_add(1, Relaxed);
                    }
                    Err(_) => {
                        occ_acc.discharge(1);
                        if let Some(ns) = elapsed {
                            s.record_sample(Class::FailBase, ns, reservoir_cap, &mut sample_rng);
                        }
                    }
                }
            }

            if tasks.last().unwrap().len() >= task_cap {
                tasks.push(Vec::new());
                task_cap = draw_working_set(&mut rng);
            }
        } else {
            let nonempty = tasks.iter().filter(|t| !t.is_empty()).count();
            if nonempty == 0 {
                continue;
            }
            if (xorshift(&mut rng) as usize % 100) < k.death_pct {
                // Task death: free its entire working set in a burst.
                let mut ti = xorshift(&mut rng) as usize % tasks.len();
                for _ in 0..tasks.len() {
                    if !tasks[ti].is_empty() {
                        break;
                    }
                    ti = (ti + 1) % tasks.len();
                }
                let task = std::mem::take(&mut tasks[ti]);
                for al in task {
                    free_alloc(
                        al,
                        &mut s,
                        &mut route_rng,
                        &mut sample_rng,
                        &mut occ_acc,
                        measuring,
                    );
                }
                if tasks.len() > 1 {
                    tasks.swap_remove(ti);
                }
                if tasks.is_empty() {
                    tasks.push(Vec::new());
                }
            } else {
                // Churn: free an allocation from a random task.
                let mut ti = xorshift(&mut rng) as usize % tasks.len();
                for _ in 0..tasks.len() {
                    if !tasks[ti].is_empty() {
                        break;
                    }
                    ti = (ti + 1) % tasks.len();
                }
                if let Some(al) = tasks[ti].pop() {
                    free_alloc(
                        al,
                        &mut s,
                        &mut route_rng,
                        &mut sample_rng,
                        &mut occ_acc,
                        measuring,
                    );
                }
            }
        }
    }

    occ_acc.flush(); // publish live occupancy before the snapshot reads it

    // Keep this worker's inbox serviced until every worker has stopped issuing..
    if issuing.fetch_sub(1, Release) > 1 {
        while issuing.load(Acquire) > 0 {
            while let Some(al) = inboxes[tid].pop() {
                occ[tid].fetch_sub(al.frames, Relaxed);
                unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
            }
            std::hint::spin_loop();
        }
    }
    // Final sweep: a router may have pushed between this worker's last pop and
    // its own exit; after `issuing` reaches zero no further push can occur.
    while let Some(al) = inboxes[tid].pop() {
        occ[tid].fetch_sub(al.frames, Relaxed);
        unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
    }

    barrier.wait(); // #7 done issuing - allocations remain live for diagnostics
    barrier.wait(); // #8 diagnostics complete - discard allocation records

    s
}

/// Run one allocator instance through monotonic prefill, unmeasured post-prefill
/// churn, and measurement. `warmup_boundary` runs after workers have stopped and
/// drained cross-CPU inboxes; `snapshot` runs at the final quiescent barrier. A
/// single-threaded fragmentation [`Probe`] may also run during measurement.
///
/// This runner is deliberately one-shot: it discards live allocation records and
/// may return with allocations still outstanding. Every caller must destroy the
/// allocator before destroying its backing region.
///
/// `budget` is a soft per-pass workload budget covering prefill, warmup, inbox
/// draining, and measured work. Construction/prefaulting, final diagnostics, and
/// state discard are excluded. It is checked cooperatively and can overrun by one
/// allocator operation or check interval.
#[allow(clippy::too_many_arguments)]
pub fn run_config_with<A, W, F>(
    a: &A,
    n_threads: usize,
    k: Knobs,
    pool_frames: usize,
    rep_seed: u64,
    options: RunOptions,
    budget: Option<Duration>,
    probe: Option<&Probe<A>>,
    warmup_boundary: W,
    snapshot: F,
) -> (Samples, f64, FillStats, usize, bool)
where
    A: PhysicalAllocator + Sync,
    W: FnOnce(&A),
    F: FnOnce(&A, usize),
{
    let probe = if n_threads == 1 && options.kind == MeasureKind::Fragmentation {
        probe
    } else {
        None
    };
    let occ: Vec<CachePad<AtomicUsize>> = (0..n_threads)
        .map(|_| CachePad(AtomicUsize::new(0)))
        .collect();
    let inboxes: Vec<CachePad<Inbox>> = (0..n_threads).map(|_| CachePad(SegQueue::new())).collect();
    let barrier = Barrier::new(n_threads + 1);
    let global_occ = AtomicUsize::new(0);
    let fill_samples = Mutex::new(Vec::new());
    let aborted = AtomicBool::new(false); // raised if any worker trips `budget`
    let deadline = OnceLock::new();
    let issuing = AtomicUsize::new(n_threads);

    let (per_thread, wall, prefill_frames) = thread::scope(|scope| {
        let handles: Vec<_> = (0..n_threads)
            .map(|tid| {
                let inboxes = &inboxes;
                let barrier = &barrier;
                let occ = &occ;
                let global_occ = &global_occ;
                let fill_samples = &fill_samples;
                let aborted = &aborted;
                let deadline = &deadline;
                let issuing = &issuing;
                scope.spawn(move || {
                    worker(
                        a,
                        tid,
                        n_threads,
                        pool_frames,
                        k,
                        rep_seed,
                        inboxes,
                        barrier,
                        occ,
                        global_occ,
                        fill_samples,
                        options,
                        deadline,
                        probe,
                        aborted,
                        issuing,
                    )
                })
            })
            .collect();

        barrier.wait(); // all workers have completed setup/pinning
        let pass_start = Instant::now();
        deadline
            .set(budget.map(|b| pass_start + b))
            .expect("workload deadline must only be published once");
        barrier.wait(); // #1 release prefill
        barrier.wait(); // #2 prefill complete
        let prefill_frames = occ.iter().map(|v| v.load(Relaxed)).sum();
        barrier.wait(); // #3 release warmup

        barrier.wait(); // #4 warmup issuing complete
        barrier.wait(); // #5 warmup inboxes drained
        if !aborted.load(Relaxed) {
            warmup_boundary(a);
        }
        let t0 = Instant::now();
        barrier.wait(); // #6 release measured window
        barrier.wait(); // #7 workers done issuing
        let wall = t0.elapsed().as_secs_f64();

        let live_frames = occ.iter().map(|v| v.load(Relaxed)).sum();
        if !aborted.load(Relaxed) {
            if options.kind.records_fill() {
                fill_samples.lock().unwrap().push(live_frames);
            }
            snapshot(a, live_frames);
        }
        barrier.wait(); // #8 release workers to discard their records

        let merged: Vec<Samples> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        (merged, wall, prefill_frames)
    });

    let mut s = Samples::default();
    for ps in per_thread {
        s.merge(ps);
    }
    let fill = FillStats::from_samples(fill_samples.into_inner().unwrap());
    (s, wall, fill, prefill_frames, aborted.load(Relaxed))
}

/// Run the workload against one allocator over a `pool_frames`-frame pool with
/// `n_threads` workers; returns merged samples and wall time. This convenience
/// wrapper has the same one-shot lifetime contract as [`run_config_with`].
pub fn run_config<A: PhysicalAllocator + Sync>(
    a: &A,
    n_threads: usize,
    k: Knobs,
    pool_frames: usize,
    rep_seed: u64,
) -> (Samples, f64, usize) {
    let options = RunOptions {
        kind: MeasureKind::Latency,
        min_runtime: Duration::ZERO,
        reservoir_cap: 0,
    };
    let (s, wall, fill, _prefill, _aborted) = run_config_with(
        a,
        n_threads,
        k,
        pool_frames,
        rep_seed,
        options,
        None,
        None,
        |_| {},
        |_, _| {},
    );
    (s, wall, fill.max_frames)
}
