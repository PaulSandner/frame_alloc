#![allow(dead_code)]

use crate::harness::{CPU, CachePad, n, pin_to_core, xorshift};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use frame_alloc::{PageSize, PhysicalAllocator};
use std::sync::{Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const BASE: PageSize = PageSize::from_log2(12); // 4 KiB base frame
pub const LARGE: PageSize = PageSize::from_log2(21); // 2 MiB huge page
pub const BASE_BYTES: usize = 1 << 12;
pub const ORDERS: usize = 10; // order 9 = 4 KiB << 9 = 2 MiB (one huge page)
pub const HUGE_FRAMES: usize = 1 << (ORDERS - 1); // 512 base frames per 2 MiB page

/// Buddy order (in base-frame units) of the largest *requestable* page.
pub const HUGE_ORDER: usize = (LARGE.log2() - BASE.log2()) as usize;

pub const UTIL_FLOOR_PCT: usize = 50;
pub const UTIL_PEAK_PCT: usize = 99;
pub const UTIL_CYCLES: usize = 0;
/// Default size-mix knobs (kernel-typical). The sweep overrides via [`Knobs`].
pub const DEFAULT_MULTI_PER_MILLE: usize = 150;
pub const DEFAULT_HUGE_PER_MILLE: usize = 20;

/// Tunable workload knobs.
#[derive(Clone, Copy)]
pub struct Knobs {
    /// Minimum measurement-loop iterations issued per worker.
    pub ops: usize,
    /// Hard per-worker ceiling used when collecting enough latency samples.
    pub max_ops: usize,
    /// Fraction of frees routed to *another* CPU.
    pub cross_cpu_pct: usize,
    /// Cross-CPU flow shape. `false` (default) keeps the symmetric any->any
    /// routing. `true` splits workers into producers and consumers.
    pub directional: bool,
    /// Share of workers that are producers under `directional`, in per-mille
    /// (`500` = half). Ignored when `directional == false`.
    pub producer_per_mille: usize,
    pub multi_per_mille: usize,
    pub huge_per_mille: usize,
    pub death_pct: usize,
    /// Inclusive buddy-order range for multi-frame requests. Each request draws an
    /// order `o` in this range and a frame count in `(2^(o-1), 2^o]`.
    pub multi_min_order: usize,
    pub multi_max_order: usize,
    /// Actual global-pool occupancy band and shape. The workload prefills to the
    /// starting level before measurement. `util_cycles == 0` holds a fixed
    /// occupancy at `util_peak_pct`; otherwise it runs a triangle wave
    /// `floor -> peak -> floor`, `util_cycles` times.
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
            max_ops: 1 << 24,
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

/// Latency classes. Allocs and **frees** are both split by size class.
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
}

#[derive(Clone, Copy)]
pub struct RunOptions {
    pub kind: MeasureKind,
    /// Throughput runs continue until every worker has run for at least this
    /// long, even if `Knobs::ops` was reached sooner.
    pub min_runtime: Duration,
    /// Latency runs continue (up to `Knobs::max_ops`) until each active success
    /// and free class has this many samples in aggregate.
    pub sample_target: usize,
}

/// Free latency class for `al`, mirroring its allocation class.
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
    /// Total samples observed per class, i.e. the reservoir's population size. May
    /// exceed `lat[c].len()` once a fast class fills its reservoir.
    pub seen: [u64; N_CLASS],
    /// Allocation calls made during the full wall-time window, split into
    /// base/multi/huge classes. Unlike latency samples these include warmup.
    pub alloc_attempts: [u64; N_ALLOC_CLASS],
    pub alloc_successes: [u64; N_ALLOC_CLASS],
    /// Deallocation calls cannot fail (on correct usage) -> they count as successful
    /// operations.
    free_ops: u64,
    pub workload_iterations: u64,
}

impl Samples {
    /// Record a latency sample into class `c`'s bounded reservoir (algorithm R,
    /// size `cap`). `rng` is a **dedicated** sampling PRNG so reservoir draws never
    /// perturb the workload's own decision stream.
    #[inline]
    fn record_sample(&mut self, c: Class, ns: u64, cap: usize, rng: &mut u64) {
        let i = c as usize;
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
        }
        for i in 0..N_ALLOC_CLASS {
            self.alloc_attempts[i] += other.alloc_attempts[i];
            self.alloc_successes[i] += other.alloc_successes[i];
        }
        self.free_ops += other.free_ops;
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

    /// Successful allocator calls in the full wall-time window. Every free is
    /// successful.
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
    /// The workload's own count of outstanding base frames, so
    /// `internal_frag = (total - free) - live_frames * BASE_BYTES`.
    pub live_frames: usize,
    /// Shared-depot fill as a percent of `DEPOT_CAP`, for the depot tiers only
    /// (`None` for every other candidate).
    pub depot_occ_pct: Option<f64>,
    /// Base frames a wrapper is holding in its per-CPU magazines + shared depot at
    /// the snapshot. `None` for bare backends.
    pub sequestered_frames: Option<usize>,
    /// External-fragmentation index: fraction of free bytes sitting in blocks *too
    /// small* to satisfy a huge-page request. 0.0 = all free memory is huge-usable; 1.0 = none
    /// is. Needs per-order free counts, so `Some` only for the buddy backends (`None` otherwise).
    pub frag_index: Option<f64>,
}

impl FragSnapshot {
    /// Buddy rounding waste (+ any wrapper sequestration): reserved minus requested.
    pub fn internal_frag_bytes(&self) -> usize {
        let occupied = self.total_bytes.saturating_sub(self.free_bytes);
        occupied.saturating_sub(self.live_frames * BASE_BYTES)
    }

    /// Internal fragmentation as a fraction of *occupied* bytes: the share of what
    /// the allocator considers handed-out that is rounding waste rather than
    /// requested payload. 0.0 when nothing is occupied.
    pub fn internal_frag_ratio(&self) -> f64 {
        let occupied = self.total_bytes.saturating_sub(self.free_bytes);
        if occupied == 0 {
            return 0.0;
        }
        self.internal_frag_bytes() as f64 / occupied as f64
    }

    /// External fragmentation: fraction of free memory *not* in the largest run.
    /// 0.0 = one contiguous free block; 1.0 = free memory shattered into fragments.
    pub fn external_frag_ratio(&self) -> f64 {
        if self.free_bytes == 0 {
            return 0.0;
        }
        1.0 - self.largest_free_bytes as f64 / self.free_bytes as f64
    }
}

/// External-fragmentation index from a buddy's per-order free-block counts:
/// `free_by_order[k]` free blocks of `base_bytes << k` bytes each. Returns the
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

/// Triangle-wave (or fixed) occupancy target in frames. `cycles == 0` => hold at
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

/// Per-worker batched view of the shared occupancy counter. Frame charges and
/// discharges accumulate in a thread-local `delta`; only when it crosses `batch`
/// is the net folded into the shared `global`/`peak` atomics.
struct OccAcc<'a> {
    global: &'a AtomicUsize,
    peak: &'a AtomicUsize,
    delta: isize,
    peak_local: usize,
    batch: isize,
}

impl<'a> OccAcc<'a> {
    fn new(global: &'a AtomicUsize, peak: &'a AtomicUsize, batch: isize) -> Self {
        Self {
            global,
            peak,
            delta: 0,
            peak_local: 0,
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

    /// Record the occupancy reached after a successful allocation, for the
    /// peak-fill diagnostic. Kept thread-local and folded into `peak` at flush.
    #[inline]
    fn note_peak(&mut self) {
        let est = self.estimate();
        if est > self.peak_local {
            self.peak_local = est;
        }
    }

    /// Fold the accumulated delta and local peak into the shared atomics.
    fn flush(&mut self) {
        if self.delta > 0 {
            self.global.fetch_add(self.delta as usize, Relaxed);
        } else if self.delta < 0 {
            self.global.fetch_sub((-self.delta) as usize, Relaxed);
        }
        self.delta = 0;
        if self.peak_local > 0 {
            self.peak.fetch_max(self.peak_local, Relaxed);
        }
    }
}

pub type Inbox = Mutex<Vec<Alloc>>;

/// One worker = one CPU. Drives its own tasks against the shared allocator, timing
/// every op by class; routes a fraction of frees to other CPUs' inboxes and drains
/// its own. `rep_seed` mixes into the PRNG so reps are distinct realisations.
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
    peak: &AtomicUsize,
    sample_counts: &[AtomicUsize; N_CLASS],
    options: RunOptions,
    budget: Option<Duration>,
    aborted: &AtomicBool,
) -> Samples {
    CPU.set(tid);
    if k.pin {
        pin_to_core(tid);
    }
    let mut rng =
        0x1357_9bdf_2468_ace0u64 ^ (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ rep_seed;
    let mut sample_rng =
        rep_seed ^ (tid as u64 + 1).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ 0x9E37_79B9_7F4A_7C15;
    let reservoir_cap = options.sample_target.max(1);
    let mut s = Samples::default();
    let occ_batch = (pool_frames / (128 * n_threads.max(1))).max(1) as isize;
    let mut occ_acc = OccAcc::new(global_occ, peak, occ_batch);
    let mut folded = [0u64; N_CLASS];
    let fold_counts = |seen: &[u64; N_CLASS], folded: &mut [u64; N_CLASS]| {
        for c in 0..N_CLASS {
            let delta = seen[c] - folded[c];
            if delta != 0 {
                sample_counts[c].fetch_add(delta as usize, Relaxed);
                folded[c] = seen[c];
            }
        }
    };
    let mut tasks: Vec<Vec<Alloc>> = vec![Vec::new()];
    let mut task_cap = draw_working_set(&mut rng);

    // Directional flow: tids `[0, n_prod)` are producers, `[n_prod, n_threads)`
    // consumers.
    let n_prod = (n_threads.saturating_mul(k.producer_per_mille) / 1000).min(n_threads);
    let n_cons = n_threads - n_prod;
    let is_producer = tid < n_prod;

    // All workers start prefilling together. Each receives a deterministic
    // share of the initial global target.
    barrier.wait(); // #1 release prefill
    let start_pct = if k.util_cycles == 0 {
        k.util_peak_pct
    } else {
        k.util_floor_pct
    };
    let global_start = pool_frames * start_pct / 100;
    let local_start = global_start / n_threads + usize::from(tid < global_start % n_threads);
    let prefill_limit = local_start.saturating_mul(4).max(10_000);
    for _ in 0..prefill_limit {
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
            occ_acc.note_peak();
            if tasks.last().unwrap().len() >= task_cap {
                tasks.push(Vec::new());
                task_cap = draw_working_set(&mut rng);
            }
        }
    }

    // Free `al`: a cross-CPU route hands it to another inbox (the *dealloc* is timed
    // on the draining side); otherwise free locally, timed and classed by size.
    //
    // Routing depends on the flow shape. Symmetric: any worker routes `cross_cpu_pct`%
    // to a random *other* CPU. Directional: only producers route, and only to a random
    // *consumer* (so flow is one-way producer->consumer); consumers always free locally.
    let free_alloc =
        |al: Alloc, s: &mut Samples, rng: &mut u64, sample_rng: &mut u64, occ_acc: &mut OccAcc| {
            let dst = if n_threads <= 1 {
                None
            } else if k.directional {
                if is_producer && n_cons > 0 && (xorshift(rng) as usize % 100) < k.cross_cpu_pct {
                    Some(n_prod + xorshift(rng) as usize % n_cons)
                } else {
                    None
                }
            } else if (xorshift(rng) as usize % 100) < k.cross_cpu_pct {
                let mut d = xorshift(rng) as usize % n_threads;
                if d == tid {
                    d = (d + 1) % n_threads;
                }
                Some(d)
            } else {
                None
            };

            match dst {
                Some(dst) => {
                    occ[tid].fetch_sub(al.frames, Relaxed);
                    occ[dst].fetch_add(al.frames, Relaxed);
                    inboxes[dst].lock().unwrap().push(al);
                }
                None => {
                    occ[tid].fetch_sub(al.frames, Relaxed);
                    occ_acc.discharge(al.frames);
                    let elapsed = if options.kind == MeasureKind::Latency {
                        let t0 = Instant::now();
                        unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                        Some(t0.elapsed().as_nanos() as u64)
                    } else {
                        unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                        None
                    };
                    s.record_free();
                    if let Some(ns) = elapsed {
                        s.record_sample(free_class(&al), ns, reservoir_cap, sample_rng);
                    }
                }
            }
        };

    occ_acc.flush(); // publish prefill occupancy before the main thread reads it
    barrier.wait(); // #2 prefill complete
    barrier.wait(); // #3 release measured window
    let measured_start = Instant::now();
    let deadline = budget.map(|b| measured_start + b);
    let required_samples_met = || {
        let required = [
            (Class::Base, true),
            (Class::FreeBase, true),
            (Class::Multi, k.multi_per_mille > 0),
            (Class::FreeMulti, k.multi_per_mille > 0),
            (Class::Huge, k.huge_per_mille > 0),
            (Class::FreeHuge, k.huge_per_mille > 0),
        ];
        required.into_iter().all(|(c, active)| {
            !active || sample_counts[c as usize].load(Relaxed) >= options.sample_target
        })
    };

    let mut op = 0usize;
    loop {
        // Publish this worker's sample tallies to the shared counters every 1024 ops.
        if options.kind == MeasureKind::Latency && op & 0x3FF == 0 {
            fold_counts(&s.seen, &mut folded);
        }
        if op >= k.ops {
            let done = match options.kind {
                MeasureKind::Throughput => measured_start.elapsed() >= options.min_runtime,
                MeasureKind::Latency => required_samples_met() || op >= k.max_ops,
            };
            if done {
                break;
            }
        }
        if aborted.load(Relaxed) {
            break;
        }
        // Check every 1024 ops if the deadline is exceeded.
        if op & 0x3FF == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            aborted.store(true, Relaxed);
            break;
        }
        let current_op = op;
        op += 1;
        s.workload_iterations += 1;

        // Drain one inbound cross-CPU free.
        let inbound = inboxes[tid].lock().unwrap().pop();
        if let Some(al) = inbound {
            occ[tid].fetch_sub(al.frames, Relaxed);
            occ_acc.discharge(al.frames);
            let elapsed = if options.kind == MeasureKind::Latency {
                let t0 = Instant::now();
                unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                Some(t0.elapsed().as_nanos() as u64)
            } else {
                unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                None
            };
            s.record_free();
            if let Some(ns) = elapsed {
                s.record_sample(free_class(&al), ns, reservoir_cap, &mut sample_rng);
            }
        }

        let phase_op = if k.ops == 0 { 0 } else { current_op % k.ops };
        let tgt = target_frames(
            phase_op,
            k.ops,
            pool_frames,
            k.util_floor_pct,
            k.util_peak_pct,
            k.util_cycles,
        );

        if occ_acc.estimate() < tgt {
            let r = xorshift(&mut rng) as usize % 1000;
            if r < k.huge_per_mille {
                occ_acc.charge(HUGE_FRAMES);
                let (res, elapsed) = if options.kind == MeasureKind::Latency {
                    let t0 = Instant::now();
                    let res = a.allocate_physical(LARGE, n(1));
                    (res, Some(t0.elapsed().as_nanos() as u64))
                } else {
                    (a.allocate_physical(LARGE, n(1)), None)
                };
                s.record_alloc(Class::Huge, res.is_ok());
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
                        occ_acc.note_peak();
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
                let (res, elapsed) = if options.kind == MeasureKind::Latency {
                    let t0 = Instant::now();
                    let res = a.allocate_physical(BASE, n(cnt));
                    (res, Some(t0.elapsed().as_nanos() as u64))
                } else {
                    (a.allocate_physical(BASE, n(cnt)), None)
                };
                s.record_alloc(Class::Multi, res.is_ok());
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
                        occ_acc.note_peak();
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
                let (res, elapsed) = if options.kind == MeasureKind::Latency {
                    let t0 = Instant::now();
                    let res = a.allocate_physical(BASE, n(1));
                    (res, Some(t0.elapsed().as_nanos() as u64))
                } else {
                    (a.allocate_physical(BASE, n(1)), None)
                };
                s.record_alloc(Class::Base, res.is_ok());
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
                        occ_acc.note_peak();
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
                    free_alloc(al, &mut s, &mut rng, &mut sample_rng, &mut occ_acc);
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
                    free_alloc(al, &mut s, &mut rng, &mut sample_rng, &mut occ_acc);
                }
            }
        }
    }

    fold_counts(&s.seen, &mut folded);
    occ_acc.flush(); // publish live occupancy before the snapshot reads it
    barrier.wait(); // #4 done issuing — allocations still live for the frag snapshot
    barrier.wait(); // #5 snapshot taken — proceed to cleanup

    // Cleanup (untimed): free everything still held + everything in our inbox.
    for task in tasks.drain(..) {
        for al in task {
            occ[tid].fetch_sub(al.frames, Relaxed);
            occ_acc.discharge(al.frames);
            unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
        }
    }
    let mut inbox = inboxes[tid].lock().unwrap();
    for al in inbox.drain(..) {
        occ[tid].fetch_sub(al.frames, Relaxed);
        occ_acc.discharge(al.frames);
        unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
    }

    s
}

/// Run the workload and additionally invoke `snapshot` once, on the main thread, at
/// the quiescent "done issuing" barrier passing the live base-frame count. Returns
/// merged samples, wall time of the timed window, the peak global occupancy reached,
/// and whether the run was aborted early by `budget`.
#[allow(clippy::too_many_arguments)]
pub fn run_config_with<A, F>(
    a: &A,
    n_threads: usize,
    k: Knobs,
    pool_frames: usize,
    rep_seed: u64,
    options: RunOptions,
    budget: Option<Duration>,
    snapshot: F,
) -> (Samples, f64, usize, usize, bool, bool)
where
    A: PhysicalAllocator + Sync,
    F: FnOnce(&A, usize),
{
    let occ: Vec<CachePad<AtomicUsize>> = (0..n_threads)
        .map(|_| CachePad(AtomicUsize::new(0)))
        .collect();
    let inboxes: Vec<CachePad<Inbox>> = (0..n_threads)
        .map(|_| CachePad(Mutex::new(Vec::new())))
        .collect();
    let barrier = Barrier::new(n_threads + 1);
    let global_occ = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0); // highest global occupancy reached
    let sample_counts: [AtomicUsize; N_CLASS] = core::array::from_fn(|_| AtomicUsize::new(0));
    let aborted = AtomicBool::new(false); // raised if any worker trips `budget`

    let (per_thread, wall, prefill_frames) = thread::scope(|scope| {
        let handles: Vec<_> = (0..n_threads)
            .map(|tid| {
                let inboxes = &inboxes;
                let barrier = &barrier;
                let occ = &occ;
                let global_occ = &global_occ;
                let peak = &peak;
                let sample_counts = &sample_counts;
                let aborted = &aborted;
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
                        peak,
                        sample_counts,
                        options,
                        budget,
                        aborted,
                    )
                })
            })
            .collect();

        barrier.wait(); // #1 release prefill
        barrier.wait(); // #2 prefill complete
        let prefill_frames = global_occ.load(Relaxed);
        let t0 = Instant::now();
        barrier.wait(); // #3 release measured window
        barrier.wait(); // #4 workers done issuing
        let wall = t0.elapsed().as_secs_f64();

        let live_frames = global_occ.load(Relaxed);
        snapshot(a, live_frames);
        barrier.wait(); // #5 release workers to clean up

        let merged: Vec<Samples> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        (merged, wall, prefill_frames)
    });

    let mut s = Samples::default();
    for ps in per_thread {
        s.merge(ps);
    }
    let required = [
        (Class::Base, true),
        (Class::FreeBase, true),
        (Class::Multi, k.multi_per_mille > 0),
        (Class::FreeMulti, k.multi_per_mille > 0),
        (Class::Huge, k.huge_per_mille > 0),
        (Class::FreeHuge, k.huge_per_mille > 0),
    ];
    let sample_target_met = options.kind != MeasureKind::Latency
        || required.into_iter().all(|(c, active)| {
            !active || sample_counts[c as usize].load(Relaxed) >= options.sample_target
        });
    (
        s,
        wall,
        peak.load(Relaxed),
        prefill_frames,
        aborted.load(Relaxed),
        sample_target_met,
    )
}

/// Run the workload against one allocator over a `pool_frames`-frame pool with
/// `n_threads` workers; returns merged samples and wall time. `rep_seed` selects
/// the workload realisation (pass the same value to every candidate in a rep).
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
        sample_target: 0,
    };
    let (s, wall, peak, _prefill, _aborted, _samples_met) = run_config_with(
        a,
        n_threads,
        k,
        pool_frames,
        rep_seed,
        options,
        None,
        |_, _| {},
    );
    (s, wall, peak)
}
