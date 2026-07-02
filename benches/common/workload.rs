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
pub const UTIL_CYCLES: usize = 4;
/// Summed per-CPU budget as a fraction of pool (occupancy peaks near-OOM).
pub const POOL_BUDGET_PCT: usize = 92;
/// Default size-mix knobs (kernel-typical). The sweep overrides via [`Knobs`].
pub const DEFAULT_MULTI_PER_MILLE: usize = 150;
pub const DEFAULT_HUGE_PER_MILLE: usize = 20;

/// Tunable workload knobs.
#[derive(Clone, Copy)]
pub struct Knobs {
    /// Total ops issued per worker (timed + warmup).
    pub ops: usize,
    /// Leading ops whose samples are **discarded** so the timed window measures
    /// steady state rather than the cold-start fill transient. Set to 0 for the
    /// throughput configs (wall time spans the whole run).
    pub warmup_ops: usize,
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
    /// order `o` in this range and a frame count in `(2^(o-1), 2^o]`, i.e. mostly
    /// **non-power-of-two** counts that round up to order `o`.
    pub multi_min_order: usize,
    pub multi_max_order: usize,
    /// Occupancy band and shape. `util_cycles == 0` holds a **fixed** occupancy at
    /// `util_peak_pct` (clean "metric vs fill" curves + the frag snapshot); otherwise
    /// occupancy is a triangle wave `floor -> peak -> floor`, `util_cycles` times.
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
            warmup_ops: 0,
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
/// requested with, so the matching free reconstructs the request.
#[derive(Clone, Copy)]
pub struct Alloc {
    pub addr: usize,
    pub ps: PageSize,
    pub count: usize,
    pub frames: usize, // base frames consumed (occupancy accounting)
}

/// Latency classes. Allocs and **frees** are both split by size class: a huge free
/// coalesces up to 512 frames while a base free coalesces none, so aggregating them
/// would hide the buddy-vs-freelist asymmetry on the free path.
#[derive(Clone, Copy)]
pub enum Class {
    Base = 0,
    Multi = 1,
    Huge = 2,
    FreeBase = 3,
    FreeMulti = 4,
    FreeHuge = 5,
}

pub const N_CLASS: usize = 6;
pub const CLASS_NAMES: [&str; N_CLASS] = [
    "base alloc",
    "multi alloc",
    "huge alloc",
    "base free",
    "multi free",
    "huge free",
];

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
    pub lat: [Vec<u64>; N_CLASS],
    pub hp_ok: u64,
    pub hp_fail: u64,
    pub alloc_fail: u64,
}

impl Samples {
    #[inline]
    fn push(&mut self, c: Class, ns: u64) {
        self.lat[c as usize].push(ns);
    }
    pub fn merge(&mut self, other: Samples) {
        for i in 0..N_CLASS {
            self.lat[i].extend_from_slice(&other.lat[i]);
        }
        self.hp_ok += other.hp_ok;
        self.hp_fail += other.hp_fail;
        self.alloc_fail += other.alloc_fail;
    }
    /// Total **completed** ops in the timed window (successful + failed), for a
    /// throughput figure derived from real work rather than the issued `ops`, since
    /// some loop iterations only drain an inbox or skip when nothing is held.
    pub fn n_ops(&self) -> u64 {
        let timed: u64 = self.lat.iter().map(|v| v.len() as u64).sum();
        timed + self.hp_fail + self.alloc_fail
    }
}

/// Snapshot of allocator occupancy taken at the quiescent "done issuing" barrier,
/// with all allocations still live and no thread mutating. The caller fills this
/// from `AllocatorStats` (which is non-linearizable, hence the quiescence
/// requirement).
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
    /// is. Needs per-order free counts, so `Some` only for the buddy backends that
    /// expose them (`None` otherwise).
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
/// memory sits below `huge_order`; 0.0 too when nothing is free.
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

pub type Inbox = Mutex<Vec<Alloc>>;

/// One worker = one CPU. Drives its own tasks against the shared allocator, timing
/// every op by class; routes a fraction of frees to other CPUs' inboxes and drains
/// its own. `rep_seed` mixes into the PRNG so reps are distinct realisations.
#[allow(clippy::too_many_arguments)]
fn worker<A: PhysicalAllocator + Sync>(
    a: &A,
    tid: usize,
    n_threads: usize,
    cap_total: usize,
    k: Knobs,
    rep_seed: u64,
    inboxes: &[CachePad<Inbox>],
    barrier: &Barrier,
    occ: &[CachePad<AtomicUsize>],
    peak: &AtomicUsize,
    deadline: Option<Instant>,
    aborted: &AtomicBool,
) -> Samples {
    CPU.set(tid);
    if k.pin {
        let cores = thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(1);
        pin_to_core(tid % cores);
    }
    let mut rng =
        0x1357_9bdf_2468_ace0u64 ^ (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ rep_seed;
    let mut s = Samples::default();
    let cap = cap_total / n_threads;
    let mut tasks: Vec<Vec<Alloc>> = vec![Vec::new()];
    let mut task_cap = draw_working_set(&mut rng);

    // Directional flow: tids `[0, n_prod)` are producers, `[n_prod, n_threads)`
    // consumers.
    let n_prod = (n_threads.saturating_mul(k.producer_per_mille) / 1000).min(n_threads);
    let n_cons = n_threads - n_prod;
    let is_producer = tid < n_prod;

    // Free `al`: a cross-CPU route hands it to another inbox (the *dealloc* is timed
    // on the draining side); otherwise free locally, timed and classed by size.
    // `timed` gates sample recording so warmup frees are excluded.
    //
    // Routing depends on the flow shape. Symmetric: any worker routes `cross_cpu_pct`%
    // to a random *other* CPU. Directional: only producers route, and only to a random
    // *consumer* (so flow is one-way producer->consumer); consumers always free locally.
    let free_alloc = |al: Alloc, s: &mut Samples, rng: &mut u64, timed: bool| {
        let dst = if n_threads <= 1 {
            None
        } else if k.directional {
            if is_producer && n_cons > 0 && (xorshift(rng) as usize % 100) < k.cross_cpu_pct {
                // Producers occupy the low tids, consumers the high ones, so the
                // chosen consumer is always a different CPU than `tid`.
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
                let t0 = Instant::now();
                unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
                if timed {
                    s.push(free_class(&al), t0.elapsed().as_nanos() as u64);
                }
            }
        }
    };

    barrier.wait(); // #1 release

    for op in 0..k.ops {
        if aborted.load(Relaxed) {
            break;
        }
        // Check every 1024 ops if the deadline is exceeded.
        if op & 0x3FF == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            aborted.store(true, Relaxed);
            break;
        }

        let timed = op >= k.warmup_ops;

        // Sample global occupancy every 256 ops.
        if op & 0xFF == 0 {
            let total: usize = occ.iter().map(|o| o.load(Relaxed)).sum();
            peak.fetch_max(total, Relaxed);
        }

        // Drain one inbound cross-CPU free.
        let inbound = inboxes[tid].lock().unwrap().pop();
        if let Some(al) = inbound {
            occ[tid].fetch_sub(al.frames, Relaxed);
            let t0 = Instant::now();
            unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
            if timed {
                s.push(free_class(&al), t0.elapsed().as_nanos() as u64);
            }
        }

        let tgt = target_frames(
            op,
            k.ops,
            cap,
            k.util_floor_pct,
            k.util_peak_pct,
            k.util_cycles,
        );

        if occ[tid].load(Relaxed) < tgt {
            let r = xorshift(&mut rng) as usize % 1000;
            if r < k.huge_per_mille {
                let t0 = Instant::now();
                let res = a.allocate_physical(LARGE, n(1));
                let el = t0.elapsed().as_nanos() as u64;
                match res {
                    Ok(addr) => {
                        if timed {
                            s.push(Class::Huge, el);
                            s.hp_ok += 1;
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
                        if timed {
                            s.hp_fail += 1;
                        }
                    }
                }
            } else if r < k.huge_per_mille + k.multi_per_mille {
                let span = k.multi_max_order - k.multi_min_order + 1;
                let o = k.multi_min_order + (xorshift(&mut rng) as usize % span);
                let lo = 1usize << o.saturating_sub(1);
                let cnt = lo + 1 + (xorshift(&mut rng) as usize % lo);
                let t0 = Instant::now();
                let res = a.allocate_physical(BASE, n(cnt));
                let el = t0.elapsed().as_nanos() as u64;
                match res {
                    Ok(addr) => {
                        if timed {
                            s.push(Class::Multi, el);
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
                        if timed {
                            s.alloc_fail += 1;
                        }
                    }
                }
            } else {
                let t0 = Instant::now();
                let res = a.allocate_physical(BASE, n(1));
                let el = t0.elapsed().as_nanos() as u64;
                match res {
                    Ok(addr) => {
                        if timed {
                            s.push(Class::Base, el);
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
                        if timed {
                            s.alloc_fail += 1;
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
                    free_alloc(al, &mut s, &mut rng, timed);
                }
                if tasks.len() > 1 {
                    tasks.swap_remove(ti);
                }
                if tasks.is_empty() {
                    tasks.push(Vec::new());
                }
            } else {
                // Churn: free a single frame from a random task.
                let mut ti = xorshift(&mut rng) as usize % tasks.len();
                for _ in 0..tasks.len() {
                    if !tasks[ti].is_empty() {
                        break;
                    }
                    ti = (ti + 1) % tasks.len();
                }
                if let Some(al) = tasks[ti].pop() {
                    free_alloc(al, &mut s, &mut rng, timed);
                }
            }
        }
    }

    barrier.wait(); // #2 done issuing — allocations still live for the frag snapshot
    barrier.wait(); // #3 snapshot taken — proceed to cleanup

    // Cleanup (untimed): free everything still held + everything in our inbox.
    for task in tasks.drain(..) {
        for al in task {
            occ[tid].fetch_sub(al.frames, Relaxed);
            unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
        }
    }
    let mut inbox = inboxes[tid].lock().unwrap();
    for al in inbox.drain(..) {
        occ[tid].fetch_sub(al.frames, Relaxed);
        unsafe { a.deallocate_physical(al.ps, n(al.count), al.addr) };
    }

    s
}

/// Run the workload and additionally invoke `snapshot` once, on the main thread, at
/// the quiescent "done issuing" barrier — all allocations live, no worker mutating —
/// passing the live base-frame count. Returns merged samples, wall time of the timed
/// window, the peak global occupancy reached, and whether the run was aborted early by
/// `budget` (an optional per-run wall-time cap: `None` runs uncapped).
pub fn run_config_with<A, F>(
    a: &A,
    n_threads: usize,
    k: Knobs,
    pool_frames: usize,
    rep_seed: u64,
    budget: Option<Duration>,
    snapshot: F,
) -> (Samples, f64, usize, bool)
where
    A: PhysicalAllocator + Sync,
    F: FnOnce(&A, usize),
{
    let cap_total = pool_frames * POOL_BUDGET_PCT / 100;
    let occ: Vec<CachePad<AtomicUsize>> = (0..n_threads)
        .map(|_| CachePad(AtomicUsize::new(0)))
        .collect();
    let inboxes: Vec<CachePad<Inbox>> = (0..n_threads)
        .map(|_| CachePad(Mutex::new(Vec::new())))
        .collect();
    let barrier = Barrier::new(n_threads + 1);
    let peak = AtomicUsize::new(0); // highest global occupancy reached (fill diagnostic)
    let aborted = AtomicBool::new(false); // raised if any worker trips `budget`
    let deadline = budget.map(|b| Instant::now() + b);

    let (per_thread, wall) = thread::scope(|scope| {
        let handles: Vec<_> = (0..n_threads)
            .map(|tid| {
                let inboxes = &inboxes;
                let barrier = &barrier;
                let occ = &occ;
                let peak = &peak;
                let aborted = &aborted;
                scope.spawn(move || {
                    worker(
                        a, tid, n_threads, cap_total, k, rep_seed, inboxes, barrier, occ, peak,
                        deadline, aborted,
                    )
                })
            })
            .collect();

        barrier.wait(); // #1 release workers
        let t0 = Instant::now();
        barrier.wait(); // #2 workers done issuing
        let wall = t0.elapsed().as_secs_f64();

        let live_frames: usize = occ.iter().map(|o| o.load(Relaxed)).sum();
        snapshot(a, live_frames);
        barrier.wait(); // #3 release workers to clean up

        let merged: Vec<Samples> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        (merged, wall)
    });

    let mut s = Samples::default();
    for ps in per_thread {
        s.merge(ps);
    }
    (s, wall, peak.load(Relaxed), aborted.load(Relaxed))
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
    let (s, wall, peak, _aborted) =
        run_config_with(a, n_threads, k, pool_frames, rep_seed, None, |_, _| {});
    (s, wall, peak)
}
