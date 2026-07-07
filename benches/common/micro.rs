//! Shared infrastructure for the controlled-state microbenches
//! (`micro_buddy`, `micro_freelist`, `micro_tiers`, `summary_gate`).
//!
//! ## Measurement modes
//!
//! Every microbench point is one of three modes, chosen by whether the timed
//! op restores its own state:
//!
//! * **Batched** ([`bench_batched`]) - the op is exactly state-restoring
//!   (buddy split+merge round trip, magazine hit, freelist round trip). One
//!   `Instant` span times the whole batch of `iters` ops, so there is **no
//!   per-op timing floor**: this resolves the small-state points the per-op
//!   pattern cannot.
//! * **Per-op** ([`bench_per_op`]) - the op mutates state irreversibly
//!   (list-buddy merge scan, freelist insert) and/or needs a cache flush. An
//!   untimed `prep` (state rebuild and/or flush) runs before every timed op;
//!   each op is bracketed by `Instant::now()` (~20–40 ns floor, announced once
//!   per process as `instant_floor_ns=<n>` on stderr via [`announce`]).
//!
//! Cold points always use per-op mode: the flush must stay outside the timing.
//!
//! ## Cold-flush convention
//!
//! Cold flushes evict exactly the metadata the op *traverses*: the bitmap span
//! for bitmap-based allocators ([`flush_span`]), the intrusive node lines for
//! list-based ones ([`flush_addrs`]). Small fixed metadata (the allocator
//! struct itself, list heads) stays warm. `clflush` is x86-64 only; elsewhere 
//! cold degrades to warm.

#![allow(dead_code)]

use crate::harness::{self, n};
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId};
use frame_alloc::{PageSize, PhysicalAllocator};
use std::sync::Once;
use std::time::{Duration, Instant};

pub const BASE: PageSize = PageSize::from_log2(12); // 4 KiB base frame
pub const BASE_BYTES: usize = 1 << 12;
pub const WORD_BITS: usize = usize::BITS as usize;

/// Metadata temperature of a measured point. `Cold` flushes the op-traversed
/// metadata before each (per-op-timed) op; `Warm` allows batched timing.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Temp {
    Warm,
    Cold,
}

impl Temp {
    pub const ALL: [Temp; 2] = [Temp::Warm, Temp::Cold];
    /// Criterion group-name suffix: `""` (warm) / `"_cold"`.
    pub fn suffix(self) -> &'static str {
        match self {
            Temp::Warm => "",
            Temp::Cold => "_cold",
        }
    }
}

/// Where the interesting free entity sits relative to the metadata scan the op
/// performs - how deep the scan runs. 
#[derive(Clone, Copy)]
pub enum Placement {
    /// Scan terminates (nearly) immediately - the best case.
    Start,
    /// Half-depth scan.
    Mid,
    /// Full-depth scan - the worst case / tail bound.
    End,
}

impl Placement {
    pub const ALL: [Placement; 3] = [Placement::Start, Placement::Mid, Placement::End];
    pub fn tag(self) -> &'static str {
        match self {
            Placement::Start => "start",
            Placement::Mid => "mid",
            Placement::End => "end",
        }
    }
    /// Index into `0..len` at the placement's depth.
    pub fn index(self, len: usize) -> usize {
        match self {
            Placement::Start => 0,
            Placement::Mid => len / 2,
            Placement::End => len.saturating_sub(1),
        }
    }
}

/// Pin the bench thread and announce the per-op `Instant` floor, once per
/// process. Call at the top of every Criterion group function. The floor only
/// matters for per-op (cold / rebuilt) groups; batched groups escape it.
pub fn announce() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        harness::pin_to_core(0);
        crate::stats::report_floor_ns();
    });
}

/// Mode 1 - batched timing of a **state-restoring** op: one `Instant` span
/// around all `iters` ops, so the per-op floor is amortised away. The reported
/// per-op number is a batch mean: best-case µarch (trained predictor, hot
/// state), honest for *crossover* reads, not for absolute tails.
pub fn bench_batched<F: FnMut()>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    id: usize,
    mut op: F,
) {
    g.bench_with_input(BenchmarkId::new(label, id), &id, |b, _| {
        b.iter_custom(|iters| {
            let t = Instant::now();
            for _ in 0..iters {
                op();
            }
            t.elapsed()
        });
    });
}

/// Mode 2 - per-op timing with an untimed `prep` (state rebuild and/or cache
/// flush) before every op. Pays the `Instant` floor announced by [`announce`];
/// use it only where the op mutates state or must run cold.
pub fn bench_per_op<P: FnMut(), F: FnMut()>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    id: usize,
    mut prep: P,
    mut op: F,
) {
    g.bench_with_input(BenchmarkId::new(label, id), &id, |b, _| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                prep();
                let t = Instant::now();
                op();
                total += t.elapsed();
            }
            total
        });
    });
}

/// Evict `[ptr, ptr+bytes)` from cache (x86-64). Fenced so the flushes retire
/// before the timed op begins. On other arches a no-op: "cold" reads as warm.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn flush_span(ptr: *mut u8, bytes: usize) {
    use core::arch::x86_64::{_mm_clflush, _mm_mfence};
    let mut off = 0;
    while off < bytes {
        // SAFETY: caller guarantees `[ptr, ptr+bytes)` is a committed span.
        unsafe { _mm_clflush(ptr.add(off)) };
        off += 64;
    }
    // SAFETY: fence so the flushes retire before the timed op begins.
    unsafe { _mm_mfence() };
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn flush_span(_ptr: *mut u8, _bytes: usize) {}

/// Evict the first cache line at each physical address (x86-64) - the line an
/// intrusive node occupies at its frame's base. Fenced once at the end.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn flush_addrs(addrs: &[usize]) {
    use core::arch::x86_64::{_mm_clflush, _mm_mfence};
    for &a in addrs {
        // SAFETY: `a` is an identity-mapped, committed pool frame whose
        // provenance was exposed by `Region::addr`.
        unsafe { _mm_clflush(core::ptr::with_exposed_provenance::<u8>(a)) };
    }
    // SAFETY: fence so the flushes retire before the timed op begins.
    unsafe { _mm_mfence() };
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn flush_addrs(_addrs: &[usize]) {}

/// Bitmap byte length of an in-pool-bitmap buddy over `total_frames`, per
/// order-`k` L1 words plus (when `summary_min = Some(gate)`) the summary words
/// the `SummaryBuddyAllocator` adds above the gate. Mirrors the allocators'
/// own layout so a cold flush evicts exactly the bitmap.
pub fn bitmap_bytes(total_frames: usize, orders: usize, summary_min: Option<usize>) -> usize {
    let mut words = 0usize;
    for k in 0..orders {
        let l1 = total_frames.div_ceil(1 << k).div_ceil(WORD_BITS);
        words += l1;
        if let Some(gate) = summary_min
            && l1 > gate
        {
            words += l1.div_ceil(WORD_BITS);
        }
    }
    words * size_of::<usize>()
}

/// Drain every order-0 frame, returning the addresses ascending. Leaves the
/// allocator with nothing free (everything "held" by the bench).
pub fn drain_all<A: PhysicalAllocator>(a: &A) -> Vec<usize> {
    let mut v = Vec::new();
    while let Ok(p) = a.allocate_physical(BASE, n(1)) {
        v.push(p);
    }
    v.sort_unstable();
    v
}

/// Drain every order-0 frame, then free a single one back at `place`, leaving
/// exactly one free order-0 block at a controlled scan depth. Its buddy stays
/// allocated (every other frame is held), so an alloc+free round trip restores
/// this exact state without merging. `mid_target` is the pool midpoint address.
/// Returns the kept (free) frame's address, e.g. for a cold node-line flush.
pub fn leave_one_free_at<A: PhysicalAllocator>(
    a: &A,
    place: Placement,
    mid_target: usize,
) -> usize {
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    let mut mid = 0usize;
    let mut mid_dist = usize::MAX;
    let mut any = false;
    while let Ok(p) = a.allocate_physical(BASE, n(1)) {
        lo = lo.min(p);
        hi = hi.max(p);
        let d = p.abs_diff(mid_target);
        if d < mid_dist {
            mid_dist = d;
            mid = p;
        }
        any = true;
    }
    assert!(any, "pool had no allocatable frame");
    let keep = match place {
        Placement::Start => lo,
        Placement::Mid => mid,
        Placement::End => hi,
    };
    // SAFETY: `keep` was just returned by this allocator and is not used again.
    unsafe { a.deallocate_physical(BASE, n(1), keep) };
    keep
}

/// One alloc+dealloc round trip over the single-free-block state left by
/// [`leave_one_free_at`]: net-zero, identical state each call.
#[inline]
pub fn round_trip<A: PhysicalAllocator>(a: &A) {
    let n1 = n(1);
    let p = a.allocate_physical(BASE, n1).expect("single free block");
    // SAFETY: `p` was just returned; same `(ps, count)`.
    unsafe { a.deallocate_physical(BASE, n1, p) };
}
