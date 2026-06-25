//! External baseline: an adapter exposing `buddy_system_allocator`'s
//! `FrameAllocator` (a buddy over frame *indices*, the structural peer to this
//! crate's buddy allocators) through our [`PhysicalAllocator`] trait, so it can
//! be dropped into the same workloads as a state-of-the-art reference.
//!
//! `buddy_system_allocator` is a **dev-dependency only**; this file lives under
//! `benches/common/` and is `#[path = "common/extern_buddy.rs"]`-included by the
//! benchmark binaries (the Criterion `allocators` bench and `fragmentation` /
//! `tail_latency`). It never touches `src/`, which stays `no_std` +
//! dependency-free + alloc-free.
//!
//! # Structural asymmetry (a result, not a footnote)
//!
//! Their `FrameAllocator`:
//!   * keeps its free lists in `BTreeSet`s, so it **requires `alloc`** (a global
//!     heap) and its metadata footprint grows with fragmentation.
//!   * exposes `&mut self` only, so any shared/concurrent use needs a lock
//!     (`LockedFrameAllocator`, a spin `Mutex`).
//!
//! To keep the *algorithm* comparison fair on the single-threaded axes we wrap
//! the bare `FrameAllocator` in a `RefCell` ([`ExternBuddy`]): that adds only a
//! borrow-flag check, not a lock, so we measure their buddy algorithm + `BTreeSet`
//! cost against ours, not a spinlock tax. The spin-locked variant
//! ([`LockedExternBuddy`]) is reserved for the concurrent arm, where the lock is
//! the honest, unavoidable cost of their design.
//!
//! # Index ↔ address mapping
//!
//! Their `alloc(count)` rounds `count` up to a power of two (exactly as our
//! buddies do internally — apples-to-apples) and returns a frame *index*. We map
//! index `i` to `base_phys + i * base_bytes`, and reverse it on dealloc. With the
//! pool base aligned to the max block size (as every buddy arm already requires),
//! a power-of-two block at an aligned index yields an address aligned to the
//! requested page size, so the [`PhysicalAllocator`] alignment contract holds.

#![allow(dead_code)]

use buddy_system_allocator::{FrameAllocator, LockedFrameAllocator};
use core::cell::RefCell;
use core::num::NonZeroUsize;
use frame_alloc::{AllocError, PageSize, PhysicalAllocator};

/// Frame count backing a `(PageSize, count)` request, in base frames.
#[inline]
fn frames_for(ps: PageSize, count: NonZeroUsize, base_bytes: usize) -> usize {
    (ps.bytes() / base_bytes) * count.get()
}

/// Single-threaded adapter: bare `FrameAllocator` behind a `RefCell`.
///
/// `ORDER` mirrors `buddy_system_allocator`'s convention — the largest single
/// allocation is `2^(ORDER-1)` base frames — so pass `ORDER = our ORDERS` to get
/// the same max block size.
pub struct ExternBuddy<const ORDER: usize> {
    inner: RefCell<FrameAllocator<ORDER>>,
    base_phys: usize,
    base_bytes: usize,
    /// Total base frames registered; fixed after `add_frames`.
    total_frames: usize,
    /// Base frames currently handed out, counting the power-of-two rounding their
    /// buddy applies — so `free_bytes()` reflects internal fragmentation the same
    /// way our allocators' `free_bytes()` does.
    allocated_frames: RefCell<usize>,
}

impl<const ORDER: usize> ExternBuddy<ORDER> {
    /// Create an adapter over the physical region starting at `base_phys`, using
    /// `base` as the base (order-0) frame size. Call [`add_frames`] to register
    /// the pool before allocating.
    pub fn new(base_phys: usize, base: PageSize) -> Self {
        Self {
            inner: RefCell::new(FrameAllocator::new()),
            base_phys,
            base_bytes: base.bytes(),
            total_frames: 0,
            allocated_frames: RefCell::new(0),
        }
    }

    /// Register `frames` contiguous base frames `[0, frames)` (relative to
    /// `base_phys`). Mirrors the other allocators' single-region init.
    pub fn add_frames(&mut self, frames: usize) {
        self.inner.borrow_mut().add_frame(0, frames);
        self.total_frames = frames;
    }

    /// Free base frames, including their buddy's power-of-two rounding — the
    /// analogue of our allocators' `free_bytes()`.
    pub fn free_bytes(&self) -> usize {
        (self.total_frames - *self.allocated_frames.borrow()) * self.base_bytes
    }
}

unsafe impl<const ORDER: usize> PhysicalAllocator for ExternBuddy<ORDER> {
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        let frames = frames_for(ps, count, self.base_bytes);
        match self.inner.borrow_mut().alloc(frames) {
            Some(idx) => {
                *self.allocated_frames.borrow_mut() += frames.next_power_of_two();
                Ok(self.base_phys + idx * self.base_bytes)
            }
            None => Err(AllocError::OutOfMemory),
        }
    }

    unsafe fn deallocate_physical(&self, ps: PageSize, count: NonZeroUsize, phys: usize) {
        let frames = frames_for(ps, count, self.base_bytes);
        let idx = (phys - self.base_phys) / self.base_bytes;
        self.inner.borrow_mut().dealloc(idx, frames);
        *self.allocated_frames.borrow_mut() -= frames.next_power_of_two();
    }
}

/// Concurrent adapter: `LockedFrameAllocator` (a spin `Mutex<FrameAllocator>`).
///
/// `Sync`, so it can be shared across threads in `Arc` — at the cost of a global
/// spinlock on every operation. Used only by the concurrent benchmark arm.
pub struct LockedExternBuddy<const ORDER: usize> {
    inner: LockedFrameAllocator<ORDER>,
    base_phys: usize,
    base_bytes: usize,
}

impl<const ORDER: usize> LockedExternBuddy<ORDER> {
    pub fn new(base_phys: usize, base: PageSize) -> Self {
        Self {
            inner: LockedFrameAllocator::new(),
            base_phys,
            base_bytes: base.bytes(),
        }
    }

    /// Register `frames` contiguous base frames `[0, frames)`.
    pub fn add_frames(&self, frames: usize) {
        self.inner.lock().add_frame(0, frames);
    }
}

unsafe impl<const ORDER: usize> PhysicalAllocator for LockedExternBuddy<ORDER> {
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        let frames = frames_for(ps, count, self.base_bytes);
        match self.inner.lock().alloc(frames) {
            Some(idx) => Ok(self.base_phys + idx * self.base_bytes),
            None => Err(AllocError::OutOfMemory),
        }
    }

    unsafe fn deallocate_physical(&self, ps: PageSize, count: NonZeroUsize, phys: usize) {
        let frames = frames_for(ps, count, self.base_bytes);
        let idx = (phys - self.base_phys) / self.base_bytes;
        self.inner.lock().dealloc(idx, frames);
    }
}
