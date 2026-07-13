//! External baseline: an adapter exposing `buddy_system_allocator`'s
//! `FrameAllocator` through our [`PhysicalAllocator`] trait.
//!
//! # Structural asymmetry
//!
//! Their `FrameAllocator`:
//!   * keeps its free lists in `BTreeSet`s, so it **requires `alloc`** (a global
//!     heap) and its metadata footprint grows with fragmentation.
//!   * exposes `&mut self` only, so any shared/concurrent use needs a lock
//!     (`LockedFrameAllocator`, a spin `Mutex`).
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

use buddy_system_allocator::LockedFrameAllocator;
use core::num::NonZeroUsize;
use frame_alloc::{AllocError, PageSize, PhysicalAllocator};

/// Frame count backing a `(PageSize, count)` request, in base frames.
#[inline]
fn frames_for(ps: PageSize, count: NonZeroUsize, base_bytes: usize) -> usize {
    (ps.bytes() / base_bytes) * count.get()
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
