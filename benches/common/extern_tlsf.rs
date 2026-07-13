//! External baseline: an adapter exposing the `rlsf` crate's two-level
//! segregated-fit (TLSF) allocator through this crate's [`PhysicalAllocator`]
//! trait.
//!
//! # Structural asymmetry
//!
//! TLSF is a *general byte-granular heap* allocator, not a *frame* allocator:
//!
//!   * **Intrusive metadata, no separate heap.** In-pool bitmap: TLSF
//!     stores its block headers *inside* the pool. Its only out-of-pool state is
//!     the fixed `FLLEN × SLLEN` array of free-list heads (exactly `size_of::<Tlsf<…>>()`).
//!   * **Alignment padding is the price of page granularity.** TLSF lays a
//!     `GRANULARITY/2`-byte header immediately before each payload, so to satisfy
//!     the [`PhysicalAllocator`] contract (addresses aligned to `ps.bytes()`) it
//!     must insert up to `ps.bytes() - GRANULARITY/2` bytes of *leading* padding,
//!     which `rlsf` folds into the used block rather than reclaiming. For a
//!     single-base-frame request that is nearly a whole extra frame of waste; for
//!     a `count`-frame request it is still bounded by ~one base frame, so the
//!     relative cost falls as the block grows. This is the space cost of
//!     repurposing a heap allocator as a frame allocator.
//!   * **`&mut self` only.** Every operation needs `&mut`, so any shared use needs
//!     a lock. The concurrent arm uses the spin-locked [`LockedExternTlsf`].
//!
//! # Address ↔ pointer mapping
//!
//! Because the bench "physical" pool is real heap memory exposed through
//! [`Provenance`](phys_alloc::Provenance) identity (a returned address is the
//! pointer's exposed provenance), the adapter works directly in pointer space:
//! it reconstructs the pool pointer from `base_phys` with
//! `ptr::with_exposed_provenance_mut` (exactly as the bench harness's
//! `IdentityProv` does), hands `rlsf` real pointers, and returns
//! `ptr.expose_provenance()` as the "physical" address - reversing it on dealloc.
//! With the pool base aligned to the max block size (as every buddy arm already
//! requires) and `align = ps.bytes()`, returned addresses satisfy the
//! [`PhysicalAllocator`] alignment contract.

#![allow(dead_code)]

use core::num::NonZeroUsize;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, Ordering};
use frame_alloc::{AllocError, PageSize, PhysicalAllocator};
use rlsf::Tlsf;
use std::alloc::Layout;

/// Second-level subdivisions per first-level class. Fixed across the adapter;
/// the first-level depth `FLLEN` is the per-bench knob.
const SLLEN: usize = 16;

/// The concrete `rlsf` pool type. `FLLEN` first-level classes over a `u32`
/// first-level bitmap (so `FLLEN ≤ 32`); the maximum block size is
/// `(GRANULARITY << FLLEN) - GRANULARITY`, and the maximum single-region pool is
/// `GRANULARITY << FLLEN` - pick `FLLEN` large enough to hold the bench's pool in
/// one block.
type Pool<const FLLEN: usize> = Tlsf<'static, u32, u16, FLLEN, SLLEN>;

/// Bytes backing a `(PageSize, count)` request.
#[inline]
fn bytes_for(ps: PageSize, count: NonZeroUsize) -> usize {
    ps.bytes() * count.get()
}

/// Layout for a `(PageSize, count)` request: `ps.bytes()`-aligned, as the
/// [`PhysicalAllocator`] contract demands.
#[inline]
fn layout_for(ps: PageSize, count: NonZeroUsize) -> Layout {
    Layout::from_size_align(bytes_for(ps, count), ps.bytes()).expect("valid frame layout")
}

/// Concurrent adapter: `Tlsf` behind a test-and-test-and-set spinlock.
///
/// `Sync`, so it can be shared across threads in `Arc` - at the cost of a global
/// spinlock on every operation, which `rlsf` itself flags as inherent
/// ("does not support concurrent access"). The spinlock matches the spin `Mutex`
/// the [`LockedExternBuddy`](super::extern_buddy::LockedExternBuddy) uses.
pub struct LockedExternTlsf<const FLLEN: usize> {
    lock: SpinLock<Pool<FLLEN>>,
    base_phys: usize,
}

impl<const FLLEN: usize> LockedExternTlsf<FLLEN> {
    pub fn new(base_phys: usize, _base: PageSize) -> Self {
        Self {
            lock: SpinLock::new(Tlsf::new()),
            base_phys,
        }
    }

    /// Register `frames` base frames `[0, frames)`; `base` is the frame size.
    pub fn add_frames(&self, frames: usize, base: PageSize) {
        let nn = pool_slice(self.base_phys, frames * base.bytes());
        // SAFETY: `nn` covers `frames * base.bytes()` of exclusively-owned heap pool
        // memory that outlives `self` (the bench keeps the backing `Region` alive),
        // and is never aliased while registered.
        self.lock.with(|t| unsafe { t.insert_free_block_ptr(nn) });
    }
}

unsafe impl<const FLLEN: usize> PhysicalAllocator for LockedExternTlsf<FLLEN> {
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        let layout = layout_for(ps, count);
        match self.lock.with(|t| t.allocate(layout)) {
            Some(p) => Ok(p.as_ptr().expose_provenance()),
            None => Err(AllocError::OutOfMemory),
        }
    }

    unsafe fn deallocate_physical(&self, ps: PageSize, _count: NonZeroUsize, phys: usize) {
        let p = NonNull::new(ptr::with_exposed_provenance_mut::<u8>(phys)).expect("non-null");
        // SAFETY: `phys` was returned by `allocate_physical` with this same
        // `ps`/`count`, so `p` is a live block allocated with alignment `ps.bytes()`
        // - the alignment `deallocate` requires.
        self.lock.with(|t| unsafe { t.deallocate(p, ps.bytes()) });
    }
}

/// Build the pool slice pointer from an exposed-provenance "physical" address,
/// reconstructing compiler provenance exactly as the bench harness's
/// `IdentityProv::create` does.
#[inline]
fn pool_slice(base_phys: usize, bytes: usize) -> NonNull<[u8]> {
    let p = NonNull::new(ptr::with_exposed_provenance_mut::<u8>(base_phys)).expect("non-null pool");
    NonNull::slice_from_raw_parts(p, bytes)
}

/// A minimal test-and-test-and-set spinlock - the fair concurrent counterpart to
/// `buddy_system_allocator`'s spin `Mutex`, kept local so the adapter pulls in no
/// extra crate. `T: Send` makes the lock `Sync`.
struct SpinLock<T> {
    locked: AtomicBool,
    val: core::cell::UnsafeCell<T>,
}

unsafe impl<T: Send> Sync for SpinLock<T> {}

impl<T> SpinLock<T> {
    fn new(v: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            val: core::cell::UnsafeCell::new(v),
        }
    }

    /// Run `f` under the lock. Spins (test, then test-and-set) until acquired.
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.locked.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
        // SAFETY: we hold the lock, so we have exclusive access to `val`.
        let r = f(unsafe { &mut *self.val.get() });
        self.locked.store(false, Ordering::Release);
        r
    }
}
