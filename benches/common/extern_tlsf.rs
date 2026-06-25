//! External baseline: an adapter exposing the `rlsf` crate's two-level
//! segregated-fit (TLSF) allocator through this crate's [`PhysicalAllocator`]
//! trait, so the canonical O(1) bounded-time allocator can be dropped into the
//! same workloads as a reference.
//!
//! `rlsf` is a **dev-dependency only** (enabled with its `unstable` feature for
//! [`Tlsf::iter_blocks`], used by [`free_bytes`](ExternTlsf::free_bytes)). This
//! file lives under `benches/common/` and is `#[path = "common/extern_tlsf.rs"]`
//! -included by the benchmark binaries; it never touches `src/`, which stays
//! `no_std` + dependency-free + alloc-free.
//!
//! # Structural asymmetry
//!
//! TLSF is a *general byte-granular heap* allocator, not a *frame* allocator:
//!
//!   * **Intrusive metadata, no separate heap.** In-pool
//!     bitmap (unlike the `BTreeSet` buddy's global-heap free lists): TLSF
//!     stores its block headers *inside* the pool. Its only out-of-pool state is
//!     the fixed `FLLEN × SLLEN` array of free-list heads — exactly
//!     `size_of::<Tlsf<…>>()`, an honest fixed metadata figure.
//!   * **Alignment padding is the price of page granularity.** TLSF lays a
//!     `GRANULARITY/2`-byte header immediately before each payload, so to satisfy
//!     our [`PhysicalAllocator`] contract (addresses aligned to `ps.bytes()`) it
//!     must insert up to `ps.bytes() - GRANULARITY/2` bytes of *leading* padding,
//!     which `rlsf` folds into the used block rather than reclaiming. For a
//!     single-base-frame request that is nearly a whole extra frame of waste; for
//!     a `count`-frame request it is still bounded by ~one base frame, so the
//!     relative cost falls as the block grows. This is the space cost of
//!     repurposing a heap allocator as a frame allocator.
//!   * **`&mut self` only.** Every operation needs `&mut`, so any shared use needs
//!     a lock. Single-threaded arms wrap the bare `Tlsf` in a `RefCell`
//!     ([`ExternTlsf`]) — a borrow-flag check, not a lock — so we measure the TLSF
//!     algorithm, not a spinlock tax. The concurrent arm uses the spin-locked
//!     [`LockedExternTlsf`], where the lock is the honest, unavoidable cost of the
//!     design (the `rlsf` README is explicit: "It does not support concurrent
//!     access").
//!
//! # Address ↔ pointer mapping
//!
//! Because the bench "physical" pool is real heap memory exposed through
//! [`Provenance`](phys_alloc::Provenance) identity (a returned address is the
//! pointer's exposed provenance), the adapter works directly in pointer space:
//! it reconstructs the pool pointer from `base_phys` with
//! `ptr::with_exposed_provenance_mut` (exactly as the bench harness's
//! `IdentityProv` does), hands `rlsf` real pointers, and returns
//! `ptr.expose_provenance()` as the "physical" address — reversing it on dealloc.
//! With the pool base aligned to the max block size (as every buddy arm already
//! requires) and `align = ps.bytes()`, returned addresses satisfy the
//! [`PhysicalAllocator`] alignment contract.

#![allow(dead_code)]

use core::cell::RefCell;
use core::num::NonZeroUsize;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, Ordering};
use frame_alloc::{AllocError, PageSize, PhysicalAllocator};
use rlsf::Tlsf;
use std::alloc::Layout;

/// Second-level subdivisions per first-level class. 16 (a `u16` second-level
/// bitmap) is `rlsf`'s recommended granularity: more classes ⇒ lower internal
/// fragmentation. Fixed across the adapter; the first-level depth `FLLEN` is the
/// per-bench knob.
const SLLEN: usize = 16;

/// The concrete `rlsf` pool type. `FLLEN` first-level classes over a `u32`
/// first-level bitmap (so `FLLEN ≤ 32`); the maximum block size is
/// `(GRANULARITY << FLLEN) - GRANULARITY`, and the maximum single-region pool is
/// `GRANULARITY << FLLEN` — pick `FLLEN` large enough to hold the bench's pool in
/// one block (e.g. 20 ⇒ 32 MiB, ample for a 16 MiB fragmentation pool).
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

/// Single-threaded adapter: bare `Tlsf` behind a `RefCell`.
pub struct ExternTlsf<const FLLEN: usize> {
    inner: RefCell<Pool<FLLEN>>,
    base_phys: usize,
    /// The registered pool slice, kept for [`free_bytes`](Self::free_bytes)'s
    /// block walk. `None` until [`add_frames`](Self::add_frames).
    pool: RefCell<Option<NonNull<[u8]>>>,
}

impl<const FLLEN: usize> ExternTlsf<FLLEN> {
    /// Create an adapter over the physical region starting at `base_phys`. Call
    /// [`add_frames`](Self::add_frames) to register the pool before allocating.
    /// `base` is accepted for signature symmetry with the other adapters; TLSF
    /// has no fixed base frame of its own (it is byte-granular).
    pub fn new(base_phys: usize, _base: PageSize) -> Self {
        Self {
            inner: RefCell::new(Tlsf::new()),
            base_phys,
            pool: RefCell::new(None),
        }
    }

    /// Register `frames` base frames `[0, frames)` (relative to `base_phys`) as
    /// the managed pool. Mirrors the other adapters' single-region init.
    ///
    /// `base` is the base (order-0) frame size in bytes, used only to size the
    /// region from a frame count.
    pub fn add_frames(&mut self, frames: usize, base: PageSize) {
        let bytes = frames * base.bytes();
        let nn = pool_slice(self.base_phys, bytes);
        // SAFETY: `nn` covers `bytes` of exclusively-owned heap pool memory that
        // outlives `self` (the bench keeps the backing `Region` alive), and is
        // never aliased while registered.
        unsafe { self.inner.borrow_mut().insert_free_block_ptr(nn) };
        *self.pool.borrow_mut() = Some(nn);
    }

    /// `rlsf`'s fixed out-of-pool metadata: the `FLLEN × SLLEN` array of
    /// free-list heads plus the two bitmaps — `size_of` the bare `Tlsf`. Unlike
    /// the `BTreeSet` buddy (whose real footprint is heap-resident and grows with
    /// fragmentation), this *is* TLSF's complete persistent metadata, so it is a
    /// fair byte count.
    pub fn struct_bytes() -> usize {
        size_of::<Pool<FLLEN>>()
    }

    /// Bytes currently free, summed over `rlsf`'s free blocks (`iter_blocks`).
    /// This is the ground truth — it captures header overhead, alignment padding
    /// and fragmentation the same way our allocators' `free_bytes()` reflects
    /// their own internal accounting.
    pub fn free_bytes(&self) -> usize {
        let pool = self.pool.borrow().expect("add_frames first");
        let tlsf = self.inner.borrow();
        // SAFETY: `pool` is exactly the slice passed to `insert_free_block_ptr`,
        // and no alloc/dealloc happens during the walk (we hold the borrow).
        unsafe { tlsf.iter_blocks(pool) }
            .filter(|b| !b.is_occupied())
            .map(|b| b.max_payload_size())
            .sum()
    }
}

unsafe impl<const FLLEN: usize> PhysicalAllocator for ExternTlsf<FLLEN> {
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        match self.inner.borrow_mut().allocate(layout_for(ps, count)) {
            Some(p) => Ok(p.as_ptr().expose_provenance()),
            None => Err(AllocError::OutOfMemory),
        }
    }

    unsafe fn deallocate_physical(&self, ps: PageSize, _count: NonZeroUsize, phys: usize) {
        let p = NonNull::new(ptr::with_exposed_provenance_mut::<u8>(phys)).expect("non-null");
        // SAFETY: `phys` was returned by `allocate_physical` with this same
        // `ps`/`count`, so `p` is a live block allocated with alignment
        // `ps.bytes()` — the alignment `deallocate` requires.
        unsafe { self.inner.borrow_mut().deallocate(p, ps.bytes()) };
    }
}

/// Concurrent adapter: `Tlsf` behind a test-and-test-and-set spinlock.
///
/// `Sync`, so it can be shared across threads in `Arc` — at the cost of a global
/// spinlock on every operation, which `rlsf` itself flags as inherent
/// ("does not support concurrent access"). The spinlock matches the spin `Mutex`
/// the [`LockedExternBuddy`](super::extern_buddy::LockedExternBuddy) uses, so the
/// two external concurrent arms pay the same kind of lock tax.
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
        // SAFETY: as in `ExternTlsf::add_frames`.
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
        // SAFETY: as in `ExternTlsf::deallocate_physical`.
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

/// A minimal test-and-test-and-set spinlock — the fair concurrent counterpart to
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
