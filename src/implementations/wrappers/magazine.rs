use crate::cache::CachePadded;
use crate::lock::Lock;
use crate::{
    AllocError, CpuId, InterruptControl, NoInterruptControl, PageSize, PhysicalAllocator,
    RegionInit,
};
use core::cell::UnsafeCell;
use core::marker::PhantomData;
use core::num::NonZeroUsize;

const N1: NonZeroUsize = NonZeroUsize::MIN;

/// A bounded LIFO cache of base-frame addresses for one CPU.
///
/// Every magazine gets its own cache line (the `mags` array wraps these in
/// [`CachePadded`]).
/// The buffer is guarded by `lock`. Under true per-CPU access that lock is
/// *always uncontended*. The lock is kept so that a migrated or slot-sharing thread
/// is still correct.
struct Magazine<const CAP: usize, I: InterruptControl = NoInterruptControl> {
    lock: Lock<I>,
    len: UnsafeCell<usize>,
    buf: UnsafeCell<[usize; CAP]>,
}

impl<const CAP: usize, I: InterruptControl> Magazine<CAP, I> {
    const fn new() -> Self {
        Self {
            lock: Lock::new(),
            len: UnsafeCell::new(0),
            buf: UnsafeCell::new([0; CAP]),
        }
    }
}

/// A per-CPU magazine cache layered over a backing physical allocator.
///
/// Partitions the *fast path* - each CPU keeps a small bounded LIFO of single
/// base frames.
///
/// `SLOTS` is the number of magazines (should be >= CPU count);
/// [`CpuId::current_cpu`] is taken modulo `SLOTS`. `CAP` is the per-CPU
/// cache depth.
pub struct MagazineAllocator<
    A,
    S,
    const SLOTS: usize,
    const CAP: usize,
    I: InterruptControl = NoInterruptControl,
> {
    backend: A,
    mags: [CachePadded<Magazine<CAP, I>>; SLOTS],
    base_frame: PageSize,
    _selector: PhantomData<fn() -> S>,
}

// SAFETY: The magazines' `UnsafeCell`s are always accessed under `Magazine::lock`, and the
// backend is shared only if it is itself `Sync`. So the wrapper is `Sync`/`Send`
// exactly when the backend is.
unsafe impl<A: Sync, S, const SLOTS: usize, const CAP: usize, I: InterruptControl> Sync
    for MagazineAllocator<A, S, SLOTS, CAP, I>
{
}
unsafe impl<A: Send, S, const SLOTS: usize, const CAP: usize, I: InterruptControl> Send
    for MagazineAllocator<A, S, SLOTS, CAP, I>
{
}

impl<A, S, const SLOTS: usize, const CAP: usize, I: InterruptControl>
    MagazineAllocator<A, S, SLOTS, CAP, I>
{
    /// Create a magazine cache over `backend`. Call
    /// [`init_region`](RegionInit::init_region) before use.
    ///
    /// `base_frame` must match the backend's base frame size.
    pub const fn new(base_frame: PageSize, backend: A) -> Self {
        assert!(SLOTS > 0, "SLOTS must be > 0");
        assert!(CAP >= 2, "CAP must be >= 2");
        Self {
            backend,
            mags: [const { CachePadded::new(Magazine::new()) }; SLOTS],
            base_frame,
            _selector: PhantomData,
        }
    }

    /// The backing allocator, for diagnostics.
    #[cfg(any(feature = "stats", test))]
    pub(crate) fn backend(&self) -> &A {
        &self.backend
    }

    /// Number of base frames currently cached across all magazines. These are
    /// frames the backend considers allocated but that are immediately available
    /// on the fast path. Non-linearizable under concurrent use.
    #[cfg(any(feature = "stats", test))]
    pub fn cached_frames(&self) -> usize {
        let mut total = 0;
        for mag in &self.mags {
            mag.lock.acquire();
            // SAFETY: len is read under the magazine lock.
            total += unsafe { *mag.len.get() };
            mag.lock.release();
        }
        total
    }
}

impl<A: PhysicalAllocator, S: CpuId, const SLOTS: usize, const CAP: usize, I: InterruptControl>
    MagazineAllocator<A, S, SLOTS, CAP, I>
{
    /// Frames moved per refill / drain. Half the capacity gives boundary
    /// hysteresis; `new` asserts `CAP >= 2`, so this is always >= 1.
    #[inline(always)]
    const fn batch() -> usize {
        CAP / 2
    }

    fn alloc_one(&self) -> Result<usize, AllocError> {
        let mag = &self.mags[S::current_cpu() % SLOTS];
        mag.lock.acquire();
        // SAFETY: exclusive access to this magazine's cells is held via `lock`.
        let len = unsafe { &mut *mag.len.get() };
        let buf = unsafe { &mut *mag.buf.get() };

        if *len > 0 {
            *len -= 1;
            let addr = buf[*len];
            mag.lock.release();
            return Ok(addr);
        }

        // Empty — refill a batch from the backend, then hand out one of them.
        let mut filled = 0usize;
        while filled < Self::batch() {
            match self.backend.allocate_physical(self.base_frame, N1) {
                Ok(addr) => {
                    buf[filled] = addr;
                    filled += 1;
                }
                Err(AllocError::OutOfMemory) => break,
                Err(e) => {
                    mag.lock.release();
                    return Err(e);
                }
            }
        }

        if filled == 0 {
            mag.lock.release();
            return Err(AllocError::OutOfMemory);
        }

        filled -= 1;
        let addr = buf[filled];
        *len = filled;
        mag.lock.release();
        Ok(addr)
    }

    /// # Safety
    ///
    /// `addr` must be a `(base, 1)` frame previously obtained from this allocator.
    unsafe fn free_one(&self, addr: usize) {
        let mag = &self.mags[S::current_cpu() % SLOTS];
        mag.lock.acquire();
        // SAFETY: exclusive access to this magazine's cells is held via `lock`.
        let len = unsafe { &mut *mag.len.get() };
        let buf = unsafe { &mut *mag.buf.get() };

        if *len >= CAP {
            for _ in 0..Self::batch() {
                *len -= 1;
                let a = buf[*len];
                // SAFETY: `a` was handed out by the backend as a (base, 1) frame
                // and is not referenced elsewhere once popped.
                unsafe { self.backend.deallocate_physical(self.base_frame, N1, a) };
            }
        }

        buf[*len] = addr;
        *len += 1;
        mag.lock.release();
    }
}

unsafe impl<
    A: PhysicalAllocator,
    S: CpuId,
    const SLOTS: usize,
    const CAP: usize,
    I: InterruptControl,
> PhysicalAllocator for MagazineAllocator<A, S, SLOTS, CAP, I>
{
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        if ps == self.base_frame && count == N1 {
            self.alloc_one()
        } else {
            self.backend.allocate_physical(ps, count)
        }
    }

    unsafe fn deallocate_physical(&self, ps: PageSize, count: NonZeroUsize, phys: usize) {
        if ps == self.base_frame && count == N1 {
            // SAFETY: caller upholds the per-frame contract; (base, 1) frames are
            // fungible and cached.
            unsafe { self.free_one(phys) };
        } else {
            // SAFETY: forwarded unchanged to the backend.
            unsafe { self.backend.deallocate_physical(ps, count, phys) };
        }
    }
}

unsafe impl<A: RegionInit, S, const SLOTS: usize, const CAP: usize, I: InterruptControl> RegionInit
    for MagazineAllocator<A, S, SLOTS, CAP, I>
{
    unsafe fn init(
        &self,
        phys_base: usize,
        virt_base: *mut u8,
        span_len: usize,
        usable: &[crate::allocator::PhysRange],
    ) {
        // SAFETY: forwarded unchanged to the backend.
        unsafe { self.backend.init(phys_base, virt_base, span_len, usable) };
    }

    unsafe fn add_usable(&self, base: usize, len: usize) {
        // SAFETY: forwarded unchanged to the backend.
        unsafe { self.backend.add_usable(base, len) };
    }
}

#[cfg(any(feature = "stats", test))]
impl<A: crate::AllocatorStats, S, const SLOTS: usize, const CAP: usize, I: InterruptControl>
    crate::AllocatorStats for MagazineAllocator<A, S, SLOTS, CAP, I>
{
    fn total_bytes(&self) -> usize {
        self.backend().total_bytes()
    }

    fn free_bytes(&self) -> usize {
        self.backend().free_bytes() + self.cached_frames() * self.base_frame.bytes()
    }

    fn largest_free_bytes(&self) -> usize {
        self.backend().largest_free_bytes()
    }
}
