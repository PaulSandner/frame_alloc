use crate::util::cache::CachePadded;
use crate::util::lifo::Lifo;
use crate::{
    AllocError, CpuId, InterruptControl, NoInterruptControl, PageSize, PhysicalAllocator,
    RegionInit,
};
use core::marker::PhantomData;
use core::num::NonZeroUsize;

const N1: NonZeroUsize = NonZeroUsize::MIN;

/// A per-CPU magazine cache layered over a backing physical allocator.
///
/// Partitions the *fast path* - each CPU keeps a small bounded LIFO of single
/// base frames.
///
/// `SLOTS` is the number of magazines (should be >= CPU count);
/// [`CpuId::current_cpu`] is taken modulo `SLOTS`. `CAP` is the per-CPU
/// cache depth, defaulting to 256. `I` is the [`InterruptControl`] strategy for the
/// global lock, defaulting to [`NoInterruptControl`].
/// Multi-frame requests first use the backend unchanged; on backend OOM the
/// wrapper returns its cached frames so the backend can coalesce them and retries.
pub struct MagazineAllocator<
    A,
    S,
    const SLOTS: usize,
    const CAP: usize = 256,
    I: InterruptControl = NoInterruptControl,
> {
    backend: A,
    /// One per-CPU magazine per slot, each on its own cache line. Under true
    /// per-CPU access a magazine's lock is *always uncontended*; it is kept so
    /// that a migrated or slot-sharing thread is still correct.
    mags: [CachePadded<Lifo<CAP, I>>; SLOTS],
    base_frame: PageSize,
    _selector: PhantomData<fn() -> S>,
}

// SAFETY: each magazine's cells are only touched through a `LifoGuard` (i.e. under
// its lock), and the backend is shared only if it is itself `Sync`. So the wrapper
// is `Sync`/`Send` exactly when the backend is.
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
            mags: [const { CachePadded::new(Lifo::new()) }; SLOTS],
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
            total += mag.lock().len();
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
        let current = S::current_cpu() % SLOTS;
        {
            let mut mag = self.mags[current].lock();
            if let Some(addr) = mag.pop() {
                return Ok(addr);
            }

            // Empty — refill a batch from the backend, then hand out one of them.
            let mut filled = 0usize;
            while filled < Self::batch() {
                match self.backend.allocate_physical(self.base_frame, N1) {
                    Ok(addr) => {
                        mag.push(addr);
                        filled += 1;
                    }
                    Err(AllocError::OutOfMemory) => break,
                    Err(e) => return Err(e),
                }
            }

            if let Some(addr) = mag.pop() {
                return Ok(addr);
            }
        }

        // The backend can be empty while another CPU's magazine still owns a
        // free frame. Steal one directly rather than reporting a wrapper-induced
        // OOM (or needlessly returning an order-0 frame through the backend).
        for offset in 1..SLOTS {
            let slot = (current + offset) % SLOTS;
            if let Some(addr) = self.mags[slot].lock().pop() {
                return Ok(addr);
            }
        }

        Err(AllocError::OutOfMemory)
    }

    /// Return up to `want` frames from one magazine to the backend. The number
    /// examined is bounded by the caller's snapshot; backend calls happen only
    /// after releasing the magazine lock.
    fn drain_magazine(&self, slot: usize, want: usize) -> usize {
        let mut moved = 0;
        let mut batch = [0usize; CAP];
        while moved < want {
            let take = (want - moved).min(CAP);
            let n = {
                let mut mag = self.mags[slot].lock();
                let mut got = 0;
                while got < take {
                    match mag.pop() {
                        Some(addr) => {
                            batch[got] = addr;
                            got += 1;
                        }
                        None => break,
                    }
                }
                got
            };
            if n == 0 {
                break;
            }
            for &addr in &batch[..n] {
                // SAFETY: the frame was owned by this magazine until it was
                // popped into `batch` above.
                unsafe { self.backend.deallocate_physical(self.base_frame, N1, addr) };
            }
            moved += n;
        }
        moved
    }

    /// Return the current bounded snapshot of every magazine to the backend.
    /// Concurrent frees may repopulate a slot after its snapshot is taken.
    fn reclaim_all(&self) -> usize {
        let mut moved = 0;
        for slot in 0..SLOTS {
            let want = self.mags[slot].lock().len();
            moved += self.drain_magazine(slot, want);
        }
        moved
    }

    fn alloc_multiframe(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        match self.backend.allocate_physical(ps, count) {
            Err(AllocError::OutOfMemory) => {}
            other => return other,
        }

        self.reclaim_all();
        self.backend.allocate_physical(ps, count)
    }

    /// # Safety
    ///
    /// `addr` must be a `(base, 1)` frame previously obtained from this allocator.
    unsafe fn free_one(&self, addr: usize) {
        let mut mag = self.mags[S::current_cpu() % SLOTS].lock();
        if mag.is_full() {
            // Drain a batch back to the backend to make room.
            for _ in 0..Self::batch() {
                if let Some(a) = mag.pop() {
                    // SAFETY: `a` was handed out by the backend as a (base, 1)
                    // frame and is not referenced elsewhere once popped.
                    unsafe { self.backend.deallocate_physical(self.base_frame, N1, a) };
                }
            }
        }
        mag.push(addr);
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
            self.alloc_multiframe(ps, count)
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
    unsafe fn try_init(
        &self,
        phys_base: usize,
        span_len: usize,
        usable: &[crate::allocator::PhysRange],
    ) -> Result<(), crate::InitError> {
        // SAFETY: forwarded unchanged to the backend.
        unsafe { self.backend.try_init(phys_base, span_len, usable) }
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
