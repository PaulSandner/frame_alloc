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

/// Selects how a [`DepotAllocator`] returns depot-cached frames to the backend
/// ahead of a contiguous request larger than one magazine.
pub trait FlushPolicy {
    /// `true` to drain incrementally on demand; `false` to drain the whole depot
    /// up front.
    const LAZY: bool;
}

/// Eager full-drain flush policy: the contiguous path returns the entire depot to
/// the backend before allocating. Opt-in via the `P` parameter.
pub struct FullFlush;

/// Demand-driven incremental flush policy: the contiguous path returns only as many
/// depot frames as the request needs, preserving the rest of the cache. The default
/// for [`DepotAllocator`].
pub struct LazyFlush;

impl FlushPolicy for FullFlush {
    const LAZY: bool = false;
}
impl FlushPolicy for LazyFlush {
    const LAZY: bool = true;
}

/// A bounded LIFO cache of base-frame addresses for one CPU.
///
/// Every LIFO gets its own cache line (each is stored behind a [`CachePadded`]).
/// The buffer is guarded by `lock`.
struct Lifo<const N: usize, I: InterruptControl = NoInterruptControl> {
    lock: Lock<I>,
    len: UnsafeCell<usize>,
    buf: UnsafeCell<[usize; N]>,
}

impl<const N: usize, I: InterruptControl> Lifo<N, I> {
    const fn new() -> Self {
        Self {
            lock: Lock::new(),
            len: UnsafeCell::new(0),
            buf: UnsafeCell::new([0; N]),
        }
    }
}

/// A per-CPU magazine cache with a shared **depot** tier, over a backing physical
/// allocator. This extends [`MagazineAllocator`](crate::MagazineAllocator) with a second,
/// shared cache tier between the per-CPU magazines and the backend.
///
/// `SLOTS` is the number of per-CPU magazines, `CAP` each magazine's depth, and
/// `DEPOT_CAP` the shared depot's capacity in frames. [`CpuId::current_cpu`] is taken
/// modulo `SLOTS`.
/// `I` is the [`InterruptControl`] strategy for the magazine and depot locks; it
/// defaults to [`NoInterruptControl`].
/// `P` is the flush policy for the contiguous path — [`FullFlush`] or
/// [`LazyFlush`] (the default).
pub struct DepotAllocator<
    A,
    S,
    const SLOTS: usize,
    const CAP: usize,
    const DEPOT_CAP: usize,
    I: InterruptControl = NoInterruptControl,
    P: FlushPolicy = LazyFlush,
> {
    backend: A,
    mags: [CachePadded<Lifo<CAP, I>>; SLOTS],
    depot: CachePadded<Lifo<DEPOT_CAP, I>>,
    base_frame: PageSize,
    /// Total base frames returned to the backend by the contiguous-path drain,
    /// across the allocator's life. Diagnostic only.
    #[cfg(any(feature = "stats", test))]
    frames_flushed: core::sync::atomic::AtomicUsize,
    _selector: PhantomData<fn() -> S>,
    _policy: PhantomData<fn() -> P>,
}

// SAFETY: The Depots' `UnsafeCell`s are always accessed under `Depot::lock`, and the
// backend is shared only if it is itself `Sync`. So the wrapper is `Sync`/`Send`
// exactly when the backend is.
unsafe impl<
    A: Sync,
    S,
    const SLOTS: usize,
    const CAP: usize,
    const DEPOT_CAP: usize,
    I: InterruptControl,
    P: FlushPolicy,
> Sync for DepotAllocator<A, S, SLOTS, CAP, DEPOT_CAP, I, P>
{
}
unsafe impl<
    A: Send,
    S,
    const SLOTS: usize,
    const CAP: usize,
    const DEPOT_CAP: usize,
    I: InterruptControl,
    P: FlushPolicy,
> Send for DepotAllocator<A, S, SLOTS, CAP, DEPOT_CAP, I, P>
{
}

impl<
    A,
    S,
    const SLOTS: usize,
    const CAP: usize,
    const DEPOT_CAP: usize,
    I: InterruptControl,
    P: FlushPolicy,
> DepotAllocator<A, S, SLOTS, CAP, DEPOT_CAP, I, P>
{
    /// Create a depot cache over `backend`. Call
    /// [`init_region`](RegionInit::init_region) before use.
    ///
    /// `base_frame` must match the backend's base frame size.
    pub const fn new(base_frame: PageSize, backend: A) -> Self {
        assert!(SLOTS > 0, "SLOTS must be > 0");
        assert!(CAP >= 2, "CAP must be >= 2");
        assert!(DEPOT_CAP >= 1, "DEPOT_CAP must be >= 1");
        Self {
            backend,
            mags: [const { CachePadded::new(Lifo::new()) }; SLOTS],
            depot: CachePadded::new(Lifo::new()),
            base_frame,
            #[cfg(any(feature = "stats", test))]
            frames_flushed: core::sync::atomic::AtomicUsize::new(0),
            _selector: PhantomData,
            _policy: PhantomData,
        }
    }

    /// The backing allocator, for diagnostics.
    #[cfg(any(feature = "stats", test))]
    pub(crate) fn backend(&self) -> &A {
        &self.backend
    }

    /// Number of base frames currently cached across all Depots. These are
    /// frames the backend considers allocated but that are immediately available
    /// on the fast path. Non-linearizable under concurrent use.
    #[cfg(any(feature = "stats", test))]
    pub fn cached_frames(&self) -> usize {
        let mut total = 0;
        for mag in &self.mags {
            mag.lock.acquire();
            // SAFETY: len is read under the Depot lock.
            total += unsafe { *mag.len.get() };
            mag.lock.release();
        }
        total + self.depot_len()
    }

    /// Base frames currently held in the shared depot. Non-linearizable under
    /// concurrent use.
    #[cfg(any(feature = "stats", test))]
    pub fn depot_len(&self) -> usize {
        self.depot.lock.acquire();
        // SAFETY: len read under the depot lock.
        let n = unsafe { *self.depot.len.get() };
        self.depot.lock.release();
        n
    }

    /// Total base frames returned to the backend by the contiguous-path drain over
    /// this allocator's life (every [`flush`](Self::flush) / lazy drain). Monotonic;
    /// safe to read concurrently.
    #[cfg(any(feature = "stats", test))]
    pub fn frames_flushed(&self) -> usize {
        self.frames_flushed
            .load(core::sync::atomic::Ordering::Relaxed)
    }
}

impl<
    A: PhysicalAllocator,
    S: CpuId,
    const SLOTS: usize,
    const CAP: usize,
    const DEPOT_CAP: usize,
    I: InterruptControl,
    P: FlushPolicy,
> DepotAllocator<A, S, SLOTS, CAP, DEPOT_CAP, I, P>
{
    /// Frames moved per refill / drain. Half the capacity gives boundary
    /// hysteresis; `new` asserts `CAP >= 2`, so this is always >= 1.
    #[inline(always)]
    const fn batch() -> usize {
        CAP / 2
    }

    /// Number of base frames a `(ps, count)` request spans, or 0 if `ps` is smaller
    /// than the base frame (an error the backend will reject without a flush).
    #[inline]
    fn request_frames(&self, ps: PageSize, count: NonZeroUsize) -> usize {
        if ps.bytes() < self.base_frame.bytes() {
            return 0;
        }
        let per = ps.bytes() >> self.base_frame.log2();
        per.saturating_mul(count.get())
    }

    /// Move up to `want` frames from the depot into `dst[0..moved]`. Returns the
    /// number moved. The caller holds the destination magazine's lock.
    fn depot_to_mag(&self, dst: &mut [usize], want: usize) -> usize {
        self.depot.lock.acquire();
        // SAFETY: depot cells accessed under the depot lock.
        let d_len = unsafe { &mut *self.depot.len.get() };
        let d_buf = unsafe { &mut *self.depot.buf.get() };
        let moved = want.min(*d_len);
        for slot in dst.iter_mut().take(moved) {
            *d_len -= 1;
            *slot = d_buf[*d_len];
        }
        self.depot.lock.release();
        moved
    }

    /// Push as many of `src` as fit into the depot. Returns the number accepted.
    /// The caller holds the source magazine's lock.
    fn push_to_depot(&self, src: &[usize]) -> usize {
        self.depot.lock.acquire();
        // SAFETY: depot cells accessed under the depot lock.
        let d_len = unsafe { &mut *self.depot.len.get() };
        let d_buf = unsafe { &mut *self.depot.buf.get() };
        let take = (DEPOT_CAP - *d_len).min(src.len());
        for &addr in src.iter().take(take) {
            d_buf[*d_len] = addr;
            *d_len += 1;
        }
        self.depot.lock.release();
        take
    }

    fn alloc_one(&self) -> Result<usize, AllocError> {
        let mag = &self.mags[S::current_cpu() % SLOTS];
        mag.lock.acquire();
        // SAFETY: exclusive access to this Depot's cells is held via `lock`.
        let len = unsafe { &mut *mag.len.get() };
        let buf = unsafe { &mut *mag.buf.get() };

        if *len > 0 {
            *len -= 1;
            let addr = buf[*len];
            mag.lock.release();
            return Ok(addr);
        }

        // Empty — pull a batch from the shared depot, then hand out one of them.
        let pulled = self.depot_to_mag(&mut buf[..], Self::batch());
        if pulled > 0 {
            *len = pulled - 1;
            let addr = buf[*len];
            mag.lock.release();
            return Ok(addr);
        }

        // Depot empty — refill a batch from the backend, then hand out one of them.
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
        // SAFETY: exclusive access to this Depot's cells is held via `lock`.
        let len = unsafe { &mut *mag.len.get() };
        let buf = unsafe { &mut *mag.buf.get() };

        if *len >= CAP {
            let start = *len - Self::batch();
            let pushed = self.push_to_depot(&buf[start..*len]);
            for &addr in &buf[start + pushed..*len] {
                // SAFETY: addr was handed out by the backend as a (base, 1) frame
                // and is not referenced elsewhere once drained.
                unsafe { self.backend.deallocate_physical(self.base_frame, N1, addr) };
            }
            *len = start;
        }

        buf[*len] = addr;
        *len += 1;
        mag.lock.release();
    }

    /// Return up to `want` depot-cached frames to the backend. Returns the number drained.
    fn drain_chunk(&self, want: usize) -> usize {
        self.depot.lock.acquire();
        // SAFETY: depot cells accessed under the depot lock.
        let d_len = unsafe { &mut *self.depot.len.get() };
        let d_buf = unsafe { &*self.depot.buf.get() };
        let moved = want.min(*d_len);
        for _ in 0..moved {
            *d_len -= 1;
            // SAFETY: dbuf[*dlen] was handed out by the backend as a (base, 1)
            // frame and is owned by the depot until drained here.
            unsafe {
                self.backend
                    .deallocate_physical(self.base_frame, N1, d_buf[*d_len])
            };
        }
        self.depot.lock.release();
        #[cfg(any(feature = "stats", test))]
        self.frames_flushed
            .fetch_add(moved, core::sync::atomic::Ordering::Relaxed);
        moved
    }

    /// Return **every** depot-cached frame to the backend. Used by [`FullFlush`] before
    /// a contiguous request bigger than one magazine; also exposed for explicit reclaim
    /// under memory pressure.
    pub fn flush(&self) {
        self.drain_chunk(DEPOT_CAP);
    }

    /// Satisfy a contiguous request larger than one magazine under [`LazyFlush`].
    fn alloc_contiguous_lazy(
        &self,
        ps: PageSize,
        count: NonZeroUsize,
    ) -> Result<usize, AllocError> {
        match self.backend.allocate_physical(ps, count) {
            Err(AllocError::OutOfMemory) => {}
            other => return other,
        }
        let mut chunk = Self::batch();
        loop {
            if self.drain_chunk(chunk) == 0 {
                return self.backend.allocate_physical(ps, count);
            }
            match self.backend.allocate_physical(ps, count) {
                Err(AllocError::OutOfMemory) => {}
                other => return other,
            }
            chunk = chunk.saturating_mul(2);
        }
    }
}

unsafe impl<
    A: PhysicalAllocator,
    S: CpuId,
    const SLOTS: usize,
    const CAP: usize,
    const DEPOT_CAP: usize,
    I: InterruptControl,
    P: FlushPolicy,
> PhysicalAllocator for DepotAllocator<A, S, SLOTS, CAP, DEPOT_CAP, I, P>
{
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        if ps == self.base_frame && count == N1 {
            return self.alloc_one();
        }
        if self.request_frames(ps, count) > CAP {
            if P::LAZY {
                return self.alloc_contiguous_lazy(ps, count);
            }
            self.flush();
        }
        self.backend.allocate_physical(ps, count)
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

unsafe impl<
    A: RegionInit,
    S,
    const SLOTS: usize,
    const CAP: usize,
    const DEPOT_CAP: usize,
    I: InterruptControl,
    P: FlushPolicy,
> RegionInit for DepotAllocator<A, S, SLOTS, CAP, DEPOT_CAP, I, P>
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
impl<
    A: crate::AllocatorStats,
    S,
    const SLOTS: usize,
    const CAP: usize,
    const DEPOT_CAP: usize,
    I: InterruptControl,
    P: FlushPolicy,
> crate::AllocatorStats for DepotAllocator<A, S, SLOTS, CAP, DEPOT_CAP, I, P>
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
