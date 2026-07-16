use crate::util::lock::Lock;
use crate::{
    AllocError, InitError, InterruptControl, NoInterruptControl, PageSize, PhysRange,
    PhysicalAllocator, Provenance, RegionInit,
};
use core::cell::UnsafeCell;
use core::marker::PhantomData;
use core::num::NonZeroUsize;
use core::ptr;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, Ordering};

/// Metadata stored *inside* the head (lowest-address) frame of a free run.
///
/// `next` carries the compiler provenance for the next node's frame.
#[repr(C)]
struct FreeNode {
    /// Pointer to the next free node (strictly higher than `base`), or null at tail.
    next: *mut FreeNode,
    /// Physical base address of this run's first frame.
    base: usize,
    /// Number of contiguous base-frames in this run.
    count: usize,
}

/// A coalescing physical frame allocator backed by a single address-ordered
/// intrusive free list over the base frame size.
///
/// The type parameter `P` is the user-supplied [`Provenance`] strategy.
/// `I` is the [`InterruptControl`] strategy for the global lock, defaulting to
/// [`NoInterruptControl`].
pub struct FreeListAllocator<P: Provenance, I: InterruptControl = NoInterruptControl> {
    base: PageSize,
    /// Set after the one successful `RegionInit::try_init`.
    initialized: AtomicBool,
    head: UnsafeCell<*mut FreeNode>,
    lock: Lock<I>,
    /// Total base-frames ever registered, for [`AllocatorStats::total_bytes`].
    /// Written single-threaded at init; read for diagnostics. Stats-only.
    #[cfg(any(feature = "stats", test))]
    capacity_frames: core::sync::atomic::AtomicUsize,
    _provenance: PhantomData<P>,
}

unsafe impl<P: Provenance, I: InterruptControl> Sync for FreeListAllocator<P, I> {}
unsafe impl<P: Provenance, I: InterruptControl> Send for FreeListAllocator<P, I> {}

impl<P: Provenance, I: InterruptControl> FreeListAllocator<P, I> {
    /// Create a new, empty allocator over base frame size `base`.
    pub const fn new(base: PageSize) -> Self {
        assert!(
            base.bytes() >= size_of::<FreeNode>(),
            "base page size too small to hold a FreeNode"
        );
        Self {
            base,
            initialized: AtomicBool::new(false),
            head: UnsafeCell::new(ptr::null_mut()),
            lock: Lock::new(),
            #[cfg(any(feature = "stats", test))]
            capacity_frames: core::sync::atomic::AtomicUsize::new(0),
            _provenance: PhantomData,
        }
    }

    /// Internal function behind [`RegionInit::try_init`](RegionInit::try_init).
    ///
    /// All arguments are validated before the first `add_region` mutation, so on
    /// `Err` the allocator is untouched and the call may be retried.
    ///
    /// # Errors
    ///
    /// See [`RegionInit::try_init`](RegionInit::try_init). Nodes live in free
    /// frames rather than a carved bitmap, so this backend never reports
    /// [`InitError::MetadataWontFit`].
    unsafe fn init_impl(
        &self,
        phys_base: usize,
        span_len: usize,
        usable: &[PhysRange],
    ) -> Result<(), InitError> {
        let frame_bytes = self.base.bytes();

        if self.initialized.load(Ordering::Relaxed) {
            return Err(InitError::AlreadyInitialized);
        }

        if span_len == 0 || !span_len.is_multiple_of(frame_bytes) {
            return Err(InitError::InvalidSpan);
        }
        let total_frames = span_len / frame_bytes;

        if !phys_base.is_multiple_of(frame_bytes) {
            return Err(InitError::Misaligned {
                required: frame_bytes,
            });
        }

        let span_end = phys_base
            .checked_add(total_frames * frame_bytes)
            .ok_or(InitError::InvalidSpan)?;
        let mut prev_end = phys_base;
        for (index, r) in usable.iter().enumerate() {
            if r.len == 0
                || !r.base.is_multiple_of(frame_bytes)
                || !r.len.is_multiple_of(frame_bytes)
                || r.base < prev_end
            {
                return Err(InitError::InvalidUsable { index });
            }
            let r_end = r
                .base
                .checked_add(r.len)
                .ok_or(InitError::InvalidUsable { index })?;
            if r_end > span_end {
                return Err(InitError::InvalidUsable { index });
            }
            prev_end = r_end;
        }
        for r in usable {
            unsafe { self.add_region(r.base, r.len) };
        }
        self.initialized.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Register the region `[base, base + len)` as free base-frames.
    ///
    /// Internal function behind [`RegionInit::init`]/[`RegionInit::add_usable`].
    /// Adjacent regions coalesce with anything already registered.
    ///
    /// # Safety
    ///
    /// * `base` must be aligned to the base frame size.
    /// * `len` must be a non-zero multiple of the base frame size.
    /// * The memory must be exclusively owned, accessible through the virtual
    ///   address returned by `P::create`, and must not be used for anything
    ///   else after this call.
    unsafe fn add_region(&self, base: usize, len: usize) {
        let fs = self.base.bytes();
        debug_assert_eq!(base % fs, 0, "base not aligned to base frame size");
        debug_assert_eq!(len % fs, 0, "len not a multiple of base frame size");
        debug_assert!(len > 0, "empty region");
        debug_assert!(
            base.checked_add(len).is_some(),
            "add_region: base + len overflows"
        );
        #[cfg(any(feature = "stats", test))]
        self.capacity_frames.fetch_add(len / fs, Ordering::Relaxed);
        self.lock.acquire();
        // SAFETY: caller guarantees the region is valid and exclusively owned;
        // lock held.
        unsafe { self.insert_coalesce(base, len / fs) };
        self.lock.release();
    }

    /// Allocate `count` contiguous frames of size `ps`.
    ///
    /// Returns the physical base address (aligned to `ps.bytes()`) on success.
    #[inline]
    fn alloc(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        let total = self.request_frames(ps, count)?;
        let align = ps.bytes();
        self.lock.acquire();
        // SAFETY: the list only holds runs from add_region/dealloc; lock held.
        let result = unsafe { self.alloc_frames(total, align) };
        self.lock.release();
        #[cfg(audit)]
        self.audit();
        result.ok_or(AllocError::OutOfMemory)
    }

    /// Return `count` contiguous frames of size `ps` starting at `phys`.
    ///
    /// # Safety
    ///
    /// `phys` must have been returned by [`alloc`](Self::alloc) with the same
    /// `ps` and `count`, and must not be used after this call.
    #[inline]
    unsafe fn dealloc(&self, ps: PageSize, count: NonZeroUsize, phys: usize) {
        let total = match self.request_frames(ps, count) {
            Ok(t) => t,
            Err(_) => {
                debug_assert!(false, "dealloc: invalid page size or count");
                return;
            }
        };
        debug_assert_eq!(phys % ps.bytes(), 0, "dealloc: phys not aligned to ps");
        self.lock.acquire();
        // SAFETY: caller guarantees phys covers `total` exclusively-owned frames
        // previously handed out by alloc; lock held.
        unsafe { self.insert_coalesce(phys, total) };
        self.lock.release();
        #[cfg(audit)]
        self.audit();
    }

    /// Insert a run of `frames` base-frames at `phys`, coalescing with the
    /// physically-adjacent preceding and following runs.
    ///
    /// Maintains the list invariants: nodes are in strictly ascending `base`
    /// order and no two nodes are physically contiguous.
    ///
    /// # Safety
    ///
    /// Caller must hold the lock. `phys` must be exclusively owned and not
    /// overlap any free run already in the list.
    unsafe fn insert_coalesce(&self, phys: usize, frames: usize) {
        let fs = self.base.bytes();
        let head_ptr = self.head.get();

        // Find pred = last node with base < phys, and succ = the node after it.
        let mut pred: *mut FreeNode = ptr::null_mut();
        let mut curr: *mut FreeNode = unsafe { *head_ptr };
        while !curr.is_null() && unsafe { (*curr).base } < phys {
            pred = curr;
            curr = unsafe { (*curr).next };
        }
        let succ = curr;

        // Debug: adjacency / no-overlap: catches double-free and bad args.
        debug_assert!(
            pred.is_null() || unsafe { (*pred).base + (*pred).count * fs } <= phys,
            "freed run overlaps preceding free run (double free?)"
        );
        debug_assert!(
            succ.is_null() || phys + frames * fs <= unsafe { (*succ).base },
            "freed run overlaps following free run (double free?)"
        );

        let merge_left = !pred.is_null() && unsafe { (*pred).base + (*pred).count * fs } == phys;
        let merge_right = !succ.is_null() && phys + frames * fs == unsafe { (*succ).base };

        match (merge_left, merge_right) {
            (true, true) => {
                // pred absorbs the freed run and succ.
                let succ_next = unsafe { (*succ).next };
                let succ_count = unsafe { (*succ).count };
                unsafe {
                    (*pred).count += frames + succ_count;
                    (*pred).next = succ_next;
                    // succ is no longer a node; end its provenance.
                    let _ = P::destroy(NonNull::new_unchecked(succ));
                }
            }
            (true, false) => {
                // Extend pred; the freed frames become interior.
                unsafe { (*pred).count += frames };
            }
            (false, true) => {
                // A new run head at phys absorbs succ.
                let succ_next = unsafe { (*succ).next };
                let succ_count = unsafe { (*succ).count };
                let node = unsafe { self.write_node(phys, succ_next, frames + succ_count) };
                unsafe {
                    let _ = P::destroy(NonNull::new_unchecked(succ));
                    self.link(pred, node, head_ptr);
                }
            }
            (false, false) => {
                let node = unsafe { self.write_node(phys, succ, frames) };
                unsafe { self.link(pred, node, head_ptr) };
            }
        }
    }

    /// First-fit search for an `align`-aligned run of `total_frames` base-frames.
    ///
    /// On success the surrounding frames (the unaligned head before the chosen
    /// start, and the tail after it) are returned to the list as their own runs,
    /// and the aligned physical start is returned. Returns `None` if no run can
    /// hold an aligned block of the requested size.
    ///
    /// # Safety
    ///
    /// Caller must hold the lock.
    unsafe fn alloc_frames(&self, total_frames: usize, align: usize) -> Option<usize> {
        let fs = self.base.bytes();
        let shift = self.base.log2();
        let head_ptr = self.head.get();

        let mut pred: *mut FreeNode = ptr::null_mut();
        let mut curr: *mut FreeNode = unsafe { *head_ptr };

        while !curr.is_null() {
            let run_base = unsafe { (*curr).base };
            let run_frames = unsafe { (*curr).count };
            let run_end = run_base + run_frames * fs;

            // Lowest `align`-aligned address in this run.
            let start = (run_base + (align - 1)) & !(align - 1);

            // Fits if the aligned block ends within the run. All quantities are
            // multiples of `fs`, so the shift is exact.
            if start <= run_end && ((run_end - start) >> shift) >= total_frames {
                let head_frames = (start - run_base) >> shift;
                let tail_base = start + total_frames * fs;
                let tail_frames = run_frames - head_frames - total_frames;

                if head_frames > 0 {
                    // The run head stays as the node, shrunk to the gap [run_base, start).
                    unsafe { (*curr).count = head_frames };
                    if tail_frames > 0 {
                        let next = unsafe { (*curr).next };
                        let t = unsafe { self.write_node(tail_base, next, tail_frames) };
                        unsafe { (*curr).next = t };
                    }
                } else {
                    // The run head itself is handed out; drop its node.
                    let after = unsafe { (*curr).next };
                    unsafe {
                        let _ = P::destroy(NonNull::new_unchecked(curr));
                    }
                    if tail_frames > 0 {
                        let t = unsafe { self.write_node(tail_base, after, tail_frames) };
                        unsafe { self.link(pred, t, head_ptr) };
                    } else {
                        unsafe { self.link(pred, after, head_ptr) };
                    }
                }
                return Some(start);
            }

            pred = curr;
            curr = unsafe { (*curr).next };
        }
        None
    }

    /// Write a new `FreeNode` into the frame at physical `base`.
    ///
    /// # Safety
    ///
    /// Caller must hold the lock. `base` must be exclusively owned and
    /// accessible through `P::create`.
    #[inline]
    unsafe fn write_node(&self, base: usize, next: *mut FreeNode, count: usize) -> *mut FreeNode {
        // SAFETY: caller guarantees base is valid and exclusively owned.
        let nn: NonNull<FreeNode> = unsafe { P::create(base) }.cast();
        let node = nn.as_ptr();
        // SAFETY: node points to exclusively-owned memory large enough for FreeNode.
        unsafe { ptr::write(node, FreeNode { next, base, count }) };
        node
    }

    /// Link `node` into the list as the successor of `pred` (or as the new head
    /// if `pred` is null).
    ///
    /// # Safety
    ///
    /// Caller must hold the lock and `node`/`pred` must be valid list nodes.
    #[inline]
    unsafe fn link(&self, pred: *mut FreeNode, node: *mut FreeNode, head_ptr: *mut *mut FreeNode) {
        if pred.is_null() {
            unsafe { *head_ptr = node };
        } else {
            unsafe { (*pred).next = node };
        }
    }

    /// Number of base-frames a `(ps, count)` request spans, or an error if the
    /// page size is smaller than the base or the product overflows.
    #[inline]
    fn request_frames(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        if ps.bytes() < self.base.bytes() {
            return Err(AllocError::InvalidPageSize);
        }
        // ps and base are both powers of two with ps >= base, so this is exact.
        let frames_per_block = ps.bytes() >> self.base.log2();
        frames_per_block
            .checked_mul(count.get())
            .ok_or(AllocError::RequestTooLarge)
    }

    /// Total number of free bytes currently managed. O(free runs).
    ///
    /// Internal: the public path is [`AllocatorStats::free_bytes`].
    #[cfg(any(feature = "stats", test))]
    fn free_bytes(&self) -> usize {
        let fs = self.base.bytes();
        self.lock.acquire();
        let mut total = 0usize;
        let mut curr = unsafe { *self.head.get() };
        while !curr.is_null() {
            total = total.saturating_add(fs.saturating_mul(unsafe { (*curr).count }));
            curr = unsafe { (*curr).next };
        }
        self.lock.release();
        total
    }

    /// Largest single contiguous free run, in base frames — the largest
    /// allocation that can currently succeed. Non-destructive. O(free runs).
    #[cfg(any(feature = "stats", test))]
    pub fn largest_free_run(&self) -> usize {
        self.lock.acquire();
        let mut max = 0usize;
        let mut curr = unsafe { *self.head.get() };
        while !curr.is_null() {
            let count = unsafe { (*curr).count };
            if count > max {
                max = count;
            }
            curr = unsafe { (*curr).next };
        }
        self.lock.release();
        max
    }

    /// Number of distinct free runs (list nodes). A coalescing-quality metric:
    /// fewer runs for the same free bytes means less fragmentation. O(free runs).
    #[cfg(any(feature = "stats", test))]
    pub fn free_run_count(&self) -> usize {
        self.lock.acquire();
        let mut n = 0usize;
        let mut curr = unsafe { *self.head.get() };
        while !curr.is_null() {
            n += 1;
            curr = unsafe { (*curr).next };
        }
        self.lock.release();
        n
    }

    /// Snapshot of the free list as `(base, count)` pairs, in ascending address
    /// order. Test-only, not a real diagnostic.
    #[cfg(test)]
    pub(crate) fn free_runs(&self) -> alloc::vec::Vec<(usize, usize)> {
        self.lock.acquire();
        let mut runs = alloc::vec::Vec::new();
        let mut curr = unsafe { *self.head.get() };
        while !curr.is_null() {
            runs.push((unsafe { (*curr).base }, unsafe { (*curr).count }));
            curr = unsafe { (*curr).next };
        }
        self.lock.release();
        runs
    }

    /// Full structural-invariant check, run after every op under `--cfg audit`
    /// (test builds only). Walks the free list under the lock and asserts the
    /// invariants [`insert_coalesce`](Self::insert_coalesce) is responsible for
    /// maintaining:
    ///
    /// * runs are in **strictly ascending** `base` order;
    /// * every run is non-empty (`count > 0`) and base-frame aligned;
    /// * **no two runs are physically contiguous**.
    #[cfg(audit)]
    fn audit(&self) {
        let fs = self.base.bytes();
        self.lock.acquire();
        let mut curr = unsafe { *self.head.get() };
        let mut prev_end: Option<usize> = None;
        while !curr.is_null() {
            let base = unsafe { (*curr).base };
            let count = unsafe { (*curr).count };
            assert!(count > 0, "audit: free run at {base:#x} has zero count");
            assert_eq!(
                base % fs,
                0,
                "audit: free run base {base:#x} not aligned to base frame size"
            );
            if let Some(pe) = prev_end {
                assert!(
                    pe < base,
                    "audit: free runs not strictly ascending or not coalesced \
                     (previous run ends at {pe:#x}, next run starts at {base:#x})"
                );
            }
            prev_end = Some(base + count * fs);
            curr = unsafe { (*curr).next };
        }
        self.lock.release();
    }

    /// Test-only corruption hook used by the audit non-vacuity tests: install two
    /// physically-contiguous one-frame runs at `[base, base+fs)` and
    /// `[base+fs, base+2*fs)` *without* coalescing, bypassing `insert_coalesce`.
    /// `audit` must reject this as a missed merge. The caller must own those two
    /// frames (drain the pool first) so the node writes are sound.
    #[cfg(all(test, audit))]
    pub(crate) fn corrupt_install_contiguous_runs(&self, base: usize) {
        let fs = self.base.bytes();
        self.lock.acquire();
        let head_ptr = self.head.get();
        // SAFETY: the caller guarantees both frames are exclusively owned.
        let second = unsafe { self.write_node(base + fs, ptr::null_mut(), 1) };
        let first = unsafe { self.write_node(base, second, 1) };
        unsafe { *head_ptr = first };
        self.lock.release();
    }

    /// Test-only: run the structural audit on demand (see [`Self::audit`]).
    #[cfg(all(test, audit))]
    pub(crate) fn run_audit(&self) {
        self.audit();
    }
}

unsafe impl<P: Provenance, I: InterruptControl> RegionInit for FreeListAllocator<P, I> {
    unsafe fn try_init(
        &self,
        phys_base: usize,
        span_len: usize,
        usable: &[PhysRange],
    ) -> Result<(), InitError> {
        unsafe { self.init_impl(phys_base, span_len, usable) }
    }

    unsafe fn add_usable(&self, base: usize, len: usize) {
        unsafe { self.add_region(base, len) };
    }
}

unsafe impl<P: Provenance, I: InterruptControl> PhysicalAllocator for FreeListAllocator<P, I> {
    #[inline]
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        self.alloc(ps, count)
    }

    #[inline]
    unsafe fn deallocate_physical(&self, ps: PageSize, count: NonZeroUsize, phys: usize) {
        unsafe { self.dealloc(ps, count, phys) }
    }
}

#[cfg(any(feature = "stats", test))]
impl<P: Provenance, I: InterruptControl> crate::AllocatorStats for FreeListAllocator<P, I> {
    fn total_bytes(&self) -> usize {
        self.capacity_frames
            .load(core::sync::atomic::Ordering::Relaxed)
            * self.base.bytes()
    }

    fn free_bytes(&self) -> usize {
        // Inherent method (same name) wins method-call resolution — no recursion.
        self.free_bytes()
    }

    fn largest_free_bytes(&self) -> usize {
        self.largest_free_run() * self.base.bytes()
    }
}
