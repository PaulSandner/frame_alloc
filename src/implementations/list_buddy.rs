use crate::util::cache::CachePadded;
use crate::util::lock::Lock;
use crate::{
    AllocError, InitError, InterruptControl, NoInterruptControl, PageSize, PhysRange,
    PhysicalAllocator, Provenance, RegionInit,
};
use core::marker::PhantomData;
use core::num::NonZeroUsize;
use core::ptr;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

/// Intrusive node stored inside a free block.
/// The order is implicit from which order-level list the node lives in.
#[repr(C)]
struct BuddyNode {
    /// Pointer to the next free block, or null at tail.
    next: *mut BuddyNode,
    /// Physical base address of this block.
    phys: usize,
}

/// Spin-locked free list for a single order.
///
/// Each order lives on its own cache line (the `lists` array wraps these in
/// [`CachePadded`]), preventing false-sharing invalidations between threads
/// operating on different orders.
///
/// `head` is an `AtomicPtr` rather than `UnsafeCell<*mut BuddyNode>` to allow a
/// cheap relaxed load in the allocation fast path before acquiring the lock.
struct OrderList<I: InterruptControl> {
    head: AtomicPtr<BuddyNode>,
    lock: Lock<I>,
}

impl<I: InterruptControl> OrderList<I> {
    const fn new() -> Self {
        Self {
            head: AtomicPtr::new(ptr::null_mut()),
            lock: Lock::new(),
        }
    }

    /// # Safety
    ///
    /// Caller must hold the lock. `phys` must be the physical base address of
    /// the block that `node` points into.
    #[inline]
    unsafe fn push_locked(&self, node: *mut BuddyNode, phys: usize) {
        let old_head = self.head.load(Ordering::Relaxed);
        unsafe {
            (*node).next = old_head;
            (*node).phys = phys;
        }
        self.head.store(node, Ordering::Relaxed);
    }

    /// # Safety
    ///
    /// Caller must hold the lock.
    #[inline]
    unsafe fn pop_locked(&self) -> Option<*mut BuddyNode> {
        let node = self.head.load(Ordering::Relaxed);
        if node.is_null() {
            return None;
        }
        let next = unsafe { (*node).next };
        self.head.store(next, Ordering::Relaxed);
        Some(node)
    }

    /// Scan for the node at `buddy_phys`, unlink it, and destroy its provenance.
    /// Returns `true` if found.
    ///
    /// # Safety
    ///
    /// Caller must hold the lock.
    #[inline]
    unsafe fn remove_buddy_locked<P: Provenance>(&self, buddy_phys: usize) -> bool {
        let mut prev: *mut BuddyNode = ptr::null_mut();
        let mut curr = self.head.load(Ordering::Relaxed);

        while !curr.is_null() {
            if unsafe { (*curr).phys } == buddy_phys {
                let next = unsafe { (*curr).next };
                if prev.is_null() {
                    self.head.store(next, Ordering::Relaxed);
                } else {
                    unsafe { (*prev).next = next };
                }
                // SAFETY: curr was inserted via P::create and is now leaving the list.
                unsafe { P::destroy(NonNull::new_unchecked(curr)) };
                return true;
            }
            prev = curr;
            curr = unsafe { (*curr).next };
        }
        false
    }
}

/// A power-of-two buddy allocator for physical frames using per-order lists.
///
/// `ORDERS` is the number of size classes: order `0` corresponds to the base
/// frame size (`base.bytes()`), order `ORDERS - 1` to the largest block
/// (`base.bytes() << (ORDERS - 1)`). `P` is the user-supplied [`Provenance`]
/// strategy.
/// `I` is the [`InterruptControl`] strategy for the global lock, defaulting to
/// [`NoInterruptControl`].
///
/// # Concurrency note
///
/// Under concurrent alloc and dealloc calls an alloc may fail with a
/// spurious OutOfMemory.
pub struct ListBuddyAllocator<
    const ORDERS: usize,
    P: Provenance,
    I: InterruptControl = NoInterruptControl,
> {
    base: PageSize,
    /// Set after the one successful `RegionInit::try_init`.
    initialized: AtomicBool,
    lists: [CachePadded<OrderList<I>>; ORDERS],
    /// Total base-frames ever registered, for [`AllocatorStats::total_bytes`].
    /// Written single-threaded at init; read for diagnostics. Stats-only.
    #[cfg(any(feature = "stats", test, audit))]
    capacity_frames: core::sync::atomic::AtomicUsize,
    _provenance: PhantomData<P>,
}

unsafe impl<const ORDERS: usize, P: Provenance, I: InterruptControl> Sync
    for ListBuddyAllocator<ORDERS, P, I>
{
}
unsafe impl<const ORDERS: usize, P: Provenance, I: InterruptControl> Send
    for ListBuddyAllocator<ORDERS, P, I>
{
}

impl<const ORDERS: usize, P: Provenance, I: InterruptControl> ListBuddyAllocator<ORDERS, P, I> {
    /// Create a new, empty allocator with the given base frame size.
    pub const fn new(base: PageSize) -> Self {
        assert!(ORDERS > 0, "ORDERS must be > 0");
        assert!(
            ORDERS <= usize::BITS as usize,
            "ORDERS exceeds usize bit width; largest block would overflow"
        );
        assert!(
            base.bytes() >= size_of::<BuddyNode>(),
            "base frame size must be at least size_of::<BuddyNode>()"
        );
        assert!(
            (base.log2() as usize) + ORDERS - 1 < usize::BITS as usize,
            "base.bytes() << (ORDERS - 1) overflows usize; reduce ORDERS or base"
        );
        Self {
            base,
            initialized: AtomicBool::new(false),
            lists: [const { CachePadded::new(OrderList::new()) }; ORDERS],
            #[cfg(any(feature = "stats", test, audit))]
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

    /// Register the region `[base, base + len)` as free memory.
    ///
    /// Uses a greedy algorithm: at each address, the largest order whose block
    /// fits within the remaining range *and* is naturally aligned to that block
    /// size is inserted. This handles arbitrary-aligned, arbitrary-length
    /// regions. Blocks whose buddy falls outside the registered range will
    /// never merge.
    ///
    /// # Safety
    ///
    /// * `base` must be aligned to `self.base.bytes()`.
    /// * `len` must be a non-zero multiple of `self.base.bytes()`.
    /// * The memory must be exclusively owned, accessible through the virtual
    ///   address returned by `P::create`, and must not be used for anything
    ///   else after this call.
    unsafe fn add_region(&self, base: usize, len: usize) {
        let base_bytes = self.base.bytes();
        debug_assert_eq!(base % base_bytes, 0, "base not aligned to base frame size");
        debug_assert_eq!(len % base_bytes, 0, "len not a multiple of base frame size");
        debug_assert!(len > 0, "empty region");
        debug_assert!(
            base.checked_add(len).is_some(),
            "add_region: base + len overflows"
        );
        #[cfg(any(feature = "stats", test, audit))]
        self.capacity_frames
            .fetch_add(len / base_bytes, Ordering::Relaxed);

        let end = base + len;
        let mut addr = base;
        while addr < end {
            let remaining = end - addr;
            let order = (0..ORDERS).rev().find(|&k| {
                let block = base_bytes << k;
                block <= remaining && addr.is_multiple_of(block)
            });
            let Some(order) = order else { break };
            let block_size = base_bytes << order;
            // SAFETY: addr is within the caller-guaranteed region.
            let nn: NonNull<BuddyNode> = unsafe { P::create(addr) }.cast();
            self.lists[order].lock.acquire();
            unsafe { self.lists[order].push_locked(nn.as_ptr(), addr) };
            self.lists[order].lock.release();
            addr += block_size;
        }
    }

    /// Allocate `count` contiguous frames of size `ps`.
    ///
    /// The total `count * ps.bytes()` is rounded up to the next power-of-two
    /// multiple of `base.bytes()` to select the buddy order. If the requested
    /// total is not already such a multiple, the allocated block is larger than
    /// requested and the excess bytes are wasted until the corresponding
    /// `deallocate_physical` call (which must use the same `ps` and `count`).
    #[inline]
    fn alloc(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        let order = Self::order_for(self.base, ps, count)?;
        if order >= ORDERS {
            return Err(AllocError::RequestTooLarge);
        }
        let result = self.alloc_order(order);
        #[cfg(audit)]
        self.audit();
        result
    }

    /// Return a block of `order` starting at `phys`.
    ///
    /// # Safety
    ///
    /// `phys` must have been returned by [`alloc`](Self::alloc) with the same
    /// `order`, and must not be used after this call.
    #[inline]
    unsafe fn dealloc(&self, ps: PageSize, count: NonZeroUsize, phys: usize) {
        let order = Self::order_for(self.base, ps, count);
        debug_assert!(
            order.is_ok(),
            "deallocate_physical: invalid page size or count"
        );
        if let Ok(order) = order
            && order < ORDERS
        {
            unsafe { self.dealloc_order(order, phys) };
        }
        #[cfg(audit)]
        self.audit();
    }

    #[inline]
    fn alloc_order(&self, order: usize) -> Result<usize, AllocError> {
        // Walk upward from `order` to find the lowest level that has a free block.
        // The relaxed peek order skip may lead to a spurious OutOfMemory.
        let mut k = order;
        let node = loop {
            if k >= ORDERS {
                return Err(AllocError::OutOfMemory);
            }
            if self.lists[k].head.load(Ordering::Relaxed).is_null() {
                k += 1;
                continue;
            }
            self.lists[k].lock.acquire();
            let node = unsafe { self.lists[k].pop_locked() };
            self.lists[k].lock.release();
            if let Some(n) = node {
                break n;
            }
            k += 1;
        };

        // SAFETY: node was inserted via P::create and is now leaving the list.
        let phys = unsafe { P::destroy(NonNull::new_unchecked(node)) };

        // Split down from k to order, reinserting the upper buddy at each level.
        while k > order {
            k -= 1;
            let buddy_phys = phys + (self.base.bytes() << k);
            // SAFETY: buddy_phys is within the exclusively-owned block.
            let buddy_nn: NonNull<BuddyNode> = unsafe { P::create(buddy_phys) }.cast();
            self.lists[k].lock.acquire();
            unsafe { self.lists[k].push_locked(buddy_nn.as_ptr(), buddy_phys) };
            self.lists[k].lock.release();
        }

        Ok(phys)
    }

    #[inline]
    unsafe fn dealloc_order(&self, order: usize, phys: usize) {
        let mut k = order;
        let mut addr = phys;

        loop {
            // Pre-create provenance before acquiring the lock so it falls outside
            // the critical section.
            let nn: NonNull<BuddyNode> = unsafe { P::create(addr) }.cast();

            if k + 1 == ORDERS {
                // At the top order — cannot merge further.
                self.lists[k].lock.acquire();
                unsafe { self.lists[k].push_locked(nn.as_ptr(), addr) };
                self.lists[k].lock.release();
                return;
            }

            let buddy_phys = addr ^ (self.base.bytes() << k);

            self.lists[k].lock.acquire();
            let buddy_free = unsafe { self.lists[k].remove_buddy_locked::<P>(buddy_phys) };

            if buddy_free {
                // Both halves are free: discard the pre-created pointer and merge.
                // The lock is released before ascending -> may lead to a spurious OutOfMemory.
                self.lists[k].lock.release();
                unsafe { P::destroy(nn) };
                addr = addr.min(buddy_phys);
                k += 1;
            } else {
                // Buddy is still allocated: insert this block and stop.
                unsafe { self.lists[k].push_locked(nn.as_ptr(), addr) };
                self.lists[k].lock.release();
                return;
            }
        }
    }

    /// Compute the buddy order for `count` frames of size `ps`.
    ///
    /// `ps` must be a power-of-two multiple of `base_bytes`, which is guaranteed
    /// by construction because [`PageSize`] only represents powers of two and the
    /// caller rejects `ps < base_bytes` below.
    #[inline]
    fn order_for(base: PageSize, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        if ps.bytes() < base.bytes() {
            return Err(AllocError::InvalidPageSize);
        }
        let total = ps
            .bytes()
            .checked_mul(count.get())
            .ok_or(AllocError::RequestTooLarge)?;
        // `total >= 1`, so `total - 1` never underflows.
        let frames = ((total - 1) >> base.log2()) + 1;
        Ok(frames.next_power_of_two().trailing_zeros() as usize)
    }

    /// Total number of free bytes currently managed. O(free blocks).
    /// Non-linearizable under concurrent use.
    ///
    /// Internal: the public path is [`AllocatorStats::free_bytes`].
    #[cfg(any(feature = "stats", test))]
    fn free_bytes(&self) -> usize {
        let mut total = 0usize;
        for (order, list) in self.lists.iter().enumerate() {
            let block_size = self.base.bytes() << order;
            list.lock.acquire();
            let mut curr = list.head.load(Ordering::Relaxed);
            while !curr.is_null() {
                total = total.saturating_add(block_size);
                curr = unsafe { (*curr).next };
            }
            list.lock.release();
        }
        total
    }

    /// Returns the number of free blocks at each order level.
    ///
    /// Acquires each order's lock in turn. O(free blocks).
    /// Non-linearizable under concurrent use: may transiently over- or under-count
    /// blocks that are in flight across a merge.
    #[cfg(any(feature = "stats", test))]
    pub fn free_stats(&self) -> [usize; ORDERS] {
        let mut counts = [0usize; ORDERS];
        for (order, list) in self.lists.iter().enumerate() {
            list.lock.acquire();
            let mut curr = list.head.load(Ordering::Relaxed);
            while !curr.is_null() {
                counts[order] += 1;
                curr = unsafe { (*curr).next };
            }
            list.lock.release();
        }
        counts
    }

    /// Full structural-invariant check, run after every op under `--cfg audit`
    /// (test builds only), only meaningful for the sequential audit tests.
    /// Walks every order's free list and asserts the invariants the split/merge
    /// machinery is responsible for maintaining:
    ///
    /// * every free block at order `k` is aligned to its block size
    ///   `base.bytes() << k` — the precondition the XOR-buddy computation
    ///   (`addr ^ (base << k)`) relies on;
    /// * **no two free blocks overlap**, across all orders — this catches
    ///   double-frees (which this allocator does not detect inline) and any list
    ///   corruption that aliases a block into two places;
    /// * the free total never exceeds the registered capacity.
    #[cfg(audit)]
    fn audit(&self) {
        let base_bytes = self.base.bytes();
        let mut blocks: alloc::vec::Vec<(usize, usize)> = alloc::vec::Vec::new();

        for (order, list) in self.lists.iter().enumerate() {
            let block_size = base_bytes << order;
            list.lock.acquire();
            let mut curr = list.head.load(Ordering::Relaxed);
            while !curr.is_null() {
                let phys = unsafe { (*curr).phys };
                assert_eq!(
                    phys % block_size,
                    0,
                    "audit: order-{order} block at {phys:#x} misaligned (block size {block_size:#x})"
                );
                blocks.push((phys, phys + block_size));
                curr = unsafe { (*curr).next };
            }
            list.lock.release();
        }

        // No two free blocks may overlap. Adjacency (`end == start`) is allowed:
        // buddies registered separately can touch without ever being merged.
        blocks.sort_unstable_by_key(|&(start, _)| start);
        for w in blocks.windows(2) {
            assert!(
                w[0].1 <= w[1].0,
                "audit: overlapping free blocks [{:#x},{:#x}) and [{:#x},{:#x})",
                w[0].0,
                w[0].1,
                w[1].0,
                w[1].1
            );
        }

        // The free total can never exceed everything ever registered.
        let free: usize = blocks.iter().map(|&(s, e)| e - s).sum();
        let capacity = self.capacity_frames.load(Ordering::Relaxed) * base_bytes;
        assert!(
            free <= capacity,
            "audit: free bytes {free:#x} exceed registered capacity {capacity:#x}"
        );
    }

    /// Test-only corruption hook used by the audit non-vacuity tests: register a
    /// block at `phys` in order `order`'s list directly. Passing an address that
    /// is not aligned to that order's block size lets a test prove `audit` rejects
    /// it. The caller must own `phys` (drain the pool first) so the node write is
    /// sound.
    #[cfg(all(test, audit))]
    pub(crate) fn corrupt_push_block(&self, order: usize, phys: usize) {
        // SAFETY: caller guarantees `phys` is exclusively-owned node storage.
        let nn: NonNull<BuddyNode> = unsafe { P::create(phys) }.cast();
        self.lists[order].lock.acquire();
        unsafe { self.lists[order].push_locked(nn.as_ptr(), phys) };
        self.lists[order].lock.release();
    }

    /// Test-only: run the structural audit on demand (see [`Self::audit`]).
    #[cfg(all(test, audit))]
    pub(crate) fn run_audit(&self) {
        self.audit();
    }
}

unsafe impl<const ORDERS: usize, P: Provenance, I: InterruptControl> RegionInit
    for ListBuddyAllocator<ORDERS, P, I>
{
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

unsafe impl<const ORDERS: usize, P: Provenance, I: InterruptControl> PhysicalAllocator
    for ListBuddyAllocator<ORDERS, P, I>
{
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
impl<const ORDERS: usize, P: Provenance, I: InterruptControl> crate::AllocatorStats
    for ListBuddyAllocator<ORDERS, P, I>
{
    fn total_bytes(&self) -> usize {
        self.capacity_frames.load(Ordering::Relaxed) * self.base.bytes()
    }

    fn free_bytes(&self) -> usize {
        // Inherent method (same name) wins method-call resolution - no recursion.
        self.free_bytes()
    }

    fn largest_free_bytes(&self) -> usize {
        let counts = self.free_stats();
        // Highest order with a free block is the largest run that can be served.
        for k in (0..ORDERS).rev() {
            if counts[k] > 0 {
                return self.base.bytes() << k;
            }
        }
        0
    }
}
