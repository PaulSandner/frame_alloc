use crate::strategies::cpu_id::NoCpuId;
use crate::util::cache::CachePadded;
use crate::{AllocError, CpuId, PageSize, PhysRange, PhysicalAllocator, RegionInit};
use core::marker::PhantomData;
use core::mem::{ManuallyDrop, MaybeUninit};
use core::num::NonZeroUsize;
use core::ptr;
use core::sync::atomic::AtomicUsize;
use core::sync::atomic::Ordering::Relaxed;

/// Move `[A; N]` into `[CachePadded<A>; N]` in a `const` context.
///
/// `pub(crate)` only so the white-box drop test can reach it; not part of the
/// public API.
pub(crate) const fn pad_cells<A, const N: usize>(items: [A; N]) -> [CachePadded<A>; N] {
    let src = ManuallyDrop::new(items);
    let src_ptr = &src as *const ManuallyDrop<[A; N]> as *const A;
    let mut cells: [MaybeUninit<CachePadded<A>>; N] = [const { MaybeUninit::uninit() }; N];
    let mut i = 0;
    while i < N {
        // SAFETY: `src_ptr.add(i)` is in bounds for `i < N` and is read exactly
        // once across the loop.
        let a = unsafe { ptr::read(src_ptr.add(i)) };
        cells[i] = MaybeUninit::new(CachePadded::new(a));
        i += 1;
    }
    // SAFETY: every cell was initialised above, and `[MaybeUninit<T>; N]` shares
    // layout with `[T; N]`. `cells` is `MaybeUninit`, so its elements are never
    // dropped — no element is dropped twice.
    unsafe {
        ptr::read(&cells as *const [MaybeUninit<CachePadded<A>>; N] as *const [CachePadded<A>; N])
    }
}

/// A wrapper that routes over **`REGIONS` disjoint physical spans**, one
/// unmodified inner allocator `A` per span.
///
/// All regions are expected to share the same backend configuration — base
/// frame, order count, and `max_page`.
///
/// **Allocation** starts on the calling CPU's home region
/// ([`CpuId::current_cpu`] modulo `REGIONS`, or region 0 under the default
/// [`NoCpuId`]) and work-steals round-robin through the other regions on local
/// [`OutOfMemory`](AllocError::OutOfMemory).
///
/// **Deallocation** and [`add_usable`](Self::add_usable) route by physical
/// address to the owning region. An address owned by no region is *dropped*
/// (debug builds panic).
pub struct RegionedAllocator<const REGIONS: usize, A, S = NoCpuId> {
    /// One independent inner allocator per disjoint span, each on its own cache line.
    regions: [CachePadded<A>; REGIONS],
    /// `[base, end)` physical span per region, used to route a physical address
    /// back to its owning region. Written once by `init_at`, read-only after;
    /// `(0, 0)` marks an uninitialised region.
    bounds: [(AtomicUsize, AtomicUsize); REGIONS],
    /// Base frame size; mirrors each inner `A`'s own base frame.
    base_frame: PageSize,
    _selector: PhantomData<fn() -> S>,
}

impl<const REGIONS: usize, A, S> RegionedAllocator<REGIONS, A, S> {
    /// Create a new, uninitialised regioned allocator from `REGIONS` pre-built
    /// inner allocators.
    ///
    /// `base_frame` must match the base frame size of every inner allocator.
    pub const fn new(base_frame: PageSize, regions: [A; REGIONS]) -> Self {
        assert!(REGIONS > 0, "REGIONS must be > 0");
        Self {
            regions: pad_cells(regions),
            bounds: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; REGIONS],
            base_frame,
            _selector: PhantomData,
        }
    }

    /// Initialise region `idx` over the disjoint physical span
    /// `[phys_base, phys_base + span_len)`, freeing only `usable`. Delegates to
    /// the backend's [`RegionInit::init`] and records the span for address
    /// routing.
    ///
    /// Call once per region index, single-threaded, before any concurrent use.
    ///
    /// # Safety
    ///
    /// `idx < REGIONS`. The `(phys_base, virt_base, span_len, usable)` arguments
    /// must satisfy the backend's [`RegionInit::init`] contract, and the spans of
    /// distinct regions must be disjoint.
    pub unsafe fn init_at(
        &self,
        idx: usize,
        phys_base: usize,
        virt_base: *mut u8,
        span_len: usize,
        usable: &[PhysRange],
    ) where
        A: RegionInit,
    {
        assert!(
            idx < REGIONS,
            "region index {idx} out of range (REGIONS={REGIONS})"
        );
        assert!(span_len > 0, "span_len must be > 0");
        assert_eq!(
            phys_base % self.base_frame.bytes(),
            0,
            "phys_base must be aligned to base_frame.bytes()"
        );
        assert_eq!(
            span_len % self.base_frame.bytes(),
            0,
            "span_len must be a multiple of the base frame size"
        );
        let span_end = phys_base
            .checked_add(span_len)
            .expect("region span overflows the address space");

        assert!(
            self.bounds[idx].0.load(Relaxed) == 0 && self.bounds[idx].1.load(Relaxed) == 0,
            "region {idx} initialised twice"
        );
        assert!(
            (0..REGIONS).all(|j| {
                if j == idx {
                    return true;
                }
                let lo = self.bounds[j].0.load(Relaxed);
                let hi = self.bounds[j].1.load(Relaxed);
                hi == 0 || phys_base >= hi || span_end <= lo
            }),
            "region {idx} span [{phys_base:#x}, {span_end:#x}) overlaps another region"
        );

        // SAFETY: the caller upholds the backend's `init` contract for this span.
        unsafe { self.regions[idx].init(phys_base, virt_base, span_len, usable) };

        self.bounds[idx].0.store(phys_base, Relaxed);
        self.bounds[idx].1.store(span_end, Relaxed);
    }

    /// Transition a reserved in-span range to free, routed to the owning region.
    /// The repeatable post-init counterpart of [`RegionInit::add_usable`]
    ///
    /// # Safety
    ///
    /// `[base, base + len)` must lie within a single initialised region's span,
    /// be currently reserved (not already free), exclusively owned, and not
    /// aliased while registered.
    pub unsafe fn add_usable(&self, base: usize, len: usize)
    where
        A: RegionInit,
    {
        let Some(owner) = self.region_of(base) else {
            debug_assert!(false, "add_usable: base {base:#x} not owned by any region");
            return;
        };
        debug_assert!(
            base.checked_add(len)
                .is_some_and(|end| end <= self.bounds[owner].1.load(Relaxed)),
            "add_usable range escapes its owning region"
        );
        // SAFETY: `[base, base + len)` lies in `owner`'s span; the backend's
        // `add_usable` contract is upheld.
        unsafe { self.regions[owner].add_usable(base, len) };
    }

    /// Allocate strictly within region `idx`
    ///
    /// # Panics
    ///
    /// If `idx >= REGIONS`.
    pub fn alloc_in_region(
        &self,
        idx: usize,
        ps: PageSize,
        count: NonZeroUsize,
    ) -> Result<usize, AllocError>
    where
        A: PhysicalAllocator,
    {
        assert!(
            idx < REGIONS,
            "region index {idx} out of range (REGIONS={REGIONS})"
        );
        self.regions[idx].allocate_physical(ps, count)
    }

    /// Allocate from the first region in `chain` that can satisfy the request,
    /// trying them in the given order
    ///
    /// # Panics
    ///
    /// If any index in `chain` is `>= REGIONS`.
    pub fn alloc_in_chain(
        &self,
        chain: &[usize],
        ps: PageSize,
        count: NonZeroUsize,
    ) -> Result<usize, AllocError>
    where
        A: PhysicalAllocator,
    {
        for &idx in chain {
            assert!(
                idx < REGIONS,
                "region index {idx} in chain out of range (REGIONS={REGIONS})"
            );
            match self.regions[idx].allocate_physical(ps, count) {
                Ok(phys) => return Ok(phys),
                Err(AllocError::OutOfMemory) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(AllocError::OutOfMemory)
    }

    /// Index of the region whose span contains `phys`, or `None` if no
    /// initialised region owns it.
    #[inline]
    fn region_of(&self, phys: usize) -> Option<usize> {
        for i in 0..REGIONS {
            let lo = self.bounds[i].0.load(Relaxed);
            let hi = self.bounds[i].1.load(Relaxed);
            if phys >= lo && phys < hi {
                return Some(i);
            }
        }
        None
    }

    /// The inner per-region allocators, for diagnostics.
    #[cfg(any(feature = "stats", test))]
    pub(crate) fn regions(&self) -> impl ExactSizeIterator<Item = &A> {
        self.regions.iter().map(|r| &**r)
    }
}

unsafe impl<const REGIONS: usize, A, S> PhysicalAllocator for RegionedAllocator<REGIONS, A, S>
where
    A: PhysicalAllocator,
    S: CpuId,
{
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        let start = S::current_cpu() % REGIONS;
        for offset in 0..REGIONS {
            let i = (start + offset) % REGIONS;
            match self.regions[i].allocate_physical(ps, count) {
                Ok(phys) => return Ok(phys),
                Err(AllocError::OutOfMemory) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(AllocError::OutOfMemory)
    }

    unsafe fn deallocate_physical(&self, ps: PageSize, count: NonZeroUsize, phys: usize) {
        match self.region_of(phys) {
            // SAFETY: `phys` lies in `owner`'s span; the caller upholds the
            // per-frame contract of the inner allocator.
            Some(owner) => unsafe { self.regions[owner].deallocate_physical(ps, count, phys) },
            None => debug_assert!(
                false,
                "deallocate_physical: phys {phys:#x} not owned by any region"
            ),
        }
    }
}

#[cfg(any(feature = "stats", test))]
impl<const REGIONS: usize, A: crate::AllocatorStats, S> crate::AllocatorStats
    for RegionedAllocator<REGIONS, A, S>
{
    fn total_bytes(&self) -> usize {
        self.regions().map(|r| r.total_bytes()).sum()
    }

    fn free_bytes(&self) -> usize {
        self.regions().map(|r| r.free_bytes()).sum()
    }

    fn largest_free_bytes(&self) -> usize {
        self.regions()
            .map(|r| r.largest_free_bytes())
            .max()
            .unwrap_or(0)
    }
}
