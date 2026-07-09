use crate::page_size::PageSize;
use core::num::NonZeroUsize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocError {
    /// No free memory is available to satisfy the request.
    OutOfMemory,
    /// The requested `PageSize` is not managed by this allocator.
    InvalidPageSize,
    /// The request is too large for the allocator's configuration.
    RequestTooLarge,
}

/// Trait for physical frame allocators.
///
/// # Safety
///
/// Implementors must guarantee:
/// * `allocate_physical` returns addresses aligned to `ps.bytes()` backed by
///   real, exclusively-owned physical memory.
pub unsafe trait PhysicalAllocator {
    /// Allocate `count` contiguous frames of size `ps`.
    ///
    /// Returns the **physical** base address on success.
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError>;

    /// Return `count` contiguous frames of size `ps` starting at `phys`.
    ///
    /// # Safety
    ///
    /// * `phys` must be the address previously returned by `allocate_physical`
    ///   with the same `ps` and `count`, and must not be used after this call.
    /// * The allocator must have been initialized (see [`RegionInit`](RegionInit)).
    unsafe fn deallocate_physical(&self, ps: PageSize, count: NonZeroUsize, phys: usize);
}

/// A physically-contiguous, base-frame-aligned range of usable RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysRange {
    /// Physical base address. Must be aligned to the allocator's base frame size.
    pub base: usize,
    /// Length in bytes. Must be a non-zero multiple of the base frame size.
    pub len: usize,
}

/// Memory-map-aware initialisation interface for physical frame allocators.
///
/// [`init`](RegionInit::init) configures the allocator's metadata over the whole
/// *span* and frees only the `usable` ranges; holes between them stay reserved
/// (never handed out).
///
/// # Safety
///
/// * `phys_base` must be aligned to the allocator's base frame size.
///   It does **not** need itself to be usable RAM.
/// * `virt_base` is the virtual address of `phys_base` and must point to at
///   least `span_len` exclusively-owned bytes spanning the whole window.
/// * `virt_base` must carry valid compiler provenance over the span.
///   Establish provenance once, exactly as [`Provenance::create`](crate::Provenance::create)
///   does for individual frames.
/// * `span_len` must be a non-zero multiple of the base frame size.
/// * Every range in `usable` must be base-frame-aligned, non-empty, and lie
///   within `[phys_base, phys_base + span_len)`; the slice must be sorted
///   ascending and non-overlapping. Each range's memory must be exclusively
///   owned and not aliased while registered.
/// * Must be called once, single-threaded, before any concurrent allocation.
///
/// Individual implementations may impose **stronger** alignment requirements on
/// `phys_base` or `virt_base`. Such requirements are documented and asserted by
/// the implementation; consult it before programming generically.
pub unsafe trait RegionInit {
    /// Configure metadata over `[phys_base, phys_base + span_len)` and mark only
    /// the `usable` ranges free. Holes stay reserved.
    ///
    /// An empty `usable` slice is permitted by this interface, but some implementations
    /// may reject it: an allocator that keeps its metadata inside the managed pool needs
    /// enough usable RAM to host that metadata and may panic when none is available.
    ///
    /// # Safety
    ///
    /// See the trait-level safety documentation.
    unsafe fn init(
        &self,
        phys_base: usize,
        virt_base: *mut u8,
        span_len: usize,
        usable: &[PhysRange],
    );

    /// Transition a reserved (never-freed) in-span range to free. Repeatable
    /// after [`init`](RegionInit::init). `base`/`len` must satisfy the same per-range
    /// constraints as a `usable` entry.
    ///
    /// # Safety
    ///
    /// `init` must have run first. `[base, base + len)` must be base-frame
    /// aligned, lie within the span, be currently reserved (not already free),
    /// exclusively owned, and not aliased while registered.
    unsafe fn add_usable(&self, base: usize, len: usize);

    /// Convenience: initialise from a single fully-usable contiguous region
    /// `[phys_base, phys_base + len)`.
    ///
    /// # Safety
    ///
    /// See the trait-level safety documentation; the whole region is `usable`.
    unsafe fn init_region(&self, phys_base: usize, virt_base: *mut u8, len: usize) {
        let all = [PhysRange {
            base: phys_base,
            len,
        }];
        // SAFETY: forwarded under the caller's trait-level guarantees; the single
        // range covers the whole span and trivially satisfies the slice preconditions.
        unsafe { self.init(phys_base, virt_base, len, &all) };
    }
}

/// All three figures are in **bytes**. They are diagnostics — utilisation
/// reporting, fragmentation tracking, tests — not a basis for allocation
/// decisions: each is **non-linearizable** under concurrent use, so a value may be
/// stale the instant it is returned. Gated behind the `stats` feature.
#[cfg(any(feature = "stats", test))]
pub trait AllocatorStats {
    /// Total managed capacity in bytes — what the allocator can hand out when
    /// fully free. Counts usable frames only; excludes any metadata the allocator
    /// reserves inside its own pool.
    fn total_bytes(&self) -> usize;

    /// Currently-free bytes.
    fn free_bytes(&self) -> usize;

    /// Largest single allocation, in bytes, that can currently succeed.
    fn largest_free_bytes(&self) -> usize;
}
