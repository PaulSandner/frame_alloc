//! End-to-end tour of the default API surface.
//!
//! Walks the path a kernel actually takes: declare a `const`-constructed `static`
//! allocator, hand it a *holey* boot memory map (usable RAM punctured by the
//! kernel image and an MMIO hole), then allocate and free physical frames. The
//! second half wraps the same backend in a [`DepotAllocator`] to show that the
//! wrappers compose over any allocator through the shared traits.
//!
//! Run it:
//!
//! ```text
//! cargo run --example basic                  # the allocation walk
//! cargo run --example basic --features stats # …plus AllocatorStats readouts
//! ```
//!
//! The pool here is a heap allocation standing in for physical RAM; provenance is
//! recovered with [`with_exposed_provenance_mut`](core::ptr::with_exposed_provenance_mut)
//! via the `IdentityProv` harness. A real kernel would supply a higher-half
//! direct-map pointer carrying provenance established once with inline asm, as the
//! `Provenance` / `RegionInit` docs describe.

use frame_alloc::{
    CpuId, DepotAllocator, PageSize, PhysRange, PhysicalAllocator, Provenance, RegionInit,
    SummaryBuddyAllocator,
};
use std::alloc::{Layout, alloc, dealloc};
use std::num::NonZeroUsize;
use std::ptr;
use std::ptr::NonNull;

// This is just scaffolding.

/// The "physical" pool is a heap allocation whose provenance is exposed in
/// `Region::addr`, so `with_exposed_provenance_mut` can recover it.
pub struct IdentityProv;

unsafe impl Provenance for IdentityProv {
    unsafe fn create(phys: usize) -> NonNull<u8> {
        unsafe { NonNull::new_unchecked(ptr::with_exposed_provenance_mut(phys)) }
    }
    unsafe fn destroy<T>(p: NonNull<T>) -> usize {
        p.addr().get()
    }
}

/// How a [`Region`]'s bytes are backed: a committed heap allocation, or - for
/// pools far larger than RAM - a lazily-committed anonymous `mmap`.
enum Backing {
    /// `std::alloc`-backed: every byte is committed up front. The default; use it
    /// when the pool fits comfortably in RAM.
    Heap { base: *mut u8, layout: Layout },
    /// `mmap(MAP_NORESERVE)`-backed (Linux): address space is reserved but only
    /// *touched* pages commit.
    #[cfg(target_os = "linux")]
    Mmap { base: *mut u8, len: usize },
}

pub struct Region {
    /// Aligned, usable base handed out to the allocator (may sit *inside* the
    /// `Backing` span when the mapping was over-allocated to satisfy `align`).
    ptr: *mut u8,
    /// Usable byte length handed to the allocator (the requested `bytes`, not the
    /// possibly-larger backing span). Used by [`prefault_all`](Self::prefault_all).
    bytes: usize,
    backing: Backing,
}

impl Region {
    /// Committed heap-backed pool, `align`-aligned. Suitable when `bytes` fits in
    /// RAM; for very large logical pools use [`new_sparse`](Self::new_sparse).
    pub fn new(bytes: usize, align: usize) -> Self {
        let layout = Layout::from_size_align(bytes, align).unwrap();
        let ptr = unsafe { alloc(layout) };
        assert!(!ptr.is_null(), "region allocation failed");
        Self {
            ptr,
            bytes,
            backing: Backing::Heap { base: ptr, layout },
        }
    }

    /// Sparse, lazily-committed pool (Linux `mmap(MAP_NORESERVE)`), `align`-aligned.
    /// Reserves `bytes` of address space but commits only pages that are actually
    /// written. Over-maps by `align` and hands out the aligned sub-range; the whole
    /// span is `munmap`ped on drop.
    #[cfg(target_os = "linux")]
    pub fn new_sparse(bytes: usize, align: usize) -> Self {
        assert!(align.is_power_of_two(), "align must be a power of two");
        let len = bytes + align;
        // PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE, fd=-1.
        let raw = unsafe { mmap(ptr::null_mut(), len, 0x1 | 0x2, 0x2 | 0x20 | 0x4000, -1, 0) };
        assert_ne!(raw as isize, -1, "mmap(MAP_NORESERVE) failed");
        let base = raw as *mut u8;
        let aligned = ((base as usize + align - 1) & !(align - 1)) as *mut u8;
        Self {
            ptr: aligned,
            bytes,
            backing: Backing::Mmap { base, len },
        }
    }

    /// Non-Linux fallback: there is no portable `MAP_NORESERVE`, so commit eagerly.
    #[cfg(not(target_os = "linux"))]
    pub fn new_sparse(bytes: usize, align: usize) -> Self {
        Self::new(bytes, align)
    }

    pub fn addr(&self) -> usize {
        self.ptr.expose_provenance()
    }
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    /// Usable byte length of the pool.
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
    /// Fault in **every managed frame** (not just metadata) before the timed run.
    ///
    /// Without this, the intrusive allocators (FreeList, ListBuddy) pay first-touch
    /// zero-page faults when they write nodes *into* the frames they hand out, while
    /// the bitmap allocators - which never touch managed frames - pay nothing.
    pub fn prefault_all(&self) {
        prefault(self.ptr, self.bytes);
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        match self.backing {
            Backing::Heap { base, layout } => unsafe { dealloc(base, layout) },
            #[cfg(target_os = "linux")]
            Backing::Mmap { base, len } => unsafe {
                munmap(base as *mut core::ffi::c_void, len);
            },
        }
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    // libc, linked by std. off_t is 64-bit on the x86-64 / aarch64 hosts this runs on.
    fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: core::ffi::c_int,
        flags: core::ffi::c_int,
        fd: core::ffi::c_int,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> core::ffi::c_int;
    // `pid = 0` targets the calling thread. `mask` points at `cpusetsize` bytes.
}

/// Fault in (commit, write-mode) the `bytes` at `ptr`, preserving contents, via a
/// value-preserving read-modify-write of one byte per page. Called after an
/// in-pool-metadata allocator's init to pre-commit its bitmap, so the *timed* run
/// does not pay lazy `MAP_NORESERVE` page faults.
pub fn prefault(ptr: *mut u8, bytes: usize) {
    const PAGE: usize = 4096;
    let mut off = 0;
    while off < bytes {
        // SAFETY: `[ptr, ptr + bytes)` lies within the caller's mapped Region.
        unsafe {
            let p = ptr.add(off);
            let b = ptr::read_volatile(p);
            ptr::write_volatile(p, b);
        }
        off += PAGE;
    }
}

pub fn n(v: usize) -> NonZeroUsize {
    NonZeroUsize::new(v).expect("non-zero count")
}

// Configuration:

/// Base frame: 4 KiB.
const BASE: PageSize = PageSize::from_log2(12);
/// Order ceiling. Order `k` is a `BASE << k` block, so order 8 is a 1 MiB block.
const ORDERS: usize = 9;
const MAX_BLOCK: usize = BASE.bytes() << (ORDERS - 1);

/// Total span the allocator manages, in base frames. 256 × 4 KiB = 1 MiB.
const SPAN_FRAMES: usize = 256;

/// A `const`-constructed `static`: no runtime initialiser, nothing on the heap.
/// `init` happens once at boot; from then on it is shared, lock-free for the
/// fast path, across every CPU.
static PHYS: SummaryBuddyAllocator<ORDERS, IdentityProv> = SummaryBuddyAllocator::new(BASE);

fn main() {
    // A boot memory map with holes:
    //
    // The backing pool spans the whole window; we then declare only the *usable*
    // sub-ranges. Two holes stay reserved and are never handed out:
    //
    //   [  0 .. 100)  usable   <- the buddy carves its in-pool bitmap from here
    //   [100 .. 104)  RESERVED  (kernel image)
    //   [104 .. 200)  usable
    //   [200 .. 205)  RESERVED  (MMIO window)
    //   [205 .. 256)  usable
    let pool = Region::new(SPAN_FRAMES * BASE.bytes(), MAX_BLOCK);
    let phys_base = pool.addr(); // the "physical" origin

    let frame = BASE.bytes();
    let range = |lo: usize, hi: usize| PhysRange {
        base: phys_base + lo * frame,
        len: (hi - lo) * frame,
    };
    let usable = [range(0, 100), range(104, 200), range(205, 256)];

    // SAFETY: single-threaded, called once before any allocation. `phys_base` is
    // MAX_BLOCK-aligned (Region honours the requested alignment); the bitmap host
    // range is exclusively owned and reachable through `IdentityProv::create`; the
    // usable ranges are sorted, non-overlapping, base-frame-aligned, and within
    // the span.
    unsafe { PHYS.init(phys_base, SPAN_FRAMES * frame, &usable) };

    println!("Initialised SummaryBuddy over a 1 MiB span with two reserved holes.");
    print_stats("after init", &PHYS);

    // A few allocate / deallocate cycles:
    //
    // One single base frame, then a 4-frame (order-2) contiguous block. Every
    // address is physical and aligned to the request size.
    let single = PHYS
        .allocate_physical(BASE, n(1))
        .expect("single-frame alloc");
    let block = PHYS
        .allocate_physical(BASE, n(4))
        .expect("4-frame contiguous alloc");
    println!("\nallocate_physical(1 frame)  -> {single:#x}");
    println!("allocate_physical(4 frames) -> {block:#x}");
    print_stats("with 5 frames out", &PHYS);

    // SAFETY: each address came from `allocate_physical` with the same page size
    // and count and is not used afterwards.
    unsafe {
        PHYS.deallocate_physical(BASE, n(1), single);
        PHYS.deallocate_physical(BASE, n(4), block);
    }
    println!("\nfreed both — buddies merge back.");
    print_stats("after free", &PHYS);

    // Composition: a per-CPU magazine + shared depot over a fresh SummaryBuddy:
    compose_with_depot();
}

/// Wrap a `SummaryBuddyAllocator` in a [`DepotAllocator`].
fn compose_with_depot() {
    /// Uniprocessor selector: every CPU maps to slot 0. A real kernel returns an
    /// APIC id / `TPIDR_EL1` here.
    struct OneCpu;
    impl CpuId for OneCpu {
        fn current_cpu() -> usize {
            0
        }
    }
    const SLOTS: usize = 8; // magazines (>= CPUs you want disjoint)

    // Same const-new composability: the whole stack is one `static`-able value.
    let mag: DepotAllocator<SummaryBuddyAllocator<ORDERS, IdentityProv>, OneCpu, SLOTS> =
        DepotAllocator::new(BASE, SummaryBuddyAllocator::new(BASE));

    let pool = Region::new(SPAN_FRAMES * BASE.bytes(), MAX_BLOCK);
    // SAFETY: as above; here the whole region is usable, so the single-range
    // convenience applies.
    unsafe { mag.init_region(pool.addr(), SPAN_FRAMES * BASE.bytes()) };

    println!("\n── DepotAllocator<SummaryBuddyAllocator> ──");
    let a = mag.allocate_physical(BASE, n(1)).expect("mag alloc");
    // SAFETY: `a` came from this allocator; freed once, then not reused by us.
    unsafe { mag.deallocate_physical(BASE, n(1), a) };
    let b = mag.allocate_physical(BASE, n(1)).expect("mag re-alloc");
    println!("alloc {a:#x} -> free -> alloc {b:#x}");
    assert_eq!(a, b, "the magazine should return the just-freed frame");
    println!("re-alloc returned the cached frame (no backend round-trip).");
    // SAFETY: final free of a live frame.
    unsafe { mag.deallocate_physical(BASE, n(1), b) };
}

// Stats readout:

/// Print [`AllocatorStats`](frame_alloc::AllocatorStats) for `a` under `--features stats`.
#[cfg(feature = "stats")]
fn print_stats(label: &str, a: &impl frame_alloc::AllocatorStats) {
    let kib = |b: usize| b / 1024;
    println!(
        "  [{label}] total {} KiB · free {} KiB · largest run {} KiB",
        kib(a.total_bytes()),
        kib(a.free_bytes()),
        kib(a.largest_free_bytes()),
    );
}

#[cfg(not(feature = "stats"))]
fn print_stats<A>(_label: &str, _a: &A) {}
