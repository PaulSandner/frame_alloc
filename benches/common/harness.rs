#![allow(dead_code)]

use core::cell::Cell;
use core::num::NonZeroUsize;
use core::ptr::{self, NonNull};
use frame_alloc::{CpuId, Provenance};
use std::alloc::{Layout, alloc, dealloc};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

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
    fn sched_setaffinity(
        pid: core::ffi::c_int,
        cpusetsize: usize,
        mask: *const u64,
    ) -> core::ffi::c_int;
    fn sched_getaffinity(
        pid: core::ffi::c_int,
        cpusetsize: usize,
        mask: *mut u64,
    ) -> core::ffi::c_int;
}

#[cfg(target_os = "linux")]
fn benchmark_cpus() -> &'static [usize] {
    static CPUS: OnceLock<Vec<usize>> = OnceLock::new();
    CPUS.get_or_init(|| {
        if let Ok(spec) = std::env::var("BENCH_CPU_LIST") {
            let cpus: Vec<usize> = spec
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            assert!(!cpus.is_empty(), "BENCH_CPU_LIST contains no CPU ids");
            return cpus;
        }
        let mut set = [0u64; 16];
        // SAFETY: `set` is a writable 128-byte cpu mask; pid 0 is this thread.
        let rc = unsafe { sched_getaffinity(0, size_of_val(&set), set.as_mut_ptr()) };
        assert_eq!(rc, 0, "sched_getaffinity failed");
        let cpus: Vec<usize> = set
            .iter()
            .enumerate()
            .flat_map(|(word, &bits)| {
                (0..64)
                    .filter_map(move |bit| ((bits & (1u64 << bit)) != 0).then_some(word * 64 + bit))
            })
            .collect();
        assert!(!cpus.is_empty(), "process affinity mask contains no CPUs");
        cpus
    })
}

/// Pin the **calling thread** to a configured benchmark CPU. `slot` indexes
/// `BENCH_CPU_LIST` (topology-ordered by the runner) or the process's allowed
/// affinity mask. Affinity failures are fatal.
#[cfg(target_os = "linux")]
pub fn pin_to_core(slot: usize) {
    let cpus = benchmark_cpus();
    let cpu = cpus[slot % cpus.len()];
    // 1024-CPU mask (16 × u64 = 128 bytes), the glibc `cpu_set_t` default size.
    let mut set = [0u64; 16];
    let (idx, bit) = (cpu / 64, cpu % 64);
    assert!(idx < set.len(), "CPU id {cpu} exceeds 1024-CPU mask");
    set[idx] = 1u64 << bit;
    // SAFETY: `set` is 128 valid, initialised bytes; pid 0 = calling thread.
    let rc = unsafe { sched_setaffinity(0, size_of_val(&set), set.as_ptr()) };
    assert_eq!(rc, 0, "sched_setaffinity failed for CPU {cpu}");
}

#[cfg(not(target_os = "linux"))]
pub fn pin_to_core(_core: usize) {}

/// Number of CPUs in the benchmark budget (`BENCH_CPU_LIST`, or the process's
/// allowed affinity mask), captured before any `pin_to_core` narrows the calling
/// thread. Contention sweeps must size their thread ladder from this, not from
/// `available_parallelism()`: once `micro::announce` pins the bench thread to one
/// CPU, `available_parallelism()` (and `core_affinity::get_core_ids`) collapse to
/// that single CPU, silently reducing every sweep to one thread on one core.
#[cfg(target_os = "linux")]
pub fn benchmark_cpu_count() -> usize {
    benchmark_cpus().len()
}
#[cfg(not(target_os = "linux"))]
pub fn benchmark_cpu_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Cache-line-aligned wrapper to stop false sharing between per-thread cells.
#[repr(align(128))]
pub struct CachePad<T>(pub T);

impl<T> core::ops::Deref for CachePad<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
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

/// xorshift64: fast, deterministic PRNG for reproducible churn sequences.
pub fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

thread_local! {
    /// Per-CPU id backing the thread-local [`BenchCpuId`]. A worker sets it to its
    /// home CPU. Stands in for the real per-CPU register a kernel would read.
    pub static CPU: Cell<usize> = const { Cell::new(0) };
}

/// Thread-local [`CpuId`] for the concurrent benches.
pub struct BenchCpuId;
impl CpuId for BenchCpuId {
    fn current_cpu() -> usize {
        CPU.with(Cell::get)
    }
}
