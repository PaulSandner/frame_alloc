//! Spurious-OOM characterisation across allocators.

extern crate std;

use crate::tests::common::{OwnedRegion, TestProvenance, n};
use crate::{
    AllocError, BitmapBuddyAllocator, FreeListAllocator, ListBuddyAllocator, PageSize,
    PhysicalAllocator, RegionInit, SummaryBuddyAllocator,
};
use alloc::sync::Arc;
use std::{collections::HashSet, thread};

const SPURIOUS_OOM_RETRIES: usize = 4;
const BASE: PageSize = PageSize::from_log2(6);
const ORDERS: usize = 3;
const SLACK: usize = 4;
const ITER: usize = if cfg!(miri) { 8 } else { 10_000 };

fn max_block() -> usize {
    BASE.bytes() << (ORDERS - 1)
}

/// Single-shot (retry-free) order-0 alloc/free.
trait SpuriousProbe: Send + Sync {
    fn alloc0(&self) -> Result<usize, AllocError>;
    /// # Safety
    /// `phys` must be an order-0 block previously returned by `alloc0`.
    unsafe fn dealloc0(&self, phys: usize);
}

impl SpuriousProbe for FreeListAllocator<TestProvenance> {
    fn alloc0(&self) -> Result<usize, AllocError> {
        self.allocate_physical(BASE, n(1))
    }
    unsafe fn dealloc0(&self, phys: usize) {
        unsafe { self.deallocate_physical(BASE, n(1), phys) }
    }
}

impl SpuriousProbe for ListBuddyAllocator<ORDERS, TestProvenance> {
    fn alloc0(&self) -> Result<usize, AllocError> {
        self.allocate_physical(BASE, n(1))
    }
    unsafe fn dealloc0(&self, phys: usize) {
        unsafe { self.deallocate_physical(BASE, n(1), phys) }
    }
}

impl SpuriousProbe for BitmapBuddyAllocator<ORDERS> {
    fn alloc0(&self) -> Result<usize, AllocError> {
        self.alloc_single_shot(BASE, n(1))
    }
    unsafe fn dealloc0(&self, phys: usize) {
        unsafe { self.deallocate_physical(BASE, n(1), phys) }
    }
}

impl SpuriousProbe for SummaryBuddyAllocator<ORDERS> {
    fn alloc0(&self) -> Result<usize, AllocError> {
        self.alloc_single_shot(BASE, n(1))
    }
    unsafe fn dealloc0(&self, phys: usize) {
        unsafe { self.deallocate_physical(BASE, n(1), phys) }
    }
}

type Ctor = fn(usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion);

fn make_free_list(n_alloc: usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion) {
    let bytes = n_alloc * BASE.bytes();
    let region = OwnedRegion::new(bytes, max_block());
    let alloc = FreeListAllocator::<TestProvenance>::new(BASE);
    unsafe { alloc.init_region(region.addr(), region.addr() as *mut u8, bytes) };
    (Arc::new(alloc), n_alloc, region)
}

fn make_list_buddy(n_alloc: usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion) {
    let bytes = n_alloc * BASE.bytes();
    let region = OwnedRegion::new(bytes, max_block());
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(BASE);
    unsafe { alloc.init_region(region.addr(), region.addr() as *mut u8, bytes) };
    (Arc::new(alloc), n_alloc, region)
}

// The bitmap buddies carve the bitmap out of the pool. Grow `total` until exactly
// `n_alloc` frames remain allocatable, so the workload (thread count, tightness)
// is identical across allocators.
fn make_bitmap_buddy(n_alloc: usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion) {
    let mut total = n_alloc + 1;
    loop {
        let region = OwnedRegion::new(total * BASE.bytes(), max_block());
        let alloc = BitmapBuddyAllocator::<ORDERS>::new(BASE);
        unsafe {
            alloc.init_region(
                region.addr(),
                region.addr() as *mut u8,
                total * BASE.bytes(),
            );
        }
        if total - alloc.reserved_frames() == n_alloc {
            return (Arc::new(alloc), n_alloc, region);
        }
        total += 1;
        assert!(
            total < n_alloc + 64,
            "could not size BitmapBuddy pool to n_alloc"
        );
    }
}

fn make_summary_buddy(n_alloc: usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion) {
    let mut total = n_alloc + 1;
    loop {
        let region = OwnedRegion::new(total * BASE.bytes(), max_block());
        let alloc = SummaryBuddyAllocator::<ORDERS>::new(BASE);
        unsafe {
            alloc.init_region(
                region.addr(),
                region.addr() as *mut u8,
                total * BASE.bytes(),
            );
        }
        if total - alloc.reserved_frames() == n_alloc {
            return (Arc::new(alloc), n_alloc, region);
        }
        total += 1;
        assert!(
            total < n_alloc + 64,
            "could not size SummaryBuddy pool to n_alloc"
        );
    }
}

const ALLOCATORS: [(&str, Ctor); 4] = [
    ("free_list", make_free_list),
    ("list_buddy", make_list_buddy),
    ("bitmap_buddy", make_bitmap_buddy),
    ("summary_buddy", make_summary_buddy),
];

/// One tight-pool churn run; returns total provably-spurious OOM across threads.
fn churn(probe: &Arc<dyn SpuriousProbe>, n_alloc: usize, max_retries: usize) -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};

    assert!(n_alloc > SLACK, "pool too small to leave SLACK headroom");
    let n_threads = n_alloc - SLACK;
    let spurious = Arc::new(AtomicUsize::new(0));

    let handles: std::vec::Vec<_> = (0..n_threads)
        .map(|_| {
            let p = Arc::clone(probe);
            let s = Arc::clone(&spurious);
            thread::spawn(move || {
                let mut misses = 0usize;
                for _ in 0..ITER {
                    let mut r = p.alloc0();
                    let mut tries = 0;
                    while r.is_err() && tries < max_retries {
                        std::hint::spin_loop();
                        r = p.alloc0();
                        tries += 1;
                    }
                    match r {
                        Ok(addr) => {
                            // Hold briefly to raise simultaneous occupancy.
                            for _ in 0..16 {
                                std::hint::spin_loop();
                            }
                            unsafe { p.dealloc0(addr) };
                        }
                        Err(_) => misses += 1,
                    }
                }
                s.fetch_add(misses, Ordering::Relaxed);
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    let mut recovered = std::vec::Vec::new();
    while let Ok(a) = probe.alloc0() {
        recovered.push(a);
    }
    let unique: HashSet<usize> = recovered.iter().copied().collect();
    assert_eq!(unique.len(), recovered.len(), "duplicate frame after churn");
    assert_eq!(recovered.len(), n_alloc, "frames lost after churn");
    for a in recovered {
        unsafe { probe.dealloc0(a) };
    }

    spurious.load(Ordering::Relaxed)
}

/// Correctness only — the spurious *rate* is measured separately.
#[cfg_attr(audit, ignore = "audit builds are sequential-only")]
#[test]
fn concurrent_cross_allocator_churn_no_loss() {
    const N_ALLOC: usize = if cfg!(miri) { 8 } else { 28 };
    for (name, ctor) in ALLOCATORS {
        let (probe, n_alloc, _region) = ctor(N_ALLOC);
        assert_eq!(n_alloc, N_ALLOC, "{name}: could not size pool to target");
        churn(&probe, n_alloc, 0);
        churn(&probe, n_alloc, SPURIOUS_OOM_RETRIES);
    }
}

/// Measurement, not a pass/fail check: Sweeps the retry bound over the same churn.
/// The count is heavy-tailed and scheduling-dominated, so only the distribution
/// over `REPS` runs is meaningful. Run with:
///
/// ```text
/// cargo test --release spurious_oom_retry_sweep -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement, not a pass/fail check; run with --ignored --nocapture"]
fn spurious_oom_retry_sweep() {
    const N_ALLOC: usize = 28;
    const REPS: usize = 20;

    std::eprintln!(
        "intrinsic spurious OOM: {N_ALLOC} allocatable frames, {} threads, {ITER} allocs/thread, {REPS} reps/cell",
        N_ALLOC - SLACK,
    );
    for retries in [0usize, 1, 2, 3, 4, 6, 8, 16] {
        std::eprintln!("-- max_retries = {retries} --");
        for (name, ctor) in ALLOCATORS {
            let mut s: std::vec::Vec<usize> = (0..REPS)
                .map(|_| {
                    let (probe, n_alloc, _region) = ctor(N_ALLOC);
                    churn(&probe, n_alloc, retries)
                })
                .collect();
            s.sort_unstable();
            let sum: usize = s.iter().sum();
            std::eprintln!(
                "  {name}: min={:>5} median={:>5} max={:>6} mean={:>7.1}",
                s[0],
                s[REPS / 2],
                s[REPS - 1],
                sum as f64 / REPS as f64,
            );
        }
    }
}
