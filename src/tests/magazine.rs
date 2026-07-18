//! White-box, magazine allocator specific tests.
//!
//! Allocator-agnostic API conformance (alloc/dealloc round-trips, holes, stats
//! invariants, concurrency) and the randomised occupancy oracle live in the
//! external black-box suite under `tests/`.

extern crate std;

use crate::tests::common::{N1, OwnedRegion, TestProvenance};
use crate::{
    AllocatorStats, BitmapBuddyAllocator, CpuId, InitError, MagazineAllocator, PageSize,
    PhysicalAllocator, RegionInit,
};
use core::cell::Cell;
use core::num::NonZeroUsize;
use core::sync::atomic::AtomicUsize;
use core::sync::atomic::Ordering::Relaxed;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

const BASE: PageSize = PageSize::from_log2(6);
const ORDERS: usize = 3;
const SLOTS: usize = 2;
const CAP: usize = 8;

// A CPU selector whose "current CPU" is settable.
std::thread_local! {
    static CPU: Cell<usize> = const { Cell::new(0) };
}

struct TestCpuId;
impl CpuId for TestCpuId {
    fn current_cpu() -> usize {
        CPU.with(Cell::get)
    }
}

fn set_cpu(v: usize) {
    CPU.set(v);
}

type Mag = MagazineAllocator<BitmapBuddyAllocator<ORDERS, TestProvenance>, TestCpuId, SLOTS, CAP>;

fn pool(total_frames: usize) -> (Mag, OwnedRegion) {
    let total_bytes = total_frames * BASE.bytes();
    let max_block = BASE.bytes() << (ORDERS - 1);
    let region = OwnedRegion::new(total_bytes, max_block);
    let alloc: Mag = MagazineAllocator::new(
        BASE,
        BitmapBuddyAllocator::<ORDERS, TestProvenance>::new(BASE),
    );
    unsafe {
        alloc.init_region(region.addr(), total_bytes);
    }
    (alloc, region)
}

// `new` must be `const fn`.
static _STATIC_MAGAZINE: Mag = MagazineAllocator::new(
    BASE,
    BitmapBuddyAllocator::<ORDERS, TestProvenance>::new(BASE),
);

#[test]
fn alloc_dealloc_single_is_lifo_and_cached() {
    set_cpu(0);
    let (a, _region) = pool(64);

    let p = a.allocate_physical(BASE, N1).expect("alloc failed");
    assert_eq!(p % BASE.bytes(), 0, "address not frame-aligned");
    assert!(a.cached_frames() > 0, "refill should leave frames cached");

    unsafe { a.deallocate_physical(BASE, N1, p) };
    let p2 = a.allocate_physical(BASE, N1).expect("re-alloc failed");
    assert_eq!(p2, p, "expected the just-freed frame back (LIFO)");
    unsafe { a.deallocate_physical(BASE, N1, p2) };
}

#[test]
fn multiframe_requests_pass_through() {
    set_cpu(0);
    let (a, _region) = pool(64);

    let n4 = NonZeroUsize::new(4).unwrap();
    let p = a
        .allocate_physical(BASE, n4)
        .expect("contiguous alloc failed");
    assert_eq!(p % (4 * BASE.bytes()), 0, "order-2 block not aligned");
    assert_eq!(
        a.cached_frames(),
        0,
        "multi-frame traffic must not touch magazines"
    );
    unsafe { a.deallocate_physical(BASE, n4, p) };
    assert_eq!(
        a.cached_frames(),
        0,
        "multi-frame free must not touch magazines"
    );
}

#[test]
fn successful_multiframe_and_non_oom_error_preserve_magazines() {
    set_cpu(0);
    let (a, _region) = pool(64);
    let p = a.allocate_physical(BASE, N1).expect("alloc failed");
    unsafe { a.deallocate_physical(BASE, N1, p) };
    let cached_before = a.cached_frames();
    assert!(cached_before > 0);

    let n2 = NonZeroUsize::new(2).unwrap();
    let pair = a
        .allocate_physical(BASE, n2)
        .expect("backend has ample contiguous memory");
    assert_eq!(
        a.cached_frames(),
        cached_before,
        "a successful initial backend attempt must preserve magazines"
    );
    unsafe { a.deallocate_physical(BASE, n2, pair) };

    let too_large = NonZeroUsize::new(2 * (1usize << ORDERS)).unwrap();
    assert_eq!(
        a.allocate_physical(BASE, too_large),
        Err(crate::AllocError::RequestTooLarge)
    );
    assert_eq!(
        a.cached_frames(),
        cached_before,
        "non-OOM errors must not trigger reclamation"
    );
}

#[test]
fn dealloc_caches_in_current_cpu_magazine() {
    let (a, _region) = pool(64);

    set_cpu(0);
    let p = a.allocate_physical(BASE, N1).expect("alloc failed");
    let cached_after_alloc = a.cached_frames();

    set_cpu(1);
    unsafe { a.deallocate_physical(BASE, N1, p) };
    assert_eq!(
        a.cached_frames(),
        cached_after_alloc + 1,
        "free must cache in the current CPU's magazine"
    );

    let p1 = a.allocate_physical(BASE, N1).expect("re-alloc failed");
    assert_eq!(p1, p, "slot 1 should return the frame it just cached");
    unsafe { a.deallocate_physical(BASE, N1, p1) };
}

#[test]
fn single_frame_oom_steals_from_sibling_magazine() {
    set_cpu(0);
    let (a, _region) = pool(64);
    let mut held = std::vec::Vec::new();
    while let Ok(p) = a.allocate_physical(BASE, N1) {
        held.push(p);
    }

    let stranded = held.pop().expect("pool must contain a frame");
    set_cpu(1);
    unsafe { a.deallocate_physical(BASE, N1, stranded) };

    set_cpu(0);
    assert_eq!(
        a.allocate_physical(BASE, N1),
        Ok(stranded),
        "backend OOM must not hide a frame in a sibling magazine"
    );
}

#[test]
fn multiframe_oom_reclaims_magazines_and_retries() {
    set_cpu(0);
    let (a, _region) = pool(64);
    let mut held = std::vec::Vec::new();
    while let Ok(p) = a.allocate_physical(BASE, N1) {
        held.push(p);
    }
    held.sort_unstable();

    let pair = held
        .windows(2)
        .find(|w| w[1] == w[0] + BASE.bytes() && w[0] % (2 * BASE.bytes()) == 0)
        .map(|w| [w[0], w[1]])
        .expect("exhausted pool must contain an aligned buddy pair");
    held.retain(|p| !pair.contains(p));

    set_cpu(0);
    unsafe { a.deallocate_physical(BASE, N1, pair[0]) };
    set_cpu(1);
    unsafe { a.deallocate_physical(BASE, N1, pair[1]) };
    assert_eq!(a.cached_frames(), 2);

    set_cpu(0);
    let n2 = NonZeroUsize::new(2).unwrap();
    let p = a
        .allocate_physical(BASE, n2)
        .expect("cached buddies must be reclaimed after backend OOM");
    assert_eq!(p, pair[0]);
    assert_eq!(a.cached_frames(), 0);

    unsafe { a.deallocate_physical(BASE, n2, p) };
    for p in held {
        unsafe { a.deallocate_physical(BASE, N1, p) };
    }
}

#[test]
fn genuinely_unsatisfiable_multiframe_request_still_reclaims_magazines() {
    set_cpu(0);
    let (a, _region) = pool(64);
    let mut held = std::vec::Vec::new();
    while let Ok(p) = a.allocate_physical(BASE, N1) {
        held.push(p);
    }

    let lone = held.pop().expect("pool must contain a frame");
    unsafe { a.deallocate_physical(BASE, N1, lone) };
    assert_eq!(a.cached_frames(), 1);

    let n2 = NonZeroUsize::new(2).unwrap();
    assert_eq!(
        a.allocate_physical(BASE, n2),
        Err(crate::AllocError::OutOfMemory)
    );
    assert_eq!(
        a.cached_frames(),
        0,
        "the wrapper must attempt complete reclamation before returning OOM"
    );
}

#[test]
fn full_magazine_spills_excess_to_backend() {
    set_cpu(0);
    let (a, _region) = pool(64);

    let mut held = std::vec::Vec::new();
    for _ in 0..(3 * CAP) {
        held.push(a.allocate_physical(BASE, N1).expect("alloc failed"));
    }

    let backend_before = a.backend().free_bytes();
    let cached_before = a.cached_frames();
    for &p in &held {
        unsafe { a.deallocate_physical(BASE, N1, p) };
        assert!(
            a.cached_frames() <= CAP,
            "magazine grew past its capacity: {} > {CAP}",
            a.cached_frames()
        );
    }
    let cached_after = a.cached_frames();
    let spilled = (a.backend().free_bytes() - backend_before) / BASE.bytes();

    assert!(
        spilled > 0,
        "freeing far more than CAP frames must drain the overflow to the backend"
    );
    assert_eq!(
        cached_before + held.len(),
        cached_after + spilled,
        "every freed frame is either cached or returned to the backend (no leak/double-count)"
    );
}

#[cfg_attr(audit, ignore = "audit builds are sequential-only")]
#[test]
fn concurrent_no_double_alloc_or_leak() {
    const ITERS: usize = if cfg!(miri) { 16 } else { 5_000 };
    let (alloc, _region) = pool(if cfg!(miri) { 64 } else { 512 });
    let alloc = Arc::new(alloc);
    let checked_out: Arc<Mutex<HashSet<usize>>> = Arc::new(Mutex::new(HashSet::new()));
    let next_cpu = Arc::new(AtomicUsize::new(0));

    let handles: std::vec::Vec<_> = (0..4)
        .map(|_| {
            let alloc = Arc::clone(&alloc);
            let checked_out = Arc::clone(&checked_out);
            let next_cpu = Arc::clone(&next_cpu);
            std::thread::spawn(move || {
                set_cpu(next_cpu.fetch_add(1, Relaxed));
                for _ in 0..ITERS {
                    if let Ok(p) = alloc.allocate_physical(BASE, N1) {
                        assert!(
                            checked_out.lock().unwrap().insert(p),
                            "frame {p:#x} handed out twice"
                        );
                        assert!(checked_out.lock().unwrap().remove(&p), "frame vanished");
                        unsafe { alloc.deallocate_physical(BASE, N1, p) };
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    assert!(
        checked_out.lock().unwrap().is_empty(),
        "frames still checked out after all workers finished"
    );

    set_cpu(0);
    let mut remaining = 0;
    while alloc.allocate_physical(BASE, N1).is_ok() {
        remaining += 1;
    }
    assert!(remaining > 0, "pool empty after churn — frames leaked");
}

#[test]
fn try_init_forwards_backend_error() {
    // The wrapper's `try_init` forwards the backend's `InitError` unchanged.
    let total_bytes = 16 * BASE.bytes();
    let max_block = BASE.bytes() << (ORDERS - 1);
    let region = OwnedRegion::new(total_bytes, max_block);
    let alloc: Mag = MagazineAllocator::new(
        BASE,
        BitmapBuddyAllocator::<ORDERS, TestProvenance>::new(BASE),
    );
    // phys_base + 1 is not base-frame aligned — a backend `Misaligned`.
    let e = unsafe { alloc.try_init_region(region.addr() + 1, total_bytes) };
    assert_eq!(
        e,
        Err(InitError::Misaligned {
            required: BASE.bytes()
        })
    );
    // Untouched: a corrected retry succeeds and the allocator works.
    let ok = unsafe { alloc.try_init_region(region.addr(), total_bytes) };
    assert_eq!(ok, Ok(()));
    assert!(alloc.allocate_physical(BASE, N1).is_ok());
}

#[test]
#[should_panic(expected = "SLOTS must be > 0")]
fn zero_slots_panics() {
    let _ =
        MagazineAllocator::<BitmapBuddyAllocator<ORDERS, TestProvenance>, TestCpuId, 0, CAP>::new(
            BASE,
            BitmapBuddyAllocator::<ORDERS, TestProvenance>::new(BASE),
        );
}

#[test]
#[should_panic(expected = "CAP must be >= 2")]
fn cap_below_two_panics() {
    let _ =
        MagazineAllocator::<BitmapBuddyAllocator<ORDERS, TestProvenance>, TestCpuId, SLOTS, 1>::new(
            BASE,
            BitmapBuddyAllocator::<ORDERS, TestProvenance>::new(BASE),
        );
}
