//! White-box, list-buddy-specific tests.
//!
//! Allocator-agnostic API conformance (alloc/dealloc round-trips, holes, stats
//! invariants, concurrency) and the randomised occupancy oracle live in the
//! external black-box suite under `tests/`.

use crate::tests::common::{HhdmProvenance, N1, OwnedRegion, TestProvenance, n};
use crate::{
    AllocError, AllocatorStats, InitError, ListBuddyAllocator, PageSize, PhysRange,
    PhysicalAllocator, RegionInit,
};
use alloc::vec::Vec;

pub const PS_64: PageSize = PageSize::from_log2(6);
pub const PS_256: PageSize = PageSize::from_log2(8);
const ORDERS: usize = 3;

// `new` must be `const fn`.
static _STATIC_LIST: ListBuddyAllocator<ORDERS, TestProvenance> = ListBuddyAllocator::new(PS_64);

/// Helper: build an allocator over `frames` base-frames and return it plus the
/// region (kept alive by the caller) and the physical base. The region is
/// aligned to the max block size so `add_region`'s greedy split is deterministic.
fn pool(
    frames: usize,
) -> (
    ListBuddyAllocator<ORDERS, TestProvenance>,
    OwnedRegion,
    usize,
) {
    let fs = PS_64.bytes();
    let region = OwnedRegion::new(fs * frames, PS_256.bytes());
    let base = region.addr();
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    unsafe { alloc.init_region(base, base as *mut u8, fs * frames) };
    (alloc, region, base)
}

#[test]
fn stats_total_largest_and_free_bytes() {
    let fs = PS_64.bytes();
    // A single order-2 (max) block, so a split visibly shrinks the largest run.
    let (alloc, _region, base) = pool(4);

    assert_eq!(alloc.total_bytes(), 4 * fs, "registered capacity");
    assert_eq!(
        alloc.largest_free_bytes(),
        4 * fs,
        "the whole max-order block"
    );
    assert_eq!(alloc.free_bytes(), 4 * fs);

    // Split one base frame off the max block. The largest free block shrinks to
    // the order-1 remainder, but total_bytes must not.
    let a = alloc.allocate_physical(PS_64, N1).expect("alloc 1 frame");
    assert_eq!(a, base);
    assert_eq!(
        alloc.largest_free_bytes(),
        2 * fs,
        "order-1 remainder after split"
    );
    assert_eq!(alloc.free_bytes(), 3 * fs);
    assert_eq!(
        alloc.total_bytes(),
        4 * fs,
        "total_bytes must not shrink on alloc"
    );

    unsafe { alloc.deallocate_physical(PS_64, N1, a) };
    assert_eq!(
        alloc.largest_free_bytes(),
        4 * fs,
        "coalesces back to the full block"
    );
    assert_eq!(
        alloc.total_bytes(),
        4 * fs,
        "total_bytes unaffected by dealloc"
    );
}

#[test]
#[should_panic(expected = "base frame size must be at least size_of::<BuddyNode>()")]
fn base_too_small_panics() {
    // shift=3 -> 8 B, smaller than size_of::<BuddyNode>() = 16 B on 64-bit.
    let _ = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PageSize::from_log2(3));
}

#[test]
#[should_panic(expected = "ORDERS must be > 0")]
fn zero_orders_panics() {
    let _ = ListBuddyAllocator::<0, TestProvenance>::new(PS_64);
}

#[test]
#[should_panic(expected = "overflows usize")]
fn top_block_size_overflow_panics() {
    // base.log2()=62 with ORDERS=3 -> largest block is 64 << 62, which overflows
    // usize: 62 + (3 - 1) == usize::BITS, so the guard fires.
    let _ = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PageSize::from_log2(62));
}

#[test]
#[should_panic(expected = "deallocate_physical: invalid page size or count")]
fn dealloc_invalid_page_size_panics() {
    const PS_32: PageSize = PageSize::from_log2(5);
    let (alloc, _region, base) = pool(4);
    unsafe { alloc.deallocate_physical(PS_32, N1, base) };
}

#[test]
fn unsorted_usable_errors() {
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(16 * fb, PS_256.bytes());
    let base = region.addr();
    let usable = [
        PhysRange {
            base: base + 8 * fb,
            len: 4 * fb,
        },
        PhysRange { base, len: 4 * fb },
    ];
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    let e = unsafe { alloc.try_init(base, base as *mut u8, 16 * fb, &usable) };
    assert_eq!(e, Err(InitError::InvalidUsable { index: 1 }));
}

#[test]
fn overlapping_usable_errors() {
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(16 * fb, PS_256.bytes());
    let base = region.addr();
    let usable = [
        PhysRange { base, len: 8 * fb },
        PhysRange {
            base: base + 4 * fb,
            len: 8 * fb,
        },
    ];
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    let e = unsafe { alloc.try_init(base, base as *mut u8, 16 * fb, &usable) };
    assert_eq!(e, Err(InitError::InvalidUsable { index: 1 }));
}

#[test]
fn empty_range_errors() {
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(16 * fb, PS_256.bytes());
    let base = region.addr();
    let usable = [PhysRange { base, len: 0 }];
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    let e = unsafe { alloc.try_init(base, base as *mut u8, 16 * fb, &usable) };
    assert_eq!(e, Err(InitError::InvalidUsable { index: 0 }));
}

#[test]
fn unaligned_range_base_errors() {
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(16 * fb, PS_256.bytes());
    let base = region.addr();
    let usable = [PhysRange {
        base: base + 1,
        len: 4 * fb,
    }];
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    let e = unsafe { alloc.try_init(base, base as *mut u8, 16 * fb, &usable) };
    assert_eq!(e, Err(InitError::InvalidUsable { index: 0 }));
}

#[test]
fn unaligned_range_len_errors() {
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(16 * fb, PS_256.bytes());
    let base = region.addr();
    let usable = [PhysRange {
        base,
        len: 4 * fb + 1,
    }];
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    let e = unsafe { alloc.try_init(base, base as *mut u8, 16 * fb, &usable) };
    assert_eq!(e, Err(InitError::InvalidUsable { index: 0 }));
}

#[test]
fn init_unaligned_phys_base_errors() {
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(16 * fb, PS_256.bytes());
    let base = region.addr();
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    let e = unsafe { alloc.try_init(base + 1, base as *mut u8, 16 * fb, &[]) };
    assert_eq!(
        e,
        Err(InitError::Misaligned {
            required: PS_64.bytes()
        })
    );
}

#[test]
fn init_zero_total_frames_errors() {
    let region = OwnedRegion::new(PS_256.bytes(), PS_256.bytes());
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    let e = unsafe { alloc.try_init_region(region.addr(), region.addr() as *mut u8, 0) };
    assert_eq!(e, Err(InitError::InvalidSpan));
}

#[test]
fn err_leaves_allocator_reusable() {
    // A failed try_init must not consume the one-time init: a corrected retry
    // succeeds and the allocator works.
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(16 * fb, PS_256.bytes());
    let base = region.addr();
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);

    let bad = unsafe { alloc.try_init(base + 1, base as *mut u8, 16 * fb, &[]) };
    assert_eq!(
        bad,
        Err(InitError::Misaligned {
            required: PS_64.bytes()
        })
    );

    let ok = unsafe { alloc.try_init_region(base, base as *mut u8, 16 * fb) };
    assert_eq!(ok, Ok(()));
    let p = alloc
        .allocate_physical(PS_64, N1)
        .expect("alloc after retry");
    unsafe { alloc.deallocate_physical(PS_64, N1, p) };
}

#[test]
fn coalesce_none() {
    // Free a base frame whose buddy is still allocated: it stays a lone order-0
    // block and does not merge.
    let (alloc, _region, _base) = pool(4);
    let mut addrs = Vec::new();
    while let Ok(a) = alloc.allocate_physical(PS_64, N1) {
        addrs.push(a);
    }
    assert_eq!(addrs.len(), 4);
    assert_eq!(alloc.free_stats(), [0, 0, 0]);

    // addrs[1]'s buddy is addrs[0], still allocated -> exactly one free block.
    unsafe { alloc.deallocate_physical(PS_64, N1, addrs[1]) };
    assert_eq!(alloc.free_stats(), [1, 0, 0]);
    assert_eq!(alloc.free_bytes(), PS_64.bytes());

    for &a in &[addrs[0], addrs[2], addrs[3]] {
        unsafe { alloc.deallocate_physical(PS_64, N1, a) };
    }
}

#[test]
fn hole_refill_recovers_contiguous_region() {
    // Drain a max-order block one frame at a time, free every frame in a
    // scrambled order, and confirm they coalesce back into a single block.
    let fs = PS_64.bytes();
    let (alloc, _region, base) = pool(4);

    let mut addrs = Vec::new();
    while let Ok(a) = alloc.allocate_physical(PS_64, N1) {
        addrs.push(a);
    }
    assert_eq!(addrs.len(), 4);

    // Scrambled free order to exercise both buddy-merge directions.
    let order = [2, 0, 3, 1];
    for &i in &order {
        unsafe { alloc.deallocate_physical(PS_64, N1, addrs[i]) };
    }

    assert_eq!(
        alloc.free_stats(),
        [0, 0, 1],
        "scrambled frees must fully coalesce back to one block"
    );
    assert_eq!(alloc.free_bytes(), 4 * fs);

    // A full max-block allocation now succeeds (impossible without coalescing).
    let whole = alloc
        .allocate_physical(PS_256, N1)
        .expect("max-block alloc after coalesce");
    assert_eq!(whole, base);
    unsafe { alloc.deallocate_physical(PS_256, N1, whole) };
}

#[test]
fn hhdm_round_trip_and_coalesce() {
    let fs = PS_64.bytes();
    let huge = PS_256.bytes();
    // One max block under the simulated higher-half direct map.
    let region = OwnedRegion::new(fs * 4, huge);
    let phys_base = region.phys_addr();
    let alloc = ListBuddyAllocator::<ORDERS, HhdmProvenance>::new(PS_64);
    unsafe { alloc.init_region(phys_base, phys_base as *mut u8, fs * 4) };

    // Two order-1 halves of the block.
    let a = alloc.allocate_physical(PS_64, n(2)).expect("hhdm alloc");
    assert_eq!(a % fs, 0);
    assert_eq!(a, phys_base, "returned physical address, not virtual");
    let b = alloc.allocate_physical(PS_64, n(2)).expect("hhdm alloc 2");
    assert_eq!(b, phys_base + 2 * fs);

    unsafe { alloc.deallocate_physical(PS_64, n(2), b) };
    unsafe { alloc.deallocate_physical(PS_64, n(2), a) };
    assert_eq!(
        alloc.free_stats(),
        [0, 0, 1],
        "must coalesce under HHDM offset"
    );
    assert_eq!(alloc.free_bytes(), 4 * fs);
}

#[test]
fn request_exceeding_max_order_is_too_large() {
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    // PS_256 (order 2) * 2 = 512 B = 8 frames -> order 3 == ORDERS.
    assert_eq!(
        alloc.allocate_physical(PS_256, n(2)),
        Err(AllocError::RequestTooLarge)
    );
}

#[test]
fn multi_frame_count_rounds_up_to_order() {
    // count = 3 frames rounds up: frames=3 -> next_power_of_two=4 -> order 2, so a
    // single max block satisfies it and is fully consumed (one frame wasted).
    let mbs = PS_256.bytes();
    let region = OwnedRegion::new(mbs, mbs);
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    unsafe { alloc.init_region(region.addr(), region.addr() as *mut u8, mbs) };

    let count3 = n(3);
    let phys = alloc
        .allocate_physical(PS_64, count3)
        .expect("multi-frame alloc");
    assert_eq!(phys % mbs, 0, "order-2 block must be max-block aligned");
    assert!(
        alloc.allocate_physical(PS_64, N1).is_err(),
        "the rounded-up order-2 block consumed the whole pool"
    );

    // dealloc must replay the same (ps, count) contract.
    unsafe { alloc.deallocate_physical(PS_64, count3, phys) };
    let phys2 = alloc
        .allocate_physical(PS_64, count3)
        .expect("re-alloc after dealloc");
    assert_eq!(phys2, phys, "same block after dealloc");
    unsafe { alloc.deallocate_physical(PS_64, count3, phys2) };
}

#[test]
fn free_stats_split_and_merge() {
    // Allocating one order-0 frame from a single max block splits the whole way
    // down, leaving exactly one remainder block at each intermediate order; the
    // matching dealloc must merge all the way back.
    let (alloc, _region, _base) = pool(4);
    assert_eq!(
        alloc.free_stats(),
        [0, 0, 1],
        "one top-order block to start"
    );

    let phys = alloc.allocate_physical(PS_64, N1).expect("alloc failed");
    assert_eq!(
        alloc.free_stats(),
        [1, 1, 0],
        "split leaves one block at order 0 and order 1"
    );

    unsafe { alloc.deallocate_physical(PS_64, N1, phys) };
    assert_eq!(
        alloc.free_stats(),
        [0, 0, 1],
        "merges back to one top-order block"
    );
}

#[test]
fn greedy_add_partial_region() {
    // A region that does not start on a max-block boundary: [base+64, base+256),
    // i.e. 192 B one base-frame in. The greedy registration splits it into an
    // order-0 block at base+64 and an order-1 block at base+128 -> 3 base frames.
    let fs = PS_64.bytes();
    let mbs = PS_256.bytes();
    let region = OwnedRegion::new(mbs, mbs);
    let partial_base = region.addr() + fs;
    let partial_len = mbs - fs; // 192 B
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(PS_64);
    unsafe { alloc.init_region(partial_base, partial_base as *mut u8, partial_len) };

    assert_eq!(
        alloc.free_stats(),
        [1, 1, 0],
        "greedy order-0 + order-1 decomposition"
    );
    assert_eq!(alloc.free_bytes(), 3 * fs);

    // Exactly three order-0 frames are available, then exhaustion.
    let a = alloc.allocate_physical(PS_64, N1).expect("frame 0");
    let b = alloc.allocate_physical(PS_64, N1).expect("frame 1");
    let c = alloc.allocate_physical(PS_64, N1).expect("frame 2");
    assert!(
        alloc.allocate_physical(PS_64, N1).is_err(),
        "pool exhausted after 3 order-0 allocs"
    );

    for p in [a, b, c] {
        unsafe { alloc.deallocate_physical(PS_64, N1, p) };
    }
}

#[cfg(audit)]
#[test]
#[should_panic(expected = "misaligned")]
fn audit_detects_misaligned_block() {
    // Own every frame, then re-register the frame at base+64 in order 1, whose
    // 128 B block size it is not aligned to. audit must reject the misalignment.
    let (alloc, _region, base) = pool(4);
    let mut held = Vec::new();
    while let Ok(a) = alloc.allocate_physical(PS_64, N1) {
        held.push(a);
    }
    let target = base + PS_64.bytes();
    assert!(held.contains(&target));
    alloc.corrupt_push_block(1, target);
    alloc.run_audit();
}
