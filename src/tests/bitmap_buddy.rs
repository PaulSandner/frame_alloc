//! White-box, bitmap-buddy-specific tests.
//!
//! Allocator-agnostic API conformance (alloc/dealloc round-trips, holes, stats
//! invariants, concurrency) and the randomised occupancy oracle live in the
//! external black-box suite under `tests/`. 

use crate::tests::common::{N1, OwnedRegion, n};
use crate::{
    AllocError, AllocatorStats, BitmapBuddyAllocator, PageSize, PhysRange, PhysicalAllocator,
    RegionInit,
};
use alloc::vec::Vec;

const PS_64: PageSize = PageSize::from_log2(6);
const PS_256: PageSize = PageSize::from_log2(8);
const ORDERS: usize = 3;

// `new` must be `const fn`.
static _STATIC_BITMAP: BitmapBuddyAllocator<ORDERS> = BitmapBuddyAllocator::new(PS_64);

/// Build a fully-usable `frames`-frame pool aligned to the max block, returning
/// the allocator and its backing region (which must outlive the allocator — the
/// bitmap pointer lives inside it).
fn pool(frames: usize) -> (BitmapBuddyAllocator<ORDERS>, OwnedRegion) {
    let region = OwnedRegion::new(frames * PS_64.bytes(), PS_256.bytes());
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    unsafe { alloc.init_region(region.addr(), region.addr() as *mut u8, frames * PS_64.bytes()) };
    (alloc, region)
}

#[test]
fn reserved_frames_carved_from_pool() {
    let fs = PS_64.bytes();
    let frames = 8;
    let region = OwnedRegion::new(fs * frames, PS_256.bytes());
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    unsafe { alloc.init_region(region.addr(), region.addr() as *mut u8, fs * frames) };

    // The bitmap lives inside the pool, so at least one frame is consumed and
    // never handed out — total_bytes/free_bytes exclude it.
    let reserved = alloc.reserved_frames();
    assert!(reserved >= 1, "bitmap must occupy at least one frame");
    assert_eq!(
        alloc.total_bytes(),
        (frames - reserved) * fs,
        "total excludes the in-pool bitmap frames"
    );
    assert_eq!(
        alloc.free_bytes(),
        (frames - reserved) * fs,
        "a fresh pool is fully free apart from the bitmap"
    );
}

#[test]
fn reserved_frames_zero_before_init() {
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    assert_eq!(alloc.reserved_frames(), 0, "no reservation before init");
}

#[test]
fn free_stats_split_and_merge() {
    let fb = PS_64.bytes();
    let span = 8 * fb;
    let region = OwnedRegion::new(span, PS_256.bytes());
    let base = region.addr();
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);

    // Range [0,1) hosts the (one-frame) bitmap; range [4,8) is one order-2 block.
    let usable = [
        PhysRange { base, len: fb },
        PhysRange {
            base: base + 4 * fb,
            len: 4 * fb,
        },
    ];
    unsafe { alloc.init(base, base as *mut u8, span, &usable) };
    assert_eq!(
        alloc.free_stats(),
        [0, 0, 1],
        "the leftover range is a single top-order block"
    );

    let p = alloc.allocate_physical(PS_64, N1).expect("order-0 alloc");
    assert_eq!(p, base + 4 * fb, "served from the order-2 block");
    assert_eq!(
        alloc.free_stats(),
        [1, 1, 0],
        "split leaves one block at order 0 and order 1"
    );

    unsafe { alloc.deallocate_physical(PS_64, N1, p) };
    assert_eq!(
        alloc.free_stats(),
        [0, 0, 1],
        "merges back to one top-order block"
    );
}

#[test]
fn phantom_origin_reserves_unaligned_prefix() {
    // Real usable RAM starts one base frame into a max block, so its base is not
    // max-page aligned. `phantom_origin` rounds the coordinate origin down; the
    // gap [phys_base, real_base) is a phantom prefix that must never be handed out.
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(8 * fb, PS_256.bytes());
    let aligned = region.addr();
    let real_base = aligned + fb; // offset 64 B — not 256-aligned
    let real_len = 4 * fb;

    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64); // max_page = 256
    let (phys_base, span) = alloc.phantom_origin(real_base, real_len);
    assert_eq!(
        phys_base, aligned,
        "origin rounds down to the max-page boundary"
    );
    assert_eq!(
        span,
        fb + real_len,
        "span covers the phantom prefix plus real RAM"
    );

    unsafe {
        alloc.init(
            phys_base,
            phys_base as *mut u8,
            span,
            &[PhysRange {
                base: real_base,
                len: real_len,
            }],
        )
    };

    // Everything handed out lies inside the real RAM; never the phantom prefix
    // [aligned, real_base) nor beyond real RAM.
    let mut handed = Vec::new();
    while let Ok(p) = alloc.allocate_physical(PS_64, N1) {
        assert!(
            (real_base..real_base + real_len).contains(&p),
            "handed out a phantom-prefix or out-of-range frame {p:#x}"
        );
        handed.push(p);
    }
    assert!(!handed.is_empty(), "real RAM must yield at least one frame");
}

#[test]
#[should_panic(expected = "ORDERS must be > 0")]
fn zero_orders_panics() {
    // Call `with_max_page` directly: `new` would first underflow computing the
    // default max block for ORDERS = 0, panicking for a different reason.
    let _ = BitmapBuddyAllocator::<0>::with_max_page(PS_64, PS_64);
}

#[test]
#[should_panic(expected = "max_page must be in base_frame")]
fn max_page_above_top_block_panics() {
    // max_page log2 = 9 == base.log2()(6) + ORDERS(3); the guard requires it to be
    // strictly less, so this is out of range.
    let _ = BitmapBuddyAllocator::<ORDERS>::with_max_page(PS_64, PageSize::from_log2(9));
}

#[test]
#[should_panic(expected = "deallocate_physical: invalid page size or count")]
fn dealloc_invalid_page_size_panics() {
    const PS_32: PageSize = PageSize::from_log2(5);
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(fb * 4, PS_256.bytes());
    let base = region.addr();
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    unsafe { alloc.init_region(base, base as *mut u8, fb * 4) };
    unsafe { alloc.deallocate_physical(PS_32, N1, base) };
}

#[test]
fn managed_frames_not_written() {
    let fs = PS_64.bytes();
    let total = 8;
    let region = OwnedRegion::new(fs * total, PS_256.bytes());
    let base = region.addr();
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    unsafe { alloc.init_region(base, base as *mut u8, fs * total) };

    // A whole-span init hosts the bitmap at the span start, so allocatable frames
    // begin after `reserved` frames.
    let reserved = alloc.reserved_frames();
    let alloc_start = base + reserved * fs;
    let alloc_bytes = (total - reserved) * fs;
    let slice: &mut [u8] = unsafe {
        core::slice::from_raw_parts_mut(
            core::ptr::with_exposed_provenance_mut(alloc_start),
            alloc_bytes,
        )
    };
    slice.fill(0xAB);

    // Drain the whole allocatable pool and return it.
    let mut addrs = Vec::new();
    while let Ok(p) = alloc.allocate_physical(PS_64, N1) {
        addrs.push(p);
    }
    for &p in &addrs {
        unsafe { alloc.deallocate_physical(PS_64, N1, p) };
    }

    assert!(
        slice.iter().all(|&b| b == 0xAB),
        "allocator wrote into managed (non-bitmap) frames"
    );
}

#[test]
fn adjacent_add_regions_merge() {
    // Donate an order-2 block back in two adjacent order-1 halves: the second
    // add_region must detect the freed buddy and merge them into one order-2
    // block via the lock-free dealloc path.
    let half = PS_256.bytes() / 2;
    let (alloc, _region) = pool(16);

    // Grab every order-2 block so the one we donate back is the only free one.
    let mut blocks = Vec::new();
    while let Ok(b) = alloc.allocate_physical(PS_256, N1) {
        blocks.push(b);
    }
    let block = *blocks.first().expect("at least one order-2 block");

    unsafe { alloc.add_region(block, half) };
    unsafe { alloc.add_region(block + half, half) };

    let merged = alloc
        .allocate_physical(PS_256, N1)
        .expect("merged block not available after adjacent add_region");
    assert_eq!(merged, block, "halves must merge back into one order-2 block");

    unsafe { alloc.deallocate_physical(PS_256, N1, merged) };
    for b in blocks.into_iter().skip(1) {
        unsafe { alloc.deallocate_physical(PS_256, N1, b) };
    }
}

#[test]
fn multi_frame_count_rounds_up_to_order() {
    // count = 3 frames rounds up to the next power of two (4 = order 2), so a
    // single max block satisfies it and is returned max-block aligned.
    let fb = PS_64.bytes();
    let (alloc, _region) = pool(8);

    let count3 = n(3);
    let phys = alloc
        .allocate_physical(PS_64, count3)
        .expect("multi-frame alloc");
    assert_eq!(phys % (4 * fb), 0, "order-2 block must be 4-frame aligned");

    // dealloc must replay the same (ps, count) contract.
    unsafe { alloc.deallocate_physical(PS_64, count3, phys) };
    let phys2 = alloc
        .allocate_physical(PS_64, count3)
        .expect("re-alloc after dealloc");
    assert_eq!(phys2, phys, "same block after dealloc");
    unsafe { alloc.deallocate_physical(PS_64, count3, phys2) };
}

#[test]
fn request_exceeding_max_order_is_too_large() {
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    // PS_256 (order 2) * 2 = 512 B = 8 frames -> order 3 == ORDERS. Rejected
    // before any pool access, so no init is required.
    assert_eq!(
        alloc.allocate_physical(PS_256, n(2)),
        Err(AllocError::RequestTooLarge)
    );
}

#[test]
#[should_panic(expected = "total_frames must be > 0")]
fn init_zero_total_frames_panics() {
    let region = OwnedRegion::new(PS_256.bytes(), PS_256.bytes());
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    unsafe { alloc.init_region(region.addr(), region.addr() as *mut u8, 0) };
}

#[test]
#[should_panic(expected = "phys_base must be aligned to base_frame.bytes()")]
fn init_unaligned_phys_base_panics() {
    let span = 8 * PS_64.bytes();
    let region = OwnedRegion::new(span, PS_256.bytes());
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    // phys_base + 1 is not even base-frame aligned.
    unsafe { alloc.init_region(region.addr() + 1, region.addr() as *mut u8, span) };
}

#[test]
#[should_panic(expected = "phys_base must be aligned to max_page")]
fn init_phys_base_not_max_aligned_panics() {
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(8 * fb, PS_256.bytes());
    let base = region.addr();
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    // base + one frame is base-frame aligned but not max_page (256 B) aligned.
    unsafe { alloc.init_region(base + fb, base as *mut u8, 7 * fb) };
}

#[test]
#[should_panic(expected = "falls outside the initialised span")]
fn add_usable_out_of_span_panics() {
    let total = 16;
    let (alloc, region) = pool(total);
    let base = region.addr();
    // One frame past the end of the initialised span.
    unsafe { alloc.add_usable(base + total * PS_64.bytes(), PS_64.bytes()) };
}

#[test]
#[should_panic(expected = "call init before deallocate")]
fn dealloc_on_uninit_panics() {
    let alloc = BitmapBuddyAllocator::<ORDERS>::new(PS_64);
    unsafe { alloc.deallocate_physical(PS_64, N1, PS_64.bytes()) };
}

#[cfg(audit)]
#[test]
#[should_panic(expected = "both free (should have merged)")]
fn audit_detects_unmerged_buddies() {
    // Order-0 block 1 (frame 1) is free after init; force its buddy (block 0,
    // the bitmap frame) free too — two free order-0 buddies the merge machinery
    // must never leave.
    let (alloc, _region) = pool(8);
    alloc.corrupt_set_free_bit(0, 0);
    alloc.run_audit();
}

#[cfg(audit)]
#[test]
#[should_panic(expected = "stray free bit")]
fn audit_detects_stray_bit() {
    // Order 0 has 8 blocks (bits 0..8); bit 60 lies in the word's padding tail.
    let (alloc, _region) = pool(8);
    alloc.corrupt_set_free_bit(0, 60);
    alloc.run_audit();
}
