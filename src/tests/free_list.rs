//! White-box, free-list-specific tests.
//!
//! Allocator-agnostic API conformance (alloc/dealloc round-trips, holes, stats
//! invariants, concurrency) and the randomised occupancy oracle live in the
//! external black-box suite under `tests/`.

extern crate std;

use crate::tests::common::{HhdmProvenance, N1, OwnedRegion, TestProvenance, n};
use crate::{
    AllocatorStats, FreeListAllocator, InitError, PageSize, PhysRange, PhysicalAllocator,
    RegionInit,
};
use alloc::vec::Vec;
use core::num::NonZeroUsize;

pub const PS_64: PageSize = PageSize::from_log2(6);
pub const PS_256: PageSize = PageSize::from_log2(8);

// `new` must be `const fn`.
static _STATIC_FREE: FreeListAllocator<TestProvenance> = FreeListAllocator::new(PS_64);

/// Helper: build an allocator over `frames` base-frames and return it plus the
/// region (kept alive by the caller) and the physical base.
fn pool(frames: usize) -> (FreeListAllocator<TestProvenance>, OwnedRegion, usize) {
    let fs = PS_64.bytes();
    let region = OwnedRegion::new(fs * frames, fs);
    let base = region.addr();
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
    unsafe { alloc.init_region(base, base as *mut u8, fs * frames) };
    (alloc, region, base)
}

#[test]
fn stats_total_largest_and_free_bytes() {
    let fs = PS_64.bytes();
    let (alloc, _region, base) = pool(8);

    assert_eq!(alloc.total_bytes(), 8 * fs, "registered capacity");
    assert_eq!(alloc.largest_free_run(), 8);
    assert_eq!(alloc.largest_free_bytes(), 8 * fs);

    // Split off a chunk; largest free run shrinks but total_bytes must not.
    let a = alloc
        .allocate_physical(PS_64, n(3))
        .expect("alloc 3 frames");
    assert_eq!(a, base);
    assert_eq!(alloc.largest_free_run(), 5, "remaining run after split");
    assert_eq!(alloc.largest_free_bytes(), 5 * fs);
    assert_eq!(
        alloc.total_bytes(),
        8 * fs,
        "total_bytes must not shrink on alloc"
    );

    unsafe { alloc.deallocate_physical(PS_64, n(3), a) };
    assert_eq!(
        alloc.largest_free_run(),
        8,
        "coalesces back to the full pool"
    );
    assert_eq!(
        alloc.total_bytes(),
        8 * fs,
        "total_bytes unaffected by dealloc"
    );
}

#[test]
#[should_panic(expected = "base page size too small to hold a FreeNode")]
fn base_too_small_panics() {
    // shift=4 -> 16 B, smaller than size_of::<FreeNode>() = 24 B on 64-bit.
    let _ = FreeListAllocator::<TestProvenance>::new(PageSize::from_log2(4));
}

#[test]
#[should_panic(expected = "dealloc: invalid page size or count")]
fn dealloc_invalid_page_size_panics() {
    const PS_32: PageSize = PageSize::from_log2(5);
    let (alloc, _region, base) = pool(4);
    unsafe { alloc.deallocate_physical(PS_32, N1, base) };
}

#[test]
#[should_panic(expected = "dealloc: phys not aligned to ps")]
fn dealloc_misaligned_phys_panics() {
    let (alloc, _region, _base) = pool(4);
    let a = alloc.allocate_physical(PS_64, N1).expect("alloc failed");
    unsafe { alloc.deallocate_physical(PS_64, N1, a + 1) };
}

#[test]
#[should_panic(expected = "freed run overlaps following free run (double free?)")]
fn double_free_succ_overlap_panics() {
    let (alloc, _region, _base) = pool(8);
    let a = alloc.allocate_physical(PS_64, N1).expect("alloc failed");
    unsafe { alloc.deallocate_physical(PS_64, N1, a) };
    unsafe { alloc.deallocate_physical(PS_64, N1, a) };
}

#[test]
#[should_panic(expected = "freed run overlaps preceding free run (double free?)")]
fn double_free_pred_overlap_panics() {
    let (alloc, _region, _base) = pool(3);
    let mut addrs = Vec::new();
    while let Ok(a) = alloc.allocate_physical(PS_64, N1) {
        addrs.push(a);
    }
    assert_eq!(addrs.len(), 3);

    unsafe { alloc.deallocate_physical(PS_64, N1, addrs[0]) };
    unsafe { alloc.deallocate_physical(PS_64, N1, addrs[1]) };
    unsafe { alloc.deallocate_physical(PS_64, N1, addrs[1]) };
}

#[test]
fn coalesce_none() {
    let (alloc, _region, _base) = pool(5);
    // Drain everything into separate single-frame allocations.
    let mut addrs = Vec::new();
    while let Ok(a) = alloc.allocate_physical(PS_64, N1) {
        addrs.push(a);
    }
    assert_eq!(addrs.len(), 5);
    assert_eq!(alloc.free_run_count(), 0);

    // Free a middle frame (neighbours still allocated) -> exactly one run.
    unsafe { alloc.deallocate_physical(PS_64, N1, addrs[2]) };
    assert_eq!(alloc.free_run_count(), 1);
    assert_eq!(alloc.free_bytes(), PS_64.bytes());

    for &a in &[addrs[0], addrs[1], addrs[3], addrs[4]] {
        unsafe { alloc.deallocate_physical(PS_64, N1, a) };
    }
}

#[test]
fn coalesce_left_right_both() {
    let fs = PS_64.bytes();
    let (alloc, _region, base) = pool(4);
    // Drain to four single frames at known addresses base+0 ... base+3*fs.
    let mut addrs = Vec::new();
    while let Ok(a) = alloc.allocate_physical(PS_64, N1) {
        addrs.push(a);
    }
    addrs.sort_unstable();
    assert_eq!(
        addrs,
        std::vec![base, base + fs, base + 2 * fs, base + 3 * fs]
    );

    // Free frame 0, then frame 1 (adjacent on the LEFT) -> merge-left into one run.
    unsafe { alloc.deallocate_physical(PS_64, N1, addrs[0]) };
    unsafe { alloc.deallocate_physical(PS_64, N1, addrs[1]) };
    assert_eq!(alloc.free_run_count(), 1, "merge-left should give one run");
    assert_eq!(alloc.free_bytes(), 2 * fs);

    // Free frame 3, then frame 2 (adjacent on the RIGHT of the new node) -> merge-right.
    unsafe { alloc.deallocate_physical(PS_64, N1, addrs[3]) };
    assert_eq!(alloc.free_run_count(), 2);
    unsafe { alloc.deallocate_physical(PS_64, N1, addrs[2]) };
    // Now [0,1] and [2,3] are adjacent -> everything coalesces to one run.
    assert_eq!(
        alloc.free_run_count(),
        1,
        "merge-both should collapse to a single run"
    );
    assert_eq!(alloc.free_bytes(), 4 * fs);

    // The recovered run must serve a 4-frame contiguous allocation.
    let big = alloc
        .allocate_physical(PS_64, n(4))
        .expect("contiguous alloc after coalesce");
    assert_eq!(big, base);
    unsafe { alloc.deallocate_physical(PS_64, n(4), big) };
}

#[test]
fn hole_refill_recovers_contiguous_region() {
    // Drain a region one frame at a time, free all frames, then allocate the whole region back.
    let fs = PS_64.bytes();
    const N: usize = 16;
    let (alloc, _region, base) = pool(N);

    let mut addrs = Vec::new();
    while let Ok(a) = alloc.allocate_physical(PS_64, N1) {
        addrs.push(a);
    }
    assert_eq!(addrs.len(), N);

    // Exercise all merge directions.
    let order = [7, 0, 15, 8, 3, 1, 2, 14, 9, 13, 4, 6, 5, 10, 12, 11];
    for &i in &order {
        unsafe { alloc.deallocate_physical(PS_64, N1, addrs[i]) };
    }

    assert_eq!(
        alloc.free_run_count(),
        1,
        "scrambled frees must fully coalesce back to one run"
    );
    assert_eq!(alloc.free_bytes(), N * fs);

    // A full-region contiguous allocation now succeeds (impossible without coalescing).
    let whole = alloc
        .allocate_physical(PS_64, n(N))
        .expect("whole-region alloc");
    assert_eq!(whole, base);
    unsafe { alloc.deallocate_physical(PS_64, n(N), whole) };
}

#[test]
fn large_page_aligned_alloc() {
    let fs = PS_64.bytes();
    let huge = PS_256.bytes();
    let frames = 16;
    let region = OwnedRegion::new(fs * frames, huge);
    let base = region.addr();
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
    unsafe { alloc.init_region(base, base as *mut u8, fs * frames) };

    // Allocate one 64-B frame first so the remaining run starts UNALIGNED to 256,
    // forcing the head-split path (head_frames > 0).
    let small = alloc.allocate_physical(PS_64, N1).expect("small alloc");
    assert_eq!(small, base);

    let page = alloc
        .allocate_physical(PS_256, N1)
        .expect("huge-page alloc");
    assert_eq!(page % huge, 0, "huge page must be 256-B aligned");
    assert_eq!(page, base + huge, "expected next aligned boundary");

    // Free everything; region must fully reassemble.
    unsafe { alloc.deallocate_physical(PS_256, N1, page) };
    unsafe { alloc.deallocate_physical(PS_64, N1, small) };
    assert_eq!(alloc.free_run_count(), 1);
    assert_eq!(alloc.free_bytes(), fs * frames);
}

#[test]
fn large_page_exhaustion_and_no_max_size() {
    let fs = PS_64.bytes();
    let frames = 64;
    let region = OwnedRegion::new(fs * frames, fs);
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
    unsafe { alloc.init_region(region.addr(), region.addr() as *mut u8, fs * frames) };

    let all = alloc
        .allocate_physical(PS_64, n(frames))
        .expect("whole pool in one alloc");
    assert!(
        alloc.allocate_physical(PS_64, N1).is_err(),
        "pool should be empty"
    );
    unsafe { alloc.deallocate_physical(PS_64, n(frames), all) };
}

#[test]
fn hhdm_round_trip_and_coalesce() {
    let fs = PS_64.bytes();
    let frames = 8;
    let region = OwnedRegion::new(fs * frames, fs);
    let phys_base = region.phys_addr();
    let alloc = FreeListAllocator::<HhdmProvenance>::new(PS_64);
    unsafe { alloc.init_region(phys_base, phys_base as *mut u8, fs * frames) };

    let a = alloc.allocate_physical(PS_64, n(2)).expect("hhdm alloc");
    assert_eq!(a % fs, 0);
    assert_eq!(a, phys_base, "returned physical address, not virtual");
    let b = alloc.allocate_physical(PS_64, n(2)).expect("hhdm alloc 2");
    assert_eq!(b, phys_base + 2 * fs);

    unsafe { alloc.deallocate_physical(PS_64, n(2), b) };
    unsafe { alloc.deallocate_physical(PS_64, n(2), a) };
    assert_eq!(alloc.free_run_count(), 1, "must coalesce under HHDM offset");
    assert_eq!(alloc.free_bytes(), fs * frames);
}

#[test]
fn adjacent_add_regions_merge() {
    let fs = PS_64.bytes();
    let region = OwnedRegion::new(fs * 8, fs);
    let base = region.addr();
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
    // Register the two halves separately, low half second, to exercise both
    // merge directions during registration.
    unsafe { alloc.init_region(base + 4 * fs, (base + 4 * fs) as *mut u8, 4 * fs) };
    unsafe { alloc.add_usable(base, 4 * fs) };
    assert_eq!(
        alloc.free_run_count(),
        1,
        "adjacent add_region calls must coalesce"
    );
    let whole = alloc
        .allocate_physical(PS_64, n(8))
        .expect("alloc spanning both regions");
    assert_eq!(whole, base);
    unsafe { alloc.deallocate_physical(PS_64, n(8), whole) };
}

/// Recomputes the expected free list as the complement of `live` within
/// `[base, base + total_frames * fs)` and asserts it matches the allocator's
/// actual runs exactly — subsumes conservation, ordering, full coalescing, and bounds.
fn check_invariants(
    alloc: &FreeListAllocator<TestProvenance>,
    base: usize,
    total_frames: usize,
    fs: usize,
    live: &[(usize, usize)],
) {
    let span_end = base + total_frames * fs;

    let mut live_sorted = live.to_vec();
    live_sorted.sort_by_key(|&(addr, _)| addr);

    let mut expected = Vec::new();
    let mut cursor = base;
    for &(addr, count) in &live_sorted {
        let len = count * fs;
        assert!(
            addr >= cursor && addr + len <= span_end,
            "check_invariants: live ranges overlap or escape the span (bug in test, not allocator)"
        );
        if addr > cursor {
            expected.push((cursor, (addr - cursor) / fs));
        }
        cursor = addr + len;
    }
    if cursor < span_end {
        expected.push((cursor, (span_end - cursor) / fs));
    }

    assert_eq!(
        alloc.free_runs(),
        expected,
        "free list does not match expected complement of live ranges"
    );
}

#[test]
fn invariant_holds_after_random_ops() {
    // Deterministic xorshift; alloc/free random sizes across two page sizes
    // and assert the list stays strictly address-ordered with no two
    // physically-adjacent runs, and that no frame is ever lost or duplicated.
    let fs = PS_64.bytes();
    const FRAMES: usize = 256;
    let region = OwnedRegion::new(fs * FRAMES, fs);
    let base = region.addr();
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
    unsafe { alloc.init_region(base, base as *mut u8, fs * FRAMES) };

    let mut rng: u64 = 0x9e3779b97f4a7c15;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // Track live allocations as the exact (phys, page_size, count) triple
    // passed to allocate_physical, so dealloc replays the same contract
    let mut live: Vec<(usize, PageSize, NonZeroUsize)> = Vec::new();

    for _ in 0..4000 {
        let do_alloc = live.is_empty() || (next() & 1 == 0);
        if do_alloc {
            let ps = if next() & 1 == 0 { PS_64 } else { PS_256 };
            let count = n(1 + (next() as usize % 8));
            if let Ok(a) = alloc.allocate_physical(ps, count) {
                let span = ps.bytes() * count.get();
                // Returned block must not overlap any live allocation.
                for &(p, p_ps, p_count) in &live {
                    let p_span = p_ps.bytes() * p_count.get();
                    assert!(
                        a + span <= p || p + p_span <= a,
                        "allocator handed out overlapping memory"
                    );
                }
                live.push((a, ps, count));
            }
        } else {
            let idx = next() as usize % live.len();
            let (p, ps, count) = live.swap_remove(idx);
            unsafe { alloc.deallocate_physical(ps, count, p) };
        }

        let live_frames: Vec<(usize, usize)> = live
            .iter()
            .map(|&(p, ps, count)| (p, (ps.bytes() / fs) * count.get()))
            .collect();
        check_invariants(&alloc, base, FRAMES, fs, &live_frames);
    }

    for (p, ps, count) in live.drain(..) {
        unsafe { alloc.deallocate_physical(ps, count, p) };
    }
    assert_eq!(alloc.free_run_count(), 1, "pool must reassemble to one run");
    assert_eq!(alloc.free_bytes(), FRAMES * fs);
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
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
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
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
    let e = unsafe { alloc.try_init(base, base as *mut u8, 16 * fb, &usable) };
    assert_eq!(e, Err(InitError::InvalidUsable { index: 1 }));
}

#[test]
fn empty_range_errors() {
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(16 * fb, PS_256.bytes());
    let base = region.addr();
    let usable = [PhysRange { base, len: 0 }];
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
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
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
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
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
    let e = unsafe { alloc.try_init(base, base as *mut u8, 16 * fb, &usable) };
    assert_eq!(e, Err(InitError::InvalidUsable { index: 0 }));
}

#[test]
fn init_unaligned_phys_base_errors() {
    let fb = PS_64.bytes();
    let region = OwnedRegion::new(16 * fb, PS_256.bytes());
    let base = region.addr();
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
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
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);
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
    let alloc = FreeListAllocator::<TestProvenance>::new(PS_64);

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

#[cfg(audit)]
#[test]
#[should_panic(expected = "not strictly ascending or not coalesced")]
fn audit_detects_noncoalesced_runs() {
    // Drain the pool so we own the frames, then install two physically-adjacent
    // free runs without coalescing. audit must reject the missed merge.
    let (alloc, _region, base) = pool(4);
    while alloc.allocate_physical(PS_64, N1).is_ok() {}
    alloc.corrupt_install_contiguous_runs(base);
    alloc.run_audit();
}
