//! Property / oracle tests: randomised alloc/free sequences checked against an
//! independent reference model of frame occupancy.
//!
//! This test checks each allocator against a model built from first
//! principles (a set of occupied frame addresses), so any genuine aliasing,
//! out-of-range, or leak bug is caught regardless of how the allocator is
//! implemented.
//!
//! The model-checked invariants, on every operation:
//!
//! * **No aliasing** — an allocation never returns a frame that another live
//!   allocation already holds. This is the cardinal allocator bug; the occupancy
//!   set catches it directly, with a wide detection window (frames stay marked for
//!   as long as the allocation is live).
//! * **In range** — every returned frame lies inside the registered pool.
//! * **Frame alignment** — every returned address is base-frame aligned.
//! * **Conservation** — after freeing everything, the full allocatable count is
//!   recoverable (nothing leaked).
//!
//! Requests use power-of-two frame counts, so a buddy's power-of-two rounding and
//! a list's exact sizing both consume exactly `count` contiguous frames — keeping
//! the oracle allocator-agnostic.

extern crate std;

use crate::allocator::PhysRange;
use crate::tests::common::{HhdmProvenance, OwnedRegion, TestProvenance, n};
use crate::{FreeListAllocator, ListBuddyAllocator, PageSize, PhysicalAllocator, RegionInit};
use std::collections::HashSet;

const BASE: PageSize = PageSize::from_log2(6);
const ORDERS: usize = 4;
const FRAMES: usize = 256;
const STEPS: usize = 50_000;

const SEEDS: [u64; 6] = [
    0x1D4C_E550_4242_1AD1,
    0x9E37_79B9_7F4A_7C15,
    0xD1B5_4A32_D192_ED03,
    0xA076_1D64_78BD_642F,
    0xE703_7ED1_A0B4_28DB,
    0x2545_F491_4F6C_DD1D,
];

fn max_block() -> usize {
    BASE.bytes() << (ORDERS - 1)
}

/// Drive `a` through a randomised power-of-two alloc/free churn seeded by `seed`,
/// checking the occupancy invariants on every step. `usable` is the set of
/// `[lo, hi)` byte ranges that may legitimately be handed out (one entry for a
/// contiguous pool, several for a holed memory map); every returned block must
/// lie entirely within one of them — never in a hole.
///
/// Leaves the pool fully free again on return, so the same allocator can be
/// replayed under several seeds.
fn oracle_churn<A: PhysicalAllocator>(a: &A, usable: &[(usize, usize)], seed: u64) {
    let fb = BASE.bytes();
    let mut occupied: HashSet<usize> = HashSet::new();
    let mut live: std::vec::Vec<(usize, usize)> = std::vec::Vec::new();
    let mut rng = seed;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for step in 0..STEPS {
        let do_alloc = live.is_empty() || (next() & 1 == 0);
        if do_alloc {
            let count = 1usize << ((next() as usize) % ORDERS);
            if let Ok(addr) = a.allocate_physical(BASE, n(count)) {
                assert_eq!(
                    addr % fb,
                    0,
                    "step {step}: address {addr:#x} not frame-aligned"
                );
                let end = addr + count * fb;
                assert!(
                    usable.iter().any(|&(lo, hi)| addr >= lo && end <= hi),
                    "step {step}: block [{addr:#x}, {end:#x}) is not contained in any usable range \
                     (fell in a hole or outside the pool)"
                );
                for f in 0..count {
                    let fa = addr + f * fb;
                    assert!(
                        occupied.insert(fa),
                        "step {step}: ALIASING — frame {fa:#x} already held by a live allocation"
                    );
                }
                live.push((addr, count));
            }
        } else {
            let idx = (next() as usize) % live.len();
            let (addr, count) = live.swap_remove(idx);
            for f in 0..count {
                occupied.remove(&(addr + f * fb));
            }
            unsafe { a.deallocate_physical(BASE, n(count), addr) };
        }
    }

    // Conservation: free everything still live, then confirm full recovery.
    for &(addr, count) in &live {
        unsafe { a.deallocate_physical(BASE, n(count), addr) };
    }
    let mut recovered: std::vec::Vec<usize> = std::vec::Vec::new();
    while let Ok(addr) = a.allocate_physical(BASE, n(1)) {
        recovered.push(addr);
    }
    let expected: usize = usable.iter().map(|&(lo, hi)| (hi - lo) / fb).sum();
    assert_eq!(
        recovered.len(),
        expected,
        "frames leaked: recovered {} of {expected}",
        recovered.len()
    );

    // Return everything so the pool is fully free (and re-coalesced) again,
    // ready for the next seed's replay on this same allocator.
    for addr in recovered {
        unsafe { a.deallocate_physical(BASE, n(1), addr) };
    }
}

#[test]
fn list_buddy_matches_occupancy_oracle() {
    let region = OwnedRegion::new(FRAMES * BASE.bytes(), max_block());
    let a = ListBuddyAllocator::<ORDERS, TestProvenance>::new(BASE);
    unsafe {
        a.init_region(
            region.addr(),
            region.addr() as *mut u8,
            FRAMES * BASE.bytes(),
        )
    };
    let usable = [(region.addr(), region.addr() + FRAMES * BASE.bytes())];
    for &seed in &SEEDS {
        oracle_churn(&a, &usable, seed);
    }
}

#[test]
fn list_buddy_matches_occupancy_oracle_hhdm() {
    let span = FRAMES * BASE.bytes();
    let region = OwnedRegion::new(span, max_block());
    let virt = region.addr();
    let phys_base = region.phys_addr();
    let a = ListBuddyAllocator::<ORDERS, HhdmProvenance>::new(BASE);
    unsafe {
        a.init(
            phys_base,
            virt as *mut u8,
            span,
            &[PhysRange {
                base: phys_base,
                len: span,
            }],
        )
    };
    let usable = [(phys_base, phys_base + span)];
    for &seed in &SEEDS {
        oracle_churn(&a, &usable, seed);
    }
}

#[test]
fn free_list_matches_occupancy_oracle() {
    let region = OwnedRegion::new(FRAMES * BASE.bytes(), max_block());
    let a = FreeListAllocator::<TestProvenance>::new(BASE);
    unsafe {
        a.init_region(
            region.addr(),
            region.addr() as *mut u8,
            FRAMES * BASE.bytes(),
        )
    };
    let usable = [(region.addr(), region.addr() + FRAMES * BASE.bytes())];
    for &seed in &SEEDS {
        oracle_churn(&a, &usable, seed);
    }
}

#[test]
fn free_list_matches_occupancy_oracle_hhdm() {
    let span = FRAMES * BASE.bytes();
    let region = OwnedRegion::new(span, max_block());
    let virt = region.addr();
    let phys_base = region.phys_addr();
    let a = FreeListAllocator::<HhdmProvenance>::new(BASE);
    unsafe {
        a.init(
            phys_base,
            virt as *mut u8,
            span,
            &[PhysRange {
                base: phys_base,
                len: span,
            }],
        )
    };
    let usable = [(phys_base, phys_base + span)];
    for &seed in &SEEDS {
        oracle_churn(&a, &usable, seed);
    }
}

/// Build a holed span: a max-block-aligned region of `total` frames with a hole
/// punched at `[hole_lo_frame, hole_hi_frame)`. Returns the two usable byte
/// ranges (sorted) for the oracle to validate against.
fn holed_usable(base: usize, total: usize, hole_lo: usize, hole_hi: usize) -> [(usize, usize); 2] {
    let fb = BASE.bytes();
    [
        (base, base + hole_lo * fb),
        (base + hole_hi * fb, base + total * fb),
    ]
}

#[test]
fn list_buddy_matches_occupancy_oracle_holed() {
    // Hole straddling the interior; both sides max-block aligned so merges work.
    let (hlo, hhi) = (64, 96);
    let region = OwnedRegion::new(FRAMES * BASE.bytes(), max_block());
    let base = region.addr();
    let fb = BASE.bytes();
    let usable = holed_usable(base, FRAMES, hlo, hhi);
    let ranges = [
        PhysRange {
            base,
            len: hlo * fb,
        },
        PhysRange {
            base: base + hhi * fb,
            len: (FRAMES - hhi) * fb,
        },
    ];
    let a = ListBuddyAllocator::<ORDERS, TestProvenance>::new(BASE);
    unsafe { a.init(base, base as *mut u8, FRAMES * fb, &ranges) };
    for &seed in &SEEDS {
        oracle_churn(&a, &usable, seed);
    }
}

#[test]
fn free_list_matches_occupancy_oracle_holed() {
    let (hlo, hhi) = (64, 96);
    let region = OwnedRegion::new(FRAMES * BASE.bytes(), max_block());
    let base = region.addr();
    let fb = BASE.bytes();
    let usable = holed_usable(base, FRAMES, hlo, hhi);
    let ranges = [
        PhysRange {
            base,
            len: hlo * fb,
        },
        PhysRange {
            base: base + hhi * fb,
            len: (FRAMES - hhi) * fb,
        },
    ];
    let a = FreeListAllocator::<TestProvenance>::new(BASE);
    unsafe { a.init(base, base as *mut u8, FRAMES * fb, &ranges) };
    for &seed in &SEEDS {
        oracle_churn(&a, &usable, seed);
    }
}
