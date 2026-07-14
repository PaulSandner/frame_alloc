//! Fragmentation benchmark.
//!
//! ## Scenarios
//!
//! **packing**: drive a deterministic mixed-size (1–8 frame) churn to a target
//! occupancy so the free space is realistically broken up, then greedily place as
//! many `S`-frame blocks as fit and report `pack_pct = placed·S / free`.
//!
//! **sprinkle**: pin one immortal base frame in `coverage`% of the 2 MiB regions and free
//! everything else, so each pinned region is almost entirely free yet cannot form a huge page.
//!
//! Both share the placement probe: `huge_ok` records whether a 2 MiB block can still be
//! obtained; one row per `(scenario, alloc, point, S)`, the snapshot columns describing
//! the shared state.
//!
//! In-crate bare allocators only (`bitmap`/`summary`/`list`/`freelist`).
//!
//! Run:
//! ```text
//! FRAG_FORMAT=csv cargo bench --features stats --bench fragmentation > frag.csv
//! ```
//! Env knobs: `FRAG_FORMAT` (`csv` on stdout, else stderr summary only), `FRAG_POOLS`
//! (base-frame pool sizes; default `4096,65536,262144`), `FRAG_PACK` (block sizes in frames;
//! default `4,5,16,24,64,96,256`), `FRAG_FILL` (packing target occupancy percents; default
//! `25,50,75,90`), `FRAG_SPRINKLE` (sprinkle region-coverage percents; default
//! `25,50,75,100`). Requires `--features stats`.

#[path = "common/harness.rs"]
mod harness;
#[path = "common/stats.rs"]
mod stats;
#[path = "common/sweep.rs"]
mod sweep;
#[path = "common/workload.rs"]
mod workload;

use sweep::parse_list;

/// Default pool sizes in 4 KiB base frames: 16 MiB, 256 MiB, 1 GiB.
const DEFAULT_POOLS: [usize; 3] = [1 << 12, 1 << 16, 1 << 18];
/// Default block sizes (base frames): po2 anchors (4/16/64/256) paired with nearby
/// non-po2 sizes (5/24/96) (-> show buddy rounding penalty).
const DEFAULT_PACK: [usize; 7] = [4, 5, 16, 24, 64, 96, 256];
/// Default target occupancies (percent) the churn settles to before packing.
const DEFAULT_FILL: [usize; 4] = [25, 50, 75, 90];
/// Default sprinkle coverages (percent of 2 MiB regions pinned by an immortal frame).
const DEFAULT_SPRINKLE: [usize; 4] = [25, 50, 75, 100];

#[cfg(feature = "stats")]
const CSV_HEADER: &str = "scenario,alloc,config,pool_frames,target_fill_pct,block_frames,\
                          free_frames,live_frames,largest_free_frames,int_frag_bytes,\
                          int_frag_ratio,ext_frag_ratio,frag_index,huge_ok,pack_pct,\
                          fragmentation_index,huge_free";

fn main() {
    let csv = std::env::var("FRAG_FORMAT").as_deref() == Ok("csv");
    let pools = parse_list("FRAG_POOLS", &DEFAULT_POOLS, false);
    let packs = parse_list("FRAG_PACK", &DEFAULT_PACK, false);
    let fills = parse_list("FRAG_FILL", &DEFAULT_FILL, false);
    let sprinkles = parse_list("FRAG_SPRINKLE", &DEFAULT_SPRINKLE, false);

    #[cfg(not(feature = "stats"))]
    {
        let _ = (csv, pools, packs, fills, sprinkles);
        eprintln!(
            "fragmentation: build with `--features stats` — the snapshot accessors it \
             reads are stats-gated."
        );
    }

    #[cfg(feature = "stats")]
    imp::run(csv, &pools, &packs, &fills, &sprinkles);
}

#[cfg(feature = "stats")]
mod imp {
    use super::CSV_HEADER;
    use crate::harness::{IdentityProv, n, xorshift};
    use crate::sweep::{build_in_pool, snap_in, snap_in_exact, snap_in_frag};
    use crate::workload::{BASE, BASE_BYTES, FragSnapshot, HUGE_BYTES, HUGE_FRAMES, LARGE, ORDERS};
    use frame_alloc::{
        BitmapBuddyAllocator, FreeListAllocator, ListBuddyAllocator, NoInterruptControl,
        PhysicalAllocator, SummaryBuddyAllocator,
    };

    /// Fixed seed for the deterministic churn that builds the fragmented state.
    const CHURN_SEED: u64 = 0xA11C;

    type Bitmap = BitmapBuddyAllocator<ORDERS, IdentityProv>;
    type Summary = SummaryBuddyAllocator<ORDERS, IdentityProv>;
    type List = ListBuddyAllocator<ORDERS, IdentityProv, NoInterruptControl>;
    type Flist = FreeListAllocator<IdentityProv, NoInterruptControl>;

    /// Probe whether a huge-page (max-order) allocation can still succeed in the
    /// current state, restoring the state on success.
    fn huge_ok<A: PhysicalAllocator>(a: &A) -> bool {
        match a.allocate_physical(LARGE, n(1)) {
            Ok(addr) => {
                // SAFETY: `addr` was just handed out for `(LARGE, 1)`; free it back.
                unsafe { a.deallocate_physical(LARGE, n(1), addr) };
                true
            }
            Err(_) => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        csv: bool,
        scenario: &str,
        alloc: &str,
        pool: usize,
        fill: usize,
        block: usize,
        snap: &FragSnapshot,
        huge: bool,
        pack: f64,
    ) {
        let free_frames = snap.free_bytes / BASE_BYTES;
        let largest = snap.largest_free_bytes / BASE_BYTES;
        let intf = snap.internal_frag_bytes();
        let intr = snap.internal_frag_ratio();
        let ext = snap
            .external_frag_ratio()
            .map(|x| format!("{x:.4}"))
            .unwrap_or_default();
        let fragix = snap
            .frag_index
            .map(|x| format!("{x:.4}"))
            .unwrap_or_default();
        let fragix_lin = snap
            .fragmentation_index
            .map(|x| format!("{x:.4}"))
            .unwrap_or_default();
        let huge_free = snap.huge_free.map(|n| n.to_string()).unwrap_or_default();
        let huge = huge as u8;
        if csv {
            println!(
                "{scenario},{alloc},bare,{pool},{fill},{block},{free_frames},{live},{largest},\
                 {intf},{intr:.4},{ext},{fragix},{huge},{pack:.1},{fragix_lin},{huge_free}",
                live = snap.live_frames,
            );
        } else {
            eprintln!(
                "  {scenario:>8} {alloc:>9} pool={pool:>8} fill={fill:>3} S={block:<4} \
                 free={free_frames:>8} largest={largest:>8} fragix={fragix:>6} \
                 flin={fragix_lin:>6} hfree={huge_free:>5} huge={huge} pack={pack:>5.1}%",
            );
        }
    }

    /// Drive a deterministic mixed-size (1–8 frame) churn to `fill`% occupancy, so the
    /// free space is realistically fragmented. Returns the still-live `(addr, count)`
    /// allocations for the caller to free.
    fn churn_to_fill<A: PhysicalAllocator>(a: &A, pool: usize, fill: usize) -> Vec<(usize, usize)> {
        let target = pool * fill / 100;
        let ceiling = (target + pool / 4).min(pool);
        let mut rng = CHURN_SEED;
        let mut live: Vec<(usize, usize)> = Vec::new();
        let mut occ = 0usize;
        for _ in 0..(pool * 6) {
            let alloc = occ < target || (occ < ceiling && xorshift(&mut rng) & 1 == 0);
            if alloc {
                let k = 1 + (xorshift(&mut rng) as usize % 8);
                if let Ok(x) = a.allocate_physical(BASE, n(k)) {
                    live.push((x, k));
                    occ += k;
                }
            } else if !live.is_empty() {
                let idx = xorshift(&mut rng) as usize % live.len();
                let (x, k) = live.swap_remove(idx);
                // SAFETY: `(x, k)` is a live allocation handed out above, freed once.
                unsafe { a.deallocate_physical(BASE, n(k), x) };
                occ -= k;
            }
        }
        while occ > target {
            let (x, k) = live.pop().unwrap();
            // SAFETY: live allocation, freed once.
            unsafe { a.deallocate_physical(BASE, n(k), x) };
            occ -= k;
        }
        while occ < target {
            match a.allocate_physical(BASE, n(1)) {
                Ok(x) => {
                    live.push((x, 1));
                    occ += 1;
                }
                Err(_) => break,
            }
        }
        live
    }

    /// Pin one never-freed base frame in `coverage`% of the pool's 2 MiB regions, freeing
    /// every other allocation. Each pinned region  Returns the pinned `(addr, 1)` allocations
    /// for the caller to free.
    fn sprinkle_pin<A: PhysicalAllocator>(
        a: &A,
        pool: usize,
        coverage: usize,
    ) -> Vec<(usize, usize)> {
        let regions = pool / HUGE_FRAMES;
        let target = regions * coverage / 100;
        let mut pinned: Vec<(usize, usize)> = Vec::new();
        let mut scratch: Vec<(usize, usize)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        while pinned.len() < target {
            match a.allocate_physical(BASE, n(1)) {
                Ok(x) => {
                    if seen.insert(x / HUGE_BYTES) {
                        pinned.push((x, 1));
                    } else {
                        scratch.push((x, 1));
                    }
                }
                Err(_) => break,
            }
        }
        for (x, k) in scratch {
            // SAFETY: live base frame just handed out, freed once.
            unsafe { a.deallocate_physical(BASE, n(k), x) };
        }
        pinned
    }

    /// Packing efficiency at the current (fragmented) state: greedily place as many
    /// `s`-frame blocks as the free space admits, then free them all (net-zero).
    /// Returns `placed * s / free_frames` as a percent.
    fn packing<A: PhysicalAllocator>(a: &A, s: usize, free_frames: usize) -> f64 {
        let mut held = Vec::new();
        while let Ok(x) = a.allocate_physical(BASE, n(s)) {
            held.push(x);
        }
        let placed = held.len();
        for x in held {
            // SAFETY: each `x` is a live `(BASE, s)` block just handed out, freed once.
            unsafe { a.deallocate_physical(BASE, n(s), x) };
        }
        if free_frames == 0 {
            0.0
        } else {
            100.0 * (placed * s) as f64 / free_frames as f64
        }
    }

    pub fn run(csv: bool, pools: &[usize], packs: &[usize], fills: &[usize], sprinkles: &[usize]) {
        eprintln!(
            "fragmentation — pools={pools:?} block-sizes={packs:?} \
             packing-fills={fills:?} sprinkle-coverage={sprinkles:?}"
        );
        if csv {
            println!("{CSV_HEADER}");
        }

        for &pool in pools {
            let region_bytes = pool * BASE_BYTES;

            // One (candidate, scenario) drives a state-builder to a per-point target,
            // snapshots, then runs the placement probe at each block size. `$build`
            // takes `(&alloc, pool, point)` and returns the still-live allocations.
            macro_rules! scenario {
                ($scen:literal, $points:expr, $build:expr,
                 $alloc:literal, $bty:ty, $buddy:literal, $snap:path) => {{
                    for &point in $points {
                        let (a, r) =
                            build_in_pool::<$bty>(pool, region_bytes, true, $buddy, || {
                                <$bty>::new(BASE)
                            });
                        let held = $build(&a, pool, point);
                        let live: usize = held.iter().map(|&(_, k)| k).sum();
                        if let Some(s) = $snap(&a, live) {
                            let free_frames = s.free_bytes / BASE_BYTES;
                            let hk = huge_ok(&a);
                            for &sz in packs {
                                let eff = packing(&a, sz, free_frames);
                                emit(csv, $scen, $alloc, pool, point, sz, &s, hk, eff);
                            }
                        }
                        for (x, k) in held {
                            // SAFETY: each `(x, k)` is a live allocation from `$build`, freed once.
                            unsafe { a.deallocate_physical(BASE, n(k), x) };
                        }
                        let _ = (a, r);
                    }
                }};
            }

            macro_rules! all_backends {
                ($scen:literal, $points:expr, $build:expr) => {{
                    scenario!($scen, $points, $build, "bitmap", Bitmap, true, snap_in_frag);
                    scenario!(
                        $scen,
                        $points,
                        $build,
                        "summary",
                        Summary,
                        true,
                        snap_in_frag
                    );
                    scenario!($scen, $points, $build, "list", List, false, snap_in);
                    scenario!(
                        $scen,
                        $points,
                        $build,
                        "freelist",
                        Flist,
                        false,
                        snap_in_exact
                    );
                }};
            }

            all_backends!("packing", fills, churn_to_fill);
            all_backends!("sprinkle", sprinkles, sprinkle_pin);
        }
    }
}
