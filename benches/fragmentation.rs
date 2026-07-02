//! Fragmentation: **packing efficiency** under a churned pool (deterministic, non-timed).
//!
//! `selection_sweep`/`depot_sweep` report expected fragmentation *snapshots*
//! (`int_frag_ratio`, `ext_frag_ratio`, `frag_index`, `hp_success`, `seq_frames`), and
//! `footprint` reports the exact worst-case metadata + sequestration ceilings. None of
//! them does a **placement probe**: given a realistically fragmented pool, greedily
//! place as many `S`-frame blocks as fit and see how much of the free space is
//! actually usable.
//!
//! ## Scenario
//!
//! **packing**: drive a deterministic mixed-size (1–8 frame) churn to a target
//! occupancy so the free space is realistically broken up, then greedily place as
//! many `S`-frame blocks as fit and report `pack_pct = placed·S / free`. Swept over
//! block size `S` and over target fill. `huge_ok` records whether a 2 MiB block can
//! still be obtained in that state. One row per `(alloc, fill, S)`; the snapshot
//! columns describe the shared churned state.
//!
//! In-crate bare allocators only (`bitmap`/`summary`/`list`/`freelist`); the external
//! anchors carry no `largest_free`/per-order introspection.
//!
//! Run:
//! ```text
//! FRAG_FORMAT=csv cargo bench --features stats --bench fragmentation > frag.csv
//! ```
//! Env knobs: `FRAG_FORMAT` (`csv` on stdout, else stderr summary only), `FRAG_POOLS`
//! (base-frame pool sizes; default `4096,65536,262144`), `FRAG_PACK` (block sizes in frames;
//! default `4,5,16,24,64,96,256`), `FRAG_FILL` (target occupancy percents; default
//! `25,50,75,90`). Requires `--features stats`.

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
/// non-po2 sizes (5/24/96) so the buddy rounding penalty is directly visible.
const DEFAULT_PACK: [usize; 7] = [4, 5, 16, 24, 64, 96, 256];
/// Default target occupancies (percent) the churn settles to before packing.
const DEFAULT_FILL: [usize; 4] = [25, 50, 75, 90];

#[cfg(feature = "stats")]
const CSV_HEADER: &str = "scenario,alloc,config,pool_frames,target_fill_pct,block_frames,\
                          free_frames,live_frames,largest_free_frames,int_frag_bytes,\
                          int_frag_ratio,ext_frag_ratio,frag_index,huge_ok,pack_pct";

fn main() {
    let csv = std::env::var("FRAG_FORMAT").as_deref() == Ok("csv");
    let pools = parse_list("FRAG_POOLS", &DEFAULT_POOLS, false);
    let packs = parse_list("FRAG_PACK", &DEFAULT_PACK, false);
    let fills = parse_list("FRAG_FILL", &DEFAULT_FILL, false);

    #[cfg(not(feature = "stats"))]
    {
        let _ = (csv, pools, packs, fills);
        eprintln!(
            "fragmentation: build with `--features stats` — the snapshot accessors it \
             reads are stats-gated."
        );
    }

    #[cfg(feature = "stats")]
    imp::run(csv, &pools, &packs, &fills);
}

#[cfg(feature = "stats")]
mod imp {
    use super::CSV_HEADER;
    use crate::harness::{IdentityProv, n, xorshift};
    use crate::sweep::{build_in_pool, snap_in, snap_in_frag};
    use crate::workload::{BASE, BASE_BYTES, FragSnapshot, LARGE, ORDERS};
    use frame_alloc::{
        BitmapBuddyAllocator, FreeListAllocator, ListBuddyAllocator, NoInterruptControl,
        PhysicalAllocator, SummaryBuddyAllocator,
    };

    /// Fixed seed for the deterministic churn that builds the fragmented state.
    const CHURN_SEED: u64 = 0xA11C;

    type Bitmap = BitmapBuddyAllocator<ORDERS>;
    type Summary = SummaryBuddyAllocator<ORDERS>;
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
        let ext = snap.external_frag_ratio();
        let fragix = snap
            .frag_index
            .map(|x| format!("{x:.4}"))
            .unwrap_or_default();
        let huge = huge as u8;
        if csv {
            println!(
                "packing,{alloc},bare,{pool},{fill},{block},{free_frames},{live},{largest},\
                 {intf},{intr:.4},{ext:.4},{fragix},{huge},{pack:.1}",
                live = snap.live_frames,
            );
        } else {
            eprintln!(
                "  {alloc:>9} pool={pool:>8} fill={fill:>3} S={block:<4} free={free_frames:>8} \
                 largest={largest:>8} ext={ext:>6.3} fragix={fragix:>6} huge={huge} pack={pack:>5.1}%",
            );
        }
    }

    /// Drive a deterministic mixed-size (1–8 frame) churn to `fill`% occupancy, so the
    /// free space is realistically fragmented rather than empty or checkerboarded.
    /// Returns the still-live `(addr, count)` allocations for the caller to free.
    fn churn_to_fill<A: PhysicalAllocator>(a: &A, pool: usize, fill: usize) -> Vec<(usize, usize)> {
        let target = pool * fill / 100;
        // Let occupancy wobble a quarter-pool above the target during churn so the
        // free space is genuinely broken up, then settle back down to `target`.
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
        // Settle exactly to `target` so every candidate is packed at equal pressure.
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

    /// Packing efficiency at the current (fragmented) state: greedily place as many
    /// `s`-frame blocks as the free space admits, then free them all (net-zero).
    /// Returns `placed * s / free_frames` as a percent — 100% = the free space packs
    /// perfectly into `s`-blocks, lower = external fragmentation (or, for non-po2 `s`
    /// on a buddy, external fragmentation plus rounding) blocking placement.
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

    pub fn run(csv: bool, pools: &[usize], packs: &[usize], fills: &[usize]) {
        eprintln!(
            "fragmentation (packing) — pools={pools:?} fills={fills:?} block-sizes={packs:?}"
        );
        if csv {
            println!("{CSV_HEADER}");
        }

        for &pool in pools {
            let region_bytes = pool * BASE_BYTES;

            // Buddies pass `snap_in_frag` (per-order `frag_index`); intrusive `snap_in`.
            // Rebuild per (candidate, fill): the churned state depends on the target.
            macro_rules! pack {
                ($alloc:literal, $bty:ty, $buddy:literal, $snap:path) => {{
                    for &fill in fills {
                        let (a, r) = build_in_pool::<$bty>(pool, region_bytes, true, $buddy, || {
                            <$bty>::new(BASE)
                        });
                        let held = churn_to_fill(&a, pool, fill);
                        let live: usize = held.iter().map(|&(_, k)| k).sum();
                        if let Some(s) = $snap(&a, live) {
                            let free_frames = s.free_bytes / BASE_BYTES;
                            let hk = huge_ok(&a);
                            for &sz in packs {
                                let eff = packing(&a, sz, free_frames);
                                emit(csv, $alloc, pool, fill, sz, &s, hk, eff);
                            }
                        }
                        for (x, k) in held {
                            // SAFETY: each `(x, k)` is a live allocation from the churn, freed once.
                            unsafe { a.deallocate_physical(BASE, n(k), x) };
                        }
                        // `r` frees the committed region on scope exit; `a` is non-Drop.
                        let _ = (a, r);
                    }
                }};
            }
            pack!("bitmap", Bitmap, true, snap_in_frag);
            pack!("summary", Summary, true, snap_in_frag);
            pack!("list", List, false, snap_in);
            pack!("freelist", Flist, false, snap_in);
        }
    }
}
