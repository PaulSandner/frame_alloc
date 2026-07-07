//! Space & metadata **footprint** report (deterministic).
//!
//! Standing metadata here is a pure function of `(pool_frames, ORDERS,
//! const-generic params)`.
//!
//! ## What is reported
//!
//! For every candidate:
//! * `control_struct_bytes` - `size_of` of the allocator struct itself (stack/heap
//!   resident, independent of pool).
//! * `in_pool_meta_bytes` - metadata carved out of the managed region, measured as
//!   `region_bytes - total_bytes()`.
//! * `total_meta_bytes`, `overhead_pct` (of managed bytes), `meta_bytes_per_frame`.
//! * `seq_capacity_frames` - worst-case frames a wrapper can hold idle in its
//!   per-CPU magazines + shared depot (`SLOTS*CAP (+ DEPOT_CAP)`). 0 for unwrapped
//!   allocators. Magazine/depot rows sweep `SLOTS` ([`SLOTS_SWEEP`]) as well as
//!   `CAP`/`DEPOT_CAP`.
//! * `location` - where the metadata lives: in-pool bitmap / intrusive / control-struct
//!   / heap (dynamic).
//!
//! The **buddy-backed** candidates (bitmap, summary, magazine, depot) are built over
//! a sparse `MAP_NORESERVE` region and initialised so `in_pool_meta_bytes` is read
//! exactly from `AllocatorStats`. The **intrusive** (list/freelist) and **external**
//! (ext-buddy/tlsf) candidates are reported analytically. **LLFree** (`llfree`/`lf`)
//! is built too, but keeps its metadata out-of-band: its exact `metadata_size` is
//! read from the adapter and reported in `in_pool_meta_bytes` as the fair analogue
//! of the buddies' carved bitmap (it never actually carves the pool).
//!
//! Run:
//! ```text
//! FOOT_FORMAT=csv cargo bench --features stats --bench footprint > footprint.csv
//! ```
//! Env knobs: `FOOT_FORMAT` (`csv` for the machine-readable table on stdout; any
//! other value prints only the stderr summary), `FOOT_POOLS` (comma list of pool
//! sizes in base frames; default `4096,65536,262144,1048576,16777216`).
//!
//! Requires `--features stats` (the `total_bytes`/`reserved_frames` accessors are
//! stats-gated).

#[path = "common/harness.rs"]
mod harness;
#[path = "common/stats.rs"]
mod stats;
#[path = "common/sweep.rs"]
mod sweep;
#[path = "common/workload.rs"]
mod workload;

use sweep::parse_list;

/// Default pool sizes in 4 KiB base frames: 16 MiB, 256 MiB, 1 GiB, 4 GiB, 64 GiB.
const DEFAULT_POOLS: [usize; 5] = [1 << 12, 1 << 16, 1 << 18, 1 << 20, 1 << 24];

/// Canonical CSV column order. Only the stats build emits rows.
#[cfg(feature = "stats")]
const CSV_HEADER: &str = "alloc,config,pool_frames,managed_bytes,control_struct_bytes,\
                          in_pool_meta_bytes,total_meta_bytes,overhead_pct,meta_bytes_per_frame,\
                          seq_capacity_frames,location";

fn main() {
    let csv = std::env::var("FOOT_FORMAT").as_deref() == Ok("csv");
    let pools = parse_list("FOOT_POOLS", &DEFAULT_POOLS, false);

    #[cfg(not(feature = "stats"))]
    {
        let _ = (csv, pools);
        eprintln!(
            "footprint: build with `--features stats` - the total_bytes/reserved_frames \
             accessors it reads are stats-gated."
        );
    }

    #[cfg(feature = "stats")]
    imp::run(csv, &pools);
}

#[cfg(feature = "stats")]
mod imp {
    use super::CSV_HEADER;
    use crate::harness::{BenchCpuId, IdentityProv, Region};
    use crate::sweep::{DEPOT_CAP, SLOTS, align_bytes};
    use crate::workload::{BASE, BASE_BYTES, ORDERS};
    use frame_alloc::{
        AllocatorStats, BitmapBuddyAllocator, DepotAllocator, FreeListAllocator,
        ListBuddyAllocator, MagazineAllocator, NoInterruptControl, RegionInit, RegionedAllocator,
        SummaryBuddyAllocator,
    };
    use std::mem::size_of;

    type Bitmap = BitmapBuddyAllocator<ORDERS>;
    type Summary = SummaryBuddyAllocator<ORDERS>;
    type List = ListBuddyAllocator<ORDERS, IdentityProv, NoInterruptControl>;
    type Flist = FreeListAllocator<IdentityProv, NoInterruptControl>;
    type Mag<const SLOTS: usize, const CAP: usize> =
        MagazineAllocator<Bitmap, BenchCpuId, SLOTS, CAP>;
    type Dep<const SLOTS: usize, const CAP: usize, const DCAP: usize> =
        DepotAllocator<Bitmap, BenchCpuId, SLOTS, CAP, DCAP>;

    /// Per-CPU slot counts swept for every magazine/depot row.
    const SLOTS_SWEEP: [usize; 3] = [4, 16, 64];
    const _: () = assert!(
        SLOTS_SWEEP[2] == SLOTS,
        "SLOTS_SWEEP's largest entry should mirror sweep::SLOTS - update both if it changes"
    );

    /// One tabulated row. `managed` = bytes handed out when fully free; `in_pool` =
    /// metadata carved from the region; `ctrl` = `size_of` of the control struct;
    /// `seq_cap` = worst-case wrapper-sequestered frames.
    #[allow(clippy::too_many_arguments)]
    fn emit(
        csv: bool,
        alloc: &str,
        config: &str,
        pool: usize,
        managed: usize,
        ctrl: usize,
        in_pool: usize,
        seq_cap: usize,
        location: &str,
    ) {
        let total_meta = ctrl + in_pool;
        let overhead = if managed == 0 {
            0.0
        } else {
            total_meta as f64 / managed as f64 * 100.0
        };
        let frames = (managed / BASE_BYTES).max(1);
        let bpf = total_meta as f64 / frames as f64;
        if csv {
            println!(
                "{alloc},{config},{pool},{managed},{ctrl},{in_pool},{total_meta},\
                 {overhead:.4},{bpf:.4},{seq_cap},{location}"
            );
        } else {
            eprintln!(
                "  {alloc:>9}/{config:<12} pool={pool:>9} managed={managed:>14} \
                 ctrl={ctrl:>7} in_pool={in_pool:>10} overhead={overhead:>7.4}% \
                 b/frame={bpf:>8.4} seq_cap={seq_cap:>6} [{location}]"
            );
        }
    }

    /// Build a buddy-backed allocator over a sparse region, init it, and read
    /// `(managed_bytes, in_pool_meta_bytes)`. Init touches only the bitmap, so even
    /// the 64 GiB pool commits just a few MiB. Region is dropped before returning.
    fn measure_in_pool<A: RegionInit + AllocatorStats>(
        pool: usize,
        make: impl FnOnce() -> A,
    ) -> (usize, usize) {
        let region_bytes = pool * BASE_BYTES;
        let r = Region::new_sparse(region_bytes, align_bytes());
        let a = make();
        // SAFETY: `r` is a fresh, exclusively-owned, max-block-aligned span of
        // `region_bytes`; `addr()`/`ptr()` are its physical/virtual base. Single
        // call, single-threaded, before any allocation.
        unsafe { a.init_region(r.addr(), r.ptr(), region_bytes) };
        let managed = a.total_bytes();
        let in_pool = region_bytes.saturating_sub(managed);
        drop(a);
        drop(r);
        (managed, in_pool)
    }

    pub fn run(csv: bool, pools: &[usize]) {
        eprintln!(
            "footprint - pools={pools:?} SLOTS_SWEEP={SLOTS_SWEEP:?} DEPOT_CAP={DEPOT_CAP} \
             ORDERS={ORDERS}\n\
             (managed excludes in-pool metadata; seq_capacity is worst-case wrapper hold)"
        );
        if csv {
            println!("{CSV_HEADER}");
        }

        for &pool in pools {
            let region_bytes = pool * BASE_BYTES;

            // Buddies: built + measured exactly (bitmap carved from the pool).
            let (m, ip) = measure_in_pool(pool, || Bitmap::new(BASE));
            emit(
                csv,
                "bitmap",
                "bare",
                pool,
                m,
                size_of::<Bitmap>(),
                ip,
                0,
                "in-pool bitmap",
            );

            let (m, ip) = measure_in_pool(pool, || Summary::new(BASE));
            emit(
                csv,
                "summary",
                "bare",
                pool,
                m,
                size_of::<Summary>(),
                ip,
                0,
                "in-pool bitmap+summary",
            );

            // Intrusive: nodes live inside free frames - 0 standing in-pool metadata, report
            // analytically. `managed` is the full pool; the structural cost is the
            // `base >= size_of::<Node>()` floor, not standing bytes.
            emit(
                csv,
                "list",
                "bare",
                pool,
                region_bytes,
                size_of::<List>(),
                0,
                0,
                "intrusive (nodes in free frames)",
            );
            emit(
                csv,
                "freelist",
                "bare",
                pool,
                region_bytes,
                size_of::<Flist>(),
                0,
                0,
                "intrusive (nodes in free frames)",
            );

            // Wrappers over the bitmap backend:
            // Control struct (magazines/depot arrays) is the interesting cost;
            // in-pool metadata is the backend's bitmap. `seq_cap` is the worst-case
            // idle hold (reported free, but unavailable to other CPUs). Every row
            // sweeps `SLOTS` ([`SLOTS_SWEEP`]) in addition to `CAP`/`DEPOT_CAP`.
            macro_rules! mag_row {
                ($slots:literal, $cap:literal) => {{
                    let (m, ip) = measure_in_pool::<Mag<$slots, $cap>>(pool, || {
                        MagazineAllocator::new(BASE, Bitmap::new(BASE))
                    });
                    emit(
                        csv,
                        "magazine",
                        concat!("s", stringify!($slots), "-c", stringify!($cap)),
                        pool,
                        m,
                        size_of::<Mag<$slots, $cap>>(),
                        ip,
                        $slots * $cap,
                        "control array + in-pool bitmap",
                    );
                }};
            }
            macro_rules! mag_rows {
                ($cap:literal) => {
                    mag_row!(4, $cap);
                    mag_row!(16, $cap);
                    mag_row!(64, $cap);
                };
            }
            macro_rules! depot_row {
                ($slots:literal, $cap:literal, $dcap:literal) => {{
                    let (m, ip) = measure_in_pool::<Dep<$slots, $cap, $dcap>>(pool, || {
                        DepotAllocator::new(BASE, Bitmap::new(BASE))
                    });
                    emit(
                        csv,
                        "depot",
                        concat!(
                            "s",
                            stringify!($slots),
                            "-c",
                            stringify!($cap),
                            "-d",
                            stringify!($dcap)
                        ),
                        pool,
                        m,
                        size_of::<Dep<$slots, $cap, $dcap>>(),
                        ip,
                        $slots * $cap + $dcap,
                        "control array + in-pool bitmap",
                    );
                }};
            }
            macro_rules! depot_rows {
                ($cap:literal, $dcap:literal) => {
                    depot_row!(4, $cap, $dcap);
                    depot_row!(16, $cap, $dcap);
                    depot_row!(64, $cap, $dcap);
                };
            }
            mag_rows!(64);
            mag_rows!(128);
            depot_rows!(128, 512);
            depot_rows!(128, 2048);

            // Regioned (analytic):
            // Control struct is `REGIONS` inline backends + a routing table
            // (size_of, exact). In-pool metadata is one sub-pool's bitmap times
            // REGIONS (each region carves its own), measured by building a single
            // sub-buddy at `pool / REGIONS`.
            macro_rules! regioned_row {
                ($regions:literal) => {{
                    let sub = pool / $regions;
                    let (_m, sub_ip) = measure_in_pool(sub, || Bitmap::new(BASE));
                    let in_pool = sub_ip * $regions;
                    let managed = region_bytes.saturating_sub(in_pool);
                    let ctrl = size_of::<RegionedAllocator<$regions, Bitmap, BenchCpuId>>();
                    emit(
                        csv,
                        "regioned-bitmap",
                        concat!("r", stringify!($regions)),
                        pool,
                        managed,
                        ctrl,
                        in_pool,
                        0,
                        "per-region bitmaps + control array",
                    );
                }};
            }
            regioned_row!(4);
            regioned_row!(16);

            // External anchors (analytic, for context):
            // ext-buddy keeps its free lists in heap BTreeSets: 0 in-pool, but a
            // dynamic heap footprint that grows with fragmentation - not a static
            // figure (see the fragmentation bench). TLSF keeps free-list headers in
            // the pool; its exact carve-out needs its own accounting, reported here
            // only as the control struct.
            emit(
                csv,
                "ext-buddy",
                "lk",
                pool,
                region_bytes,
                size_of::<crate::extern_buddy::LockedExternBuddy<ORDERS>>(),
                0,
                0,
                "heap BTreeSet (dynamic; grows with frag)",
            );
            emit(
                csv,
                "ext-tlsf",
                "lk",
                pool,
                region_bytes,
                size_of::<crate::extern_tlsf::LockedExternTlsf<24>>(),
                0,
                0,
                "in-pool free-list headers (not counted here)",
            );

            // LLFree (llfree/lf): out-of-band metadata - per-CPU locals, tree
            // array and lower bitfields in three heap buffers, sized up front by
            // `LLFree::metadata_size`. Unlike ext-buddy's dynamic heap this is a
            // fixed, deterministic figure, so we build the adapter and read the
            // exact `struct_bytes()`. It never carves the pool; but its pool-scaling
            // per-frame metadata is still reported in the in-pool column as the fair
            // analogue of the buddies' carved bitmap.
            {
                let r = Region::new_sparse(region_bytes, align_bytes());
                let a = crate::extern_llfree::ExternLlfree::new(r.addr(), BASE, pool);
                let meta = a.struct_bytes();
                drop(a);
                drop(r);
                emit(
                    csv,
                    "llfree",
                    "lf",
                    pool,
                    region_bytes,
                    size_of::<crate::extern_llfree::ExternLlfree>(),
                    meta,
                    0,
                    "out-of-band heap (sized by frame count)",
                );
            }
        }
    }
}

#[cfg(feature = "stats")]
#[path = "common/extern_buddy.rs"]
mod extern_buddy;
#[cfg(feature = "stats")]
#[path = "common/extern_llfree.rs"]
mod extern_llfree;
#[cfg(feature = "stats")]
#[path = "common/extern_tlsf.rs"]
mod extern_tlsf;
