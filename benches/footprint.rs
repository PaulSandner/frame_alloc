//! Space & metadata **footprint** report (deterministic).
//!
//! ## What is reported
//!
//! For every candidate:
//! * `layout` / `span_frames` / `usable_frames` / `gap_frames` - the physical-map
//!   shape for structural rows. Ordinary rows are dense (`span == usable == pool`,
//!   `gap == 0`). Sparse-envelope rows keep usable capacity fixed while inserting
//!   a large reserved hole between usable islands.
//! * `control_struct_bytes` - `size_of` of the allocator struct itself (stack/heap
//!   resident, independent of pool).
//! * `in_pool_meta_bytes` - metadata carved out of usable memory, measured as
//!   `usable_bytes - total_bytes()` for holey rows and equivalently as
//!   `region_bytes - total_bytes()` for dense rows.
//! * `total_meta_bytes`, `overhead_pct` (of managed bytes), `meta_bytes_per_frame`.
//! * `seq_capacity_frames` - worst-case frames a wrapper can hold idle in its
//!   per-CPU magazines + shared depot (`SLOTS*CAP (+ DEPOT_CAP)`). 0 for unwrapped
//!   allocators. Magazine/depot rows sweep `SLOTS` ([`SLOTS_SWEEP`]) as well as
//!   `CAP`/`DEPOT_CAP`. For the regioned compositions it is the **per-region** hold
//!   times `REGIONS` - regioning multiplies the sequestration ceiling.
//! * `max_alloc_frames` - largest single contiguous allocation the composition's
//!   routing structure permits. The whole managed pool for every unpartitioned
//!   allocator; **one region's usable frames** for the regioned wrapper, which
//!   caps a contiguous allocation at a single region no matter how large the pool
//!   (backend max-order limits are a separate, backend-level ceiling).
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
const CSV_HEADER: &str = "alloc,config,layout,pool_frames,span_frames,usable_frames,gap_frames,\
                          managed_bytes,control_struct_bytes,in_pool_meta_bytes,total_meta_bytes,\
                          overhead_pct,meta_bytes_per_frame,seq_capacity_frames,max_alloc_frames,\
                          location";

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
    use crate::sweep::{CAP, DEPOT_CAP, SLOTS, align_bytes};
    use crate::workload::{BASE, BASE_BYTES, ORDERS};
    use frame_alloc::{
        AllocatorStats, BitmapBuddyAllocator, DepotAllocator, FreeListAllocator,
        ListBuddyAllocator, MagazineAllocator, NoInterruptControl, PhysRange, RegionInit,
        RegionedAllocator, SummaryBuddyAllocator,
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

    /// Production-shaped per-region wrappers, over the summary backend, at the
    /// canonical sweep geometry (`SLOTS`/`CAP`/`DEPOT_CAP`). Used only as the inner
    /// `A` of the regioned compositions `Regioned<Magazine<Summary>>` /
    /// `Regioned<Depot<Summary>>`.
    type RegMag = MagazineAllocator<Summary, BenchCpuId, SLOTS, CAP>;
    type RegDepot = DepotAllocator<Summary, BenchCpuId, SLOTS, CAP, DEPOT_CAP>;

    /// Per-CPU slot counts swept for every magazine/depot row.
    const SLOTS_SWEEP: [usize; 3] = [4, 16, 64];
    /// One 2 MiB max-order block in base frames, for aligned sparse/asymmetric shapes.
    const MAX_BLOCK_FRAMES: usize = 1 << (ORDERS - 1);
    /// Minimum hole in the sparse-envelope profile: 4 GiB at 4 KiB frames.
    const MIN_SPARSE_GAP_FRAMES: usize = 1 << 20;
    const _: () = assert!(
        SLOTS_SWEEP[2] == SLOTS,
        "SLOTS_SWEEP's largest entry should mirror sweep::SLOTS - update both if it changes"
    );

    /// One tabulated row. `managed` = bytes handed out when fully free; `in_pool` =
    /// metadata carved from usable memory; `ctrl` = `size_of` of the control struct;
    /// `seq_cap` = worst-case wrapper-sequestered frames.
    #[allow(clippy::too_many_arguments)]
    fn emit_shape(
        csv: bool,
        alloc: &str,
        config: &str,
        layout: &str,
        pool: usize,
        span_frames: usize,
        usable_frames: usize,
        gap_frames: usize,
        managed: usize,
        ctrl: usize,
        in_pool: usize,
        seq_cap: usize,
        max_alloc: Option<usize>,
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
        // Structural ceiling on a single contiguous allocation.
        let max_alloc_frames = max_alloc.unwrap_or(frames);
        if csv {
            println!(
                "{alloc},{config},{layout},{pool},{span_frames},{usable_frames},{gap_frames},\
                 {managed},{ctrl},{in_pool},{total_meta},{overhead:.4},{bpf:.4},{seq_cap},\
                 {max_alloc_frames},{location}"
            );
        } else {
            eprintln!(
                "  {alloc:>17}/{config:<16} layout={layout:<15} pool={pool:>9} \
                 span={span_frames:>9} usable={usable_frames:>9} gap={gap_frames:>9} \
                 managed={managed:>14} ctrl={ctrl:>7} in_pool={in_pool:>10} \
                 overhead={overhead:>7.4}% b/frame={bpf:>8.4} seq_cap={seq_cap:>6} \
                 max_alloc={max_alloc_frames:>9} [{location}]"
            );
        }
    }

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
        max_alloc: Option<usize>,
        location: &str,
    ) {
        emit_shape(
            csv, alloc, config, "dense", pool, pool, pool, 0, managed, ctrl, in_pool, seq_cap,
            max_alloc, location,
        );
    }

    /// Build a buddy-backed allocator over a sparse region, init it, and read
    /// `(managed_bytes, in_pool_meta_bytes)`. Region is dropped before returning.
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

    fn sparse_gap_frames(pool: usize) -> usize {
        pool.saturating_mul(16)
            .max(MIN_SPARSE_GAP_FRAMES)
            .next_multiple_of(MAX_BLOCK_FRAMES)
    }

    fn two_way_split(pool: usize) -> (usize, usize) {
        let mut left = (pool / 2 / MAX_BLOCK_FRAMES) * MAX_BLOCK_FRAMES;
        if left == 0 {
            left = pool / 2;
        }
        (left, pool - left)
    }

    fn measure_sparse_envelope(pool: usize, gap: usize) -> (usize, usize, usize, usize) {
        let (left, right) = two_way_split(pool);
        let span = left + gap + right;
        let r = Region::new_sparse(span * BASE_BYTES, align_bytes());
        let a = Summary::new(BASE);
        let second = r.addr() + (left + gap) * BASE_BYTES;
        let usable = [
            PhysRange {
                base: r.addr(),
                len: left * BASE_BYTES,
            },
            PhysRange {
                base: second,
                len: right * BASE_BYTES,
            },
        ];
        // SAFETY: `r` backs the whole enclosing span; both usable islands are sorted,
        // in-span, base-frame-aligned, and exclusively owned.
        unsafe { a.init(r.addr(), r.ptr(), r.len(), &usable) };
        let managed = a.total_bytes();
        let in_pool = (pool * BASE_BYTES).saturating_sub(managed);
        let largest = a.largest_free_bytes() / BASE_BYTES;
        drop(a);
        drop(r);
        (span, managed, in_pool, largest)
    }

    fn measure_sparse_regioned_summary(pool: usize, gap: usize) -> (usize, usize, usize, usize) {
        let (left, right) = two_way_split(pool);
        let span = left + gap + right;
        let r = Region::new_sparse(span * BASE_BYTES, align_bytes());
        let a: RegionedAllocator<2, Summary, BenchCpuId> =
            RegionedAllocator::new(BASE, [Summary::new(BASE), Summary::new(BASE)]);
        let second_off = (left + gap) * BASE_BYTES;
        let second = r.addr() + second_off;
        let first_usable = [PhysRange {
            base: r.addr(),
            len: left * BASE_BYTES,
        }];
        let second_usable = [PhysRange {
            base: second,
            len: right * BASE_BYTES,
        }];
        // SAFETY: both region spans are disjoint sub-spans of `r`, with a reserved
        // gap between them; each usable range covers its whole region span.
        unsafe {
            a.init_at(0, r.addr(), r.ptr(), left * BASE_BYTES, &first_usable);
            a.init_at(
                1,
                second,
                r.ptr().add(second_off),
                right * BASE_BYTES,
                &second_usable,
            );
        }
        let managed = a.total_bytes();
        let in_pool = (pool * BASE_BYTES).saturating_sub(managed);
        let largest = a.largest_free_bytes() / BASE_BYTES;
        drop(a);
        drop(r);
        (span, managed, in_pool, largest)
    }

    fn weighted_parts<const N: usize>(pool: usize, weights: [usize; N]) -> [usize; N] {
        let total_weight: usize = weights.iter().sum();
        assert!(total_weight > 0, "partition weights must not be all zero");
        let mut parts = [0usize; N];
        let mut used = 0usize;
        let mut i = 0;
        while i < N {
            parts[i] = pool.saturating_mul(weights[i]) / total_weight;
            used += parts[i];
            i += 1;
        }
        parts[N - 1] += pool.saturating_sub(used);
        parts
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
                None,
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
                None,
                "in-pool bitmap+summary",
            );

            // Intrusive: nodes live inside free frames - 0 standing in-pool metadata, report
            // analytically. `managed` is the full pool.
            emit(
                csv,
                "list",
                "bare",
                pool,
                region_bytes,
                size_of::<List>(),
                0,
                0,
                None,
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
                None,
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
                        None,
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
                        None,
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

            // Regioned (analytic): the wrapper routes over REGIONS disjoint
            // sub-pools of one inner allocator each. Control struct = REGIONS inline
            // (cache-line-padded) backends + a per-region physical-bounds routing
            // table (`size_of`, exact). In-pool metadata is measured by building the
            // same backend over each sub-pool and summing the reservations.
            // `max_alloc_frames` is the largest single region's managed capacity.
            macro_rules! regioned_partition_row {
                ($name:literal, $config:expr, $layout:expr, $regions:literal, $parts:expr, $backend:ty, $mk:expr, $seq_each:expr, $loc:literal $(,)?) => {{
                    let parts: [usize; $regions] = $parts;
                    let mut managed = 0usize;
                    let mut in_pool = 0usize;
                    let mut max_managed_region = 0usize;
                    for sub in parts {
                        let (sub_m, sub_ip) = measure_in_pool::<$backend>(sub.max(1), $mk);
                        managed += sub_m;
                        in_pool += sub_ip;
                        max_managed_region = max_managed_region.max(sub_m);
                    }
                    let ctrl = size_of::<RegionedAllocator<$regions, $backend, BenchCpuId>>();
                    emit_shape(
                        csv,
                        $name,
                        $config,
                        $layout,
                        pool,
                        pool,
                        pool,
                        0,
                        managed,
                        ctrl,
                        in_pool,
                        ($seq_each) * $regions,
                        Some(max_managed_region / BASE_BYTES),
                        $loc,
                    );
                }};
            }
            macro_rules! regioned_row {
                ($name:literal, $regions:literal, $backend:ty, $mk:expr, $seq_each:expr, $loc:literal) => {{
                    regioned_partition_row!(
                        $name,
                        concat!("r", stringify!($regions)),
                        "equal",
                        $regions,
                        weighted_parts(pool, [1usize; $regions]),
                        $backend,
                        $mk,
                        $seq_each,
                        $loc,
                    );
                }};
            }
            // Sweep REGIONS = 1/2/4/8/16 at equal total capacity for every backend.
            macro_rules! regioned_ladder {
                ($name:literal, $backend:ty, $mk:expr, $seq_each:expr, $loc:literal) => {{
                    regioned_row!($name, 1, $backend, $mk, $seq_each, $loc);
                    regioned_row!($name, 2, $backend, $mk, $seq_each, $loc);
                    regioned_row!($name, 4, $backend, $mk, $seq_each, $loc);
                    regioned_row!($name, 8, $backend, $mk, $seq_each, $loc);
                    regioned_row!($name, 16, $backend, $mk, $seq_each, $loc);
                }};
            }
            regioned_ladder!(
                "regioned-bitmap",
                Bitmap,
                || Bitmap::new(BASE),
                0,
                "per-region bitmaps + control array"
            );
            regioned_ladder!(
                "regioned-summary",
                Summary,
                || Summary::new(BASE),
                0,
                "per-region bitmap+summary + control array"
            );
            regioned_ladder!(
                "regioned-magazine",
                RegMag,
                || MagazineAllocator::new(BASE, Summary::new(BASE)),
                SLOTS * CAP,
                "per-region summary + per-region magazines + control array"
            );
            regioned_ladder!(
                "regioned-depot",
                RegDepot,
                || DepotAllocator::new(BASE, Summary::new(BASE)),
                SLOTS * CAP + DEPOT_CAP,
                "per-region summary + per-region depot/magazines + control array"
            );

            // Uneven low/high-memory-style partitions. These keep total usable
            // capacity fixed but make the largest single allocation follow the
            // largest region rather than the average equal-split region.
            let asym_r2 = weighted_parts(pool, [1, 15]);
            let asym_r4 = weighted_parts(pool, [1, 1, 1, 13]);
            regioned_partition_row!(
                "regioned-summary",
                "a2-1-15",
                "asym-1-15",
                2,
                asym_r2,
                Summary,
                || Summary::new(BASE),
                0,
                "per-region bitmap+summary + control array"
            );
            regioned_partition_row!(
                "regioned-summary",
                "a4-1-1-1-13",
                "asym-1-1-1-13",
                4,
                asym_r4,
                Summary,
                || Summary::new(BASE),
                0,
                "per-region bitmap+summary + control array"
            );
            regioned_partition_row!(
                "regioned-depot",
                "a2-1-15",
                "asym-1-15",
                2,
                asym_r2,
                RegDepot,
                || DepotAllocator::new(BASE, Summary::new(BASE)),
                SLOTS * CAP + DEPOT_CAP,
                "per-region summary + per-region depot/magazines + control array"
            );
            regioned_partition_row!(
                "regioned-depot",
                "a4-1-1-1-13",
                "asym-1-1-1-13",
                4,
                asym_r4,
                RegDepot,
                || DepotAllocator::new(BASE, Summary::new(BASE)),
                SLOTS * CAP + DEPOT_CAP,
                "per-region summary + per-region depot/magazines + control array"
            );

            // Sparse-envelope profile: same usable capacity, but with two usable
            // islands separated by a large reserved hole.
            if pool >= 2 * MAX_BLOCK_FRAMES {
                let gap = sparse_gap_frames(pool);
                let (span, managed, in_pool, largest) = measure_sparse_envelope(pool, gap);
                emit_shape(
                    csv,
                    "shape-summary",
                    "dense",
                    "shape-dense",
                    pool,
                    pool,
                    pool,
                    0,
                    m,
                    size_of::<Summary>(),
                    ip,
                    0,
                    None,
                    "single dense summary span",
                );
                emit_shape(
                    csv,
                    "shape-summary",
                    "sparse-envelope",
                    "shape-sparse-envelope",
                    pool,
                    span,
                    pool,
                    gap,
                    managed,
                    size_of::<Summary>(),
                    in_pool,
                    0,
                    Some(largest),
                    "single summary span over reserved gap",
                );
                let (span, managed, in_pool, largest) = measure_sparse_regioned_summary(pool, gap);
                emit_shape(
                    csv,
                    "shape-regioned-summary",
                    "sparse-r2",
                    "shape-sparse-regioned",
                    pool,
                    span,
                    pool,
                    gap,
                    managed,
                    size_of::<RegionedAllocator<2, Summary, BenchCpuId>>(),
                    in_pool,
                    0,
                    Some(largest),
                    "two regioned summary spans around reserved gap",
                );
            }

            // External anchors (analytic, for context):
            // ext-buddy keeps its free lists in heap BTreeSets: 0 in-pool, but a
            // dynamic heap footprint that grows with fragmentation. TLSF keeps free-list
            // headers in the pool; reported here only as the control struct.
            emit(
                csv,
                "ext-buddy",
                "lk",
                pool,
                region_bytes,
                size_of::<crate::extern_buddy::LockedExternBuddy<ORDERS>>(),
                0,
                0,
                None,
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
                None,
                "in-pool free-list headers (not counted here)",
            );

            // LLFree (llfree/lf): out-of-band metadata - per-CPU locals, tree
            // array and lower bitfields in three heap buffers, sized up front by
            // `LLFree::metadata_size`. It never carves the pool; but its pool-scaling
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
                    None,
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
