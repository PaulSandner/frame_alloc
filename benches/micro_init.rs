//! Controlled-state, single-threaded microbenches for the **initialisation /
//! cold-start** path.
//!
//! Every group runs the four bases (bitmap, summary, list, freelist).
//!
//! ## Groups
//!
//! * **`init_span[_cold]`** - `try_init` time versus **span** over a single
//!   fully-usable range (`try_init_region`). `_cold` flushes the metadata the
//!   init writes. Per-op with a fresh-allocator rebuild each op.
//! * **`init_ranges`** - `try_init` versus **usable-range count** `U` at fixed
//!   total usable capacity: one large host island plus `U-1` one-frame islands
//!   separated by one-frame reserved holes. Per-op, rebuilt.
//! * **`init_host`** - **bitmap-host placement**: the first island large enough
//!   to host the bitmap sits at `start`/`mid`/`end` of `U` islands (earlier ones
//!   are one frame, too small), so the host `position()` scan runs `0`/`U/2`/`U-1`
//!   deep. Bitmap bases only. Per-op, rebuilt.
//! * **`first_alloc`** - the **cold-metadata first-touch** penalty of the first
//!   `allocate_physical` after init: `base` (order-0) and `huge` (order-9) rows
//!   against a warm steady-state `round_trip` baseline. The free structure is
//!   seeded with one order-0 and one order-9 block at bitmap word 0, so the
//!   allocator's *search* cost is O(1) and held constant across spans - the point
//!   isolates cold-touch, near-flat in span. Per-op: an untimed fresh-allocator+init
//!   rebuild precedes each timed single allocation.
//! * **`alloc_scan`** - **flat-bitmap first-alloc search cost versus free-
//!   structure state**: at a fixed span, seed a single free order-`k` block above
//!   the metadata host and time the first order-0 `allocate_physical`, sweeping
//!   `k` over `0..9`. The bitmap base's `alloc_order` scans every empty order
//!   below `k` (O(span) words per order), so its first-alloc cost climbs with
//!   `k`; the summary base's hint tree finds the block in O(1) (flat). Isolates
//!   the search-cost confounder that `first_alloc` holds fixed. Bitmap bases
//!   only. Per-op, rebuilt.
//! * **`add_usable_boot`** - **`add_usable` donation cost at boot**: a reserved
//!   top hole donated into an idle, freshly-initialised allocator. Donated sizes
//!   `f1` (one base frame), `m2` (2 MiB), `big` (16 MiB). The donation frees the
//!   hole, so every op is preceded by an untimed fresh-allocator+init rebuild.
//! * **`add_usable_live`** - the **bootloader-reclaim / hotplug** pattern:
//!   donate a fixed 2 MiB hole into an allocator already carrying an occupancy
//!   (`0`/`50`/`90` % of its usable frames held, established by untimed
//!   deterministic churn). Isolates whether a live, populated free structure
//!   changes donation cost. Per-op, rebuilt+churned.
//! * **`regioned_init`** - **regioned initialisation across sparse spans**:
//!   `init_at` over all `R` regions of a [`RegionedAllocator`] (summary backend),
//!   swept over `REGIONS`, `sparse` (`MAP_NORESERVE`) versus `dense` (committed)
//!   backing. Per-op, rebuilt.
//!
//! Every point is per-op (init mutates one-time state irreversibly), so all sit
//! on the `Instant` floor announced as `instant_floor_ns=<n>` on stderr.
//! Single-threaded and deterministic: the tail *is* the worst state (largest
//! span / range count, `end` host, highest occupancy).
//!
//! Run with:
//! ```text
//! cargo bench --bench micro_init
//! cargo bench --bench micro_init -- init_span
//! ```

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, criterion_group, criterion_main};
use frame_alloc::{
    BitmapBuddyAllocator, DefaultGates, FreeListAllocator, GateConfig, ListBuddyAllocator,
    PageSize, PhysRange, PhysicalAllocator, RegionInit, RegionedAllocator, SummaryBuddyAllocator,
};
use std::cell::RefCell;
use std::hint::black_box;

#[path = "common/harness.rs"]
mod harness;
#[path = "common/micro.rs"]
mod micro;
#[path = "common/stats.rs"]
mod stats;

use harness::{BenchCpuId, CPU, IdentityProv, Region, n};
use micro::{
    BASE, BASE_BYTES, Placement, Temp, announce, bench_batched, bench_per_op, bitmap_bytes,
    flush_addrs, flush_span, round_trip,
};

/// Orders for every base: order 9 = 512 base frames = one 2 MiB huge page, so
/// `HUGE` is a representable max-order request and `MAX_BLOCK` the max-order size.
const ORDERS: usize = 10;
/// Frames in a max-order block: 512 = 2 MiB.
const MAX_BLOCK: usize = 1 << (ORDERS - 1);
/// Max-block alignment in bytes, as the buddy bases' `init` requires.
const MAX_BLOCK_BYTES: usize = BASE_BYTES << (ORDERS - 1);
/// One 2 MiB huge page - the bases' largest request.
const HUGE: PageSize = PageSize::from_log2(12 + (ORDERS as u8) - 1);
/// Summary base's L1-word gate, for its bitmap-size accounting.
const GATE: usize = DefaultGates::SUMMARY_MIN_L1_WORDS;

type Bitmap = BitmapBuddyAllocator<ORDERS>;
type Summary = SummaryBuddyAllocator<ORDERS>;
type List = ListBuddyAllocator<ORDERS, IdentityProv>;
type Flist = FreeListAllocator<IdentityProv>;

/// Which base a point measures.
#[derive(Clone, Copy)]
enum Base {
    Bitmap,
    Summary,
    List,
    Flist,
}

impl Base {
    const ALL: [Base; 4] = [Base::Bitmap, Base::Summary, Base::List, Base::Flist];
    fn tag(self) -> &'static str {
        match self {
            Base::Bitmap => "bitmap",
            Base::Summary => "summary",
            Base::List => "list",
            Base::Flist => "freelist",
        }
    }
    /// Intrusive bases write into frames, so their pools must be committed.
    fn sparse(self) -> bool {
        matches!(self, Base::Bitmap | Base::Summary)
    }
}

/// Pool region for `frames`. Sparse (`MAP_NORESERVE`) for the bitmap bases whose
/// metadata never touches handed-out frames; committed + prefaulted for the
/// intrusive bases, which write nodes into the frames they register.
fn region_for(frames: usize, sparse: bool) -> Region {
    let bytes = frames * BASE_BYTES;
    if sparse {
        Region::new_sparse(bytes, MAX_BLOCK_BYTES)
    } else {
        let r = Region::new(bytes, MAX_BLOCK_BYTES);
        r.prefault_all();
        r
    }
}

/// The cache lines the metadata write of `try_init` touches over `[r]`, for the
/// `_cold` flush: the bitmap host span for the bitmap bases (contiguous), the
/// max-block-strided block heads for the list, the single run head for the
/// freelist. Returned as a boxed closure so a group can flush the right thing.
fn cold_flush<'a>(base: Base, r: &'a Region, frames: usize) -> Box<dyn Fn() + 'a> {
    match base {
        // The host is the whole first (only) usable range at `phys_base`.
        Base::Bitmap => {
            let bytes = bitmap_bytes(frames, ORDERS, None);
            Box::new(move || flush_span(r.ptr(), bytes))
        }
        Base::Summary => {
            let bytes = bitmap_bytes(frames, ORDERS, Some(GATE));
            Box::new(move || flush_span(r.ptr(), bytes))
        }
        // A max-block-aligned contiguous span decomposes into one order-9 node
        // per max-block window; flush each node head.
        Base::List => {
            let heads: Vec<usize> = (0..frames)
                .step_by(MAX_BLOCK)
                .map(|f| r.addr() + f * BASE_BYTES)
                .collect();
            Box::new(move || flush_addrs(&heads))
        }
        // One run node at the range base.
        Base::Flist => {
            let head = [r.addr()];
            Box::new(move || flush_addrs(&head))
        }
    }
}

/// Time one `try_init` point: `prep` installs a fresh allocator (init consumes
/// the one-time setup, so each op needs a virgin instance) and runs `flush`;
/// the timed op is the init itself. `mk` rebuilds the base allocator.
#[allow(clippy::too_many_arguments)]
fn init_point<A: RegionInit>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    id: usize,
    mk: impl Fn() -> A,
    phys: usize,
    virt: *mut u8,
    span_len: usize,
    usable: &[PhysRange],
    flush: &dyn Fn(),
) {
    let cell = RefCell::new(mk());
    bench_per_op(
        g,
        label,
        id,
        || {
            *cell.borrow_mut() = mk();
            flush();
        },
        || {
            // SAFETY: `phys`/`virt` describe an identity-mapped, exclusively-owned,
            // max-block-aligned span; the `usable` ranges lie within it. `prep`
            // installs a fresh allocator each op, so the one-time init guard passes.
            let res = unsafe { cell.borrow().try_init(phys, virt, span_len, usable) };
            black_box(res).expect("init failed");
        },
    );
}

/// Lay out `sizes.len()` usable islands (frame counts) separated by one-frame
/// reserved holes from `phys_base`. Returns the ranges and the total span frame
/// count (last island's end offset).
fn build_islands(phys_base: usize, sizes: &[usize]) -> (Vec<PhysRange>, usize) {
    let mut ranges = Vec::with_capacity(sizes.len());
    let mut cur = 0usize;
    for (i, &s) in sizes.iter().enumerate() {
        if i > 0 {
            cur += 1; // one-frame hole between islands
        }
        ranges.push(PhysRange {
            base: phys_base + cur * BASE_BYTES,
            len: s * BASE_BYTES,
        });
        cur += s;
    }
    (ranges, cur)
}

/// Span frames a `sizes` island layout occupies (mirrors [`build_islands`]).
fn islands_span(sizes: &[usize]) -> usize {
    sizes.iter().sum::<usize>() + sizes.len().saturating_sub(1)
}

/// Bitmap-base spans (sparse): 16 MiB .. 64 GiB.
const SPAN_SPARSE: [usize; 5] = [1 << 12, 1 << 15, 1 << 18, 1 << 21, 1 << 24];
/// Intrusive-base spans (committed): 16 MiB .. 1 GiB - the intrusive pools
/// commit every frame, so the top of the sweep is capped.
const SPAN_DENSE: [usize; 4] = [1 << 12, 1 << 14, 1 << 16, 1 << 18];

/// One `init_span` row for one base: `try_init_region` over a single fully-usable
/// span of `frames`.
fn init_span_base(g: &mut BenchmarkGroup<'_, WallTime>, base: Base, frames: usize, temp: Temp) {
    let r = region_for(frames, base.sparse());
    let usable = [PhysRange {
        base: r.addr(),
        len: r.len(),
    }];
    let noop = || {};
    let cold = cold_flush(base, &r, frames);
    let flush: &dyn Fn() = if matches!(temp, Temp::Cold) {
        &*cold
    } else {
        &noop
    };
    let (phys, virt, span) = (r.addr(), r.ptr(), r.len());
    let label = base.tag();
    match base {
        Base::Bitmap => init_point(
            g,
            label,
            frames,
            || Bitmap::new(BASE),
            phys,
            virt,
            span,
            &usable,
            flush,
        ),
        Base::Summary => init_point(
            g,
            label,
            frames,
            || Summary::new(BASE),
            phys,
            virt,
            span,
            &usable,
            flush,
        ),
        Base::List => init_point(
            g,
            label,
            frames,
            || List::new(BASE),
            phys,
            virt,
            span,
            &usable,
            flush,
        ),
        Base::Flist => init_point(
            g,
            label,
            frames,
            || Flist::new(BASE),
            phys,
            virt,
            span,
            &usable,
            flush,
        ),
    }
}

fn init_span_run(c: &mut Criterion, temp: Temp) {
    announce();
    let mut g = c.benchmark_group(format!("init_span{}", temp.suffix()));
    g.sample_size(30);
    for base in Base::ALL {
        let spans: &[usize] = if base.sparse() {
            &SPAN_SPARSE
        } else {
            &SPAN_DENSE
        };
        for &frames in spans {
            init_span_base(&mut g, base, frames, temp);
        }
    }
    g.finish();
}

fn init_span(c: &mut Criterion) {
    init_span_run(c, Temp::Warm);
}
fn init_span_cold(c: &mut Criterion) {
    init_span_run(c, Temp::Cold);
}

/// Host-island frames for the range-count sweeps: hosts the bitmap and holds
/// (nearly) all usable capacity, so total usable is ~fixed as `U` varies.
const ISLAND0: usize = 1 << 14;
/// Usable-range counts swept.
const RANGE_COUNTS: [usize; 5] = [1, 4, 16, 64, 256];

/// `sizes` for `U` islands: one host island of [`ISLAND0`] frames then `U-1`
/// one-frame islands (each isolated by a reserved hole, so it seeds an
/// unmergeable order-0 block).
fn range_sizes(u: usize) -> Vec<usize> {
    let mut s = vec![ISLAND0];
    s.extend(std::iter::repeat_n(1usize, u - 1));
    s
}

fn init_ranges_base(g: &mut BenchmarkGroup<'_, WallTime>, base: Base, u: usize) {
    let sizes = range_sizes(u);
    let r = region_for(islands_span(&sizes), base.sparse());
    let (usable, _span) = build_islands(r.addr(), &sizes);
    let (phys, virt, span) = (r.addr(), r.ptr(), r.len());
    let noop = || {};
    let label = base.tag();
    match base {
        Base::Bitmap => init_point(
            g,
            label,
            u,
            || Bitmap::new(BASE),
            phys,
            virt,
            span,
            &usable,
            &noop,
        ),
        Base::Summary => init_point(
            g,
            label,
            u,
            || Summary::new(BASE),
            phys,
            virt,
            span,
            &usable,
            &noop,
        ),
        Base::List => init_point(
            g,
            label,
            u,
            || List::new(BASE),
            phys,
            virt,
            span,
            &usable,
            &noop,
        ),
        Base::Flist => init_point(
            g,
            label,
            u,
            || Flist::new(BASE),
            phys,
            virt,
            span,
            &usable,
            &noop,
        ),
    }
}

fn init_ranges(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("init_ranges");
    g.sample_size(30);
    for base in Base::ALL {
        for &u in &RANGE_COUNTS {
            init_ranges_base(&mut g, base, u);
        }
    }
    g.finish();
}

/// Island counts swept for the host-placement group.
const HOST_COUNTS: [usize; 3] = [16, 64, 256];

/// `sizes` for `U` islands with the host island (the only one large enough to
/// hold the bitmap) at index `host_idx`; all others are one frame.
fn host_sizes(u: usize, host_idx: usize) -> Vec<usize> {
    (0..u)
        .map(|i| if i == host_idx { ISLAND0 } else { 1 })
        .collect()
}

/// Bitmap-base only host-placement row.
fn init_host_base(g: &mut BenchmarkGroup<'_, WallTime>, base: Base, u: usize, place: Placement) {
    let host_idx = place.index(u);
    let sizes = host_sizes(u, host_idx);
    let r = region_for(islands_span(&sizes), base.sparse());
    let (usable, _span) = build_islands(r.addr(), &sizes);
    let (phys, virt, span) = (r.addr(), r.ptr(), r.len());
    let noop = || {};
    let label = format!("{}_{}", base.tag(), place.tag());
    match base {
        Base::Bitmap => init_point(
            g,
            &label,
            u,
            || Bitmap::new(BASE),
            phys,
            virt,
            span,
            &usable,
            &noop,
        ),
        Base::Summary => init_point(
            g,
            &label,
            u,
            || Summary::new(BASE),
            phys,
            virt,
            span,
            &usable,
            &noop,
        ),
        _ => unreachable!("init_host runs the bitmap bases only"),
    }
}

fn init_host(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("init_host");
    g.sample_size(30);
    for base in [Base::Bitmap, Base::Summary] {
        for place in Placement::ALL {
            for &u in &HOST_COUNTS {
                init_host_base(&mut g, base, u, place);
            }
        }
    }
    g.finish();
}

/// Frames the base carves out of the front of the first usable range to host its
/// bitmap (`0` for the intrusive bases, which store their nodes in-frame).
fn reserved_frames(base: Base, frames: usize) -> usize {
    let bytes = match base {
        Base::Bitmap => bitmap_bytes(frames, ORDERS, None),
        Base::Summary => bitmap_bytes(frames, ORDERS, Some(GATE)),
        Base::List | Base::Flist => 0,
    };
    bytes.div_ceil(BASE_BYTES)
}

/// Usable ranges that host the metadata (if any) then seed exactly one free
/// order-0 block and one free order-9 block, both at bitmap word 0. With the only
/// free blocks sitting at the front of their order segments, every base finds its
/// block in O(1) - so `first_alloc` measures cold-touch, not search depth (which
/// `alloc_scan` sweeps instead).
fn seed_ranges(base: Base, phys: usize, frames: usize) -> Vec<PhysRange> {
    let host = reserved_frames(base, frames);
    let a0 = host; // first free frame past the metadata host
    let a9 = (a0 + 1).div_ceil(MAX_BLOCK) * MAX_BLOCK; // next max-block boundary
    debug_assert!(a9 + MAX_BLOCK <= frames, "seed blocks overrun the span");
    let mut usable = Vec::with_capacity(3);
    if host > 0 {
        usable.push(PhysRange {
            base: phys,
            len: host * BASE_BYTES,
        });
    }
    usable.push(PhysRange {
        base: phys + a0 * BASE_BYTES,
        len: BASE_BYTES,
    });
    usable.push(PhysRange {
        base: phys + a9 * BASE_BYTES,
        len: MAX_BLOCK * BASE_BYTES,
    });
    usable
}

/// One `first_alloc` row: for each base, the first `allocate_physical(ps)` after
/// a fresh init (per-op, cold metadata) plus a warm steady-state `round_trip`
/// baseline (batched). `ps` is `BASE` or `HUGE`. The free structure is seeded so
/// the search is O(1) (see [`seed_ranges`]); the timed cost is the cold-touch.
fn first_alloc_base(g: &mut BenchmarkGroup<'_, WallTime>, base: Base, frames: usize) {
    let r = region_for(frames, base.sparse());
    let (phys, virt, span) = (r.addr(), r.ptr(), r.len());
    let usable = seed_ranges(base, phys, frames);

    // Build+init an allocator into `cell`; used by the per-op prep to reset cold
    // metadata before each timed first allocation.
    macro_rules! first_alloc_for {
        ($mk:expr) => {{
            let cell = RefCell::new($mk());
            let reset = || {
                let a = $mk();
                // SAFETY: identity-mapped, exclusively-owned, max-block-aligned span;
                // the seed ranges are disjoint and in-span. Fresh allocator each op.
                unsafe { a.try_init(phys, virt, span, &usable).expect("init") };
                *cell.borrow_mut() = a;
            };
            for (tag, ps) in [("base", BASE), ("huge", HUGE)] {
                bench_per_op(
                    g,
                    &format!("{}_{}", base.tag(), tag),
                    frames,
                    &reset,
                    || {
                        black_box(cell.borrow().allocate_physical(ps, n(1))).ok();
                    },
                );
            }
            // Warm baseline: one initialised allocator, batched net-zero round trip.
            let warm = $mk();
            // SAFETY: as `reset` above; a single init before the timed batch.
            unsafe { warm.try_init(phys, virt, span, &usable).expect("init") };
            bench_batched(g, &format!("{}_warm", base.tag()), frames, || {
                round_trip(&warm)
            });
        }};
    }
    match base {
        Base::Bitmap => first_alloc_for!(|| Bitmap::new(BASE)),
        Base::Summary => first_alloc_for!(|| Summary::new(BASE)),
        Base::List => first_alloc_for!(|| List::new(BASE)),
        Base::Flist => first_alloc_for!(|| Flist::new(BASE)),
    }
}

/// Spans for the first-alloc sweep (16 MiB .. 64 GiB / 1 GiB). With the search
/// held O(1) by [`seed_ranges`], cold-touch is genuinely near-flat in span, so a
/// coarse sweep suffices to confirm the flatness.
const FIRST_SPARSE: [usize; 3] = [1 << 12, 1 << 18, 1 << 24];
const FIRST_DENSE: [usize; 2] = [1 << 12, 1 << 18];

fn first_alloc(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("first_alloc");
    g.sample_size(30);
    for base in Base::ALL {
        let spans: &[usize] = if base.sparse() {
            &FIRST_SPARSE
        } else {
            &FIRST_DENSE
        };
        for &frames in spans {
            first_alloc_base(&mut g, base, frames);
        }
    }
    g.finish();
}

/// Fixed span for the scan-order study: 1 GiB sparse. Large enough that the empty
/// low-order bitmap segments are hundreds of cache lines, so the ascending scan
/// is visible.
const SCAN_SPAN: usize = 1 << 18;

/// One `alloc_scan` row: seed a single free order-`k` block just above the
/// metadata host, then time the first order-0 `allocate_physical`.
fn alloc_scan_base(g: &mut BenchmarkGroup<'_, WallTime>, base: Base, k: usize) {
    let r = region_for(SCAN_SPAN, base.sparse());
    let (phys, virt, span) = (r.addr(), r.ptr(), r.len());
    // Metadata host, then one order-k block at the first 2^k boundary past it.
    let host = reserved_frames(base, SCAN_SPAN);
    let off = host.div_ceil(1 << k) << k;
    debug_assert!(off + (1 << k) <= SCAN_SPAN, "seed block overruns the span");
    let usable = [
        PhysRange {
            base: phys,
            len: host * BASE_BYTES,
        },
        PhysRange {
            base: phys + off * BASE_BYTES,
            len: (1 << k) * BASE_BYTES,
        },
    ];
    macro_rules! scan_for {
        ($mk:expr) => {{
            let cell = RefCell::new($mk());
            let reset = || {
                let a = $mk();
                // SAFETY: identity-mapped, exclusively-owned, max-block-aligned span;
                // the host and seed ranges are disjoint and in-span. Fresh each op.
                unsafe { a.try_init(phys, virt, span, &usable).expect("init") };
                *cell.borrow_mut() = a;
            };
            bench_per_op(g, base.tag(), k, &reset, || {
                black_box(cell.borrow().allocate_physical(BASE, n(1))).ok();
            });
        }};
    }
    match base {
        Base::Bitmap => scan_for!(|| Bitmap::new(BASE)),
        Base::Summary => scan_for!(|| Summary::new(BASE)),
        _ => unreachable!("alloc_scan runs the bitmap bases only"),
    }
}

fn alloc_scan(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("alloc_scan");
    g.sample_size(30);
    for base in [Base::Bitmap, Base::Summary] {
        for k in 0..ORDERS {
            alloc_scan_base(&mut g, base, k);
        }
    }
    g.finish();
}

/// Span for the donation groups: 32 max-order blocks = 64 MiB, enough to host a
/// reserved top hole up to `big` while the bottom hosts the bitmap + churn set.
const DONATE_FRAMES: usize = 32 * MAX_BLOCK;
/// Donated hole sizes (frames): one base frame, one 2 MiB block, 16 MiB.
const DONATE_SIZES: [(&str, usize); 3] = [("f1", 1), ("m2", MAX_BLOCK), ("big", 8 * MAX_BLOCK)];
/// Occupancy percentages for the live-donation group.
const OCCUPANCY: [usize; 3] = [0, 50, 90];

/// Build a fresh allocator over `[phys,virt,span]` whose top `hole_frames` are
/// left reserved (usable = the bottom range only), optionally draining `occ_pct`
/// % of the usable frames to model a live, partly-full allocator. Returns the
/// hole `(base, len)`.
///
/// `A::init_region` is used with the bottom range as the single usable range;
/// the top hole is registered later by the timed `add_usable`.
fn donate_reset<A: PhysicalAllocator + RegionInit>(
    a: &A,
    phys: usize,
    virt: *mut u8,
    span: usize,
    hole_frames: usize,
    occ_pct: usize,
) -> (usize, usize) {
    let bottom_frames = DONATE_FRAMES - hole_frames;
    let usable = [PhysRange {
        base: phys,
        len: bottom_frames * BASE_BYTES,
    }];
    // SAFETY: identity-mapped, exclusively-owned, max-block-aligned span; the
    // bottom usable range lies within it and hosts the metadata. Fresh each op.
    unsafe { a.try_init(phys, virt, span, &usable).expect("init") };
    if occ_pct > 0 {
        // Deterministic churn: hold `occ_pct`% of the bottom's order-0 frames.
        let want = bottom_frames * occ_pct / 100;
        for _ in 0..want {
            if a.allocate_physical(BASE, n(1)).is_err() {
                break;
            }
        }
    }
    let hole_base = phys + (DONATE_FRAMES - hole_frames) * BASE_BYTES;
    (hole_base, hole_frames * BASE_BYTES)
}

/// One donation row for one base: `add_usable` of a `hole_frames` top hole into
/// an allocator rebuilt (and churned to `occ_pct`) untimed before every op.
fn donate_base(
    g: &mut BenchmarkGroup<'_, WallTime>,
    base: Base,
    label: &str,
    id: usize,
    hole_frames: usize,
    occ_pct: usize,
) {
    let r = region_for(DONATE_FRAMES, base.sparse());
    let (phys, virt, span) = (r.addr(), r.ptr(), r.len());
    macro_rules! donate_for {
        ($mk:expr) => {{
            let cell = RefCell::new($mk());
            let hole = std::cell::Cell::new((0usize, 0usize));
            bench_per_op(
                g,
                label,
                id,
                || {
                    let a = $mk();
                    let h = donate_reset(&a, phys, virt, span, hole_frames, occ_pct);
                    hole.set(h);
                    *cell.borrow_mut() = a;
                },
                || {
                    let (hb, hl) = hole.get();
                    // SAFETY: `[hb, hb+hl)` is the reserved top window of the span -
                    // in-span, base-frame aligned, currently reserved (the rebuild
                    // re-reserves it), exclusively owned.
                    unsafe { cell.borrow().add_usable(hb, hl) };
                },
            );
        }};
    }
    match base {
        Base::Bitmap => donate_for!(|| Bitmap::new(BASE)),
        Base::Summary => donate_for!(|| Summary::new(BASE)),
        Base::List => donate_for!(|| List::new(BASE)),
        Base::Flist => donate_for!(|| Flist::new(BASE)),
    }
}

fn add_usable_boot(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("add_usable_boot");
    g.sample_size(30);
    for base in Base::ALL {
        for &(tag, hole_frames) in &DONATE_SIZES {
            donate_base(
                &mut g,
                base,
                &format!("{}_{}", base.tag(), tag),
                hole_frames,
                hole_frames,
                0,
            );
        }
    }
    g.finish();
}

fn add_usable_live(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("add_usable_live");
    g.sample_size(30);
    // Fixed 2 MiB donation; sweep occupancy (the live-load axis).
    for base in Base::ALL {
        for &occ in &OCCUPANCY {
            donate_base(&mut g, base, base.tag(), occ, MAX_BLOCK, occ);
        }
    }
    g.finish();
}

/// Frames per region for the regioned-init sweep: 64 MiB, small enough that the
/// `dense` (committed) variant at `REGIONS = 16` stays ~1 GiB.
const REG_FRAMES: usize = 1 << 14;

/// One `regioned_init` row: init all `R` regions of a summary-backed
/// [`RegionedAllocator`], per-op with a fresh-allocator rebuild.
fn regioned_init_point<const R: usize>(g: &mut BenchmarkGroup<'_, WallTime>, sparse: bool) {
    type Reg<const R: usize> = RegionedAllocator<R, Summary, BenchCpuId>;
    let mem: Vec<Region> = (0..R).map(|_| region_for(REG_FRAMES, sparse)).collect();
    let mk = || Reg::<R>::new(BASE, [const { Summary::new(BASE) }; R]);
    let cell = RefCell::new(mk());
    let label = if sparse { "sparse" } else { "dense" };
    bench_per_op(
        g,
        label,
        R,
        || *cell.borrow_mut() = mk(),
        || {
            let a = cell.borrow();
            for (i, r) in mem.iter().enumerate() {
                let usable = [PhysRange {
                    base: r.addr(),
                    len: r.len(),
                }];
                // SAFETY: each region's span is identity-mapped, exclusively owned,
                // max-block aligned and disjoint; the single usable range covers it.
                // Fresh allocator each op, so every region's one-time init passes.
                unsafe { a.init_at(i, r.addr(), r.ptr(), r.len(), &usable) };
            }
        },
    );
}

fn regioned_init(c: &mut Criterion) {
    announce();
    CPU.set(0);
    let mut g = c.benchmark_group("regioned_init");
    g.sample_size(30);
    for &sparse in &[true, false] {
        regioned_init_point::<1>(&mut g, sparse);
        regioned_init_point::<2>(&mut g, sparse);
        regioned_init_point::<4>(&mut g, sparse);
        regioned_init_point::<8>(&mut g, sparse);
        regioned_init_point::<16>(&mut g, sparse);
    }
    g.finish();
}

criterion_group!(
    benches,
    init_span,
    init_span_cold,
    init_ranges,
    init_host,
    first_alloc,
    alloc_scan,
    add_usable_boot,
    add_usable_live,
    regioned_init
);
criterion_main!(benches);
