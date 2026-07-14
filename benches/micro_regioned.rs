//! Controlled-state, single-threaded microbenches for the
//! [`RegionedAllocator`](RegionedAllocator) wrapper.
//!
//! Every group uses [`SummaryBuddyAllocator`] as the per-region backend.
//!
//! ## Groups
//!
//! * **`local_hit`** - round trip that succeeds on the home region (no
//!   fallback). Swept over `REGIONS`; a `bare` row isolates the wrapper floor
//!   at `R = 1`. State-restoring, batched warm.
//! * **`fallback_depth`** - home + first `d-1` fallback regions exhausted, the
//!   region at depth `d` holding one free frame. The round trip probes `d`
//!   empty backends before the hit and routes the free back. One group label per
//!   `REGIONS`, input axis `d`. State-restoring, batched warm.
//! * **`fallback_fail`** - every region exhausted: the total-miss path that
//!   turns one backend OOM into `REGIONS` backend OOM probes. `base` and `huge`
//!   request rows, input axis `REGIONS`. Batched warm (nothing to free).
//! * **`free_route`** - one held frame from a controlled owner region, freed
//!   per-op: isolates the linear `region_of()` scan (owner at
//!   `start`/`mid`/`end`). Per-op with an untimed re-alloc rebuild.
//! * **`add_usable_route`** - late-donation routing: a reserved hole at a
//!   controlled owner region donated via `add_usable`. Per-op with a full
//!   untimed fresh-allocator rebuild (the range becomes free, so the op does
//!   not restore state). Donated sizes `f1` (one base frame) and `m2` (2 MiB).
//! * **`chain_depth`** - `alloc_in_chain` over a chain with `d` exhausted
//!   regions before the hit (`start`/`mid`/`end`), independent of CPU
//!   selection, plus an all-`fail` row. State-restoring, batched warm.
//! * **`pinned_region`** - `alloc_in_region` round trip: the baseline where the
//!   policy already names the target region (index + assert + one backend op).
//! * **`largest_request_boundary`** - the structural rule that a single
//!   allocation is bounded by one region: a request that `fits_one` region
//!   versus one that `spans_regions` (enough free capacity globally, none in a
//!   single region) and must therefore fail. Semantic control group.
//!
//! Per-op points sit on the `Instant` floor announced as `instant_floor_ns=<n>`
//! on stderr; batched points do not. Single-threaded and deterministic
//! throughout: the tail *is* the worst state (largest `REGIONS`/`depth`, `end`
//! placement).
//!
//! Run with:
//! ```text
//! cargo bench --bench micro_regioned
//! cargo bench --bench micro_regioned -- fallback_depth
//! ```

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, criterion_group, criterion_main};
use frame_alloc::{
    AllocError, PageSize, PhysRange, PhysicalAllocator, RegionInit, RegionedAllocator,
    SummaryBuddyAllocator,
};
use std::cell::{Cell, RefCell};
use std::hint::black_box;

#[path = "common/harness.rs"]
mod harness;
#[path = "common/micro.rs"]
mod micro;
#[path = "common/stats.rs"]
mod stats;

use harness::{BenchCpuId, CPU, IdentityProv, Region, n};
use micro::{BASE, BASE_BYTES, Placement, announce, bench_batched, bench_per_op, round_trip};

/// Orders for the per-region backend: order 9 = 512 base frames = one 2 MiB
/// huge page, so `HUGE` is a representable max-order request.
const ORDERS: usize = 10;
/// Frames in a max-order (order `ORDERS-1`) block: 512 = 2 MiB.
const MAX_BLOCK: usize = 1 << (ORDERS - 1);
/// One 2 MiB huge page - the backend's largest request (`= max_page`).
const HUGE: PageSize = PageSize::from_log2(12 + (ORDERS as u8) - 1);

type Summary = SummaryBuddyAllocator<ORDERS, IdentityProv>;
type Regioned<const R: usize> = RegionedAllocator<R, Summary, BenchCpuId>;

/// Frames per region for the routing/fallback groups: enough order-0 frames to
/// drain and re-fill without touching the max-order path.
const FRAMES: usize = 64;
/// Frames per region for `add_usable_route` / `largest_request_boundary`: two
/// max-order blocks, so a 2 MiB hole/block sits at an aligned top window.
const FRAMES_BIG: usize = 2 * MAX_BLOCK;

/// A sparse (`MAP_NORESERVE`) region span, max-block aligned as the backend's
/// `init` requires. Sparse is sound because `SummaryBuddy` keeps its bitmap in
/// the pool's first frames and never writes into a handed-out frame.
fn region_mem(frames: usize) -> Region {
    Region::new_sparse(frames * BASE_BYTES, BASE_BYTES << (ORDERS - 1))
}

/// Build a fresh regioned allocator over `mem`, freeing `usable_frames[i]` of
/// each region `i` (the rest stays reserved). `usable_frames.len() == R`.
fn build_over<const R: usize>(mem: &[Region], usable_frames: &[usize; R]) -> Regioned<R> {
    let a: Regioned<R> = RegionedAllocator::new(BASE, [const { Summary::new(BASE) }; R]);
    for i in 0..R {
        let r = &mem[i];
        let usable = [PhysRange {
            base: r.addr(),
            len: usable_frames[i] * BASE_BYTES,
        }];
        // SAFETY: identity-mapped, exclusively-owned, max-block-aligned disjoint
        // span; the single usable range lies within it.
        unsafe { a.init_at(i, r.addr(), r.len(), &usable) };
    }
    a
}

/// Build over freshly-allocated memory with every region fully usable; returns
/// the allocator and the memory that backs it (drop order: allocator first).
fn build_full<const R: usize>(frames: usize) -> (Regioned<R>, Vec<Region>) {
    let mem: Vec<Region> = (0..R).map(|_| region_mem(frames)).collect();
    let a = build_over::<R>(&mem, &[frames; R]);
    (a, mem)
}

/// Drain region `idx` to empty via the pinned path (never steals), returning
/// the frames handed out (ascending order not guaranteed).
fn drain_region<const R: usize>(a: &Regioned<R>, idx: usize) -> Vec<usize> {
    let mut v = Vec::new();
    while let Ok(p) = a.alloc_in_region(idx, BASE, n(1)) {
        v.push(p);
    }
    v
}

/// One `local_hit` row: home region (CPU 0 -> region 0) is non-empty, so the
/// round trip succeeds first-try with no fallback probing.
fn local_hit_point<const R: usize>(g: &mut BenchmarkGroup<'_, WallTime>) {
    let (a, _mem) = build_full::<R>(FRAMES);
    bench_batched(g, "regioned", R, || round_trip(&a));
}

fn local_hit(c: &mut Criterion) {
    announce();
    CPU.set(0);
    let mut g = c.benchmark_group("local_hit");
    // Wrapper floor: a lone backend with no regioned layer in front.
    {
        let mem = region_mem(FRAMES);
        let a = Summary::new(BASE);
        // SAFETY: identity-mapped, exclusively-owned, max-block-aligned pool.
        unsafe { a.init_region(mem.addr(), mem.len()) };
        bench_batched(&mut g, "bare", 1, || round_trip(&a));
    }
    local_hit_point::<1>(&mut g);
    local_hit_point::<2>(&mut g);
    local_hit_point::<4>(&mut g);
    local_hit_point::<8>(&mut g);
    local_hit_point::<16>(&mut g);
    g.finish();
}

/// Build the depth-`d` fallback state: every region drained, then one frame
/// freed back into the region at round-robin offset `d` from home (CPU 0 ->
/// home 0).
fn fallback_depth_state<const R: usize>(frames: usize, depth: usize) -> (Regioned<R>, Vec<Region>) {
    let (a, mem) = build_full::<R>(frames);
    let mut kept = 0usize;
    for i in 0..R {
        let v = drain_region(&a, i);
        if i == depth {
            kept = v[0];
        }
    }
    // SAFETY: `kept` was just handed out by region `depth`; routed back to it.
    unsafe { a.deallocate_physical(BASE, n(1), kept) };
    (a, mem)
}

fn fallback_depth_point<const R: usize>(g: &mut BenchmarkGroup<'_, WallTime>) {
    for depth in 0..R {
        let (a, _mem) = fallback_depth_state::<R>(FRAMES, depth);
        bench_batched(g, &format!("r{R}"), depth, || round_trip(&a));
    }
}

fn fallback_depth(c: &mut Criterion) {
    announce();
    CPU.set(0);
    let mut g = c.benchmark_group("fallback_depth");
    fallback_depth_point::<2>(&mut g);
    fallback_depth_point::<4>(&mut g);
    fallback_depth_point::<8>(&mut g);
    fallback_depth_point::<16>(&mut g);
    g.finish();
}

/// One `fallback_fail` row: every region exhausted, so both requests walk all
/// `R` backends and return `OutOfMemory`. Nothing to free, so batched warm.
fn fallback_fail_point<const R: usize>(g: &mut BenchmarkGroup<'_, WallTime>) {
    let (a, _mem) = build_full::<R>(FRAMES);
    for i in 0..R {
        let _ = drain_region(&a, i);
    }
    bench_batched(g, "base", R, || {
        debug_assert!(matches!(
            a.allocate_physical(BASE, n(1)),
            Err(AllocError::OutOfMemory)
        ));
        black_box(a.allocate_physical(BASE, n(1))).ok();
    });
    bench_batched(g, "huge", R, || {
        debug_assert!(matches!(
            a.allocate_physical(HUGE, n(1)),
            Err(AllocError::OutOfMemory)
        ));
        black_box(a.allocate_physical(HUGE, n(1))).ok();
    });
}

fn fallback_fail(c: &mut Criterion) {
    announce();
    CPU.set(0);
    let mut g = c.benchmark_group("fallback_fail");
    fallback_fail_point::<1>(&mut g);
    fallback_fail_point::<2>(&mut g);
    fallback_fail_point::<4>(&mut g);
    fallback_fail_point::<8>(&mut g);
    fallback_fail_point::<16>(&mut g);
    g.finish();
}

/// `free_route` rows for one `R`: free a frame owned by the region at
/// `start`/`mid`/`end`, isolating the linear `region_of()` scan (scan depth =
/// owner index). Per-op - the free mutates the region, so an untimed re-alloc
/// from the same owner rebuilds the single held frame before each timed free.
fn free_route_point<const R: usize>(g: &mut BenchmarkGroup<'_, WallTime>) {
    for place in Placement::ALL {
        let owner = place.index(R);
        let (a, _mem) = build_full::<R>(FRAMES);
        // `held` is (re)set by `prep` before every timed `op`; the initial value
        // is never freed. prep-alloc / op-free is net-zero, so the region never
        // drains across the batch.
        let held = Cell::new(0usize);
        bench_per_op(
            g,
            &format!("owner_{}", place.tag()),
            R,
            || held.set(a.alloc_in_region(owner, BASE, n(1)).expect("region ample")),
            || {
                // SAFETY: `held` is the frame `prep` just allocated from `owner`;
                // freed exactly once per op with its original `(BASE, 1)`.
                unsafe { a.deallocate_physical(BASE, n(1), held.get()) };
            },
        );
    }
}

fn free_route(c: &mut Criterion) {
    announce();
    CPU.set(0);
    let mut g = c.benchmark_group("free_route");
    g.sample_size(30);
    free_route_point::<1>(&mut g);
    free_route_point::<2>(&mut g);
    free_route_point::<4>(&mut g);
    free_route_point::<8>(&mut g);
    free_route_point::<16>(&mut g);
    g.finish();
}

/// Fresh allocator over `mem` whose region `owner` keeps a top hole of
/// `hole_frames` reserved (all other regions fully usable). `add_usable` on
/// that hole routes through `region_of(hole_base)` - a scan of `owner+1`
/// regions.
fn build_hole<const R: usize>(
    mem: &[Region],
    frames: usize,
    owner: usize,
    hole_frames: usize,
) -> Regioned<R> {
    let mut usable = [frames; R];
    usable[owner] = frames - hole_frames;
    build_over::<R>(mem, &usable)
}

/// `add_usable_route` rows for one donated size and `R`: donate a reserved hole
/// at owner `start`/`mid`/`end`. Every op is preceded by an untimed *fresh-allocator*
/// rebuild that.
fn add_usable_point<const R: usize>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    tag: &str,
    hole_frames: usize,
) {
    for place in Placement::ALL {
        let owner = place.index(R);
        let mem: Vec<Region> = (0..R).map(|_| region_mem(FRAMES_BIG)).collect();
        let hole_base = mem[owner].addr() + (FRAMES_BIG - hole_frames) * BASE_BYTES;
        let hole_len = hole_frames * BASE_BYTES;
        let cell = RefCell::new(build_hole::<R>(&mem, FRAMES_BIG, owner, hole_frames));
        bench_per_op(
            g,
            &format!("{tag}_{}", place.tag()),
            R,
            || *cell.borrow_mut() = build_hole::<R>(&mem, FRAMES_BIG, owner, hole_frames),
            || {
                // SAFETY: `[hole_base, +hole_len)` is the reserved top window of
                // `owner`'s span - in-span, base-frame aligned, currently
                // reserved (the rebuild re-reserves it), exclusively owned.
                unsafe { cell.borrow().add_usable(hole_base, hole_len) };
            },
        );
    }
}

fn add_usable_route(c: &mut Criterion) {
    announce();
    CPU.set(0);
    let mut g = c.benchmark_group("add_usable_route");
    g.sample_size(30);
    for &(tag, hole_frames) in &[("f1", 1usize), ("m2", MAX_BLOCK)] {
        add_usable_point::<1>(&mut g, tag, hole_frames);
        add_usable_point::<2>(&mut g, tag, hole_frames);
        add_usable_point::<4>(&mut g, tag, hole_frames);
        add_usable_point::<8>(&mut g, tag, hole_frames);
        add_usable_point::<16>(&mut g, tag, hole_frames);
    }
    g.finish();
}

/// `chain_depth` rows for chain length `R` (`chain = [0, 1, .., R-1]`): the hit
/// sits at chain position `start`/`mid`/`end`, with every earlier region
/// exhausted.
fn chain_depth_point<const R: usize>(g: &mut BenchmarkGroup<'_, WallTime>) {
    let chain: Vec<usize> = (0..R).collect();
    for place in Placement::ALL {
        let hit = place.index(R);
        let (a, _mem) = build_full::<R>(FRAMES);
        for i in 0..R {
            let v = drain_region(&a, i);
            if i == hit {
                // SAFETY: `v[0]` was just handed out by region `hit`; routed back.
                unsafe { a.deallocate_physical(BASE, n(1), v[0]) };
            }
        }
        let chain = chain.clone();
        bench_batched(g, &format!("hit_{}", place.tag()), R, || {
            let p = a
                .alloc_in_chain(&chain, BASE, n(1))
                .expect("chain hit region free");
            // SAFETY: `p` was just returned; freed once with its original request.
            unsafe { a.deallocate_physical(BASE, n(1), p) };
        });
    }
    // All-fail: whole chain exhausted.
    let (a, _mem) = build_full::<R>(FRAMES);
    for i in 0..R {
        let _ = drain_region(&a, i);
    }
    let chain = chain.clone();
    bench_batched(g, "fail", R, || {
        debug_assert!(matches!(
            a.alloc_in_chain(&chain, BASE, n(1)),
            Err(AllocError::OutOfMemory)
        ));
        black_box(a.alloc_in_chain(&chain, BASE, n(1))).ok();
    });
}

fn chain_depth(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("chain_depth");
    chain_depth_point::<1>(&mut g);
    chain_depth_point::<2>(&mut g);
    chain_depth_point::<4>(&mut g);
    chain_depth_point::<8>(&mut g);
    chain_depth_point::<16>(&mut g);
    g.finish();
}

/// `pinned_region` rows for one `R`: `alloc_in_region(target)` round trip where
/// `target` is at `start`/`mid`/`end`.
fn pinned_region_point<const R: usize>(g: &mut BenchmarkGroup<'_, WallTime>) {
    for place in Placement::ALL {
        let target = place.index(R);
        let (a, _mem) = build_full::<R>(FRAMES);
        bench_batched(g, &format!("target_{}", place.tag()), R, || {
            let p = a
                .alloc_in_region(target, BASE, n(1))
                .expect("target region ample");
            // SAFETY: `p` was just returned; freed once with its original request.
            unsafe { a.deallocate_physical(BASE, n(1), p) };
        });
    }
}

fn pinned_region(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("pinned_region");
    pinned_region_point::<1>(&mut g);
    pinned_region_point::<2>(&mut g);
    pinned_region_point::<4>(&mut g);
    pinned_region_point::<8>(&mut g);
    pinned_region_point::<16>(&mut g);
    g.finish();
}

/// `largest_request_boundary` rows for one `R`. Each region is two max-order
/// blocks wide, so its only *whole* order-9 block is the aligned top window
/// `[MAX_BLOCK, 2*MAX_BLOCK)` (the bottom window's low frames host the bitmap).
///
/// * `fits_one` - a 2 MiB request the home region satisfies: state-restoring
///   round trip.
/// * `spans_regions` - that one whole block is held in *every* region, so no
///   single region can satisfy 2 MiB even though the pool holds far more than
///   2 MiB free in total. The request walks all `R` backends and fails: the
///   structural bound that one allocation cannot span regions.
fn largest_boundary_point<const R: usize>(g: &mut BenchmarkGroup<'_, WallTime>) {
    {
        let (a, _mem) = build_full::<R>(FRAMES_BIG);
        bench_batched(g, "fits_one", R, || {
            let p = a
                .allocate_physical(HUGE, n(1))
                .expect("home has a 2 MiB block");
            // SAFETY: `p` was just returned; freed once with its original request.
            unsafe { a.deallocate_physical(HUGE, n(1), p) };
        });
    }
    {
        let (a, _mem) = build_full::<R>(FRAMES_BIG);
        // Hold each region's single whole 2 MiB block (leaked for the bench's
        // lifetime): every region keeps > 2 MiB free, but none contiguously.
        for i in 0..R {
            a.alloc_in_region(i, HUGE, n(1))
                .expect("each region has one 2 MiB block");
        }
        bench_batched(g, "spans_regions", R, || {
            debug_assert!(matches!(
                a.allocate_physical(HUGE, n(1)),
                Err(AllocError::OutOfMemory)
            ));
            black_box(a.allocate_physical(HUGE, n(1))).ok();
        });
    }
}

fn largest_request_boundary(c: &mut Criterion) {
    announce();
    CPU.set(0);
    let mut g = c.benchmark_group("largest_request_boundary");
    largest_boundary_point::<2>(&mut g);
    largest_boundary_point::<4>(&mut g);
    largest_boundary_point::<8>(&mut g);
    largest_boundary_point::<16>(&mut g);
    g.finish();
}

criterion_group!(
    benches,
    local_hit,
    fallback_depth,
    fallback_fail,
    free_route,
    add_usable_route,
    chain_depth,
    pinned_region,
    largest_request_boundary
);
criterion_main!(benches);
