//! Controlled-state single-op microbenches for the buddy-family bases (plus
//! the freelist as a cross-base control): pure latency curves and algorithmic
//! crossovers that the workload sweeps average away.
//!
//! ## Groups
//!
//! * **`scan_cost[_cold]`** — the unified "find the single free frame in a
//!   `W`-word pool" figure across **all four bases** (bitmap, summary, list,
//!   freelist). State: [`leave_one_free_at`] — one free order-0 frame at a
//!   controlled depth (`start`/`mid`/`end`), buddy held, so the round trip is
//!   net-zero. Bitmap/summary scan `O(W)`; the intrusive bases are `O(1)`
//!   pops regardless of `W` (their points verify flatness). Cold flushes the
//!   traversed metadata: bitmap span vs. the single node line — the
//!   metadata-cache-footprint comparison in its purest form.
//! * **`split_depth[_cold]`** — buddy split+merge machinery cost vs. depth.
//!   State: everything held except one max-order (order 9 = 2 MiB) block; an
//!   order-`k` alloc splits `9-k` levels and the free merges them back —
//!   exactly state-restoring, so warm points are batched (no floor). Bases:
//!   bitmap, summary, list. Reads: per-level bit-op vs. pointer push/pop cost.
//! * **`merge_scan[_cold]`** — the list buddy's hidden `O(n)`:
//!   `remove_buddy_locked` linearly scans the order list on merge. State: `L`
//!   free order-0 blocks (buddies held) with the victim's buddy at a
//!   controlled list position (`start`/`mid`/`end` = head/mid/tail); the op
//!   frees the victim, forcing a scan of `position` nodes. The op mutates the
//!   list order, so every point is per-op with a full untimed rebuild.
//!   The bitmap runs the same states as the `O(1)`-merge baseline (its
//!   "position" is vacuous — the three placements should coincide).
//!
//! ## Reading the numbers
//!
//! Warm batched points are best-case µarch (trained branch predictor, one hot
//! address) — honest for crossovers, since every base gets the same flattery;
//! quote absolute latencies from the cold points. Per-op points (all of
//! `merge_scan`, everything cold) sit on the `Instant` floor announced as
//! `instant_floor_ns=<n>` on stderr. `clflush` cold is x86-64 only.
//!
//! Run with:
//! ```text
//! cargo bench --bench micro_buddy
//! cargo bench --bench micro_buddy -- merge_scan
//! ```

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, criterion_group, criterion_main};
use frame_alloc::{
    BitmapBuddyAllocator, FreeListAllocator, GateConfig, ListBuddyAllocator, PhysicalAllocator,
    RegionInit, SummaryBuddyAllocator,
};
use std::collections::HashSet;

#[path = "common/harness.rs"]
mod harness;
#[path = "common/micro.rs"]
mod micro;
#[path = "common/stats.rs"]
mod stats;

use harness::{IdentityProv, Region, n};
use micro::{
    BASE, BASE_BYTES, Placement, Temp, announce, bench_batched, bench_per_op, bitmap_bytes,
    drain_all, flush_addrs, flush_span, leave_one_free_at, round_trip,
};

/// Spare frames absorbing the in-pool bitmap reservation (and pool-size
/// rounding) of the bitmap-based bases; harmless surplus for the intrusive ones.
const MARGIN: usize = 8;

/// Orders for the scan-cost and merge-scan states — matches `summary_gate`'s
/// geometry so the bitmap/summary curves are directly comparable.
const ORDERS_SCAN: usize = 4;

/// Orders for the split-depth sweep: order 9 = 512 frames = one 2 MiB huge
/// page, the deepest split a huge-page-capable configuration performs.
const ORDERS_DEPTH: usize = 10;
const DEPTH_BLOCK: usize = 1 << (ORDERS_DEPTH - 1);

type Bitmap<const O: usize> = BitmapBuddyAllocator<O>;
type Summary<const O: usize> = SummaryBuddyAllocator<O>;
type List<const O: usize> = ListBuddyAllocator<O, IdentityProv>;
type Flist = FreeListAllocator<IdentityProv>;

/// Pool region for `frames` under `orders`. Sparse (`MAP_NORESERVE`) is sound
/// only for the bitmap-based bases, whose metadata never touches handed-out
/// frames; the intrusive bases write nodes *into* frames, so their pools are
/// committed and prefaulted (per the fairness note in `harness::prefault_all`).
fn region_for(frames: usize, orders: usize, sparse: bool) -> Region {
    let bytes = frames * BASE_BYTES;
    let align = BASE_BYTES << (orders - 1); // max-block alignment
    if sparse {
        Region::new_sparse(bytes, align)
    } else {
        let r = Region::new(bytes, align);
        r.prefault_all();
        r
    }
}

fn init_over<A: RegionInit>(a: &A, r: &Region) {
    // SAFETY: identity-mapped, exclusively-owned, max-block-aligned pool.
    unsafe { a.init_region(r.addr(), r.ptr(), r.len()) };
}

/// L1-word widths for the bitmap-based bases (order-0 words, as in
/// `summary_gate`) and the smaller committed widths for the intrusive bases,
/// whose curve is flat in `W` (control points only — their pools commit every
/// frame, so large `W` would just burn RAM).
const SCAN_WIDTHS_DENSE: [usize; 6] = [1, 8, 64, 512, 4096, 32768];
const SCAN_WIDTHS_INTRUSIVE: [usize; 3] = [1, 64, 512];

/// One scan-cost point: warm = batched round trip, cold = flush + per-op.
fn scan_point<A: PhysicalAllocator>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    w: usize,
    temp: Temp,
    a: &A,
    flush: &dyn Fn(),
) {
    match temp {
        Temp::Warm => bench_batched(g, label, w, || round_trip(a)),
        Temp::Cold => bench_per_op(g, label, w, flush, || round_trip(a)),
    }
}

fn scan_cost_run(c: &mut Criterion, temp: Temp) {
    announce();
    let mut g = c.benchmark_group(format!("scan_cost{}", temp.suffix()));
    if matches!(temp, Temp::Cold) {
        g.sample_size(30);
    }
    for place in Placement::ALL {
        let p = place.tag();
        for &w in &SCAN_WIDTHS_DENSE {
            let total = w * micro::WORD_BITS + MARGIN;
            {
                let r = region_for(total, ORDERS_SCAN, true);
                let a = Bitmap::<ORDERS_SCAN>::new(BASE);
                init_over(&a, &r);
                leave_one_free_at(&a, place, r.addr() + (total / 2) * BASE_BYTES);
                let (ptr, bytes) = (r.ptr(), bitmap_bytes(total, ORDERS_SCAN, None));
                scan_point(&mut g, &format!("bitmap_{p}"), w, temp, &a, &|| {
                    flush_span(ptr, bytes)
                });
            }
            {
                let r = region_for(total, ORDERS_SCAN, true);
                let a = Summary::<ORDERS_SCAN>::new(BASE);
                init_over(&a, &r);
                leave_one_free_at(&a, place, r.addr() + (total / 2) * BASE_BYTES);
                let gate = frame_alloc::DefaultGates::SUMMARY_MIN_L1_WORDS;
                let (ptr, bytes) = (r.ptr(), bitmap_bytes(total, ORDERS_SCAN, Some(gate)));
                scan_point(&mut g, &format!("summary_{p}"), w, temp, &a, &|| {
                    flush_span(ptr, bytes)
                });
            }
        }
        for &w in &SCAN_WIDTHS_INTRUSIVE {
            let total = w * micro::WORD_BITS + MARGIN;
            {
                let r = region_for(total, ORDERS_SCAN, false);
                let a = List::<ORDERS_SCAN>::new(BASE);
                init_over(&a, &r);
                let kept = leave_one_free_at(&a, place, r.addr() + (total / 2) * BASE_BYTES);
                scan_point(&mut g, &format!("list_{p}"), w, temp, &a, &|| {
                    flush_addrs(&[kept])
                });
            }
            {
                let r = region_for(total, ORDERS_SCAN, false);
                let a = Flist::new(BASE);
                init_over(&a, &r);
                let kept = leave_one_free_at(&a, place, r.addr() + (total / 2) * BASE_BYTES);
                scan_point(&mut g, &format!("freelist_{p}"), w, temp, &a, &|| {
                    flush_addrs(&[kept])
                });
            }
        }
    }
    g.finish();
}

fn scan_cost(c: &mut Criterion) {
    scan_cost_run(c, Temp::Warm);
}

fn scan_cost_cold(c: &mut Criterion) {
    scan_cost_run(c, Temp::Cold);
}

/// Leave exactly one max-order block free: drain everything, then free the
/// frames of the highest fully-drained naturally-aligned `DEPTH_BLOCK`-frame
/// window ascending (they cascade-merge back to one order-9 block). Returns
/// the block's base address.
fn leave_one_max_block<A: PhysicalAllocator>(a: &A, region_addr: usize) -> usize {
    let addrs = drain_all(a);
    let set: HashSet<usize> = addrs.iter().copied().collect();
    let block_bytes = DEPTH_BLOCK * BASE_BYTES;
    let first = region_addr.next_multiple_of(block_bytes);
    let last = addrs
        .last()
        .copied()
        .expect("pool had no allocatable frame");
    let mut cand = last & !(block_bytes - 1);
    loop {
        assert!(cand >= first, "no fully-free aligned max block in pool");
        if (0..DEPTH_BLOCK).all(|i| set.contains(&(cand + i * BASE_BYTES))) {
            break;
        }
        cand -= block_bytes;
    }
    for i in 0..DEPTH_BLOCK {
        // SAFETY: each frame was just returned by this allocator's drain.
        unsafe { a.deallocate_physical(BASE, n(1), cand + i * BASE_BYTES) };
    }
    cand
}

/// Sweep alloc order `k = ORDERS-1..0` over the single-max-block state: the
/// round trip splits and re-merges `depth = ORDERS-1-k` levels, restoring the
/// state exactly (split buddies sit at their list heads / cleared bits).
fn split_run<A: PhysicalAllocator>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    temp: Temp,
    a: &A,
    flush: &dyn Fn(),
) {
    for k in (0..ORDERS_DEPTH).rev() {
        let depth = ORDERS_DEPTH - 1 - k;
        let count = n(1 << k);
        let op = || {
            let p = a.allocate_physical(BASE, count).expect("max block free");
            // SAFETY: `p` was just returned; same `(ps, count)`.
            unsafe { a.deallocate_physical(BASE, count, p) };
        };
        match temp {
            Temp::Warm => bench_batched(g, label, depth, op),
            Temp::Cold => bench_per_op(g, label, depth, flush, op),
        }
    }
}

fn split_depth_run(c: &mut Criterion, temp: Temp) {
    announce();
    let mut g = c.benchmark_group(format!("split_depth{}", temp.suffix()));
    if matches!(temp, Temp::Cold) {
        g.sample_size(30);
    }
    let total = 2 * DEPTH_BLOCK + MARGIN;
    {
        let r = region_for(total, ORDERS_DEPTH, false);
        let a = Bitmap::<ORDERS_DEPTH>::new(BASE);
        init_over(&a, &r);
        leave_one_max_block(&a, r.addr());
        let (ptr, bytes) = (r.ptr(), bitmap_bytes(total, ORDERS_DEPTH, None));
        split_run(&mut g, "bitmap", temp, &a, &|| flush_span(ptr, bytes));
    }
    {
        let r = region_for(total, ORDERS_DEPTH, false);
        let a = Summary::<ORDERS_DEPTH>::new(BASE);
        init_over(&a, &r);
        leave_one_max_block(&a, r.addr());
        let gate = frame_alloc::DefaultGates::SUMMARY_MIN_L1_WORDS;
        let (ptr, bytes) = (r.ptr(), bitmap_bytes(total, ORDERS_DEPTH, Some(gate)));
        split_run(&mut g, "summary", temp, &a, &|| flush_span(ptr, bytes));
    }
    {
        let r = region_for(total, ORDERS_DEPTH, false);
        let a = List::<ORDERS_DEPTH>::new(BASE);
        init_over(&a, &r);
        let block = leave_one_max_block(&a, r.addr());
        // The free state between ops is a single order-9 node at `block`; the
        // split writes the intermediate buddy nodes freshly each op.
        split_run(&mut g, "list", temp, &a, &|| flush_addrs(&[block]));
    }
    g.finish();
}

fn split_depth(c: &mut Criterion) {
    split_depth_run(c, Temp::Warm);
}

fn split_depth_cold(c: &mut Criterion) {
    split_depth_run(c, Temp::Cold);
}

/// Order-0 list lengths swept.
const MS_LENS: [usize; 5] = [1, 8, 64, 512, 4096];

/// Build the merge-scan state pieces over a drained pool: `L` buddy pairs with
/// the even half free (its odd half held), plus the victim pair whose even
/// half `B_v` is one of the free members and odd half `V` is the held victim.
/// Returns `(victim, seq)` where freeing `seq` in order puts `B_v` at list
/// position `place` (LIFO push order: last freed = head, so position of
/// `seq[i]` is `L-1-i`).
fn merge_state<A: PhysicalAllocator>(a: &A, l: usize, place: Placement) -> (usize, Vec<usize>) {
    let addrs = drain_all(a);
    let set: HashSet<usize> = addrs.iter().copied().collect();
    let pair_bytes = 2 * BASE_BYTES;
    let heads: Vec<usize> = addrs
        .iter()
        .copied()
        .filter(|a0| a0 % pair_bytes == 0 && set.contains(&(a0 + BASE_BYTES)))
        .take(l)
        .collect();
    assert_eq!(heads.len(), l, "pool too small for {l} buddy pairs");
    let b_v = heads[0];
    let victim = b_v + BASE_BYTES;
    let mut seq: Vec<usize> = heads[1..].to_vec();
    // Position of B_v after freeing `seq` in order is `L-1 - index`, so index
    // `L-1-p` puts it at position `p` (start=head=0, end=tail=L-1).
    seq.insert(l - 1 - place.index(l), b_v);
    (victim, seq)
}

/// Drain everything and re-free `seq` in canonical order — restores the exact
/// list state (including `B_v`'s position) after the op merged it away. The
/// victim ends (and stays) held.
fn merge_rebuild<A: PhysicalAllocator>(a: &A, seq: &[usize]) {
    while a.allocate_physical(BASE, n(1)).is_ok() {}
    for &m in seq {
        // SAFETY: `m` is a drained (held) frame of this allocator's pool,
        // originally obtained as a `(BASE, 1)` allocation.
        unsafe { a.deallocate_physical(BASE, n(1), m) };
    }
}

#[allow(clippy::too_many_arguments)]
fn merge_run<A: PhysicalAllocator>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    l: usize,
    temp: Temp,
    a: &A,
    victim: usize,
    seq: &[usize],
    flush: &dyn Fn(),
) {
    let op = || {
        // SAFETY: `victim` is held between ops (rebuild re-drains it); same
        // `(ps, count)` as its original allocation.
        unsafe { a.deallocate_physical(BASE, n(1), victim) };
    };
    match temp {
        Temp::Warm => bench_per_op(g, label, l, || merge_rebuild(a, seq), op),
        Temp::Cold => bench_per_op(
            g,
            label,
            l,
            || {
                merge_rebuild(a, seq);
                flush();
            },
            op,
        ),
    }
}

fn merge_scan_run(c: &mut Criterion, temp: Temp) {
    announce();
    let mut g = c.benchmark_group(format!("merge_scan{}", temp.suffix()));
    g.sample_size(30);
    for place in Placement::ALL {
        let p = place.tag();
        for &l in &MS_LENS {
            let total = 2 * l + 4 * MARGIN;
            {
                let r = region_for(total, ORDERS_SCAN, false);
                let a = List::<ORDERS_SCAN>::new(BASE);
                init_over(&a, &r);
                let (victim, seq) = merge_state(&a, l, place);
                let nodes = seq.clone();
                merge_run(
                    &mut g,
                    &format!("list_{p}"),
                    l,
                    temp,
                    &a,
                    victim,
                    &seq,
                    &|| flush_addrs(&nodes),
                );
            }
            {
                let r = region_for(total, ORDERS_SCAN, false);
                let a = Bitmap::<ORDERS_SCAN>::new(BASE);
                init_over(&a, &r);
                let (victim, seq) = merge_state(&a, l, place);
                let (ptr, bytes) = (r.ptr(), bitmap_bytes(total, ORDERS_SCAN, None));
                merge_run(
                    &mut g,
                    &format!("bitmap_{p}"),
                    l,
                    temp,
                    &a,
                    victim,
                    &seq,
                    &|| flush_span(ptr, bytes),
                );
            }
        }
    }
    g.finish();
}

fn merge_scan(c: &mut Criterion) {
    merge_scan_run(c, Temp::Warm);
}

fn merge_scan_cold(c: &mut Criterion) {
    merge_scan_run(c, Temp::Cold);
}

criterion_group!(
    benches,
    scan_cost,
    scan_cost_cold,
    split_depth,
    split_depth_cold,
    merge_scan,
    merge_scan_cold
);
criterion_main!(benches);
