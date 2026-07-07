//! Controlled-state single-op microbenches for the `FreeListAllocator`: the
//! address-ordered intrusive list's three separately controllable walks, which
//! the workload sweeps only ever sample mixed together.
//!
//! ## Groups
//!
//! * **`ff_walk[_cold]`** — first-fit search cost vs. run count. State: `R`
//!   one-frame runs (too short for the request) at low addresses, then one
//!   exact-fit two-frame run; `alloc(2)` walks all `R` runs, and the free
//!   walks back to the same insertion point — a state-restoring round trip of
//!   `2R` node visits, batched warm (no floor). Cold flushes every node line:
//!   each visited node is a *different frame*, so cold cost ≈ one miss per
//!   node — the intrusive-metadata cache story in one curve (compare the
//!   bitmap's dense span in `micro_buddy`'s `scan_cost`).
//! * **`insert_pos`** — the dealloc-side insert walk in isolation: free a held
//!   frame whose address falls at a controlled depth (`start`/`mid`/`end`) in
//!   an `R`-run list, neighbours held so nothing coalesces. Mutates the list,
//!   so per-op with a full untimed rebuild.
//! * **`coalesce`** — the four merge cases at the head of a short list (walk
//!   ≈ 0, isolating the merge arithmetic): free a frame with `none` / `left`
//!   / `right` / `both` physically-adjacent free neighbours. Per-op, rebuilt.
//!
//! Per-op points sit on the `Instant` floor announced as
//! `instant_floor_ns=<n>` on stderr; batched (`ff_walk` warm) points do not.
//! `clflush` cold is x86-64 only. States are deterministic and
//! single-threaded: there is no run-to-run distribution, and the tail *is* the
//! worst state (largest `R`, `end` placement).
//!
//! Run with:
//! ```text
//! cargo bench --bench micro_freelist
//! cargo bench --bench micro_freelist -- ff_walk
//! ```

use criterion::{Criterion, criterion_group, criterion_main};
use frame_alloc::{FreeListAllocator, PhysicalAllocator, RegionInit};

#[path = "common/harness.rs"]
mod harness;
#[path = "common/micro.rs"]
mod micro;
#[path = "common/stats.rs"]
mod stats;

use harness::{IdentityProv, Region, n};
use micro::{
    BASE, BASE_BYTES, Placement, Temp, announce, bench_batched, bench_per_op, drain_all,
    flush_addrs,
};

type Flist = FreeListAllocator<IdentityProv>;

/// Committed, prefaulted pool of `frames` with a fresh initialised allocator,
/// drained so every frame is held; returns the ascending frame addresses.
/// (The freelist writes nodes *into* frames, so the pool must be committed;
/// see the fairness note at `harness::prefault_all`.)
fn build(frames: usize) -> (Region, Flist, Vec<usize>) {
    let r = Region::new(frames * BASE_BYTES, BASE_BYTES);
    r.prefault_all();
    let a = Flist::new(BASE);
    // SAFETY: identity-mapped, exclusively-owned, base-frame-aligned pool.
    unsafe { a.init_region(r.addr(), r.ptr(), r.len()) };
    let addrs = drain_all(&a);
    assert_eq!(addrs.len(), frames, "freelist pool drained short");
    (r, a, addrs)
}

/// Free `set` in descending address order — each insert lands at the list
/// head, so building any state is O(runs) instead of O(runs²).
fn free_desc(a: &Flist, set: &[usize]) {
    for &f in set.iter().rev() {
        // SAFETY: every address in `set` is a held `(BASE, 1)` frame of this
        // allocator's pool.
        unsafe { a.deallocate_physical(BASE, n(1), f) };
    }
}

/// Drain everything and re-free `set` (descending) — restores the exact list
/// after an op mutated it. Frames not in `set` end (and stay) held.
fn rebuild(a: &Flist, set: &[usize]) {
    while a.allocate_physical(BASE, n(1)).is_ok() {}
    free_desc(a, set);
}
const WALK_RUNS: [usize; 7] = [0, 1, 8, 64, 512, 4096, 32768];

fn ff_walk_run(c: &mut Criterion, temp: Temp) {
    announce();
    let mut g = c.benchmark_group(format!("ff_walk{}", temp.suffix()));
    if matches!(temp, Temp::Cold) {
        g.sample_size(30);
    }
    for &runs in &WALK_RUNS {
        let (_r, a, addrs) = build(2 * runs + 2 + 8);
        // R singleton runs (odd-index frames held as gaps), then the exact-fit
        // two-frame run; frames above it stay held so the round trip can't
        // over-coalesce.
        let mut free_set: Vec<usize> = (0..runs).map(|i| addrs[2 * i]).collect();
        free_set.push(addrs[2 * runs]);
        free_set.push(addrs[2 * runs + 1]);
        free_desc(&a, &free_set);
        let fit = addrs[2 * runs];
        let two = n(2);
        let op = || {
            let p = a.allocate_physical(BASE, two).expect("exact-fit run");
            debug_assert_eq!(p, fit, "first fit must land on the final run");
            // SAFETY: `p` was just returned; same `(ps, count)`.
            unsafe { a.deallocate_physical(BASE, two, p) };
        };
        // Node lines: the R singleton heads plus the two-frame run's head.
        let nodes: Vec<usize> = free_set[..runs + 1].to_vec();
        match temp {
            Temp::Warm => bench_batched(&mut g, "freelist", runs, op),
            Temp::Cold => bench_per_op(&mut g, "freelist", runs, || flush_addrs(&nodes), op),
        }
    }
    g.finish();
}

fn ff_walk(c: &mut Criterion) {
    ff_walk_run(c, Temp::Warm);
}

fn ff_walk_cold(c: &mut Criterion) {
    ff_walk_run(c, Temp::Cold);
}

const INSERT_RUNS: [usize; 5] = [1, 8, 64, 512, 4096];

fn insert_pos(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("insert_pos");
    g.sample_size(30);
    for place in Placement::ALL {
        for &runs in &INSERT_RUNS {
            let (_r, a, addrs) = build(4 * runs + 8);
            // Singles at every 4th frame; the victim sits two frames above the
            // placement-selected single, so both its neighbours are held and
            // the insert cannot coalesce.
            let singles: Vec<usize> = (0..runs).map(|i| addrs[4 * i]).collect();
            let victim = addrs[4 * place.index(runs) + 2];
            free_desc(&a, &singles);
            let op = || {
                // SAFETY: `victim` is held between ops (the rebuild re-drains
                // it); same `(ps, count)` as its original allocation.
                unsafe { a.deallocate_physical(BASE, n(1), victim) };
            };
            bench_per_op(
                &mut g,
                &format!("freelist_{}", place.tag()),
                runs,
                || rebuild(&a, &singles),
                op,
            );
        }
    }
    g.finish();
}

/// Context list length behind the target zone (walked only during rebuild).
const COALESCE_CONTEXT: usize = 8;

fn coalesce(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("coalesce");
    g.sample_size(30);
    // (case tag, free left neighbour?, free right neighbour?)
    let cases: [(&str, bool, bool); 4] = [
        ("none", false, false),
        ("left", true, false),
        ("right", false, true),
        ("both", true, true),
    ];
    for (tag, left, right) in cases {
        let (_r, a, addrs) = build(4 * COALESCE_CONTEXT + 8 + 8);
        // Target zone at the lowest addresses (so the op's walk is ≈ 0), the
        // context singles above it.
        let target = addrs[2];
        let mut free_set: Vec<usize> = (0..COALESCE_CONTEXT).map(|i| addrs[8 + 4 * i]).collect();
        if right {
            free_set.insert(0, addrs[3]);
        }
        if left {
            free_set.insert(0, addrs[1]);
        }
        free_desc(&a, &free_set);
        let op = || {
            // SAFETY: `target` is held between ops (the rebuild re-drains it);
            // same `(ps, count)` as its original allocation.
            unsafe { a.deallocate_physical(BASE, n(1), target) };
        };
        bench_per_op(
            &mut g,
            &format!("freelist_{tag}"),
            COALESCE_CONTEXT,
            || rebuild(&a, &free_set),
            op,
        );
    }
    g.finish();
}

criterion_group!(benches, ff_walk, ff_walk_cold, insert_pos, coalesce);
criterion_main!(benches);
