//! Controlled-state single-op microbenches for the magazine / depot wrapper
//! tiers over a `SummaryBuddyAllocator` backend.
//!
//! ## Groups
//!
//! * **`tier_hit`** - the fast-path floor: an alloc+free round trip that never
//!   leaves the top tier. `bare` = the backend itself over a single-free-frame
//!   state; `mag` / `depot` = a preloaded per-CPU magazine (pop+push, lock uncontended).
//! * **`tier_period`** - refill/drain economics, batched with no floor: the
//!   super-op [alloc 3·BATCH singles, free them] is exactly state-restoring
//!   from the mag-full steady state and contains exactly **one** magazine miss
//!   (refill of BATCH = CAP/2) and **one** overflow drain per period, plus
//!   6·BATCH−2 hits. With `tier_hit` this yields the derived cost
//!   `refill+drain = period − 3·BATCH · hit_pair`, and hence the break-even
//!   hit rate of the layer. `bare` runs the same 3·BATCH pattern directly on
//!   the backend; `mag` refills from / drains to the backend; `depot` refills
//!   from / drains to the depot (the depot self-establishes at BATCH frames
//!   after two warm-up periods), so `mag − depot` isolates
//!   (backend refill+drain) − (depot refill+drain).
//! * **`depot_flush`** - complete-wrapper `flush()` cost vs. total cached
//!   occupancy (magazine plus depot): per-op, with an untimed exact-occupancy
//!   reload between ops. Zero is the empty-flush baseline.
//!
//! Run with:
//! ```text
//! cargo bench --bench micro_tiers
//! cargo bench --features stats --bench micro_tiers   # + state asserts
//! ```

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use frame_alloc::{
    DepotAllocator, MagazineAllocator, PhysicalAllocator, RegionInit, SummaryBuddyAllocator,
};

#[path = "common/harness.rs"]
mod harness;
#[path = "common/micro.rs"]
mod micro;
#[path = "common/stats.rs"]
mod stats;

use harness::{BenchCpuId, IdentityProv, Region, n};
use micro::{
    BASE, BASE_BYTES, Placement, announce, bench_batched, bench_per_op, leave_one_free_at,
    round_trip,
};

const ORDERS: usize = 10;
const CAP: usize = 128;
const BATCH: usize = CAP / 2;
const DEPOT_CAP: usize = 512;
const SLOTS: usize = 1;
const POOL_FRAMES: usize = 4096;

type Backend = SummaryBuddyAllocator<ORDERS, IdentityProv>;
type Mag = MagazineAllocator<Backend, BenchCpuId, SLOTS, CAP>;
type Dep = DepotAllocator<Backend, BenchCpuId, SLOTS, CAP, DEPOT_CAP>;

/// Committed, prefaulted pool with the allocator initialised over it.
fn build<A: RegionInit>(a: &A) -> Region {
    let r = Region::new(
        POOL_FRAMES * BASE_BYTES,
        BASE_BYTES << (ORDERS - 1), // max-block alignment
    );
    r.prefault_all();
    // SAFETY: identity-mapped, exclusively-owned, max-block-aligned pool.
    unsafe { a.init_region(r.addr(), r.len()) };
    r
}

fn tier_hit(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("tier_hit");
    {
        let a = Backend::new(BASE);
        let r = build(&a);
        // Single free frame, buddy held: the backend's O(1) best case, no
        // split/merge cascade.
        leave_one_free_at(
            &a,
            Placement::Start,
            r.addr() + (POOL_FRAMES / 2) * BASE_BYTES,
        );
        bench_batched(&mut g, "bare", CAP, || round_trip(&a));
    }
    {
        let a = Mag::new(BASE, Backend::new(BASE));
        let _r = build(&a);
        // One miss+free preloads the magazine..
        round_trip(&a);
        bench_batched(&mut g, "mag", CAP, || round_trip(&a));
    }
    {
        let a = Dep::new(BASE, Backend::new(BASE));
        let _r = build(&a);
        round_trip(&a);
        bench_batched(&mut g, "depot", CAP, || round_trip(&a));
    }
    g.finish();
}

/// The 3·BATCH alloc / 3·BATCH free super-op. From the mag-full steady state
/// it contains exactly one miss-refill and one overflow-drain; on the bare
/// backend it is the same op pattern without a cache in front.
fn period<A: PhysicalAllocator>(a: &A, buf: &mut Vec<usize>) {
    let n1 = n(1);
    for _ in 0..3 * BATCH {
        buf.push(a.allocate_physical(BASE, n1).expect("pool ample"));
    }
    for &p in buf.iter() {
        // SAFETY: `p` was just returned by this allocator; same `(ps, count)`.
        unsafe { a.deallocate_physical(BASE, n1, p) };
    }
    buf.clear();
}

fn tier_period(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("tier_period");
    g.throughput(Throughput::Elements(6 * BATCH as u64));
    let mut buf: Vec<usize> = Vec::with_capacity(3 * BATCH);
    {
        let a = Backend::new(BASE);
        let _r = build(&a);
        period(&a, &mut buf); // warm the split pattern
        bench_batched(&mut g, "bare", CAP, || period(&a, &mut buf));
    }
    {
        let a = Mag::new(BASE, Backend::new(BASE));
        let _r = build(&a);
        // One untimed period lands the magazine at CAP (full): 3 misses on
        // the way up, drain-to-CAP on the way down; thereafter each period is
        // exactly 1 miss + 1 drain.
        period(&a, &mut buf);
        bench_batched(&mut g, "mag", CAP, || period(&a, &mut buf));
    }
    {
        let a = Dep::new(BASE, Backend::new(BASE));
        let _r = build(&a);
        // Two untimed periods: the first lands mag=CAP and depot=BATCH, the
        // second confirms the steady cycle (refill from depot, drain to it).
        period(&a, &mut buf);
        period(&a, &mut buf);
        bench_batched(&mut g, "depot", CAP, || period(&a, &mut buf));
    }
    g.finish();
}

/// `(magazine, depot)` occupancies swept. Non-zero depot occupancies are batch
/// multiples so the loader lands exactly.
const FLUSH_STATES: [(usize, usize); 6] = [
    (0, 0),
    (CAP, 0),
    (CAP, 64),
    (CAP, 128),
    (CAP, 256),
    (CAP, 512),
];

/// Drives the real allocator while mirroring the wrapper's mag/depot
/// arithmetic, so states are exact without `--features stats` (and asserted
/// against `depot_len()` with it).
struct DepotDriver<'a> {
    a: &'a Dep,
    mag: usize,
    depot: usize,
    held: Vec<usize>,
}

impl<'a> DepotDriver<'a> {
    fn new(a: &'a Dep) -> Self {
        Self {
            a,
            mag: 0,
            depot: 0,
            held: Vec::new(),
        }
    }

    fn alloc(&mut self) {
        if self.mag > 0 {
            self.mag -= 1;
        } else if self.depot > 0 {
            let take = BATCH.min(self.depot);
            self.depot -= take;
            self.mag = take - 1;
        } else {
            self.mag = BATCH - 1; // backend refill; the pool is ample
        }
        self.held
            .push(self.a.allocate_physical(BASE, n(1)).expect("pool ample"));
    }

    fn free(&mut self) {
        let p = self.held.pop().expect("free without held frame");
        if self.mag == CAP {
            let fit = (DEPOT_CAP - self.depot).min(BATCH);
            self.depot += fit; // the rest of the BATCH goes to the backend
            self.mag -= BATCH;
        }
        self.mag += 1;
        // SAFETY: `p` came from this allocator's `held` ledger; same
        // `(ps, count)`.
        unsafe { self.a.deallocate_physical(BASE, n(1), p) };
    }

    /// From a depot-empty state, land the depot at exactly `d` (a multiple of
    /// BATCH) and the magazine at CAP: empty the magazine, stock CAP+d held
    /// frames, then free CAP+d - the pushes fill the magazine and overflow
    /// exactly d/BATCH drains into the depot.
    fn load_depot(&mut self, d: usize) {
        assert_eq!(self.depot, 0, "load_depot needs an empty depot");
        assert_eq!(d % BATCH, 0, "occupancy must be a BATCH multiple");
        while self.mag > 0 || self.held.len() < CAP + d {
            self.alloc();
        }
        for _ in 0..CAP + d {
            self.free();
        }
        assert_eq!(self.depot, d);
        assert_eq!(self.mag, CAP);
        #[cfg(feature = "stats")]
        {
            assert_eq!(self.a.depot_len(), d, "model diverged from allocator");
            assert_eq!(
                self.a.cached_frames(),
                CAP + d,
                "total cached occupancy diverged from allocator"
            );
        }
    }
}

fn depot_flush(c: &mut Criterion) {
    announce();
    let mut g = c.benchmark_group("depot_flush");
    g.sample_size(30);
    for &(mag, depot) in &FLUSH_STATES {
        let cached = mag + depot;
        let a = Dep::new(BASE, Backend::new(BASE));
        let _r = build(&a);
        let alloc_ref = &a;
        let mut driver = DepotDriver::new(&a);
        bench_per_op(
            &mut g,
            "flush",
            cached,
            move || {
                // The previous op emptied every cache; mirror it, then reload.
                driver.mag = 0;
                driver.depot = 0;
                if mag > 0 {
                    driver.load_depot(depot);
                }
            },
            || alloc_ref.flush(),
        );
    }
    g.finish();
}

criterion_group!(benches, tier_hit, tier_period, depot_flush);
criterion_main!(benches);
