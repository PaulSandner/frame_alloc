//! Calibration sweep for the two `SummaryBuddyAllocator` scan gates
//! (`SUMMARY_MIN_L1_WORDS`, `CURSOR_MIN_SUMMARY_WORDS`).
//!
//! ## Axes
//!
//! * **Scan width** — order-0 L1 words `W` (summary sweep) or summary words
//!   `S = ceil(W/64)` (cursor sweep).
//! * **Free-block placement** (`Start`/`Mid`/`End`) — which L1 word holds the single
//!   surviving free block, i.e. how deep the scan runs before it hits a free bit.
//! * **Metadata temperature** — warm (bitmap cache-resident, the hot-loop case) vs
//!   **cold** (bitmap `clflush`ed before each op, the realistic intermittent case: a
//!   kernel calls the frame allocator between unrelated work, so its bitmap is
//!   usually evicted). Cold lifts the small-`W` crossover off the `Instant` floor and
//!   is the decision signal for the summary gate. Cold is single-threaded only — it
//!   does not compose with contention.
//! * **Fill** — fraction of the pool held live under contention. Sets the size of the
//!   free remainder, hence how hard every thread's frontier converges onto the same
//!   few words.
//! * **Concurrency** — thread count, powers of two up to the core count
//!   (`BENCH_MAX_THREADS`).
//!
//! Factors deliberately *not* swept, because the per-word scan and `sync_summary`
//! costs (hence the crossover-in-`W`) are invariant to them: the **order index**
//! (a higher order with `W` words behaves like order 0 with `W` words — only its
//! own `W` matters, which the width sweep already covers), **`base_frame`** and
//! **`ORDERS`** (they change bytes-per-`W`, not per-word cost). `usize::BITS` (= 64,
//! L1-words-per-summary-word) is the one architecture constant baked in.
//!
//! ## Reporting / tail latency
//!
//! Single-threaded states are deterministic, so per-point timing has no run-to-run
//! distribution: the *tail is the worst state*, captured by the `End`-placement cold
//! point. Under contention there is genuine variance (scheduling, CAS retries), so read
//! **p99/max** off Criterion's raw samples there, not just the median.
//!
//! Run with:
//! ```text
//! cargo bench --bench summary_gate
//! cargo bench --bench summary_gate -- summary_scan
//! BENCH_MAX_THREADS=8 cargo bench --bench summary_gate -- contention
//! ```
//!
//! Caveat: ops are bracketed by `Instant::now()` (~20–40 ns floor); every scan under
//! test sits above it once `W`/`S` pass the crossover, the only region that decides
//! the gate. The exact floor is measured once per run and emitted as `instant_floor_ns=<n>`
//! on stderr. `clflush`-based cold timing is x86-64 only; on other arches the cold
//! groups degrade to warm (documented at `flush_bitmap`).

use criterion::measurement::WallTime;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use frame_alloc::{GateConfig, PageSize, PhysicalAllocator, RegionInit, SummaryBuddyAllocator};
use std::sync::{Barrier, Once};
use std::time::{Duration, Instant};

#[path = "common/harness.rs"]
mod harness;
#[path = "common/stats.rs"]
mod stats;
use harness::{Region, n};

/// Announce the per-sample `Instant` floor once per process (whichever Criterion
/// group runs first), so it lands on stderr for `capture_meta.py` to record. The
/// gate crossover this bench measures sits right on this floor, so the recorded
/// value is what the small-`W` points should be read against.
fn report_floor() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        stats::report_floor_ns();
    });
}

const BASE: PageSize = PageSize::from_log2(12); // 4 KiB base frame
const BASE_BYTES: usize = 1 << 12;
const ORDERS: usize = 4;
const WORD_BITS: usize = usize::BITS as usize;
const MARGIN: usize = 8; // spare frames absorbing the in-pool bitmap reservation

/// Summary on for every order, cursor off — isolates the summary's effect.
struct SummaryOn;
impl GateConfig for SummaryOn {
    const SUMMARY_MIN_L1_WORDS: usize = 0;
    const CURSOR_MIN_SUMMARY_WORDS: usize = usize::MAX;
}

/// No summary at all (plain bitmap scan) — the in-type "off" baseline.
struct SummaryOff;
impl GateConfig for SummaryOff {
    const SUMMARY_MIN_L1_WORDS: usize = usize::MAX;
    const CURSOR_MIN_SUMMARY_WORDS: usize = usize::MAX;
}

/// Summary on, cursor on.
struct CursorOn;
impl GateConfig for CursorOn {
    const SUMMARY_MIN_L1_WORDS: usize = 0;
    const CURSOR_MIN_SUMMARY_WORDS: usize = 0;
}

/// Summary on, cursor off.
struct CursorOff;
impl GateConfig for CursorOff {
    const SUMMARY_MIN_L1_WORDS: usize = 0;
    const CURSOR_MIN_SUMMARY_WORDS: usize = usize::MAX;
}

/// Which L1 word holds the single surviving free block -> how deep the scan runs
/// before it hits a free bit.
#[derive(Clone, Copy)]
enum Placement {
    /// Lowest-address free block — scan terminates in (near) word 0.
    Start,
    /// Free block nearest the pool midpoint — half-depth scan.
    Mid,
    /// Highest-address free block — full-depth scan; the worst case / tail bound.
    End,
}

impl Placement {
    const ALL: [Placement; 3] = [Placement::Start, Placement::Mid, Placement::End];
    fn tag(self) -> &'static str {
        match self {
            Placement::Start => "start",
            Placement::Mid => "mid",
            Placement::End => "end",
        }
    }
}

/// Bitmap byte length for a `total_frames` pool under gate `G` — mirrors the
/// allocator's own `alloc_bitmap_words_for`, so the cold path flushes exactly the
/// bitmap (and nothing else).
fn bitmap_bytes<G: GateConfig>(total_frames: usize) -> usize {
    let mut words = 0usize;
    for k in 0..ORDERS {
        let l1 = total_frames.div_ceil(1 << k).div_ceil(WORD_BITS);
        let summary = if l1 > G::SUMMARY_MIN_L1_WORDS {
            l1.div_ceil(WORD_BITS)
        } else {
            0
        };
        words += l1 + summary;
    }
    words * size_of::<usize>()
}

/// Build an allocator over a `total_frames` pool and `init` it. The pool is a
/// `MAP_NORESERVE` mapping with **no prefault**.
fn build<G: GateConfig>(total_frames: usize) -> (Region, SummaryBuddyAllocator<ORDERS, G>) {
    let bytes = total_frames * BASE_BYTES;
    let align = BASE_BYTES << (ORDERS - 1); // max-block alignment
    let region = Region::new_sparse(bytes, align);
    let a = SummaryBuddyAllocator::<ORDERS, G>::new(BASE);
    // SAFETY: identity-mapped, exclusively-owned, max-block-aligned pool.
    unsafe { a.init_region(region.addr(), region.ptr(), bytes) };
    (region, a)
}

/// Drain every order-0 frame, then free a single block at `place`, leaving exactly
/// one free order-0 block at a controlled scan depth. Its buddy stays allocated
/// (every other block is held), so an alloc+free round-trip restores this exact state
/// without merging. `mid_target` is the pool midpoint.
fn leave_one_free_at<A: PhysicalAllocator>(a: &A, place: Placement, mid_target: usize) {
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    let mut mid = 0usize;
    let mut mid_dist = usize::MAX;
    let mut any = false;
    while let Ok(p) = a.allocate_physical(BASE, n(1)) {
        lo = lo.min(p);
        hi = hi.max(p);
        let d = p.abs_diff(mid_target);
        if d < mid_dist {
            mid_dist = d;
            mid = p;
        }
        any = true;
    }
    assert!(any, "pool had no allocatable frame");
    let keep = match place {
        Placement::Start => lo,
        Placement::Mid => mid,
        Placement::End => hi,
    };
    // SAFETY: `keep` was just returned by this allocator and is not used again.
    unsafe { a.deallocate_physical(BASE, n(1), keep) };
}

/// One alloc+dealloc round-trip over the single-free-block state: the allocator holds
/// exactly one free order-0 block, so the alloc must scan to it and the dealloc
/// returns it without merging — net-zero, identical state each call.
#[inline]
fn round_trip<A: PhysicalAllocator>(a: &A) {
    let n1 = n(1);
    let p = a.allocate_physical(BASE, n1).expect("single free block");
    // SAFETY: `p` was just returned; same `(ps, count)`.
    unsafe { a.deallocate_physical(BASE, n1, p) };
}

/// Evict the bitmap from cache so the next scan pays cold misses (x86-64). Targeted
/// at the bitmap only, so warm vs cold isolates the *scan's* cache cost; the small
/// metadata arrays in the struct stay warm. On non-x86-64 this is a no-op, so the
/// "cold" groups there read as warm.
#[cfg(target_arch = "x86_64")]
#[inline]
fn flush_bitmap(ptr: *mut u8, bytes: usize) {
    use core::arch::x86_64::{_mm_clflush, _mm_mfence};
    let mut off = 0;
    while off < bytes {
        // SAFETY: `[ptr, ptr+bytes)` is the committed bitmap span.
        unsafe { _mm_clflush(ptr.add(off)) };
        off += 64;
    }
    // SAFETY: fence so the flushes retire before the timed scan begins.
    unsafe { _mm_mfence() };
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn flush_bitmap(_ptr: *mut u8, _bytes: usize) {}

/// Bench one gate variant over the single-free-block round-trip, swept over width.
/// `cold` flushes the bitmap before each (untimed) op; `id_by_summary_words` labels
/// each point by `S = ceil(W/64)` (cursor sweep) instead of `W` (summary sweep);
/// `place` sets the surviving block's scan depth.
fn bench_scan<G: GateConfig>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    widths: &[usize],
    id_by_summary_words: bool,
    cold: bool,
    place: Placement,
) {
    for &w in widths {
        let total_frames = w * WORD_BITS + MARGIN;
        let (region, a) = build::<G>(total_frames);
        let mid_target = region.addr() + (total_frames / 2) * BASE_BYTES;
        leave_one_free_at(&a, place, mid_target);
        let bm_ptr = region.ptr();
        let bm_bytes = bitmap_bytes::<G>(total_frames);
        let id = if id_by_summary_words {
            w.div_ceil(WORD_BITS)
        } else {
            w
        };
        g.bench_with_input(BenchmarkId::new(label, id), &w, |b, _| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    if cold {
                        flush_bitmap(bm_ptr, bm_bytes);
                    }
                    let t = Instant::now();
                    round_trip(&a);
                    total += t.elapsed();
                }
                total
            });
        });
        drop((a, region));
    }
}

/// Order-0 L1 widths swept by the summary gate.
const SUMMARY_WIDTHS: [usize; 11] = [1, 8, 16, 32, 64, 128, 512, 2048, 8192, 16384, 32768];

/// L1 widths for the cursor scan.
const CURSOR_WIDTHS: [usize; 10] = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];

/// Summary-word targets `S` for the cursor *contention* sweep.
const CURSOR_S: [usize; 10] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];

/// Fill levels (% of pool held live) swept by the contention benches.
const FILLS: [usize; 3] = [50, 90, 99];

/// Summary gate — warm single-threaded scan. Sweeps width × placement.
/// The crossover read here is the hot-loop (best) case; `summary_scan_cold` is the
/// decision signal.
fn summary_scan(c: &mut Criterion) {
    report_floor();
    let mut g = c.benchmark_group("summary_scan");
    for place in Placement::ALL {
        let p = place.tag();
        bench_scan::<SummaryOff>(
            &mut g,
            &format!("summary_off_{p}"),
            &SUMMARY_WIDTHS,
            false,
            false,
            place,
        );
        bench_scan::<SummaryOn>(
            &mut g,
            &format!("summary_on_{p}"),
            &SUMMARY_WIDTHS,
            false,
            false,
            place,
        );
    }
    g.finish();
}

/// Summary gate — **cold** single-threaded scan.  The `End`-placement points are the
/// worst-case (tail) latency the gate exists to cap.
fn summary_scan_cold(c: &mut Criterion) {
    report_floor();
    let mut g = c.benchmark_group("summary_scan_cold");
    g.sample_size(30);
    for place in Placement::ALL {
        let p = place.tag();
        bench_scan::<SummaryOff>(
            &mut g,
            &format!("summary_off_{p}"),
            &SUMMARY_WIDTHS,
            false,
            true,
            place,
        );
        bench_scan::<SummaryOn>(
            &mut g,
            &format!("summary_on_{p}"),
            &SUMMARY_WIDTHS,
            false,
            true,
            place,
        );
    }
    g.finish();
}

/// Cursor gate — warm single-threaded scan. Single-threaded the cursor is only a
/// start-hint, so this mostly confirms it adds no overhead and shows whether the hint
/// begins to help at large `S`.
fn cursor_scan(c: &mut Criterion) {
    report_floor();
    let mut g = c.benchmark_group("cursor_scan");
    for place in Placement::ALL {
        let p = place.tag();
        bench_scan::<CursorOff>(
            &mut g,
            &format!("cursor_off_{p}"),
            &CURSOR_WIDTHS,
            true,
            false,
            place,
        );
        bench_scan::<CursorOn>(
            &mut g,
            &format!("cursor_on_{p}"),
            &CURSOR_WIDTHS,
            true,
            false,
            place,
        );
    }
    g.finish();
}

/// Thread counts swept by the contention benches: powers of two from 1 up to the
/// machine's logical-core count, capped by `BENCH_MAX_THREADS`.
fn thread_counts() -> Vec<usize> {
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    let cap = std::env::var("BENCH_MAX_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(hw);
    let mut v = vec![1usize];
    while v.last().unwrap() * 2 <= cap {
        v.push(v.last().unwrap() * 2);
    }
    v
}

/// Run `iters` single-frame alloc+dealloc cycles on each of `n_threads` pinned
/// workers against the shared `a`; return the wall time (for `iter_custom`). Workers
/// spin if the small free remainder is momentarily exhausted.
fn run_concurrent<A: PhysicalAllocator + Sync>(a: &A, n_threads: usize, iters: u64) -> Duration {
    let cores = core_affinity::get_core_ids().unwrap_or_default();
    let barrier = Barrier::new(n_threads + 1);
    std::thread::scope(|s| {
        for i in 0..n_threads {
            let barrier = &barrier;
            let cores = &cores;
            s.spawn(move || {
                if let Some(c) = cores.get(i % cores.len().max(1)).copied() {
                    core_affinity::set_for_current(c);
                }
                let n1 = n(1);
                barrier.wait();
                for _ in 0..iters {
                    let addr = loop {
                        if let Ok(p) = a.allocate_physical(BASE, n1) {
                            break p;
                        }
                        std::hint::spin_loop();
                    };
                    // SAFETY: `addr` was just returned; same `(ps, count)`.
                    unsafe { a.deallocate_physical(BASE, n1, addr) };
                }
                barrier.wait();
            });
        }
        barrier.wait();
        let t0 = Instant::now();
        barrier.wait();
        t0.elapsed()
    })
}

/// Hold `fill` frames live (so the pool sits at the contended fill level, where the
/// free remainder — and thus any summary write / converged cursor — is deep in the
/// bitmap) and bench `n_threads` workers churning the remainder.
fn bench_contention<G: GateConfig>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    n_threads: usize,
    pool_frames: usize,
    fill: usize,
) {
    let (region, a) = build::<G>(pool_frames + MARGIN);
    let held: Vec<usize> = (0..fill)
        .map(|_| a.allocate_physical(BASE, n(1)).expect("fill within pool"))
        .collect();

    g.bench_with_input(BenchmarkId::new(label, n_threads), &n_threads, |b, &nt| {
        b.iter_custom(|iters| run_concurrent(&a, nt, iters));
    });

    for p in held {
        unsafe { a.deallocate_physical(BASE, n(1), p) };
    }
    drop((a, region));
}

/// Fixed-width pool for the summary maintenance guard.
const SUMMARY_CONTENTION_POOL: usize = 70_000;

/// Summary maintenance under contention. `sync_summary`'s writes to the shared
/// summary words become a hotspot, against the deeper scan summary-off pays. Swept
/// over fill × threads at a fixed representative width.
fn summary_contention(c: &mut Criterion) {
    report_floor();
    let mut g = c.benchmark_group("summary_contention");
    g.measurement_time(Duration::from_secs(5));
    for &fill_pct in &FILLS {
        let fill = SUMMARY_CONTENTION_POOL * fill_pct / 100;
        for nt in thread_counts() {
            g.throughput(Throughput::Elements(nt as u64));
            bench_contention::<SummaryOff>(
                &mut g,
                &format!("summary_off_f{fill_pct}"),
                nt,
                SUMMARY_CONTENTION_POOL,
                fill,
            );
            bench_contention::<SummaryOn>(
                &mut g,
                &format!("summary_on_f{fill_pct}"),
                nt,
                SUMMARY_CONTENTION_POOL,
                fill,
            );
        }
    }
    g.finish();
}

/// Cursor under contention: Swept over `S` (via pool size) × threads at the high
/// fill levels (90/99%) where the frontier actually converges.
fn cursor_contention(c: &mut Criterion) {
    report_floor();
    let mut g = c.benchmark_group("cursor_contention");
    g.measurement_time(Duration::from_secs(5));
    for &fill_pct in &[90usize, 99] {
        for &s in &CURSOR_S {
            let pool = s * WORD_BITS * WORD_BITS;
            let fill = pool * fill_pct / 100;
            for nt in thread_counts() {
                g.throughput(Throughput::Elements(nt as u64));
                bench_contention::<CursorOff>(
                    &mut g,
                    &format!("cursor_off_f{fill_pct}_s{s}"),
                    nt,
                    pool,
                    fill,
                );
                bench_contention::<CursorOn>(
                    &mut g,
                    &format!("cursor_on_f{fill_pct}_s{s}"),
                    nt,
                    pool,
                    fill,
                );
            }
        }
    }
    g.finish();
}

criterion_group!(
    benches,
    summary_scan,
    summary_scan_cold,
    cursor_scan,
    summary_contention,
    cursor_contention
);
criterion_main!(benches);
