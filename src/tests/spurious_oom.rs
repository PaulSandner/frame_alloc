//! Spurious-OOM characterisation across allocators.

extern crate std;

use crate::tests::common::{OwnedRegion, TestProvenance, n};
use crate::{
    AllocError, BitmapBuddyAllocator, FreeListAllocator, ListBuddyAllocator, PageSize,
    PhysicalAllocator, RegionInit, SummaryBuddyAllocator,
};
use alloc::{format, sync::Arc};
use std::{
    collections::HashSet,
    env,
    fs::File,
    io::{BufWriter, Write},
    thread,
};

const SPURIOUS_OOM_RETRIES: usize = 4;
const BASE: PageSize = PageSize::from_log2(6);
const ORDERS: usize = 3;
const SLACK: usize = 4;
const DEFAULT_REPS: usize = 20;
const DEFAULT_RETRIES: [usize; 8] = [0, 1, 2, 3, 4, 6, 8, 16];

fn default_iter() -> usize {
    if cfg!(miri) { 8 } else { 10_000 }
}

fn max_block() -> usize {
    BASE.bytes() << (ORDERS - 1)
}

/// Single-shot (retry-free) order-0 alloc/free.
trait SpuriousProbe: Send + Sync {
    fn alloc0(&self) -> Result<usize, AllocError>;
    /// # Safety
    /// `phys` must be an order-0 block previously returned by `alloc0`.
    unsafe fn dealloc0(&self, phys: usize);
}

impl SpuriousProbe for FreeListAllocator<TestProvenance> {
    fn alloc0(&self) -> Result<usize, AllocError> {
        self.allocate_physical(BASE, n(1))
    }
    unsafe fn dealloc0(&self, phys: usize) {
        unsafe { self.deallocate_physical(BASE, n(1), phys) }
    }
}

impl SpuriousProbe for ListBuddyAllocator<ORDERS, TestProvenance> {
    fn alloc0(&self) -> Result<usize, AllocError> {
        self.allocate_physical(BASE, n(1))
    }
    unsafe fn dealloc0(&self, phys: usize) {
        unsafe { self.deallocate_physical(BASE, n(1), phys) }
    }
}

impl SpuriousProbe for BitmapBuddyAllocator<ORDERS> {
    fn alloc0(&self) -> Result<usize, AllocError> {
        self.alloc_single_shot(BASE, n(1))
    }
    unsafe fn dealloc0(&self, phys: usize) {
        unsafe { self.deallocate_physical(BASE, n(1), phys) }
    }
}

impl SpuriousProbe for SummaryBuddyAllocator<ORDERS> {
    fn alloc0(&self) -> Result<usize, AllocError> {
        self.alloc_single_shot(BASE, n(1))
    }
    unsafe fn dealloc0(&self, phys: usize) {
        unsafe { self.deallocate_physical(BASE, n(1), phys) }
    }
}

type Ctor = fn(usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion);

fn make_free_list(n_alloc: usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion) {
    let bytes = n_alloc * BASE.bytes();
    let region = OwnedRegion::new(bytes, max_block());
    let alloc = FreeListAllocator::<TestProvenance>::new(BASE);
    unsafe { alloc.init_region(region.addr(), region.addr() as *mut u8, bytes) };
    (Arc::new(alloc), n_alloc, region)
}

fn make_list_buddy(n_alloc: usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion) {
    let bytes = n_alloc * BASE.bytes();
    let region = OwnedRegion::new(bytes, max_block());
    let alloc = ListBuddyAllocator::<ORDERS, TestProvenance>::new(BASE);
    unsafe { alloc.init_region(region.addr(), region.addr() as *mut u8, bytes) };
    (Arc::new(alloc), n_alloc, region)
}

// The bitmap buddies carve the bitmap out of the pool. Grow `total` until exactly
// `n_alloc` frames remain allocatable, so the workload (thread count, tightness)
// is identical across allocators.
fn make_bitmap_buddy(n_alloc: usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion) {
    let mut total = n_alloc + 1;
    loop {
        let region = OwnedRegion::new(total * BASE.bytes(), max_block());
        let alloc = BitmapBuddyAllocator::<ORDERS>::new(BASE);
        unsafe {
            alloc.init_region(
                region.addr(),
                region.addr() as *mut u8,
                total * BASE.bytes(),
            );
        }
        if total - alloc.reserved_frames() == n_alloc {
            return (Arc::new(alloc), n_alloc, region);
        }
        total += 1;
        assert!(
            total < n_alloc + 64,
            "could not size BitmapBuddy pool to n_alloc"
        );
    }
}

fn make_summary_buddy(n_alloc: usize) -> (Arc<dyn SpuriousProbe>, usize, OwnedRegion) {
    let mut total = n_alloc + 1;
    loop {
        let region = OwnedRegion::new(total * BASE.bytes(), max_block());
        let alloc = SummaryBuddyAllocator::<ORDERS>::new(BASE);
        unsafe {
            alloc.init_region(
                region.addr(),
                region.addr() as *mut u8,
                total * BASE.bytes(),
            );
        }
        if total - alloc.reserved_frames() == n_alloc {
            return (Arc::new(alloc), n_alloc, region);
        }
        total += 1;
        assert!(
            total < n_alloc + 64,
            "could not size SummaryBuddy pool to n_alloc"
        );
    }
}

const ALLOCATORS: [(&str, Ctor); 4] = [
    ("free_list", make_free_list),
    ("list_buddy", make_list_buddy),
    ("bitmap_buddy", make_bitmap_buddy),
    ("summary_buddy", make_summary_buddy),
];

fn env_usize(name: &str, default: usize) -> usize {
    match env::var(name) {
        Ok(v) if !v.trim().is_empty() => v
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer")),
        _ => default,
    }
}

fn env_usize_list(name: &str, default: &[usize]) -> std::vec::Vec<usize> {
    match env::var(name) {
        Ok(v) if !v.trim().is_empty() => v
            .split(',')
            .map(|s| {
                s.trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("{name} must be a comma-separated usize list"))
            })
            .collect(),
        _ => default.to_vec(),
    }
}

fn env_slacks() -> std::vec::Vec<usize> {
    if env::var("OOM_SLACKS").is_ok() {
        env_usize_list("OOM_SLACKS", &[SLACK])
    } else {
        env_usize_list("OOM_SLACK", &[SLACK])
    }
}

fn configured_core_ids() -> Option<Arc<std::vec::Vec<core_affinity::CoreId>>> {
    let spec = env::var("BENCH_CPU_LIST").ok()?;
    if spec.trim().is_empty() {
        return None;
    }
    let cores: std::vec::Vec<_> =
        spec.split(',')
            .map(|s| {
                let id = s.trim().parse().unwrap_or_else(|_| {
                    panic!("BENCH_CPU_LIST must be a comma-separated usize list")
                });
                core_affinity::CoreId { id }
            })
            .collect();
    assert!(!cores.is_empty(), "BENCH_CPU_LIST contains no CPU ids");
    Some(Arc::new(cores))
}

fn pin_worker(core_ids: Option<&[core_affinity::CoreId]>, worker: usize) {
    if let Some(cores) = core_ids {
        let core = cores[worker % cores.len()];
        assert!(
            core_affinity::set_for_current(core),
            "failed to pin worker {worker} to CPU {}",
            core.id,
        );
    }
}

/// One tight-pool churn run; returns total provably-spurious OOM across threads.
fn churn(
    probe: &Arc<dyn SpuriousProbe>,
    n_alloc: usize,
    n_threads: usize,
    max_retries: usize,
    iter: usize,
    core_ids: Option<&Arc<std::vec::Vec<core_affinity::CoreId>>>,
) -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};

    assert!(n_threads > 0, "thread count must be positive");
    assert!(
        n_alloc > n_threads,
        "pool must leave at least one slack frame"
    );
    let spurious = Arc::new(AtomicUsize::new(0));

    let handles: std::vec::Vec<_> = (0..n_threads)
        .map(|worker| {
            let p = Arc::clone(probe);
            let s = Arc::clone(&spurious);
            let cores = core_ids.cloned();
            thread::spawn(move || {
                pin_worker(cores.as_ref().map(|c| c.as_slice()), worker);
                let mut misses = 0usize;
                for _ in 0..iter {
                    let mut r = p.alloc0();
                    let mut tries = 0;
                    while r.is_err() && tries < max_retries {
                        std::hint::spin_loop();
                        r = p.alloc0();
                        tries += 1;
                    }
                    match r {
                        Ok(addr) => {
                            // Hold briefly to raise simultaneous occupancy.
                            for _ in 0..16 {
                                std::hint::spin_loop();
                            }
                            unsafe { p.dealloc0(addr) };
                        }
                        Err(_) => misses += 1,
                    }
                }
                s.fetch_add(misses, Ordering::Relaxed);
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    let mut recovered = std::vec::Vec::new();
    while let Ok(a) = probe.alloc0() {
        recovered.push(a);
    }
    let unique: HashSet<usize> = recovered.iter().copied().collect();
    assert_eq!(unique.len(), recovered.len(), "duplicate frame after churn");
    assert_eq!(recovered.len(), n_alloc, "frames lost after churn");
    for a in recovered {
        unsafe { probe.dealloc0(a) };
    }

    spurious.load(Ordering::Relaxed)
}

/// Correctness only — the spurious *rate* is measured separately.
#[cfg_attr(audit, ignore = "audit builds are sequential-only")]
#[test]
fn concurrent_cross_allocator_churn_no_loss() {
    const N_ALLOC: usize = if cfg!(miri) { 8 } else { 28 };
    let n_threads = N_ALLOC - SLACK;
    let core_ids = configured_core_ids();
    for (name, ctor) in ALLOCATORS {
        let (probe, n_alloc, _region) = ctor(N_ALLOC);
        assert_eq!(n_alloc, N_ALLOC, "{name}: could not size pool to target");
        churn(
            &probe,
            n_alloc,
            n_threads,
            0,
            default_iter(),
            core_ids.as_ref(),
        );
        churn(
            &probe,
            n_alloc,
            n_threads,
            SPURIOUS_OOM_RETRIES,
            default_iter(),
            core_ids.as_ref(),
        );
    }
}

/// Measurement, not a pass/fail check: Sweeps the retry bound over the same churn.
/// The count is heavy-tailed and scheduling-dominated, so only the distribution
/// over `REPS` runs is meaningful. Run with:
///
/// ```text
/// cargo test --release spurious_oom_retry_sweep -- --ignored --nocapture
/// ./scripts/spurious_oom/run.sh bench
/// ```
#[test]
#[ignore = "measurement, not a pass/fail check; run with --ignored --nocapture"]
fn spurious_oom_retry_sweep() {
    let reps = env_usize("OOM_REPS", DEFAULT_REPS);
    assert!(reps > 0, "OOM_REPS must be positive");
    let iter = env_usize("OOM_ITER", default_iter());
    assert!(iter > 0, "OOM_ITER must be positive");
    let threads = env_usize_list("OOM_THREADS", &[28 - SLACK]);
    let slacks = env_slacks();
    let retry_counts = env_usize_list("OOM_RETRIES", &DEFAULT_RETRIES);
    let core_ids = configured_core_ids();
    let machine = env::var("OOM_MACHINE")
        .or_else(|_| env::var("MACHINE"))
        .unwrap_or_else(|_| std::string::String::from("unknown"));

    let csv_requested = matches!(env::var("OOM_FORMAT").as_deref(), Ok("csv"));
    let mut csv = match env::var("OOM_OUT") {
        Ok(path) if !path.trim().is_empty() => {
            let file = File::create(path).expect("create OOM_OUT");
            Some(BufWriter::new(file))
        }
        _ if csv_requested => panic!("OOM_FORMAT=csv requires OOM_OUT"),
        _ => None,
    };
    if let Some(out) = csv.as_mut() {
        writeln!(
            out,
            "machine,allocator,threads,slack,n_alloc,retries,rep,iter,spurious_oom"
        )
        .expect("write CSV header");
    }

    for &slack in &slacks {
        assert!(slack > 0, "slack must be positive");
        for &n_threads in &threads {
            assert!(n_threads > 0, "thread count must be positive");
            let n_alloc = n_threads + slack;
            let pinning = core_ids
                .as_ref()
                .map_or(std::string::String::from("unpinned"), |ids| {
                    format!("pinned over {} CPUs", ids.len())
                });
            std::eprintln!(
                "intrinsic spurious OOM: {n_alloc} allocatable frames, {n_threads} threads, {iter} allocs/thread, {reps} reps/cell, {pinning}",
            );
            for &retries in &retry_counts {
                std::eprintln!("-- max_retries = {retries} --");
                for (name, ctor) in ALLOCATORS {
                    let mut s = std::vec::Vec::with_capacity(reps);
                    for rep in 0..reps {
                        let (probe, sized_n_alloc, _region) = ctor(n_alloc);
                        assert_eq!(
                            sized_n_alloc, n_alloc,
                            "{name}: could not size pool to target"
                        );
                        let misses =
                            churn(&probe, n_alloc, n_threads, retries, iter, core_ids.as_ref());
                        if let Some(out) = csv.as_mut() {
                            writeln!(
                                out,
                                "{machine},{name},{n_threads},{slack},{n_alloc},{retries},{rep},{iter},{misses}"
                            )
                            .expect("write CSV row");
                        }
                        s.push(misses);
                    }
                    s.sort_unstable();
                    let sum: usize = s.iter().sum();
                    std::eprintln!(
                        "  {name}: min={:>5} median={:>5} max={:>6} mean={:>7.1}",
                        s[0],
                        s[reps / 2],
                        s[reps - 1],
                        sum as f64 / reps as f64,
                    );
                }
            }
        }
    }
}
