//! Regioned-wrapper **workload sweep**.
//!
//! Drives four production candidates through the *same* phased multi-tenant
//! workload over a grid of **region-count × layout × pool × threads × size-mix ×
//! cross-region-free**, with paired per-rep seeds.
//!
//! ## Candidates (CSV grouped by `wrapper`)
//!
//! All use [`SummaryBuddyAllocator`] as the base backend; `alloc` is always
//! `summary`, the candidate is the `wrapper` label:
//!
//! * `bare` - plain `Summary` (region-independent baseline).
//! * `depot-c<CAP>-d<DEPOT_CAP>` - `Summary` under the shared depot
//!   (region-independent baseline).
//! * `regioned-r<R>-<layout>` - [`RegionedAllocator`] over `R` disjoint spans of
//!   `Summary`.
//! * `regioned-r<R>-<layout>+depot` - regioned over per-region `Summary` + lazy
//!   depot. Regioned and depot solve different problems (placement/locality vs.
//!   contiguity sequestration); this row isolates their interaction.
//!
//! The two baselines run once per grid cell; the two regioned candidates run for
//! every `(regions, layout)` point. **Total usable capacity is held fixed** across
//! region counts - a pool of `P` frames is carved into `R` disjoint, max-block
//! (2 MiB) aligned sub-spans summing to `P`, so a larger `R` means smaller
//! per-region pools, never more memory.
//!
//! ## Layouts
//!
//! * `equal` - `R` sub-spans of ~`P/R` frames each.
//! * `asym` - one small low/DMA-like region (~half the equal share) plus larger
//!   equal peers; the imbalance shape for fallback / contiguity / starvation
//!   stress. (Identical to `equal` at `R = 1`, so `asym` is skipped there.)
//!
//! Run:
//! ```text
//! REG_FORMAT=csv cargo bench --features stats --bench regioned_sweep > regioned.csv
//! # quick smoke:
//! REG_OPS=2000 REG_REPS=1 REG_POOLS=65536 REG_THREADS=1,4 \
//!   REG_REGIONS=1,2,4 REG_LAYOUT=equal,asym \
//!   cargo bench --features stats --bench regioned_sweep
//! ```
//! Env knobs: `REG_FORMAT`, `REG_OPS`, `REG_OPS_PER_FRAME`, `REG_MIN_OPS`,
//! `REG_MAX_OPS`, `REG_REPS`, `REG_REGIONS` (subset of {1,2,4,8,16}, default
//! `1,2,4,8`), `REG_LAYOUT` ({equal,asym}, default `equal`), `REG_POOLS`
//! (committed pools, each a multiple of the 2 MiB max block; default
//! `65536,262144`), `REG_THREADS`, `REG_CROSS`, `REG_FLOWS` ({symmetric,
//! directional}, default `symmetric`), `REG_PRODUCERS` (directional producer
//! per-mille, default 500), `REG_MIX` ({base,multi,kernel,huge,huge-heavy}, where
//! base/multi/huge are isolated single-class primitives and huge-heavy is the
//! (150,100) fallback/contiguity stressor; default `kernel`),
//! `REG_UTIL_PEAK` (default 70), `REG_UTIL_FLOOR` (default 50), `REG_UTIL_CYCLES`
//! (default 0), `REG_DEATH` (default 30), `REG_RAM_CAP`, `REG_INCLUDE_BARE`
//! (default `1`). Shared: `BENCH_MAX_THREADS`, `BENCH_CELL_BUDGET_S`,
//! `BENCH_WARMUP_PCT`, `BENCH_IMPRACTICAL_SKIP`, `BENCH_LATENCY_SAMPLES`,
//! `BENCH_ORDER_SEED`.
//!
//! Build with `--features stats` to populate the `int_frag_*` columns. Throughput
//! runs are uninstrumented; fresh latency runs bracket each call with
//! `Instant::now()` (~20–40 ns floor), so read p99/p99.9 rather than p50. The floor
//! is emitted as `instant_floor_ns=<n>` on stderr.

use frame_alloc::{
    DepotAllocator, PhysRange, RegionInit, RegionedAllocator, SummaryBuddyAllocator,
};
use std::time::Instant;

#[path = "common/harness.rs"]
mod harness;
#[path = "common/stats.rs"]
mod stats;
#[path = "common/sweep.rs"]
mod sweep;
#[path = "common/workload.rs"]
mod workload;

use harness::{BenchCpuId, IdentityProv, Region, prefault};
use stats::env_usize;
use sweep::{
    Agg, CAP, Cell, DEFAULT_RAM_CAP_FRAMES, DEPOT_CAP, MAX_OPS_TOTAL, SLOTS, bitmap_prefault_bytes,
    build_in_pool, deterministic_shuffle, measure, mk_region, no_flush, no_reset, order_seed,
    parse_list, parse_threads, snap_in,
};
use workload::{BASE, BASE_BYTES, CLASS_NAMES, HUGE_FRAMES, Knobs, ORDERS, warmup_pct};

type Summary = SummaryBuddyAllocator<ORDERS, IdentityProv>;
type Depot<A> = DepotAllocator<A, BenchCpuId, SLOTS, CAP, DEPOT_CAP>;
type Regioned<const R: usize, A> = RegionedAllocator<R, A, BenchCpuId>;

/// Region-carving granularity: frames in one 2 MiB huge page (= 512). Every
/// region sub-span must be a multiple of this so each per-region buddy pool is
/// huge-page aligned and huge-page capable. This is the 2 MiB huge block, not the
/// buddy's max block (`1 << (ORDERS - 1)` = 8 MiB) — the pool is carved in 2 MiB
/// units regardless of how much headroom the buddy tree has above the huge page.
const MAX_BLOCK: usize = HUGE_FRAMES;

/// Supported region counts for the compile-time [`Regioned`] dispatch.
const SUPPORTED_REGIONS: [usize; 5] = [1, 2, 4, 8, 16];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Equal,
    Asym,
}

impl Layout {
    fn tag(self) -> &'static str {
        match self {
            Layout::Equal => "equal",
            Layout::Asym => "asym",
        }
    }
}

/// CSV header for this study. Mirrors the canonical column set of
/// [`sweep::CSV_HEADER`] with `regions`/`layout` inserted after `wrapper` and a
/// `flow` column after `cross_cpu`.
const REG_CSV_HEADER: &str = "alloc,wrapper,regions,layout,pool_frames,threads,mix,cross_cpu,flow,handoff_actual_pct,free_handoffs,free_decisions,\
                              class,rep,seed,status,observed,samples,p50_ns,p99_ns,p999_ns,max_ns,\
                              attempt_mops,success_mops,workload_iter_mops,\
                              base_alloc_attempts,base_alloc_successes,multi_alloc_attempts,multi_alloc_successes,\
                              huge_alloc_attempts,huge_alloc_successes,\
                              hp_success_pct,alloc_fail,prefill_fill_pct,mean_fill_pct,p50_fill_pct,p95_fill_pct,peak_fill_pct,final_fill_pct,\
                              int_frag_bytes,ext_frag_ratio,int_frag_ratio,util_peak_pct,death_pct,multi_min_order,multi_max_order";

/// `emit` for [`measure`], one row per size class in [`REG_CSV_HEADER`] order.
/// `regions`/`layout` are supplied by the per-candidate call site; `flow` comes
/// from the cell's knobs.
#[allow(clippy::too_many_arguments)]
fn reg_emit(cell: &Cell, alloc: &str, wrapper: &str, agg: &Agg, regions: usize, layout: &str) {
    let flow = if cell.k.directional {
        "directional"
    } else {
        "symmetric"
    };
    let csv_u64 = |v: Option<u64>| v.map(|n| n.to_string()).unwrap_or_default();
    for (c, q) in agg.per_class.iter().enumerate() {
        println!(
            "{alloc},{wrapper},{regions},{layout},{pool},{threads},{mix},{cross},{flow},{ha},{fh},{fd},\
             {class},{rep},{seed},{status},{observed},{samples},{p50},{p99},{p999},{max},\
             {attempt:.3},{success:.3},{witer:.3},\
             {ba},{bs},{ma},{ms},{hga},{hgs},\
             {hp},{afail},{pf:.1},{mf:.1},{p50f:.1},{p95f:.1},{pkf:.1},{ff:.1},\
             {intf},{extf},{intfr},{upk},{death},{mmin},{mmax}",
            pool = cell.pool,
            threads = cell.threads,
            mix = cell.mix,
            cross = cell.cross,
            ha = agg.handoff_actual,
            fh = agg.free_handoffs,
            fd = agg.free_decisions,
            class = CLASS_NAMES[c],
            rep = agg.rep,
            seed = agg.seed,
            status = agg.status,
            observed = q.observed,
            samples = q.samples,
            p50 = csv_u64(q.p50),
            p99 = csv_u64(q.p99),
            p999 = csv_u64(q.p999),
            max = csv_u64(q.max),
            attempt = agg.attempt,
            success = agg.success,
            witer = agg.workload_iter,
            ba = agg.alloc_attempts[0],
            bs = agg.alloc_successes[0],
            ma = agg.alloc_attempts[1],
            ms = agg.alloc_successes[1],
            hga = agg.alloc_attempts[2],
            hgs = agg.alloc_successes[2],
            hp = agg.hp,
            afail = agg.afail,
            pf = agg.prefill_fill,
            mf = agg.mean_fill,
            p50f = agg.p50_fill,
            p95f = agg.p95_fill,
            pkf = agg.peak_fill,
            ff = agg.final_fill,
            intf = agg.int_frag,
            extf = agg.ext_frag,
            intfr = agg.int_frag_ratio,
            upk = cell.k.util_peak_pct,
            death = cell.k.death_pct,
            mmin = cell.k.multi_min_order,
            mmax = cell.k.multi_max_order,
        );
    }
}

/// Carve `pool` base frames into `r` disjoint sub-spans (in frames), each a
/// multiple of [`MAX_BLOCK`] and summing exactly to `pool`.
///
/// `equal` splits evenly (remainder to the last regions); `asym` reserves a small
/// low region (ca. half the equal share, min one block) and splits the rest equally.
fn region_spans(pool: usize, r: usize, layout: Layout) -> Vec<usize> {
    assert_eq!(
        pool % MAX_BLOCK,
        0,
        "REG_POOLS value {pool} must be a multiple of the 2 MiB max block ({MAX_BLOCK} frames)"
    );
    let blocks = pool / MAX_BLOCK;
    assert!(
        blocks >= r,
        "pool {pool} too small: need at least one 2 MiB block per region (regions={r})"
    );
    let blocks_per_region = if r == 1 {
        vec![blocks]
    } else {
        match layout {
            Layout::Equal => {
                let base = blocks / r;
                let rem = blocks % r;
                (0..r).map(|i| base + usize::from(i >= r - rem)).collect()
            }
            Layout::Asym => {
                // Small low region, then the remainder split equally among peers.
                let small = (blocks / r / 2).max(1).min(blocks - (r - 1));
                let rest = blocks - small;
                let base = rest / (r - 1);
                let rem = rest % (r - 1);
                let mut v = vec![small];
                v.extend((0..r - 1).map(|i| base + usize::from(i >= (r - 1) - rem)));
                v
            }
        }
    };
    debug_assert_eq!(blocks_per_region.iter().sum::<usize>(), blocks);
    debug_assert_eq!(blocks_per_region.len(), r);
    blocks_per_region.iter().map(|b| b * MAX_BLOCK).collect()
}

/// Build a fresh regioned allocator over one backing region carved into the
/// `spans` sub-pools (in frames). `make` constructs one inner backend per region.
/// Committed pools are fully prefaulted by [`mk_region`]; sparse pools get each
/// sub-span's buddy bitmap prefaulted so no candidate pays first-touch faults in
/// its timed window.
fn build_regioned<const R: usize, A: RegionInit>(
    region_bytes: usize,
    committed: bool,
    spans: &[usize],
    make: impl Fn() -> A,
) -> (Regioned<R, A>, Region) {
    assert_eq!(spans.len(), R);
    let r = mk_region(region_bytes, committed);
    let a: Regioned<R, A> = RegionedAllocator::new(BASE, std::array::from_fn(|_| make()));
    let mut off_frames = 0usize;
    for (i, &span) in spans.iter().enumerate() {
        let off_bytes = off_frames * BASE_BYTES;
        let span_bytes = span * BASE_BYTES;
        let phys = r.addr() + off_bytes;
        // SAFETY: `off_bytes < region_bytes` and the sub-span lies within the
        // owned, max-block-aligned region; sub-spans are disjoint and cover it.
        let virt = unsafe { r.ptr().add(off_bytes) };
        let usable = [PhysRange {
            base: phys,
            len: span_bytes,
        }];
        // SAFETY: identity-mapped, exclusively-owned, max-block-aligned disjoint
        // span (offset and length are multiples of MAX_BLOCK); usable == the span.
        unsafe { a.init_at(i, phys, span_bytes, &usable) };
        if !committed {
            prefault(virt, bitmap_prefault_bytes(span, span_bytes));
        }
        off_frames += span;
    }
    (a, r)
}

/// Run both regioned candidates (`Summary` and `Summary` + lazy depot) at a fixed
/// compile-time region count `R` over the `(layout, spans)` carving.
fn run_regioned<const R: usize>(
    ctx: &Cell,
    region_bytes: usize,
    committed: bool,
    layout: Layout,
    spans: &[usize],
) {
    let summary_wrap = format!("regioned-r{R}-{}", layout.tag());
    measure(
        ctx,
        "summary",
        &summary_wrap,
        || build_regioned::<R, Summary>(region_bytes, committed, spans, || Summary::new(BASE)),
        snap_in,
        no_reset,
        no_flush,
        |c, a, w, g| reg_emit(c, a, w, g, R, layout.tag()),
    );
    let depot_wrap = format!("regioned-r{R}-{}+depot", layout.tag());
    measure(
        ctx,
        "summary",
        &depot_wrap,
        || {
            build_regioned::<R, Depot<Summary>>(region_bytes, committed, spans, || {
                DepotAllocator::new(BASE, Summary::new(BASE))
            })
        },
        snap_in,
        |_a: &Regioned<R, Depot<Summary>>| {
            #[cfg(feature = "stats")]
            _a.reset_activity_stats();
        },
        no_flush,
        |c, a, w, g| reg_emit(c, a, w, g, R, layout.tag()),
    );
}

/// Fail fast on an unknown or duplicate name in a comma-list knob.
fn validate_names(key: &str, spec: &str, allowed: &[&str]) {
    let mut seen = Vec::new();
    for value in spec.split(',').map(str::trim) {
        assert!(
            allowed.contains(&value),
            "{key} contains unsupported value {value:?}"
        );
        assert!(
            !seen.contains(&value),
            "{key} contains duplicate value {value}"
        );
        seen.push(value);
    }
    assert!(!seen.is_empty(), "{key} must not be empty");
}

fn parse_layouts() -> Vec<Layout> {
    let spec = std::env::var("REG_LAYOUT").unwrap_or_else(|_| "equal".to_string());
    validate_names("REG_LAYOUT", &spec, &["equal", "asym"]);
    spec.split(',')
        .map(str::trim)
        .map(|t| match t {
            "equal" => Layout::Equal,
            "asym" => Layout::Asym,
            _ => unreachable!(),
        })
        .collect()
}

fn main() {
    let csv = std::env::var("REG_FORMAT").as_deref() == Ok("csv");

    let fixed_ops = std::env::var("REG_OPS").ok().map(|value| {
        let v = value
            .parse::<usize>()
            .unwrap_or_else(|_| panic!("REG_OPS contains invalid value {value:?}"));
        assert!(v > 0, "REG_OPS must be > 0");
        v
    });
    let ops_per_frame = env_usize("REG_OPS_PER_FRAME", 2);
    let min_ops = env_usize("REG_MIN_OPS", 0);
    let max_ops = env_usize("REG_MAX_OPS", MAX_OPS_TOTAL);
    let reps = env_usize("REG_REPS", 7);
    let death = env_usize("REG_DEATH", 30);
    let ram_cap = env_usize("REG_RAM_CAP", DEFAULT_RAM_CAP_FRAMES);
    let producers = env_usize("REG_PRODUCERS", 500);
    let util_floor = env_usize("REG_UTIL_FLOOR", 50);
    let util_cycles = env_usize("REG_UTIL_CYCLES", 0);
    let include_bare = std::env::var("REG_INCLUDE_BARE").as_deref() != Ok("0");

    let mut pools = parse_list("REG_POOLS", &[65536, 262144], false);
    let mut threads_list = parse_threads("REG_THREADS");
    let mut regions_list = parse_list("REG_REGIONS", &[1, 2, 4, 8], false);
    let mut layouts = parse_layouts();
    let mut cross_list = parse_list("REG_CROSS", &[0, 20], true);
    let mut util_peaks = parse_list("REG_UTIL_PEAK", &[70], false);

    // (label, multi_per_mille, huge_per_mille). `base`/`multi`/`huge` are the
    // isolated single-class primitives (every alloc is that class); `kernel` is
    // the one illustrative realistic mix.
    let mut mixes: [(&str, usize, usize); 5] = [
        ("base", 0, 0),
        ("multi", 1000, 0),
        ("kernel", 150, 20),
        ("huge", 0, 1000),
        ("huge-heavy", 150, 100),
    ];
    let mix_sel = std::env::var("REG_MIX").unwrap_or_else(|_| "kernel".to_string());
    let mix_active = |m: &str| mix_sel.split(',').map(str::trim).any(|x| x == m);

    // Flow shapes for the cross-region free routing.
    let flow_sel = std::env::var("REG_FLOWS").unwrap_or_else(|_| "symmetric".to_string());
    let flow_active = |f: &str| flow_sel.split(',').map(str::trim).any(|x| x == f);
    let mut flows: Vec<(bool, &str)> = Vec::new();
    if flow_active("symmetric") {
        flows.push((false, "symmetric"));
    }
    if flow_active("directional") {
        flows.push((true, "directional"));
    }

    assert!(reps > 0, "REG_REPS must be > 0");
    assert!(ops_per_frame > 0, "REG_OPS_PER_FRAME must be > 0");
    assert!(max_ops > 0, "REG_MAX_OPS must be > 0");
    assert!(
        min_ops <= max_ops,
        "REG_MIN_OPS must not exceed REG_MAX_OPS"
    );
    assert!(death <= 100, "REG_DEATH must be <= 100");
    assert!(producers <= 1000, "REG_PRODUCERS must be <= 1000");
    assert!(util_floor <= 100, "REG_UTIL_FLOOR must be <= 100");
    assert!(
        regions_list.iter().all(|v| SUPPORTED_REGIONS.contains(v)),
        "REG_REGIONS values must be a subset of {SUPPORTED_REGIONS:?}"
    );
    assert!(
        pools.iter().all(|&p| p.is_multiple_of(MAX_BLOCK)),
        "REG_POOLS values must be multiples of the 2 MiB max block ({MAX_BLOCK} frames)"
    );
    assert!(
        cross_list.iter().all(|&v| v <= 100),
        "REG_CROSS values must be <= 100"
    );
    assert!(
        util_peaks.iter().all(|&v| v <= 100),
        "REG_UTIL_PEAK values must be <= 100"
    );
    if util_cycles > 0 {
        assert!(
            util_peaks.iter().all(|&v| util_floor <= v),
            "REG_UTIL_FLOOR must not exceed a swept REG_UTIL_PEAK"
        );
    }
    validate_names(
        "REG_MIX",
        &mix_sel,
        &["base", "multi", "kernel", "huge", "huge-heavy"],
    );
    validate_names("REG_FLOWS", &flow_sel, &["symmetric", "directional"]);

    let schedule_seed = order_seed();
    deterministic_shuffle(&mut pools, schedule_seed ^ 0x21);
    deterministic_shuffle(&mut threads_list, schedule_seed ^ 0x22);
    deterministic_shuffle(&mut mixes, schedule_seed ^ 0x23);
    deterministic_shuffle(&mut cross_list, schedule_seed ^ 0x24);
    deterministic_shuffle(&mut util_peaks, schedule_seed ^ 0x25);
    deterministic_shuffle(&mut regions_list, schedule_seed ^ 0x26);
    deterministic_shuffle(&mut layouts, schedule_seed ^ 0x27);
    deterministic_shuffle(&mut flows, schedule_seed ^ 0x28);

    let floor_ns = stats::report_floor_ns();
    eprintln!(
        "regioned-sweep - regions={regions_list:?} layouts={layout_names:?} pools={pools:?} \
         threads={threads_list:?} cross={cross_list:?} flows={flows:?} util={util_peaks:?} \
         mix={mix_sel} bare={include_bare} producers={producers}‰ reps={reps} \
        ops/frame={ops_per_frame} max_ops={max_ops} warmup={warmup}% floor={floor_ns}ns",
        warmup = warmup_pct(),
        layout_names = layouts.iter().map(|l| l.tag()).collect::<Vec<_>>(),
    );
    if csv {
        println!("{REG_CSV_HEADER}");
    }

    let depot_wrapper = format!("depot-c{CAP}-d{DEPOT_CAP}");
    let n_mix = mixes.iter().filter(|(m, _, _)| mix_active(m)).count();
    let total = pools.len()
        * threads_list.len()
        * n_mix
        * util_peaks.len()
        * cross_list.len()
        * flows.len();
    let t0 = Instant::now();
    let mut cell_idx = 0usize;

    for &pool in &pools {
        let committed = pool <= ram_cap;
        let region_bytes = pool
            .checked_mul(BASE_BYTES)
            .expect("pool byte size overflow");
        for &threads in &threads_list {
            let ops = match fixed_ops {
                Some(f) => f,
                None => {
                    (ops_per_frame.saturating_mul(pool).clamp(min_ops, max_ops) / threads).max(1)
                }
            };
            for &(mix, multi, huge) in &mixes {
                if !mix_active(mix) {
                    continue;
                }
                for &util_peak in &util_peaks {
                    for &cross in &cross_list {
                        for &(directional, flow) in &flows {
                            let k = Knobs {
                                ops,
                                cross_cpu_pct: cross,
                                directional,
                                producer_per_mille: producers,
                                multi_per_mille: multi,
                                huge_per_mille: huge,
                                death_pct: death,
                                util_floor_pct: util_floor,
                                util_peak_pct: util_peak,
                                util_cycles,
                                ..Knobs::default()
                            };
                            let ctx = Cell {
                                pool,
                                threads,
                                mix,
                                cross,
                                k,
                                reps,
                                csv,
                                fragmentation_only: false,
                            };
                            cell_idx += 1;
                            let el = t0.elapsed().as_secs_f64();
                            let eta = if cell_idx > 1 {
                                el / (cell_idx - 1) as f64 * (total - cell_idx + 1) as f64
                            } else {
                                0.0
                            };
                            eprintln!(
                                "[cell {cell_idx}/{total} elapsed {el:.0}s eta ~{eta:.0}s] \
                                 pool={pool} threads={threads} mix={mix} cross={cross} \
                                 flow={flow} util={util_peak} ops/thr={ops}"
                            );

                            // Region-independent baselines, once per cell.
                            if include_bare {
                                measure(
                                    &ctx,
                                    "summary",
                                    "bare",
                                    || {
                                        build_in_pool::<Summary>(
                                            pool,
                                            region_bytes,
                                            committed,
                                            true,
                                            || Summary::new(BASE),
                                        )
                                    },
                                    snap_in,
                                    no_reset,
                                    no_flush,
                                    |c, a, w, g| reg_emit(c, a, w, g, 1, "none"),
                                );
                                measure(
                                    &ctx,
                                    "summary",
                                    &depot_wrapper,
                                    || {
                                        build_in_pool::<Depot<Summary>>(
                                            pool,
                                            region_bytes,
                                            committed,
                                            true,
                                            || DepotAllocator::new(BASE, Summary::new(BASE)),
                                        )
                                    },
                                    snap_in,
                                    |_a: &Depot<Summary>| {
                                        #[cfg(feature = "stats")]
                                        _a.reset_activity_stats();
                                    },
                                    no_flush,
                                    |c, a, w, g| reg_emit(c, a, w, g, 1, "none"),
                                );
                            }

                            // Regioned candidates over the (layout, regions) grid.
                            for &layout in &layouts {
                                for &r in &regions_list {
                                    // asym == equal at R = 1: skip the duplicate.
                                    if r == 1 && layout == Layout::Asym {
                                        continue;
                                    }
                                    let spans = region_spans(pool, r, layout);
                                    macro_rules! go {
                                        ($R:literal) => {
                                            run_regioned::<$R>(
                                                &ctx,
                                                region_bytes,
                                                committed,
                                                layout,
                                                &spans,
                                            )
                                        };
                                    }
                                    match r {
                                        1 => go!(1),
                                        2 => go!(2),
                                        4 => go!(4),
                                        8 => go!(8),
                                        16 => go!(16),
                                        other => panic!("unsupported REG_REGIONS value {other}"),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
