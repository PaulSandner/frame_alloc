# Benchmarks

This directory holds the measurement side of the artifact: twelve benchmark binaries, the shared
harness they are built on, and the committed results the thesis figures are drawn from.

Nothing here is part of the library. `benches/common/` is test scaffolding — it fakes physical
memory with heap or `mmap` regions and supplies the `Provenance`, `CpuId`, and
`InterruptControl` strategies a real kernel would provide.

## Running

Every bench uses a custom main (`harness = false`) rather than Criterion's runner, and prints a
human-readable summary to **stderr** and a machine-readable CSV to **stdout** when its
`*_FORMAT=csv` knob is set:

```bash
SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep > sweep.csv
```

`--features stats` is required by the benches that read occupancy or metadata counters
(`footprint`, `fragmentation*`, and the sweeps); the microbenches run without it.

Be aware that the sweeps can take a long time depending on the chosen grid. Each
sweep header documents a reduced smoke invocation, e.g.:

```bash
SEL_OPS=2000 SEL_REPS=1 SEL_POOLS=4096,65536 SEL_THREADS=1,4 \
  cargo bench --features stats --bench selection_sweep
```

### What each benchmark measures

Full axis lists, group semantics, and how to read the numbers are in each file's module header —
the table below is a map, not a substitute.

| Benchmark                                       | Measures                                                                                                                                                                                                          | Knob prefix   |
|-------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------|
| [`selection_sweep`](selection_sweep.rs)         | The release-selection grid: every backend `bare` and depot-wrapped through one phased multi-tenant workload over pool × threads × size-mix × cross-CPU, with paired per-rep seeds. Includes the external anchors. | `SEL_`        |
| [`depot_sweep`](depot_sweep.rs)                 | Front-end sweep of the magazine and depot tiers: capacities, hand-off flows, backends, and occupancy.                                                                                                             | `DEP_`        |
| [`regioned_sweep`](regioned_sweep.rs)           | The regioned wrapper under the same workload over region-count × layout × pool × threads × mix.                                                                                                                   | `REG_`        |
| [`summary_gate`](summary_gate.rs)               | Calibration of the two `SummaryBuddyAllocator` scan gates (`SUMMARY_MIN_L1_WORDS`, `CURSOR_MIN_SUMMARY_WORDS`) over scan width, free-block placement, metadata temperature, fill, and concurrency.                | —             |
| [`fragmentation`](fragmentation.rs)             | Deterministic packing and sprinkle scenarios: external fragmentation and largest-run collapse at controlled occupancies.                                                                                          | `FRAG_`       |
| [`fragmentation_sweep`](fragmentation_sweep.rs) | Uniform allocatable capacity remaining after the shared stochastic workload, per request shape.                                                                                                                   | `FRAG_SWEEP_` |
| [`footprint`](footprint.rs)                     | Deterministic metadata and reserved-frame cost per backend and pool size. No timing, so it is machine-independent.                                                                                                | `FOOT_`       |
| [`micro_buddy`](micro_buddy.rs)                 | Single-op costs for the buddy family: `scan_cost`, `split_depth`, `merge_scan`, warm and `clflush`-cold.                                                                                                          | —             |
| [`micro_freelist`](micro_freelist.rs)           | Free-list single-op costs: first-fit walk, dealloc insert position, the four coalesce cases.                                                                                                                      | —             |
| [`micro_tiers`](micro_tiers.rs)                 | Magazine/depot tier economics: fast-path hit floor, refill/drain period cost, `flush()` versus cached occupancy.                                                                                                  | —             |
| [`micro_regioned`](micro_regioned.rs)           | Regioned routing costs: local hit, fallback depth, total miss, free/donation routing, chain and pinned placement.                                                                                                 | —             |
| [`micro_init`](micro_init.rs)                   | Boot path: `try_init` versus span and usable-range count, bitmap-host placement, and the cold-metadata first-allocation penalty.                                                                                  | —             |

### Shared harness knobs

Read by `benches/common/` and honoured by every bench that uses the shared workload or sweep
driver:

| Variable                 | Effect                                                                        |
|--------------------------|-------------------------------------------------------------------------------|
| `BENCH_CPU_LIST`         | Topology-ordered CPU budget for pinning (default: the process's allowed set). |
| `BENCH_MAX_THREADS`      | Lowers the thread ladder ceiling.                                             |
| `BENCH_CELL_BUDGET_S`    | Wall-clock budget per grid cell (`0` disables).                               |
| `BENCH_IMPRACTICAL_SKIP` | How many reps of an over-budget cell to run before skipping (`0` runs all).   |
| `BENCH_MIN_RUNTIME_MS`   | Minimum timed window per measurement (default 500).                           |
| `BENCH_LATENCY_SAMPLES`  | Latency reservoir capacity (default 10 000).                                  |
| `BENCH_WARMUP_PCT`       | Occupancy-conditioning share of the operation budget (`0` disables).          |
| `BENCH_ORDER_SEED`       | Seed for the paired per-rep request order.                                    |

### External baselines

`benches/common/extern_*.rs` place three foreign allocators behind `PhysicalAllocator`:
`buddy_system_allocator` (heap-metadata buddy) and `rlsf` (O(1) TLSF) as single-lock structural
anchors, and [LLFree](https://github.com/luhsra/llfree-rs) (USENIX ATC'23) as a lock-free
multicore page-frame allocator. LLFree is also measured under the unchanged `DepotAllocator`,
which makes the magazine tier's contribution attributable independently of the backend. They are
dev-dependencies only and are separately licensed by their authors.

## Committed data

`data/<group>/` holds one triple per host:

```
data/selection_sweep/
  zen4.csv          the measurements
  zen4.log          the run's stderr summary
  zen4.meta.json    run provenance
```

The sidecar is what makes a row re-runnable. It records the git commit and whether the tree was
dirty (plus a hash of the diff), the exact `rustc`/`cargo` versions, the OS and kernel command
line, full CPU topology and cache sizes, the CPU-frequency governor, memory state, the run
window, the measured `Instant` floor — and `bench_env`, every environment knob that run was
launched with. To reproduce a group, read its `bench_env` and re-export those variables.

Regenerate a sidecar for a new run with:

```bash
python3 scripts/capture_meta.py --name selection_sweep --machine zen4 --env-prefix SEL_ \
  > benches/data/selection_sweep/zen4.meta.json
```

### Group → benchmark

Several groups come from the same binary under different configurations; the distinguishing
knobs are in each group's `bench_env`.

| Groups                                                                                                             | Produced by                                                |
|--------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------|
| `selection_sweep`, `selection_mix`, `selection_frag`, `selection_crosscpu`, `selection_dynamics`, `selection_fill` | `selection_sweep`                                          |
| `depot_sweep`, `depot_mix`, `depot_backend`, `depot_crosscpu`, `depot_sat`, `depot_util`                           | `depot_sweep`                                              |
| `regioned_sweep`, `regioned_scaling`, `regioned_crossflow`, `regioned_fallback`                                    | `regioned_sweep`                                           |
| `fragmentation`                                                                                                    | `fragmentation`                                            |
| `fragmentation_sweep`, `fragmentation_sweep_regioned`                                                              | `fragmentation_sweep`                                      |
| `micro`                                                                                                            | `micro_buddy`, `micro_freelist`, `micro_tiers`             |
| `micro_init`, `micro_regioned`                                                                                     | the like-named benches                                     |
| `footprint`                                                                                                        | `footprint` (deterministic — one machine-independent file) |
| `summary_gate`                                                                                                     | `summary_gate`                                             |

Two groups do not come from a bench binary:

- **`spurious_oom`** — produced by the in-crate test `src/tests/spurious_oom.rs`, run in release
  with `OOM_FORMAT`/`OOM_OUT`/`OOM_RETRIES`/`OOM_THREADS`/`OOM_SLACKS`/`OOM_ITER`/`OOM_REPS`.
  It characterises how often the CAS backends return a spurious `OutOfMemory` at each retry
  bound.
- **`stats_overhead`** — an A/B of two `selection_sweep` binaries built with and without
  `--features stats`, run interleaved over three passes (`p1`–`p3`) to absorb drift. The
  interleaving wrapper is not in the tree; its layout is recorded in the sidecar's `AB_*` keys.

### Hosts

| Machine  | Role                                                 | Hardware                                          |
|----------|------------------------------------------------------|---------------------------------------------------|
| `zen4`   | Primary. All headline numbers.                       | AMD Ryzen 9 7950X, 16C/32T, 64 MiB L3, 64 GiB RAM |
| `laptop` | Untimed fragmentation measurements and cross-checks. | see the group's sidecar                           |

Runs were captured on a shared machine without root, so the `powersave` governor was left in
place rather than pinning performance; the governor of each run is recorded in its sidecar under
`cpu_freq`. Older sidecars also carry a `BENCH_ALLOW_UNSTABLE_CPU` entry, set by run scripts that
have since been removed — no code in this tree reads it.

## Figures

The plots in the thesis are generated out of tree from these CSVs; the plotting scripts are
not part of this artifact. Everything upstream of the plot — sources, harness, data, and run
provenance — is here.
