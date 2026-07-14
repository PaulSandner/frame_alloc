#!/usr/bin/env bash
#
# Expected-fragmentation run (a focused selection_sweep invocation).
#
# selection_sweep already snapshots the fragmentation columns, but its default grid
# is shaped for throughput and latency. This run:
#   * selects the single-pass, untimed fragmentation mode: fixed operation count,
#     occupancy samples and allocator counters, but no throughput repetition or
#     per-call clocks. Fragmentation is sampled across the last third of each run
#     and the row reports the sample at the median fill (final_fill_pct is that
#     sample's fill), so the result is not hostage to the occupancy-controller
#     phase the run happens to end on;
#   * drops the thread axis (SEL_THREADS=1) and cross-CPU (SEL_CROSS=0);
#   * runs 7 seeds per cell at a uniform 3 ops/frame churn age;
#   * controls around a fixed occupancy target (SEL_UTIL_CYCLES=0) and sweeps SEL_UTIL_PEAK,
#     so the output traces fragmentation as a function of fill;
#   * sweeps the size-mix (base/multi/kernel/huge-heavy), the other axis that
#     drives frag; pure `huge` is excluded — whole-page alloc/free never splits,
#     so it cannot fragment and its curves are flat and allocator-indistinguishable;
#   * skips the external anchors (SEL_NO_ANCHORS=1).
#
# It reuses the selection_sweep bench and writes to its own data dir:
#   bench -> benches/data/selection_frag/<machine>.csv        (full-schema CSV;
#                                                               timing fields blank)
#         -> benches/data/selection_frag/<machine>.frag.csv   (frag-only, 1 row/candidate)
#   meta  -> benches/data/selection_frag/<machine>.meta.json
#   plot  -> figures/selection_frag/                          (frag_plot.py)
#
# The .frag.csv projection keeps one row per candidate (class = "base alloc", whose
# cell-level frag columns are identical across the size classes) and drops every
# latency column — the directly-plottable fragmentation-vs-fill artifact.
#
# Pools are pinned to the committed (<= SLOW_POOL_CAP) range so every backend —
# including the intrusive freelist/list — runs at each cell.
#
# Before running:
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run:               ./scripts/selection_sweep/sweeps/frag_sweep.sh           (or: all)
# One step:          ./scripts/selection_sweep/sweeps/frag_sweep.sh bench|plot
# Sensitivity study: ./scripts/selection_sweep/sweeps/frag_sweep.sh sens
#                      (perturbs SEL_DEATH and SEL_MULTI_ORDERS on a reduced grid;
#                       writes <machine>.sens.{csv,frag.csv,meta.json})
# Override machine:  MACHINE=desktop ./scripts/selection_sweep/sweeps/frag_sweep.sh
# Override any axis: SEL_MIX=kernel SEL_UTIL_PEAK=80,99 ./scripts/selection_sweep/sweeps/frag_sweep.sh
# Quick smoke:       SEL_OPS=2000 SEL_REPS=1 SEL_POOLS=65536 SEL_UTIL_PEAK=80,99 \
#                      SEL_MIX=kernel ./scripts/selection_sweep/sweeps/frag_sweep.sh bench
set -euo pipefail
cd "$(dirname "$0")/../../.."

HERE=scripts/selection_sweep
DATA=benches/data/selection_frag
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
FRAG="$DATA/$MACHINE.frag.csv"
META="$DATA/$MACHINE.meta.json"

# Frag-focused grid — every value overridable from the environment. util_cycles=0
# controls each run around a fixed target, so SEL_UTIL_PEAK becomes the fill axis.
export SEL_POOLS="${SEL_POOLS:-4096,8192,16384,32768,65536,262144,1048576}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-50,70,80,90,95,99}"
export SEL_UTIL_CYCLES="${SEL_UTIL_CYCLES:-0}"
export SEL_MIX="${SEL_MIX:-base,multi,kernel,huge-heavy}"
export SEL_THREADS="${SEL_THREADS:-1}"
export SEL_CROSS="${SEL_CROSS:-0}"
export SEL_REPS="${SEL_REPS:-7}"
export SEL_OPS_PER_FRAME="${SEL_OPS_PER_FRAME:-3}"
export SEL_MAX_OPS="${SEL_MAX_OPS:-3145728}"
export SEL_NO_ANCHORS="${SEL_NO_ANCHORS:-1}"
export SEL_INCLUDE_BARE="${SEL_INCLUDE_BARE:-1}"
export SEL_FRAG_ONLY="${SEL_FRAG_ONLY:-1}"
# Lifetime/size knobs — canonical defaults keep the base fragmentation-vs-fill run
# byte-identical; the `sens` mode overrides them per invocation.
export SEL_DEATH="${SEL_DEATH:-30}"
export SEL_MULTI_ORDERS="${SEL_MULTI_ORDERS:-1-3}"

# Project the full selection CSV to a frag-only, one-row-per-candidate table.
project_frag() {
    awk -F, '
    NR==1 {
        for (i = 1; i <= NF; i++) idx[$i] = i
        n = split("alloc,wrapper,pool_frames,threads,mix,util_peak_pct,prefill_fill_pct,mean_fill_pct,p50_fill_pct,p95_fill_pct,peak_fill_pct,final_fill_pct,int_frag_bytes,int_frag_ratio,ext_frag_ratio,frag_index,fragmentation_index,huge_free,hp_success_pct,seq_frames,death_pct,multi_min_order,multi_max_order,rep,seed", cols, ",")
        for (j = 1; j <= n; j++) printf "%s%s", cols[j], (j < n ? "," : "\n")
        next
    }
    $idx["class"] == "base alloc" {
        for (j = 1; j <= n; j++) printf "%s%s", $idx[cols[j]], (j < n ? "," : "\n")
    }' "$1"
}

run_bench() {
    echo "== selection_sweep fragmentation run -> $CSV =="
    echo "   pools=$SEL_POOLS util=$SEL_UTIL_PEAK cycles=$SEL_UTIL_CYCLES mix=$SEL_MIX threads=$SEL_THREADS reps=$SEL_REPS frag_only=$SEL_FRAG_ONLY"
    mkdir -p "$DATA"
    # Fragmentation is a quiescent snapshot and its timing numbers are neglected, so an
    # unstable CPU is tolerated; preflight still guards worktree cleanliness / CPU order.
    export BENCH_ALLOW_UNSTABLE_CPU="${BENCH_ALLOW_UNSTABLE_CPU:-1}"
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local tmp_csv tmp_frag
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    tmp_frag="$(mktemp "$DATA/.${MACHINE}.frag.csv.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_frag"' RETURN
    SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep > "$tmp_csv"
    project_frag "$tmp_csv" > "$tmp_frag"
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mv "$tmp_csv" "$CSV"
    mv "$tmp_frag" "$FRAG"
    trap - RETURN
    echo "   $(($(wc -l < "$CSV") - 1)) full rows, $(($(wc -l < "$FRAG") - 1)) frag rows  [machine: $MACHINE]"
    run_meta
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py \
        --name selection_frag --env-prefix SEL_ --env-prefix BENCH_ --machine "$MACHINE" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/selection_frag/ =="
    python3 "$HERE/plots/frag_plot.py" "$DATA" figures/selection_frag/
}

# Fragmentation *sensitivity* run: same binary/dir/projection as the canonical
# frag run, but perturbs the two exposed lifetime/size knobs — task-death rate
# (SEL_DEATH) and the multi-frame order range (SEL_MULTI_ORDERS) — across a
# reduced mix/fill/pool grid. Two invocations concatenated into one CSV: the
# order axis is meaningless for the `base` mix (multi_per_mille=0), so the
# 3-5 order perturbation is run on the multi-bearing mixes only (multi/kernel/
# huge-heavy), avoiding wasted cells. Writes <machine>.sens.{csv,frag.csv,meta.json}.
run_sens() {
    local sens_csv="$DATA/$MACHINE.sens.csv"
    local sens_frag="$DATA/$MACHINE.sens.frag.csv"
    local sens_meta="$DATA/$MACHINE.sens.meta.json"
    echo "== selection_sweep fragmentation SENSITIVITY run -> $sens_csv =="
    mkdir -p "$DATA"

    # Shared sens grid — overrides the canonical top-of-file exports.
    export SEL_POOLS="65536,262144"
    export SEL_UTIL_PEAK="70,90,95"
    export SEL_UTIL_CYCLES="0"
    export SEL_THREADS="1"
    export SEL_CROSS="0"
    export SEL_REPS="5"
    export SEL_NO_ANCHORS="1"
    export SEL_INCLUDE_BARE="1"
    export SEL_FRAG_ONLY="1"
    export BENCH_ALLOW_UNSTABLE_CPU="${BENCH_ALLOW_UNSTABLE_CPU:-1}"
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

    local tmp_csv tmp_frag
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.sens.csv.XXXXXX")"
    tmp_frag="$(mktemp "$DATA/.${MACHINE}.sens.frag.csv.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_frag"' RETURN

    echo "   [1/2] mix=base,multi,kernel,huge-heavy orders=1-3 death=0,10,30,60"
    SEL_MIX="base,multi,kernel,huge-heavy" SEL_MULTI_ORDERS="1-3" SEL_DEATH="0,10,30,60" \
        SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep > "$tmp_csv"
    echo "   [2/2] mix=multi,kernel,huge-heavy orders=3-5 death=0,10,30,60"
    # Drop the header row so the second invocation concatenates cleanly.
    SEL_MIX="multi,kernel,huge-heavy" SEL_MULTI_ORDERS="3-5" SEL_DEATH="0,10,30,60" \
        SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep | tail -n +2 >> "$tmp_csv"

    project_frag "$tmp_csv" > "$tmp_frag"
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mv "$tmp_csv" "$sens_csv"
    mv "$tmp_frag" "$sens_frag"
    trap - RETURN
    echo "   $(($(wc -l < "$sens_csv") - 1)) full rows, $(($(wc -l < "$sens_frag") - 1)) frag rows  [machine: $MACHINE]"

    echo "== capture provenance -> $sens_meta =="
    # Record the two-invocation layout for provenance; the per-row death/order
    # values are self-described by the death_pct/multi_min_order/multi_max_order
    # CSV columns.
    export SEL_MIX="base,multi,kernel,huge-heavy | multi,kernel,huge-heavy"
    export SEL_MULTI_ORDERS="1-3 | 3-5"
    export SEL_DEATH="0,10,30,60"
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.sens.meta.XXXXXX")"
    python3 scripts/capture_meta.py \
        --name selection_frag_sens --env-prefix SEL_ --env-prefix BENCH_ --machine "$MACHINE" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$sens_meta"
}

case "${1:-all}" in
    bench) run_bench ;;
    plot) run_plot ;;
    sens) run_sens; run_plot ;;
    all)
        run_bench; run_plot
        echo "selection_frag artifacts written for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|bench|plot|sens]   (env: MACHINE, SEL_*)" >&2
        exit 2
        ;;
esac
