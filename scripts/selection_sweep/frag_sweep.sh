#!/usr/bin/env bash
#
# Expected-fragmentation run (a focused selection_sweep invocation).
#
# selection_sweep already snapshots the fragmentation columns, but its default grid
# is shaped for *latency*: it pays quantile-stable op counts, 5 reps, and the
# thread x cross-CPU axes. Fragmentation is a single quiescent snapshot and needs
# none of that. This run therefore:
#   * drops the thread axis (SEL_THREADS=1) and cross-CPU (SEL_CROSS=0) — a shared
#     buddy's fragmentation is thread-independent; wrapper sequestration vs.
#     concurrency is depot_sweep's job;
#   * cuts reps and op count for a lightweight pass (it needs steady state, not
#     tail-latency stability);
#   * holds a *fixed* occupancy per run (SEL_UTIL_CYCLES=0) and sweeps SEL_UTIL_PEAK,
#     so the output traces fragmentation as a function of fill — the curve the broad
#     sweep's triangle-wave default does not produce;
#   * sweeps the size-mix (base/kernel/huge), the other axis that drives frag;
#   * skips the external anchors (SEL_NO_ANCHORS=1) — they carry no frag columns.
#
# It reuses the selection_sweep bench and writes to its own data dir:
#   bench -> benches/data/selection_frag/<machine>.csv        (full selection CSV)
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
# Run:               ./scripts/selection_sweep/frag_sweep.sh           (or: all)
# Re-derive only:    ./scripts/selection_sweep/frag_sweep.sh data      (meta + plot)
# One step:          ./scripts/selection_sweep/frag_sweep.sh bench|meta|plot
# Override machine:  MACHINE=desktop ./scripts/selection_sweep/frag_sweep.sh
# Override any axis: SEL_MIX=kernel SEL_UTIL_PEAK=80,99 ./scripts/selection_sweep/frag_sweep.sh
# Quick smoke:       SEL_OPS=2000 SEL_REPS=1 SEL_POOLS=65536 SEL_UTIL_PEAK=80,99 \
#                      SEL_MIX=kernel ./scripts/selection_sweep/frag_sweep.sh bench
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/selection_sweep
DATA=benches/data/selection_frag
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
FRAG="$DATA/$MACHINE.frag.csv"
META="$DATA/$MACHINE.meta.json"

# Frag-focused grid — every value overridable from the environment. util_cycles=0
# holds each run at a fixed occupancy, so SEL_UTIL_PEAK becomes the fill axis.
export SEL_POOLS="${SEL_POOLS:-16384,65536}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-50,70,80,90,95,99}"
export SEL_UTIL_CYCLES="${SEL_UTIL_CYCLES:-0}"
export SEL_MIX="${SEL_MIX:-base,kernel,huge}"
export SEL_THREADS="${SEL_THREADS:-1}"
export SEL_CROSS="${SEL_CROSS:-0}"
export SEL_REPS="${SEL_REPS:-3}"
export SEL_OPS_PER_FRAME="${SEL_OPS_PER_FRAME:-3}"
export SEL_MAX_OPS="${SEL_MAX_OPS:-500000}"
export SEL_NO_ANCHORS="${SEL_NO_ANCHORS:-1}"

# Project the full selection CSV to a frag-only, one-row-per-candidate table.
project_frag() {
    awk -F, '
    NR==1 {
        for (i = 1; i <= NF; i++) idx[$i] = i
        n = split("alloc,wrapper,pool_frames,threads,mix,util_peak_pct,peak_fill_pct,int_frag_bytes,int_frag_ratio,ext_frag_ratio,frag_index,hp_success_pct,seq_frames", cols, ",")
        for (j = 1; j <= n; j++) printf "%s%s", cols[j], (j < n ? "," : "\n")
        next
    }
    $idx["class"] == "base alloc" {
        for (j = 1; j <= n; j++) printf "%s%s", $idx[cols[j]], (j < n ? "," : "\n")
    }' "$1"
}

run_bench() {
    echo "== selection_sweep fragmentation run -> $CSV =="
    echo "   pools=$SEL_POOLS util=$SEL_UTIL_PEAK cycles=$SEL_UTIL_CYCLES mix=$SEL_MIX threads=$SEL_THREADS reps=$SEL_REPS"
    mkdir -p "$DATA"
    SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep > "$CSV"
    project_frag "$CSV" > "$FRAG"
    echo "   $(($(wc -l < "$CSV") - 1)) full rows, $(($(wc -l < "$FRAG") - 1)) frag rows  [machine: $MACHINE]"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    python3 scripts/capture_meta.py \
        --name selection_frag --env-prefix SEL_ --machine "$MACHINE" > "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/selection_frag/ =="
    python3 "$HERE/frag_plot.py" "$DATA" figures/selection_frag/
}

case "${1:-all}" in
    bench) run_bench ;;
    meta) run_meta ;;
    plot) run_plot ;;
    data) run_meta; run_plot ;;
    all)
        run_bench; run_meta; run_plot
        echo "selection_frag artifacts written for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|data|bench|meta|plot]   (env: MACHINE, SEL_*)" >&2
        exit 2
        ;;
esac
