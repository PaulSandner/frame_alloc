#!/usr/bin/env bash
#
# Pipeline for the depot_sweep front-end-tier study.
#
#   1. bench — run the sweep      -> benches/data/depot_sweep/<machine>.csv
#   2. meta  — capture provenance -> benches/data/depot_sweep/<machine>.meta.json
#   3. plot  — render figures     -> figures/depot_sweep/
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/depot_sweep/calibrate.sh            (or: all)
# Re-derive only:    ./scripts/depot_sweep/calibrate.sh data       (meta + plot)
# One step:          ./scripts/depot_sweep/calibrate.sh bench|meta|plot
# Override machine:  MACHINE=desktop ./scripts/depot_sweep/calibrate.sh all
# Quick smoke:       DEP_PROFILE=smoke ./scripts/depot_sweep/calibrate.sh bench
#
# Honors every DEP_* knob (see benches/depot_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/depot_sweep
DATA=benches/data/depot_sweep
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"

run_bench() {
    echo "== depot_sweep [${DEP_PROFILE:-default}] -> $CSV =="
    mkdir -p "$DATA"
    DEP_FORMAT=csv cargo bench --features stats --bench depot_sweep > "$CSV"
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    python3 scripts/capture_meta.py --name depot_sweep --env-prefix DEP_ --machine "$MACHINE" > "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/depot_sweep/ =="
    python3 "$HERE/plot.py" "$DATA" figures/depot_sweep/
}

case "${1:-all}" in
    bench) run_bench ;;
    meta) run_meta ;;
    plot) run_plot ;;
    data) run_meta; run_plot ;;
    all)
        run_bench; run_meta; run_plot
        echo "depot_sweep artifacts refreshed for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|data|bench|meta|plot]   (env: MACHINE, DEP_*, BENCH_MAX_THREADS)" >&2
        exit 2
        ;;
esac
