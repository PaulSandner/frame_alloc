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
# Run all steps:     ./scripts/depot_sweep/sweep.sh            (or: all)
# Re-derive only:    ./scripts/depot_sweep/sweep.sh data       (meta + plot)
# One step:          ./scripts/depot_sweep/sweep.sh bench|meta|plot
# Override machine:  MACHINE=desktop ./scripts/depot_sweep/sweep.sh all
# Quick smoke:       DEP_PROFILE=smoke ./scripts/depot_sweep/sweep.sh bench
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
FLOOR=""

# Read a prior instant_floor_ns from an existing meta.json, so a standalone `meta`
# re-derive doesn't drop a floor a previous bench run already measured.
prior_floor() {
    [ -f "$1" ] || return 0
    python3 -c 'import json,sys
try:
    v=json.load(open(sys.argv[1])).get("measurement",{}).get("instant_floor_ns")
    print(v if v is not None else "")
except Exception:
    pass' "$1" 2>/dev/null || true
}

run_bench() {
    echo "== depot_sweep [${DEP_PROFILE:-default}] -> $CSV =="
    mkdir -p "$DATA"
    local log; log="$(mktemp)"
    DEP_FORMAT=csv cargo bench --features stats --bench depot_sweep > "$CSV" 2> >(tee "$log" >&2)
    FLOOR="$(grep -oP 'instant_floor_ns=\K[0-9]+' "$log" | head -1 || true)"
    rm -f "$log"
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]  floor=${FLOOR:-?}ns"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local floor="${FLOOR:-$(prior_floor "$META")}"
    local args=(--name depot_sweep --env-prefix DEP_ --machine "$MACHINE")
    [ -n "$floor" ] && args+=(--instant-floor-ns "$floor")
    python3 scripts/capture_meta.py "${args[@]}" > "$META"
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
