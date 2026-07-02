#!/usr/bin/env bash
#
# Pipeline for the selection_sweep benchmark:
#
#   1. bench — run the sweep      -> benches/data/selection_sweep/<machine>.csv
#   2. meta  — capture provenance -> benches/data/selection_sweep/<machine>.meta.json
#
# This is the primary decision grid: pool x threads x size-mix x cross-CPU over
# every backend x {bare, depot}, with fill held constant (util_peak=99). The
# focused fill follow-up that instead sweeps a (pool x util_peak) plane lives in
# util_sweep.sh.
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first.
#
# Before running:
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/selection_sweep/sweep.sh            (or: all)
# Re-derive meta:    ./scripts/selection_sweep/sweep.sh meta
# One step:          ./scripts/selection_sweep/sweep.sh bench|meta
# Override machine:  MACHINE=desktop ./scripts/selection_sweep/sweep.sh all
# Quick smoke:       SEL_OPS=2000 SEL_REPS=1 SEL_POOLS=4096,65536 SEL_THREADS=1,4 \
#                      ./scripts/selection_sweep/sweep.sh bench
#
# Honors every SEL_* knob (see benches/selection_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA=benches/data/selection_sweep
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
    echo "== selection_sweep -> $CSV =="
    mkdir -p "$DATA"
    local log; log="$(mktemp)"
    SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep > "$CSV" 2> >(tee "$log" >&2)
    FLOOR="$(grep -oP 'instant_floor_ns=\K[0-9]+' "$log" | head -1 || true)"
    rm -f "$log"
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]  floor=${FLOOR:-?}ns"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local floor="${FLOOR:-$(prior_floor "$META")}"
    local args=(--name selection_sweep --env-prefix SEL_ --machine "$MACHINE")
    [ -n "$floor" ] && args+=(--instant-floor-ns "$floor")
    python3 scripts/capture_meta.py "${args[@]}" > "$META"
}

case "${1:-all}" in
    bench) run_bench ;;
    meta) run_meta ;;
    all)
        run_bench; run_meta
        echo "selection_sweep artifacts refreshed for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|bench|meta]   (env: MACHINE, SEL_*, BENCH_MAX_THREADS)" >&2
        exit 2
        ;;
esac
