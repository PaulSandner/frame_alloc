#!/usr/bin/env bash
#
# selection_sweep follow-up: the fill plane.
#
# The broad sweep.sh holds fill ~constant (util_peak=99) and sweeps the full
# pool x threads x mix x cross decision grid. This run collapses every
# second-order axis (one thread count, kernel mix, one cross point) and instead
# sweeps a 2-D (pool x util_peak) plane at *fixed* occupancy (SEL_UTIL_CYCLES=0)
# across every backend x {bare, depot}. It isolates how each backend's tail /
# huge-page success / fragmentation degrades as the pool fills toward OOM — the
# regime a blended util=99 run hides.
#
# It reuses the selection_sweep bench and writes to its own data dir.
#
#   bench -> benches/data/selection_util/<machine>.csv
#   meta  -> benches/data/selection_util/<machine>.meta.json
#
# Pools are pinned to the committed (<= SLOW_POOL_CAP) range so every backend —
# including the intrusive freelist/list and in-header tlsf — runs at each cell.
# Analysis/plots are run separately (WIP).
#
# Before running:
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run:               ./scripts/selection_sweep/util_sweep.sh           (or: all)
# Re-derive meta:    ./scripts/selection_sweep/util_sweep.sh meta
# One step:          ./scripts/selection_sweep/util_sweep.sh bench|meta
# Override machine:  MACHINE=desktop ./scripts/selection_sweep/util_sweep.sh
# Override any axis: SEL_POOLS=16384,65536 ./scripts/selection_sweep/util_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA=benches/data/selection_util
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

# Targeted grid — every value overridable from the environment.
export SEL_POOLS="${SEL_POOLS:-16384,32768,65536}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-40,60,80,99}"
export SEL_UTIL_CYCLES="${SEL_UTIL_CYCLES:-0}"
export SEL_THREADS="${SEL_THREADS:-4}"
export SEL_MIX="${SEL_MIX:-kernel}"
export SEL_CROSS="${SEL_CROSS:-20}"

run_bench() {
    echo "== selection_sweep fill-plane -> $CSV =="
    echo "   pools=$SEL_POOLS util=$SEL_UTIL_PEAK cycles=$SEL_UTIL_CYCLES threads=$SEL_THREADS"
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
    local args=(--name selection_util --env-prefix SEL_ --machine "$MACHINE")
    [ -n "$floor" ] && args+=(--instant-floor-ns "$floor")
    python3 scripts/capture_meta.py "${args[@]}" > "$META"
}

case "${1:-all}" in
    bench) run_bench ;;
    meta) run_meta ;;
    all)
        run_bench; run_meta
        echo "selection_util artifacts written for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|bench|meta]   (env: MACHINE, SEL_*)" >&2
        exit 2
        ;;
esac
