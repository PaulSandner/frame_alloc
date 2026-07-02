#!/usr/bin/env bash
#
# Depot_sweep follow-up.
#
# The sweep.sh holds fill ~constant (util_peak=99) and only varies pool. This
# run collapses every second-order axis (one cap/dcap, kernel, directional,
# handoff=50) and instead sweeps a 2-D (pool x util_peak) plane across all three
# backends. Analysis then checks which x-axis (pool / fill% / free-frames)
# collapses the curves.
#
# It reuses depot_sweep and writes to its own data dir.
#
#   bench -> benches/data/depot_util/<machine>.csv
#   meta  -> benches/data/depot_util/<machine>.meta.json
#   plot  -> figures/depot_util/  (the crossover-disentangling figures)
#
# Before running:
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run:               ./scripts/depot_sweep/util_sweep.sh           (or: all)
# Re-derive only:    ./scripts/depot_sweep/util_sweep.sh data       (meta + plot)
# One step:          ./scripts/depot_sweep/util_sweep.sh bench|meta|plot
# Override machine:  MACHINE=desktop ./scripts/depot_sweep/util_sweep.sh
# Override any axis: DEP_POOLS=16384,65536 ./scripts/depot_sweep/util_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/depot_sweep
DATA=benches/data/depot_util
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
export DEP_BACKENDS="${DEP_BACKENDS:-summary,freelist,bitmap}"
export DEP_POOLS="${DEP_POOLS:-16384,32768,65536,131072,262144}"
export DEP_UTIL_PEAK="${DEP_UTIL_PEAK:-40,60,80,99}"
export DEP_CAPS="${DEP_CAPS:-128}"
export DEP_DCAPS="${DEP_DCAPS:-2048}"
export DEP_MIX="${DEP_MIX:-kernel}"
export DEP_FLOWS="${DEP_FLOWS:-directional}"
export DEP_HANDOFF="${DEP_HANDOFF:-50}"
export DEP_UTIL_CYCLES="${DEP_UTIL_CYCLES:-0}"

run_bench() {
    echo "== depot_sweep util-sweep -> $CSV =="
    echo "   backends=$DEP_BACKENDS pools=$DEP_POOLS util=$DEP_UTIL_PEAK"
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
    local args=(--name depot_util --env-prefix DEP_ --machine "$MACHINE")
    [ -n "$floor" ] && args+=(--instant-floor-ns "$floor")
    python3 scripts/capture_meta.py "${args[@]}" > "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/depot_util/ =="
    python3 "$HERE/util_plot.py" "$DATA" figures/depot_util/
}

case "${1:-all}" in
    bench) run_bench ;;
    meta) run_meta ;;
    plot) run_plot ;;
    data) run_meta; run_plot ;;
    all)
        run_bench; run_meta; run_plot
        echo "depot_util artifacts written for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|data|bench|meta|plot]   (env: MACHINE, DEP_*)" >&2
        exit 2
        ;;
esac
