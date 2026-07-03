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
LOG="$DATA/$MACHINE.log"
FLOOR=""

export DEP_PROFILE="${DEP_PROFILE:-default}"
if [ "$DEP_PROFILE" = smoke ]; then
    export DEP_REPS="${DEP_REPS:-1}"
    export DEP_POOLS="${DEP_POOLS:-65536}"
    export DEP_CAPS="${DEP_CAPS:-64}"
    export DEP_DCAPS="${DEP_DCAPS:-512,8192}"
    export DEP_HANDOFF="${DEP_HANDOFF:-50,100}"
    export DEP_SYM="${DEP_SYM:-20}"
    export DEP_BACKENDS="${DEP_BACKENDS:-summary}"
else
    export DEP_REPS="${DEP_REPS:-7}"
    export DEP_POOLS="${DEP_POOLS:-16384,65536,262144}"
    if [ "$DEP_PROFILE" = full ]; then
        export DEP_CAPS="${DEP_CAPS:-32,64,128,256}"
        export DEP_HANDOFF="${DEP_HANDOFF:-25,50,100}"
        export DEP_SYM="${DEP_SYM:-0,20,50}"
        export DEP_BACKENDS="${DEP_BACKENDS:-summary,freelist,bitmap}"
    else
        export DEP_CAPS="${DEP_CAPS:-64,128,256}"
        export DEP_HANDOFF="${DEP_HANDOFF:-50}"
        export DEP_SYM="${DEP_SYM:-20}"
        export DEP_BACKENDS="${DEP_BACKENDS:-summary}"
    fi
    export DEP_DCAPS="${DEP_DCAPS:-512,2048,8192}"
fi
export DEP_MIX="${DEP_MIX:-kernel,huge}"
export DEP_FLOWS="${DEP_FLOWS:-directional,symmetric}"
export DEP_UTIL_PEAK="${DEP_UTIL_PEAK:-90}"
export DEP_UTIL_CYCLES="${DEP_UTIL_CYCLES:-0}"
export DEP_LATENCY_MAX_OPS="${DEP_LATENCY_MAX_OPS:-20000000}"
export DEP_OPS_PER_FRAME="${DEP_OPS_PER_FRAME:-2}"
export DEP_MAX_OPS="${DEP_MAX_OPS:-4000000}"
export DEP_DEATH="${DEP_DEATH:-30}"
export DEP_RAM_CAP="${DEP_RAM_CAP:-1048576}"
export DEP_UTIL_FLOOR="${DEP_UTIL_FLOOR:-50}"
export BENCH_MIN_RUNTIME_MS="${BENCH_MIN_RUNTIME_MS:-500}"
export BENCH_LATENCY_SAMPLES="${BENCH_LATENCY_SAMPLES:-10000}"
export BENCH_CELL_BUDGET_S="${BENCH_CELL_BUDGET_S:-90}"
export BENCH_IMPRACTICAL_SKIP="${BENCH_IMPRACTICAL_SKIP:-0}"
export BENCH_ORDER_SEED="${BENCH_ORDER_SEED:-2974628459203128626}"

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
    echo "== depot_sweep [$DEP_PROFILE] -> $CSV =="
    mkdir -p "$DATA"
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST
    if [ -z "${DEP_THREADS:-}" ]; then
        if [ "$DEP_PROFILE" = smoke ]; then
            DEP_THREADS="1,4"
        else
            DEP_THREADS="$(python3 -c 'import os
n=len(os.environ["BENCH_CPU_LIST"].split(",")); v=[]; x=1
while x <= n: v.append(str(x)); x *= 2
print(",".join(v))')"
        fi
        export DEP_THREADS
    fi
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local tmp_csv tmp_log
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    tmp_log="$(mktemp "$DATA/.${MACHINE}.log.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_log"' RETURN
    DEP_FORMAT=csv cargo bench --features stats --bench depot_sweep \
        > "$tmp_csv" 2> >(tee "$tmp_log" >&2)
    python3 scripts/validate_sweep_csv.py "$tmp_csv"
    FLOOR="$(grep -oP 'instant_floor_ns=\K[0-9]+' "$tmp_log" | head -1 || true)"
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mv "$tmp_csv" "$CSV"
    mv "$tmp_log" "$LOG"
    trap - RETURN
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]  floor=${FLOOR:-?}ns"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local floor="${FLOOR:-$(prior_floor "$META")}"
    local args=(--name depot_sweep --env-prefix DEP_ --env-prefix BENCH_ --machine "$MACHINE")
    [ -n "$floor" ] && args+=(--instant-floor-ns "$floor")
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py "${args[@]}" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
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
