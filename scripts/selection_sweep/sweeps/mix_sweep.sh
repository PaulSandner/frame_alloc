#!/usr/bin/env bash
#
# selection_sweep - size-mix attribution.
#
#   1. bench — run the sweep      -> benches/data/selection_mix/<machine>.csv
#   2. meta  — capture provenance -> benches/data/selection_mix/<machine>.meta.json
#   3. plot  — (no plotter yet)
#
# Isolates the size-mix axis (base / kernel / huge) at a single committed pool
# and fixed cross-CPU point, sampled at three contention regimes (1 thread / a
# quarter of the CPUs / all CPUs — on Zen4 the middle point is one CCD). `base`
# is 100% order-0 requests — llfree's optimized path — while `kernel`/`huge`
# add the order-1..3 and order-9 requests it is weakest at, so this attributes
# the bare gap to the request mix. bare is included and anchors are on.
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/selection_sweep/sweeps/mix_sweep.sh            (or: all)
# One step:          ./scripts/selection_sweep/sweeps/mix_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/selection_sweep/sweeps/mix_sweep.sh all
# Override any axis:  SEL_MIX=base,kernel ./scripts/selection_sweep/sweeps/mix_sweep.sh
#
# Honors every SEL_* knob (see benches/selection_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

HERE=scripts/selection_sweep
DATA=benches/data/selection_mix
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"
LOG="$DATA/$MACHINE.log"
FLOOR=""

export SEL_REPS="${SEL_REPS:-7}"
export SEL_POOLS="${SEL_POOLS:-65536}"
export SEL_MIX="${SEL_MIX:-base,kernel,huge}"
export SEL_CROSS="${SEL_CROSS:-20}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-70}"
export SEL_UTIL_CYCLES="${SEL_UTIL_CYCLES:-0}"
export SEL_UTIL_FLOOR="${SEL_UTIL_FLOOR:-50}"
export SEL_OPS_PER_FRAME="${SEL_OPS_PER_FRAME:-2}"
export SEL_MAX_OPS="${SEL_MAX_OPS:-4000000}"
export SEL_DEATH="${SEL_DEATH:-30}"
export SEL_RAM_CAP="${SEL_RAM_CAP:-1048576}"
export SEL_INCLUDE_BARE="${SEL_INCLUDE_BARE:-1}"
export BENCH_MIN_RUNTIME_MS="${BENCH_MIN_RUNTIME_MS:-500}"
export BENCH_LATENCY_SAMPLES="${BENCH_LATENCY_SAMPLES:-10000}"
export BENCH_CELL_BUDGET_S="${BENCH_CELL_BUDGET_S:-90}"
export BENCH_IMPRACTICAL_SKIP="${BENCH_IMPRACTICAL_SKIP:-0}"
export BENCH_ORDER_SEED="${BENCH_ORDER_SEED:-2974628459203128626}"

run_bench() {
    echo "== selection_sweep size-mix attribution -> $CSV =="
    echo "   pool=$SEL_POOLS mix=$SEL_MIX cross=$SEL_CROSS util=$SEL_UTIL_PEAK bare=$SEL_INCLUDE_BARE"
    mkdir -p "$DATA"
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST
    if [ -z "${SEL_THREADS:-}" ]; then
        # Three contention regimes: uncontended, a quarter of the CPUs (one CCD
        # on Zen4), the full machine.
        SEL_THREADS="$(python3 -c 'import os
n=len(os.environ["BENCH_CPU_LIST"].split(","))
print(",".join(str(t) for t in sorted({1, max(2, n // 4), n} if n > 1 else {1})))')"
        export SEL_THREADS
    fi
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local tmp_csv tmp_log
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    tmp_log="$(mktemp "$DATA/.${MACHINE}.log.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_log"' RETURN
    SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep \
        > "$tmp_csv" 2> >(tee "$tmp_log" >&2)
    FLOOR="$(grep -oP 'instant_floor_ns=\K[0-9]+' "$tmp_log" | head -1 || true)"
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mv "$tmp_csv" "$CSV"
    mv "$tmp_log" "$LOG"
    trap - RETURN
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]  floor=${FLOOR:-?}ns"
    run_meta
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local args=(--name selection_mix --env-prefix SEL_ --env-prefix BENCH_ --machine "$MACHINE")
    [ -n "$FLOOR" ] && args+=(--instant-floor-ns "$FLOOR")
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py "${args[@]}" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
}

run_plot() {
    echo "no mix plotter yet — data in $DATA (see $HERE/plots/ for the other axes)" >&2
}

case "${1:-all}" in
    bench) run_bench ;;
    plot) run_plot ;;
    all)
        run_bench; run_plot
        echo "selection_mix artifacts written for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|bench|plot]   (env: MACHINE, SEL_*, BENCH_MAX_THREADS)" >&2
        exit 2
        ;;
esac
