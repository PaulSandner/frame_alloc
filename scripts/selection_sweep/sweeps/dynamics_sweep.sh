#!/usr/bin/env bash
#
# selection_sweep - churn resilience (dynamic fill).
#
#   1. bench — run the sweep      -> benches/data/selection_dynamics/<machine>.c<N>.csv
#   2. meta  — capture provenance -> benches/data/selection_dynamics/<machine>.meta.json
#   3. plot  — render figures     -> figures/selection_dynamics/
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/selection_sweep/sweeps/dynamics_sweep.sh            (or: all)
# One step:          ./scripts/selection_sweep/sweeps/dynamics_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/selection_sweep/sweeps/dynamics_sweep.sh all
# Override any axis:  SEL_UTIL_CYCLES=0,16 ./scripts/selection_sweep/sweeps/dynamics_sweep.sh
#
# Honors every SEL_* knob (see benches/selection_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=selection_dynamics
PLOT_SCRIPT=dynamics_plot.py

export SEL_POOLS="${SEL_POOLS:-65536}"
export SEL_UTIL_CYCLES="${SEL_UTIL_CYCLES:-0,2,8,32}"
export SEL_UTIL_FLOOR="${SEL_UTIL_FLOOR:-30}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-90}"
export SEL_MIX="${SEL_MIX:-kernel}"
export SEL_CROSS="${SEL_CROSS:-20}"

source "$SCRIPT_DIR/_lib.sh"

# Custom bench: one CSV per util-cycle count (SEL_UTIL_CYCLES is a scalar to the
# benchmark), so this sweeps the cycle axis by re-invoking per value.
run_bench() {
    echo "== selection_sweep churn resilience -> $DATA/$MACHINE.c<N>.csv =="
    echo "   pool=$SEL_POOLS cycles=$SEL_UTIL_CYCLES floor=$SEL_UTIL_FLOOR peak=$SEL_UTIL_PEAK bare=$SEL_INCLUDE_BARE"
    mkdir -p "$DATA"
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST
    if [ -z "${SEL_THREADS:-}" ]; then
        SEL_THREADS="$(resolve_threads)"
        export SEL_THREADS
    fi
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    # Clean up any hidden temp files this run leaves behind on early exit.
    trap 'rm -f "$DATA/.${MACHINE}".csv.* "$DATA/.${MACHINE}".log.*' RETURN
    local cyc out log tmp_csv tmp_log n=0
    IFS=',' read -ra CYCS <<< "$SEL_UTIL_CYCLES"
    for cyc in "${CYCS[@]}"; do
        cyc="${cyc//[[:space:]]/}"
        out="$DATA/$MACHINE.c${cyc}.csv"
        log="$DATA/$MACHINE.c${cyc}.log"
        echo "-- cycles=$cyc -> $out"
        tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
        tmp_log="$(mktemp "$DATA/.${MACHINE}.log.XXXXXX")"
        # Scalar override per run: the benchmark reads SEL_UTIL_CYCLES as a single usize.
        SEL_UTIL_CYCLES="$cyc" SEL_FORMAT=csv cargo bench --bench selection_sweep \
            > "$tmp_csv" 2> >(tee "$tmp_log" >&2)
        [ -z "$FLOOR" ] && FLOOR="$(grep -oP 'instant_floor_ns=\K[0-9]+' "$tmp_log" | head -1 || true)"
        mv "$tmp_csv" "$out"
        mv "$tmp_log" "$log"
        n=$((n + 1))
    done
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    trap - RETURN
    echo "   wrote $n per-cycle CSVs  [machine: $MACHINE]  floor=${FLOOR:-?}ns"
    run_meta
}

sel_dispatch "${1:-all}"
