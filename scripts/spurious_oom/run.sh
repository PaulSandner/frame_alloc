#!/usr/bin/env bash
#
# Spurious-OOM retry characterization pipeline.
#
# The measurement itself lives in src/tests/spurious_oom.rs because it needs the
# test-only single-shot allocation hooks.
#
#   1. bench  — run the ignored cargo-test sweep
#              -> benches/data/spurious_oom/<machine>.csv
#              -> benches/data/spurious_oom/<machine>.log
#              -> benches/data/spurious_oom/<machine>.meta.json
#   2. plot   — render figures -> figures/spurious_oom/
#
# Run all steps:     ./scripts/spurious_oom/run.sh            (or: all)
# One step:          ./scripts/spurious_oom/run.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/spurious_oom/run.sh all
#
# Env knobs passed to the Rust test:
#   OOM_THREADS  comma-separated thread counts (default: 1,2,4,... plus 24 if available)
#   OOM_SLACKS   comma-separated slack frames above the thread count (default: 2,4,8)
#   OOM_REPS     repetitions per cell (default: 50)
#   OOM_ITER     allocation attempts per worker thread (default: 10000)
#   OOM_RETRIES  comma-separated retry counts (default: 0,1,2,3,4,6,8,16)
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/spurious_oom
DATA=benches/data/spurious_oom
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"
LOG="$DATA/$MACHINE.log"

default_threads() {
    python3 -c 'import os
cpus=[c for c in os.environ["BENCH_CPU_LIST"].split(",") if c]
n=len(cpus)
vals=[]
x=1
while x <= n:
    vals.append(x)
    x *= 2
if n >= 24:
    vals.append(24)
if n and n not in vals:
    vals.append(n)
print(",".join(map(str, sorted(set(vals)))))'
}

run_bench() {
    echo "== spurious OOM retry sweep -> $CSV =="
    mkdir -p "$DATA"
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST

    export OOM_MACHINE="${OOM_MACHINE:-$MACHINE}"
    export OOM_THREADS="${OOM_THREADS:-$(default_threads)}"
    export OOM_SLACKS="${OOM_SLACKS:-${OOM_SLACK:-2,4,8}}"
    export OOM_REPS="${OOM_REPS:-50}"
    export OOM_ITER="${OOM_ITER:-10000}"
    export OOM_RETRIES="${OOM_RETRIES:-0,1,2,3,4,6,8,16,24,32}"
    export OOM_FORMAT=csv

    local tmp_csv tmp_log
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    tmp_log="$(mktemp "$DATA/.${MACHINE}.log.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_log"' RETURN

    export OOM_OUT="$tmp_csv"
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "   threads=$OOM_THREADS slack=$OOM_SLACKS reps=$OOM_REPS iter=$OOM_ITER retries=$OOM_RETRIES"
    cargo test --release spurious_oom_retry_sweep -- --ignored --nocapture \
        > >(tee -a "$tmp_log") 2> >(tee -a "$tmp_log" >&2)
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

    mv "$tmp_csv" "$CSV"
    mv "$tmp_log" "$LOG"
    export OOM_OUT="$CSV"
    trap - RETURN
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]"
    run_meta
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py \
        --name spurious_oom \
        --machine "$MACHINE" \
        --profile "release (cargo test --release)" \
        --env-prefix OOM_ \
        --env-prefix BENCH_ \
        > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/spurious_oom/ =="
    python3 "$HERE/plot.py" "$DATA" figures/spurious_oom/
}

case "${1:-all}" in
    bench) run_bench ;;
    plot) run_plot ;;
    all)
        run_bench; run_plot
        echo "Spurious-OOM artifacts refreshed for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|bench|plot]   (env: MACHINE, OOM_*, BENCH_MAX_THREADS)" >&2
        exit 2
        ;;
esac
