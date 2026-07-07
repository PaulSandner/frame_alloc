#!/usr/bin/env bash
#
# Gate calibration pipeline for the SummaryBuddyAllocator scan gates.
#
# Orchestrates the steps behind benches/data/summary_gate/ and the
# figures.
#
#   1. bench  — run the criterion sweep (writes target/criterion/**), then
#              capture provenance -> benches/data/summary_gate/<machine>.meta.json
#   2. csv    — flatten target/criterion -> benches/data/summary_gate/<machine>.csv
#   3. plot   — render figures           -> figures/summary_gate/
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running:
# echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
# echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/summary_gate/calibrate.sh            (or: all)
# Re-derive only:    ./scripts/summary_gate/calibrate.sh data       (csv + plot)
# One step:          ./scripts/summary_gate/calibrate.sh bench|csv|plot
# Override machine:  MACHINE=desktop ./scripts/summary_gate/calibrate.sh all
# Honors BENCH_MAX_THREADS for the contention sweep.
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/summary_gate
DATA=benches/data/summary_gate
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"
FLOOR=""

run_bench() {
    echo "== criterion sweep (cargo bench --bench summary_gate) =="
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local log; log="$(mktemp)"
    cargo bench --bench summary_gate 2> >(tee "$log" >&2)
    FLOOR="$(grep -oP 'instant_floor_ns=\K[0-9]+' "$log" | head -1 || true)"
    rm -f "$log"
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "   floor=${FLOOR:-?}ns  [machine: $MACHINE]"
    run_meta
}

run_csv() {
    echo "== flatten target/criterion -> $CSV =="
    mkdir -p "$DATA"
    python3 "$HERE/to_csv.py" --machine "$MACHINE" > "$CSV"
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local args=(--name summary_gate --env-prefix BENCH_ --machine "$MACHINE")
    [ -n "$FLOOR" ] && args+=(--instant-floor-ns "$FLOOR")
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py "${args[@]}" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/summary_gate/ =="
    python3 "$HERE/plot.py" "$DATA" figures/summary_gate/
}

case "${1:-all}" in
    bench) run_bench ;;
    csv) run_csv ;;
    plot) run_plot ;;
    data) run_csv; run_plot ;;
    all)
        run_bench; run_csv; run_plot
        echo "Calibration artifacts refreshed for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|data|bench|csv|plot]   (env: MACHINE, BENCH_MAX_THREADS)" >&2
        exit 2
        ;;
esac
