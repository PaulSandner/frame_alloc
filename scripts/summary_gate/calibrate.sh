#!/usr/bin/env bash
#
# Gate calibration pipeline for the SummaryBuddyAllocator scan gates.
#
# Orchestrates the four steps behind benches/data/summary_gate/ and the
# figures.
#
#   1. bench  — run the criterion sweep (writes target/criterion/**)
#   2. csv    — flatten target/criterion -> benches/data/summary_gate/<machine>.csv
#   3. meta   — capture provenance       -> benches/data/summary_gate/<machine>.meta.json
#   4. plot   — render figures           -> figures/summary_gate/
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running:
# echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
# echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/summary_gate/calibrate.sh            (or: all)
# Re-derive only:    ./scripts/summary_gate/calibrate.sh data       (csv + meta + plot)
# One step:          ./scripts/summary_gate/calibrate.sh bench|csv|meta|plot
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
    echo "== criterion sweep (cargo bench --bench summary_gate) =="
    local log; log="$(mktemp)"
    cargo bench --bench summary_gate 2> >(tee "$log" >&2)
    FLOOR="$(grep -oP 'instant_floor_ns=\K[0-9]+' "$log" | head -1 || true)"
    rm -f "$log"
    echo "   floor=${FLOOR:-?}ns  [machine: $MACHINE]"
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
    local floor="${FLOOR:-$(prior_floor "$META")}"
    local args=(--name summary_gate --machine "$MACHINE")
    [ -n "$floor" ] && args+=(--instant-floor-ns "$floor")
    python3 scripts/capture_meta.py "${args[@]}" > "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/summary_gate/ =="
    python3 "$HERE/plot.py" "$DATA" figures/summary_gate/
}

case "${1:-all}" in
    bench) run_bench ;;
    csv) run_csv ;;
    meta) run_meta ;;
    plot) run_plot ;;
    data) run_csv; run_meta; run_plot ;;
    all)
        run_bench; run_csv; run_meta; run_plot
        echo "Calibration artifacts refreshed for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|data|bench|csv|meta|plot]   (env: MACHINE, BENCH_MAX_THREADS)" >&2
        exit 2
        ;;
esac
