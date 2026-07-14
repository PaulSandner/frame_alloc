#!/usr/bin/env bash
#
# Focused stochastic fragmentation sweep for the regioned wrapper.
#
# This is intentionally narrower than measure.sh: it keeps only the summary
# backend, enables regioned summary and regioned summary+depot, and probes the
# large request shapes where region boundaries can affect retained capacity.
#
#   bench -> benches/data/fragmentation_sweep_regioned/<machine>.csv
#   meta  -> benches/data/fragmentation_sweep_regioned/<machine>.meta.json
#   plot  -> figures/fragmentation_sweep_regioned/
#
# Run all steps:     ./scripts/fragmentation_sweep/regioned.sh
# One step:          ./scripts/fragmentation_sweep/regioned.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/fragmentation_sweep/regioned.sh all
#
# Honors FRAG_SWEEP_* and BENCH_* overrides.
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/fragmentation_sweep
DATA=benches/data/fragmentation_sweep_regioned
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"
LOG="$DATA/$MACHINE.log"

export FRAG_SWEEP_POOLS="${FRAG_SWEEP_POOLS:-32768,65536,262144}"
export FRAG_SWEEP_UTIL_PEAK="${FRAG_SWEEP_UTIL_PEAK:-70,90,95}"
export FRAG_SWEEP_MIX="${FRAG_SWEEP_MIX:-kernel,huge-heavy}"
export FRAG_SWEEP_REPS="${FRAG_SWEEP_REPS:-7}"
export FRAG_SWEEP_OPS_PER_FRAME="${FRAG_SWEEP_OPS_PER_FRAME:-3}"
export FRAG_SWEEP_MAX_OPS="${FRAG_SWEEP_MAX_OPS:-3145728}"
export FRAG_SWEEP_DEATH="${FRAG_SWEEP_DEATH:-30}"
export FRAG_SWEEP_MULTI_ORDERS="${FRAG_SWEEP_MULTI_ORDERS:-1-3}"
export FRAG_SWEEP_REQUESTS="${FRAG_SWEEP_REQUESTS:-256,huge}"
export FRAG_SWEEP_ALLOCS="${FRAG_SWEEP_ALLOCS:-summary}"
export FRAG_SWEEP_INCLUDE_DEPOT="${FRAG_SWEEP_INCLUDE_DEPOT:-1}"
export FRAG_SWEEP_INCLUDE_REGIONED="${FRAG_SWEEP_INCLUDE_REGIONED:-1}"
export FRAG_SWEEP_REGIONS="${FRAG_SWEEP_REGIONS:-1,2,4,8}"
export FRAG_SWEEP_LAYOUT="${FRAG_SWEEP_LAYOUT:-equal,asym}"

run_bench() {
    echo "== regioned fragmentation_sweep -> $CSV =="
    mkdir -p "$DATA"
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local tmp_csv tmp_log
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    tmp_log="$(mktemp "$DATA/.${MACHINE}.log.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_log"' RETURN
    FRAG_SWEEP_FORMAT=csv cargo bench --features stats --bench fragmentation_sweep \
        > "$tmp_csv" 2> >(tee "$tmp_log" >&2)
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mv "$tmp_csv" "$CSV"
    mv "$tmp_log" "$LOG"
    trap - RETURN
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py \
        --name fragmentation_sweep_regioned \
        --env-prefix FRAG_SWEEP_ \
        --env-prefix BENCH_ \
        --machine "$MACHINE" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/fragmentation_sweep_regioned/ =="
    python3 "$HERE/regioned_plot.py" "$DATA" figures/fragmentation_sweep_regioned/
}

case "${1:-all}" in
    bench) run_bench; run_meta;;
    plot) run_plot ;;
    all)
        run_bench; run_meta; run_plot
        echo "regioned fragmentation_sweep artifacts refreshed for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|bench|meta|plot]   (env: MACHINE, FRAG_SWEEP_*, BENCH_*)" >&2
        exit 2
        ;;
esac
