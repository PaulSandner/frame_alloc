#!/usr/bin/env bash
#
# Pipeline for the fragmentation study (packing efficiency).
#
#   1. bench — run the scenarios  -> benches/data/fragmentation/<machine>.csv
#   2. meta  — capture provenance -> benches/data/fragmentation/<machine>.meta.json
#   3. plot  — render figures     -> figures/fragmentation/
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them. The
# scenarios are deterministic, so cross-machine rows should agree — the meta
# sidecar is kept anyway to pin git/toolchain/CPU provenance (no timing floor:
# this bench is non-timed, unlike depot_sweep/selection_sweep).
#
# Run all steps:     ./scripts/fragmentation/measure.sh          (or: all)
# Re-derive only:    ./scripts/fragmentation/measure.sh data     (meta + plot)
# One step:          ./scripts/fragmentation/measure.sh bench|meta|plot
# Override machine:  MACHINE=desktop ./scripts/fragmentation/measure.sh all
# Quick smoke:       FRAG_PROFILE=smoke ./scripts/fragmentation/measure.sh bench
#
# Honors every FRAG_* knob (see benches/fragmentation.rs): FRAG_POOLS,
# FRAG_PACK, FRAG_FILL.
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/fragmentation
DATA=benches/data/fragmentation
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"

# `smoke` shrinks the default pool for a fast correctness pass; an explicit
# FRAG_POOLS in the environment still wins.
if [ "${FRAG_PROFILE:-}" = "smoke" ]; then
    export FRAG_POOLS="${FRAG_POOLS:-1024}"
fi

run_bench() {
    echo "== fragmentation [${FRAG_PROFILE:-default}] -> $CSV =="
    mkdir -p "$DATA"
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local tmp_csv
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    trap 'rm -f "$tmp_csv"' RETURN
    FRAG_FORMAT=csv cargo bench --features stats --bench fragmentation > "$tmp_csv"
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mv "$tmp_csv" "$CSV"
    trap - RETURN
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py \
        --name fragmentation --env-prefix FRAG_ --machine "$MACHINE" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/fragmentation/ =="
    python3 "$HERE/plot.py" "$DATA" figures/fragmentation/
}

case "${1:-all}" in
    bench) run_bench ;;
    meta) run_meta ;;
    plot) run_plot ;;
    data) run_meta; run_plot ;;
    all)
        run_bench; run_meta; run_plot
        echo "fragmentation artifacts refreshed for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|data|bench|meta|plot]   (env: MACHINE, FRAG_*)" >&2
        exit 2
        ;;
esac
