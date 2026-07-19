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
# Grid tiers (same pattern as measure.sh, drawn differently). The 1 Mi-frame
# pool was ~74% of runtime (3.1M ops/pass vs ~1.1M for the three smaller pools
# together) at 16 candidates per cell. Here pool size is not only a scale
# check: per-region capacity (pool/R) is the mechanism variable behind the
# regioned+depot huge-success collapse. The collapse cells are small-pool x
# high-R x high-fill - all in the cheap pools, kept on the full grid (with 99%
# fill added: the deepest collapse point, nearly free at these pool sizes).
# The 1 Mi pool is the *recovered* end of the boundary and runs as a reduced
# scale tier (kernel mix, high fills). Net ~2x faster than the old grid while
# gaining the 99%-fill collapse cells. FRAG_SWEEP_SCALE_POOLS="" skips tier 2.
# Budget lever (not applied): FRAG_SWEEP_REPS=5 ~ -29% (medians and rankings
# are insensitive; min..max bands at high fill read as lower bounds).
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
export FRAG_SWEEP_UTIL_PEAK="${FRAG_SWEEP_UTIL_PEAK:-50,70,90,95,99}"
export FRAG_SWEEP_MIX="${FRAG_SWEEP_MIX:-base,kernel,huge-heavy}"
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
# Scale-check tier: the recovered end of the per-region-capacity boundary.
export FRAG_SWEEP_SCALE_POOLS="${FRAG_SWEEP_SCALE_POOLS:-1048576}"
export FRAG_SWEEP_SCALE_MIX="${FRAG_SWEEP_SCALE_MIX:-kernel}"
export FRAG_SWEEP_SCALE_UTIL="${FRAG_SWEEP_SCALE_UTIL:-90,95,99}"
export BENCH_WARMUP_PCT="${BENCH_WARMUP_PCT:-100}"

run_bench() {
    echo "== regioned fragmentation_sweep -> $CSV =="
    mkdir -p "$DATA"
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local tmp_csv tmp_log tmp_scale
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    tmp_log="$(mktemp "$DATA/.${MACHINE}.log.XXXXXX")"
    tmp_scale="$(mktemp "$DATA/.${MACHINE}.scale.csv.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_log" "$tmp_scale"' RETURN
    echo "   [tier 1] pools=$FRAG_SWEEP_POOLS mix=$FRAG_SWEEP_MIX util=$FRAG_SWEEP_UTIL_PEAK"
    FRAG_SWEEP_FORMAT=csv cargo bench --features stats --bench fragmentation_sweep \
        > "$tmp_csv" 2> >(tee "$tmp_log" >&2)
    if [[ -n "$FRAG_SWEEP_SCALE_POOLS" ]]; then
        echo "   [tier 2] scale check: pools=$FRAG_SWEEP_SCALE_POOLS mix=$FRAG_SWEEP_SCALE_MIX util=$FRAG_SWEEP_SCALE_UTIL"
        FRAG_SWEEP_POOLS="$FRAG_SWEEP_SCALE_POOLS" \
        FRAG_SWEEP_MIX="$FRAG_SWEEP_SCALE_MIX" \
        FRAG_SWEEP_UTIL_PEAK="$FRAG_SWEEP_SCALE_UTIL" \
        FRAG_SWEEP_FORMAT=csv cargo bench --features stats --bench fragmentation_sweep \
            > "$tmp_scale" 2> >(tee -a "$tmp_log" >&2)
        tail -n +2 "$tmp_scale" >> "$tmp_csv"
    fi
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
