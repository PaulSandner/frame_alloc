#!/usr/bin/env bash
#
# Pipeline for the stochastic fragmentation sweep.
#
#   1. bench - run the isolated capacity probes (two grid tiers, see below)
#      -> benches/data/fragmentation_sweep/<machine>.csv
#   2. meta  - capture provenance
#      -> benches/data/fragmentation_sweep/<machine>.meta.json
#   3. plot  - render figures
#      -> figures/fragmentation_sweep/
#   anchors  - external-anchor comparison (summary vs. LLFree bare/depot vs.
#              ext-buddy) on the same two-tier grid
#      -> benches/data/fragmentation_sweep/<machine>.anchors.{csv,log,meta.json}
#
# Grid tiers. Each probe reruns the full workload, whose cost scales with
# min(pool * OPS_PER_FRAME, MAX_OPS) - so the 1 Mi-frame pool alone was ~73% of
# the previous full-grid runtime (3.1M ops/pass vs ~1.2M for the six smaller
# pools together). The capacity metrics are ratios (per free / per pool), so the
# full mix x fill grid runs only up to 256 Ki frames, and the 1 Mi pool is kept
# as a *scale check* on a reduced sub-grid (kernel mix, high fills) that
# verifies the ratios have stopped moving with pool size. Net effect: ~2.5x
# faster than the old single-tier grid with the scale evidence retained.
# FRAG_SWEEP_SCALE_POOLS="" skips the scale tier entirely.
#
# Further budget levers (not applied by default):
#   FRAG_SWEEP_REPS=5                        ~ -29% (>=5 keeps the paired-seed floor)
#   FRAG_SWEEP_REQUESTS=4,5,64,96,256,huge   ~ -25% (drops the mid shape pair 16,24)
#
# Run all steps:     ./scripts/fragmentation_sweep/measure.sh          (or: all)
# One step:          ./scripts/fragmentation_sweep/measure.sh bench|plot
# Anchor run:        ./scripts/fragmentation_sweep/measure.sh anchors
# Override machine:  MACHINE=desktop ./scripts/fragmentation_sweep/measure.sh all
#
# Honors FRAG_SWEEP_* knobs documented in benches/fragmentation_sweep.rs.
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/fragmentation_sweep
DATA=benches/data/fragmentation_sweep
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"
LOG="$DATA/$MACHINE.log"

# Main tier: full mix x fill grid up to 256 Ki frames.
export FRAG_SWEEP_POOLS="${FRAG_SWEEP_POOLS:-4096,8192,16384,32768,65536,262144}"
export FRAG_SWEEP_UTIL_PEAK="${FRAG_SWEEP_UTIL_PEAK:-50,70,80,90,95,99}"
export FRAG_SWEEP_MIX="${FRAG_SWEEP_MIX:-base,multi,kernel,huge-heavy}"
export FRAG_SWEEP_REPS="${FRAG_SWEEP_REPS:-7}"
export FRAG_SWEEP_OPS_PER_FRAME="${FRAG_SWEEP_OPS_PER_FRAME:-3}"
export FRAG_SWEEP_MAX_OPS="${FRAG_SWEEP_MAX_OPS:-3145728}"
export FRAG_SWEEP_DEATH="${FRAG_SWEEP_DEATH:-30}"
export FRAG_SWEEP_MULTI_ORDERS="${FRAG_SWEEP_MULTI_ORDERS:-1-3}"
export FRAG_SWEEP_REQUESTS="${FRAG_SWEEP_REQUESTS:-4,5,16,24,64,96,256,huge}"
export FRAG_SWEEP_ALLOCS="${FRAG_SWEEP_ALLOCS:-bitmap,summary,list,freelist}"
export FRAG_SWEEP_INCLUDE_DEPOT="${FRAG_SWEEP_INCLUDE_DEPOT:-1}"
export FRAG_SWEEP_INCLUDE_REGIONED="${FRAG_SWEEP_INCLUDE_REGIONED:-0}"
export FRAG_SWEEP_REGIONS="${FRAG_SWEEP_REGIONS:-4,8}"
export FRAG_SWEEP_LAYOUT="${FRAG_SWEEP_LAYOUT:-equal}"
# Scale-check tier: the expensive pool(s) on a reduced sub-grid.
export FRAG_SWEEP_SCALE_POOLS="${FRAG_SWEEP_SCALE_POOLS:-1048576}"
export FRAG_SWEEP_SCALE_MIX="${FRAG_SWEEP_SCALE_MIX:-kernel}"
export FRAG_SWEEP_SCALE_UTIL="${FRAG_SWEEP_SCALE_UTIL:-90,95,99}"
# Candidate set for the `anchors` mode (opt-in names in the bench).
export FRAG_SWEEP_ANCHOR_ALLOCS="${FRAG_SWEEP_ANCHOR_ALLOCS:-summary,llfree,ext-buddy}"
export BENCH_WARMUP_PCT="${BENCH_WARMUP_PCT:-100}"

# Run both grid tiers into $1 (csv) and $2 (log).
bench_two_tier() {
    local out_csv="$1" out_log="$2"
    local tmp_csv tmp_log tmp_scale
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    tmp_log="$(mktemp "$DATA/.${MACHINE}.log.XXXXXX")"
    tmp_scale="$(mktemp "$DATA/.${MACHINE}.scale.csv.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_log" "$tmp_scale"' RETURN
    echo "   [tier 1] pools=$FRAG_SWEEP_POOLS mix=$FRAG_SWEEP_MIX util=$FRAG_SWEEP_UTIL_PEAK allocs=$FRAG_SWEEP_ALLOCS"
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
    mv "$tmp_csv" "$out_csv"
    mv "$tmp_log" "$out_log"
    trap - RETURN
    echo "   $(($(wc -l < "$out_csv") - 1)) rows  [machine: $MACHINE]"
}

run_bench() {
    echo "== fragmentation_sweep -> $CSV =="
    mkdir -p "$DATA"
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    bench_two_tier "$CSV" "$LOG"
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

# capture provenance into $1 under run name $2 (the FRAG_SWEEP_SCALE_* variables
# self-describe the second tier in the captured environment).
capture_meta() {
    local out_meta="$1" name="$2"
    echo "== capture provenance -> $out_meta =="
    mkdir -p "$DATA"
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py \
        --name "$name" \
        --env-prefix FRAG_SWEEP_ \
        --env-prefix BENCH_ \
        --machine "$MACHINE" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$out_meta"
}

run_meta() {
    capture_meta "$META" fragmentation_sweep
}

run_anchors() {
    local acsv="$DATA/$MACHINE.anchors.csv"
    local alog="$DATA/$MACHINE.anchors.log"
    local ameta="$DATA/$MACHINE.anchors.meta.json"
    echo "== fragmentation_sweep ANCHOR run -> $acsv =="
    mkdir -p "$DATA"
    export FRAG_SWEEP_ALLOCS="$FRAG_SWEEP_ANCHOR_ALLOCS"
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    bench_two_tier "$acsv" "$alog"
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    capture_meta "$ameta" fragmentation_sweep_anchors
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/fragmentation_sweep/ =="
    python3 "$HERE/plot.py" "$DATA" figures/fragmentation_sweep/
}

case "${1:-all}" in
    bench) run_bench; run_meta;;
    anchors) run_anchors ;;
    plot) run_plot ;;
    all)
        run_bench; run_meta; run_plot
        echo "fragmentation_sweep artifacts refreshed for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|bench|anchors|plot]   (env: MACHINE, FRAG_SWEEP_*, BENCH_*)" >&2
        exit 2
        ;;
esac
