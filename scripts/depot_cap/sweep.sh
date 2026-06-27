#!/usr/bin/env bash
#
# Depot cap-tuning pipeline: calibrate DEPOT_CAP × flush-policy before the
# selection sweep bakes one cap into its grid (SEL_DEPOT_CAP).
#
#   1. bench — run the sweep (DCAP_FORMAT=csv) -> benches/data/depot_cap/<machine>.csv
#   2. meta  — capture provenance + DCAP_* knobs -> <machine>.meta.json
#   3. plot  — render cap-tuning figures          -> figures/depot_cap/
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# PROFILES (preset DCAP_* env; any var already set in the environment wins):
#   decide    the deciding run: full cap curve × {Lazy,Full} × pool × threads × cross
#             × {kernel,huge}, summary+freelist, reps=7 — picks SEL_DEPOT_CAP
#   full      caps {512,2048,8192} × {Lazy,Full} × pool × cross, summary backend
#   fine      adds 1024/4096 for a finer cap curve at the representative point
#   backends  summary vs freelist contrast (bounds backend-sensitivity of the cap)
#   smoke     fast sanity (tiny ops/reps, 2 cross points) -> scratch CSV
#
# Threads are not preset: the bench sweeps powers of two up to the logical-CPU count
# (honoring BENCH_MAX_THREADS), so it never oversubscribes. Set DCAP_THREADS to
# override (oversubscribing entries are dropped). The cap is an absolute frame count,
# so its knee is pool-relative: the deciding profiles bracket a small/representative/
# large pool (DCAP_POOLS) rather than pinning one.
#
# Before running:
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:    ./scripts/depot_cap/sweep.sh                  (profile=full)
# A profile:        PROFILE=fine ./scripts/depot_cap/sweep.sh
# Re-derive only:   ./scripts/depot_cap/sweep.sh data            (meta + plot)
# One step:         ./scripts/depot_cap/sweep.sh bench|meta|plot
# Override machine: MACHINE=desktop ./scripts/depot_cap/sweep.sh
# Override output:  OUT=/path/to.csv ./scripts/depot_cap/sweep.sh bench
# Cap threads:      BENCH_MAX_THREADS=8 ./scripts/depot_cap/sweep.sh
# Any knob passes through, e.g.: DCAP_REPS=3 DCAP_CROSS=0,50 ... sweep.sh bench
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/depot_cap
DATA=benches/data/depot_cap
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
PROFILE="${PROFILE:-full}"
META="$DATA/$MACHINE.meta.json"

# Preset DCAP_* defaults for the chosen profile. `: "${VAR:=default}"` only sets a
# var that is unset, so an explicit `DCAP_x=… sweep.sh` always overrides the preset.
case "$PROFILE" in
    decide)
        : "${DCAP_BACKENDS:=summary,freelist}"
        : "${DCAP_CAPS:=512,1024,2048,4096,8192}"
        : "${DCAP_POOLS:=16384,65536,524288}" "${DCAP_CROSS:=0,20,50,100}"
        : "${DCAP_MIX:=kernel,huge}" "${DCAP_REPS:=7}"
        ;;
    full)
        : "${DCAP_POOLS:=16384,65536,262144}" "${DCAP_CROSS:=0,20,50}"
        ;;
    fine)
        : "${DCAP_CAPS:=512,1024,2048,4096,8192}" "${DCAP_CROSS:=20,50}"
        ;;
    backends)
        : "${DCAP_BACKENDS:=summary,freelist}" "${DCAP_CROSS:=20,50}"
        ;;
    smoke)
        : "${DCAP_OPS:=3000}" "${DCAP_REPS:=1}" "${DCAP_THREADS:=1,4}"
        : "${DCAP_CROSS:=0,50}" "${DCAP_CAPS:=512,8192}" "${DCAP_POOLS:=16384,65536}"
        : "${OUT:=/tmp/depot_cap.$MACHINE.smoke.csv}"
        ;;
    *)
        echo "unknown PROFILE=$PROFILE (want: decide|full|fine|backends|smoke)" >&2
        exit 2
        ;;
esac
OUT="${OUT:-$DATA/$MACHINE.csv}"

# Export every knob that is set, so `bench` (the cargo subprocess) and `meta`
# (capture_meta --env-prefix DCAP_) both see the same configuration.
export DCAP_FORMAT=csv
for v in DCAP_OPS DCAP_OPS_PER_FRAME DCAP_MAX_OPS DCAP_REPS DCAP_POOLS DCAP_THREADS \
         DCAP_CROSS DCAP_MIX DCAP_DEATH DCAP_RAM_CAP DCAP_CAPS DCAP_BACKENDS; do
    [ -n "${!v:-}" ] && export "$v"
done

run_bench() {
    echo "== depot-cap sweep (profile=$PROFILE) -> $OUT =="
    mkdir -p "$(dirname "$OUT")"
    cargo bench --features stats --bench depot_cap >"$OUT"
    echo "   $(($(wc -l <"$OUT") - 1)) rows  [machine: $MACHINE, out: $OUT]"
}

run_meta() {
    echo "== capture provenance + DCAP_* knobs -> $META =="
    mkdir -p "$DATA"
    python3 scripts/capture_meta.py --name depot_cap --machine "$MACHINE" \
        --env-prefix DCAP_ >"$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/depot_cap/ =="
    python3 "$HERE/plot.py" "$DATA" figures/depot_cap/
}

case "${1:-all}" in
    bench) run_bench ;;
    meta) run_meta ;;
    plot) run_plot ;;
    data) run_meta; run_plot ;;
    all)
        run_bench; run_meta; run_plot
        echo "Depot-cap artifacts refreshed for machine: $MACHINE (profile: $PROFILE)"
        ;;
    *)
        echo "usage: $0 [all|data|bench|meta|plot]   (env: PROFILE, MACHINE, OUT, DCAP_*)" >&2
        exit 2
        ;;
esac
