#!/usr/bin/env bash
#
# Disentangling run for the depot-vs-`bare` crossover (depot_sweep follow-up).
#
# The main study (sweep.sh) holds fill ~constant (util_peak=99) and only
# varies pool, so pool *size* and *occupancy* are confounded: we cannot tell
# whether the crossover tracks pool size, fill %, or absolute free frames. This
# run collapses every second-order axis (one cap/dcap, kernel, directional,
# handoff=50) and instead sweeps a 2-D (pool x util_peak) plane across all three
# backends. Analysis then checks which x-axis (pool / fill% / free-frames)
# collapses the curves.
#
# It reuses depot_sweep unchanged (no Rust profile) — just DEP_* knobs — and
# writes to its own data dir so the main study CSV is untouched.
#
#   bench -> benches/data/depot_util/<machine>.csv
#   meta  -> benches/data/depot_util/<machine>.meta.json
#   plot  -> figures/depot_util/  (the crossover-disentangling figures)
#
# NB: `freelist` is gated in-bench to pool <= SLOW_POOL_CAP (65536), so it covers
# only the three smaller pools; summary/bitmap cover all five. t=1 is the
# no-contention control (the crossover should vanish there).
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run:               ./scripts/depot_sweep/util_sweep.sh           (or: all)
# Re-derive only:    ./scripts/depot_sweep/util_sweep.sh data       (meta + plot)
# One step:          ./scripts/depot_sweep/util_sweep.sh bench|meta|plot
# Override machine:  MACHINE=desktop ./scripts/depot_sweep/util_sweep.sh
# Override any axis: DEP_POOLS=16384,65536 ./scripts/depot_sweep/util_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/depot_sweep
DATA=benches/data/depot_util
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"

# Targeted grid — every value overridable from the environment.
export DEP_BACKENDS="${DEP_BACKENDS:-summary,freelist,bitmap}"
export DEP_POOLS="${DEP_POOLS:-16384,32768,65536,131072,262144}"
export DEP_UTIL_PEAK="${DEP_UTIL_PEAK:-40,60,80,99}"
export DEP_THREADS="${DEP_THREADS:-1,2,4,8}"
export DEP_CAPS="${DEP_CAPS:-128}"   # shipping magazine depth (see cap_sweep)
export DEP_DCAPS="${DEP_DCAPS:-2048}"
export DEP_MIX="${DEP_MIX:-kernel}"
export DEP_FLOWS="${DEP_FLOWS:-directional}"
export DEP_HANDOFF="${DEP_HANDOFF:-50}"

run_bench() {
    echo "== depot_sweep util-sweep -> $CSV =="
    echo "   backends=$DEP_BACKENDS pools=$DEP_POOLS util=$DEP_UTIL_PEAK threads=$DEP_THREADS"
    mkdir -p "$DATA"
    DEP_FORMAT=csv cargo bench --features stats --bench depot_sweep > "$CSV"
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    python3 scripts/capture_meta.py --name depot_util --env-prefix DEP_ --machine "$MACHINE" > "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/depot_util/ =="
    python3 "$HERE/util_plot.py" "$DATA" figures/depot_util/
}

case "${1:-all}" in
    bench) run_bench ;;
    meta) run_meta ;;
    plot) run_plot ;;
    data) run_meta; run_plot ;;
    all)
        run_bench; run_meta; run_plot
        echo "depot_util artifacts written for machine: $MACHINE"
        ;;
    *)
        echo "usage: $0 [all|data|bench|meta|plot]   (env: MACHINE, DEP_*, BENCH_MAX_THREADS)" >&2
        exit 2
        ;;
esac
