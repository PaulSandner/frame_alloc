#!/usr/bin/env bash
#
# Depot_sweep - size-mix and recovery-pressure attribution.
#
#   1. bench — run the sweep      -> benches/data/depot_mix/<machine>.csv
#   2. meta  — capture provenance -> benches/data/depot_mix/<machine>.meta.json
#   3. plot  — render figures     -> figures/depot_mix/
#
# Isolates the workload-size axis at fixed flow/fill settings. base / multi /
# huge are isolated single-class primitives, kernel is the realistic reference,
# and huge-heavy keeps the mixed base-frame churn plus huge-allocation pressure
# needed to expose depot OOM-recovery behavior.
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/depot_sweep/sweeps/mix_sweep.sh            (or: all)
# One step:          ./scripts/depot_sweep/sweeps/mix_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/depot_sweep/sweeps/mix_sweep.sh all
# Override any axis:  DEP_CAPS=64 DEP_POOLS=65536 ./scripts/depot_sweep/sweeps/mix_sweep.sh
#
# Honors every DEP_* knob (see benches/depot_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=depot_mix
LABEL="depot_sweep workload-mix sensitivity"
PLOT_SCRIPT=mix_plot.py
DONE_MSG="depot_mix artifacts refreshed"

export DEP_POOLS="${DEP_POOLS:-16384,65536,262144}"
export DEP_CAPS="${DEP_CAPS:-64,128,256,512}"
export DEP_DCAPS="${DEP_DCAPS:-512}"
export DEP_HANDOFF="${DEP_HANDOFF:-50}"
export DEP_BACKENDS="${DEP_BACKENDS:-summary}"
export DEP_MIX="${DEP_MIX:-base,multi,kernel,huge,huge-heavy}"
export DEP_FLOWS="${DEP_FLOWS:-directional}"
export DEP_UTIL_PEAK="${DEP_UTIL_PEAK:-70}"

source "$SCRIPT_DIR/_lib.sh"
KNOBS="pools=$DEP_POOLS caps=$DEP_CAPS dcap=$DEP_DCAPS mix=$DEP_MIX handoff=$DEP_HANDOFF util=$DEP_UTIL_PEAK"
dep_dispatch "${1:-all}"
