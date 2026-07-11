#!/usr/bin/env bash
#
# Depot_sweep - capacity saturation.
#
#   1. bench — run the sweep      -> benches/data/depot_sat/<machine>.csv
#   2. meta  — capture provenance -> benches/data/depot_sat/<machine>.meta.json
#   3. plot  — render figures     -> figures/depot_sat/  (health + absolute)
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/depot_sweep/sweeps/saturation_sweep.sh            (or: all)
# One step:          ./scripts/depot_sweep/sweeps/saturation_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/depot_sweep/sweeps/saturation_sweep.sh all
# Override any axis:  DEP_POOLS=16384 ./scripts/depot_sweep/sweeps/saturation_sweep.sh
#
# Honors every DEP_* knob (see benches/depot_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=depot_sat
META_NAME=depot_saturation
LABEL="depot_sweep (saturation)"
PLOT_SCRIPT=saturation_plot.py
DONE_MSG="depot_sat (phase C) artifacts written"

export DEP_BACKENDS="${DEP_BACKENDS:-summary}"
export DEP_POOLS="${DEP_POOLS:-16384,65536,262144}"
export DEP_UTIL_PEAK="${DEP_UTIL_PEAK:-90,95,97,99}"
export DEP_CAPS="${DEP_CAPS:-128}"
export DEP_DCAPS="${DEP_DCAPS:-512}"
export DEP_MIX="${DEP_MIX:-kernel}"
export DEP_FLOWS="${DEP_FLOWS:-directional}"
export DEP_HANDOFF="${DEP_HANDOFF:-25}"
KNOBS="backends=$DEP_BACKENDS pools=$DEP_POOLS util=$DEP_UTIL_PEAK"

source "$SCRIPT_DIR/_lib.sh"
dep_dispatch "${1:-all}"
