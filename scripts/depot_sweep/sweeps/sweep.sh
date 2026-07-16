#!/usr/bin/env bash
#
# Pipeline for the depot_sweep front-end-tier study.
#
#   1. bench — run the sweep      -> benches/data/depot_sweep/<machine>.csv
#   2. meta  — capture provenance -> benches/data/depot_sweep/<machine>.meta.json
#   3. plot  — render figures     -> figures/depot_sweep/
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/depot_sweep/sweeps/sweep.sh            (or: all)
# One step:          ./scripts/depot_sweep/sweeps/sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/depot_sweep/sweeps/sweep.sh all
# Override any axis:  DEP_CAPS=64 DEP_POOLS=65536 ./scripts/depot_sweep/sweeps/sweep.sh
#
# Honors every DEP_* knob (see benches/depot_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=depot_sweep
DONE_MSG="depot_sweep artifacts refreshed"

export DEP_POOLS="${DEP_POOLS:-16384,65536,262144,1048576}"
export DEP_CAPS="${DEP_CAPS:-64,128,256,512}"
export DEP_DCAPS="${DEP_DCAPS:-256,512,1024,2048}"
export DEP_HANDOFF="${DEP_HANDOFF:-50}"
export DEP_SYM="${DEP_SYM:-0,50}"
export DEP_BACKENDS="${DEP_BACKENDS:-summary}"
export DEP_MIX="${DEP_MIX:-kernel}"
export DEP_FLOWS="${DEP_FLOWS:-directional,symmetric}"
export DEP_UTIL_PEAK="${DEP_UTIL_PEAK:-70}"

source "$SCRIPT_DIR/_lib.sh"
dep_dispatch "${1:-all}"
