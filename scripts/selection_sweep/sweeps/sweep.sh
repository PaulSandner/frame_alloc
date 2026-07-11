#!/usr/bin/env bash
#
# Pipeline for the selection_sweep benchmark:
#
#   1. bench — run the sweep      -> benches/data/selection_sweep/<machine>.csv
#   2. meta  — capture provenance -> benches/data/selection_sweep/<machine>.meta.json
#   3. plot  — render figures     -> figures/selection_sweep/
#
# This is the primary decision grid: pool x threads at the kernel mix and one
# symmetric cross-CPU point, over the depot-wrapped backends, their bare
# counterparts, and the external anchors (llfree both bare and depot-wrapped), so
# one grid carries the product comparison and the tier-vs-backend attribution.
# Global fill is prefaulted before measurement and controlled around a 70% target.
# The other axes have focused follow-ups: size-mix in mix_sweep.sh, (pool x
# util_peak) in fill_sweep.sh, handoff in crosscpu_sweep.sh, occupancy dynamics in
# dynamics_sweep.sh.
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running:
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/selection_sweep/sweeps/sweep.sh            (or: all)
# One step:          ./scripts/selection_sweep/sweeps/sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/sweeps/selection_sweep/sweep.sh all
# Quick smoke:       SEL_OPS=2000 SEL_REPS=1 SEL_POOLS=4096,65536 SEL_THREADS=1,4 \
#                      ./scripts/sweeps/selection_sweep/sweep.sh bench
#
# Honors every SEL_* knob (see benches/selection_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=selection_sweep
DONE_MSG="selection_sweep artifacts refreshed"

export SEL_POOLS="${SEL_POOLS:-16384,65536,262144,1048576,16777216}"
export SEL_MIX="${SEL_MIX:-kernel}"
export SEL_CROSS="${SEL_CROSS:-20}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-70}"

source "$SCRIPT_DIR/_lib.sh"
sel_dispatch "${1:-all}"
