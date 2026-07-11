#!/usr/bin/env bash
#
# regioned_sweep — primary product grid.
#
#   1. bench — run the sweep      -> benches/data/regioned_sweep/<machine>.csv
#   2. meta  — capture provenance -> benches/data/regioned_sweep/<machine>.meta.json
#   3. plot  — render figures     -> figures/regioned_sweep/
#
# The decision grid across the four candidates (bare summary, summary+lazy depot,
# regioned<summary>, regioned<summary+depot>) over region-count × threads × the
# kernel/huge mixes at one symmetric cross-region-free point, equal layout, fixed
# total capacity. Region-count scaling in scaling_sweep.sh, home-region depletion +
# contiguity in fallback_sweep.sh, handoff flow in crossflow_sweep.sh.
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/regioned_sweep/sweeps/sweep.sh            (or: all)
# One step:          ./scripts/regioned_sweep/sweeps/sweep.sh bench|meta|plot
# Override machine:  MACHINE=desktop ./scripts/regioned_sweep/sweeps/sweep.sh all
# Quick smoke:       REG_OPS=2000 REG_REPS=1 REG_POOLS=65536 REG_THREADS=1,4 \
#                      REG_REGIONS=1,2,4 ./scripts/regioned_sweep/sweeps/sweep.sh bench
#
# Honors every REG_* knob (see benches/regioned_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=regioned_sweep
export REG_REGIONS="${REG_REGIONS:-1,2,4,8}"
export REG_LAYOUT="${REG_LAYOUT:-equal}"
export REG_POOLS="${REG_POOLS:-65536,262144}"
export REG_MIX="${REG_MIX:-kernel,huge}"
export REG_CROSS="${REG_CROSS:-0,20}"
export REG_FLOWS="${REG_FLOWS:-symmetric}"
export REG_UTIL_PEAK="${REG_UTIL_PEAK:-70}"

source "$SCRIPT_DIR/_lib.sh"
reg_dispatch "${1:-all}"
