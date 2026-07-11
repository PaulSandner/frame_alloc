#!/usr/bin/env bash
#
# regioned_sweep — region-count scaling.
#
#   1. bench — run the sweep      -> benches/data/regioned_scaling/<machine>.csv
#   2. meta  — capture provenance -> benches/data/regioned_scaling/<machine>.meta.json
#   3. plot  — render figures     -> figures/regioned_scaling/
#
# Isolates the region axis at a fixed mid-fill target and the kernel mix, over the
# full thread ladder and one symmetric cross-region-free point. Answers the core
# question: does splitting the allocator into regions reduce contention enough to
# pay for routing and smaller per-region pools? Total usable capacity is held fixed
# across region counts (equal layout), so more regions == smaller per-region pools.
# `bare` and `depot` baselines are the R=1 reference curves.
#
# Per-machine files (named by $MACHINE, default: hostname slug).
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/regioned_sweep/sweeps/scaling_sweep.sh            (or: all)
# One step:          ./scripts/regioned_sweep/sweeps/scaling_sweep.sh bench|meta|plot
# Override machine:  MACHINE=desktop ./scripts/regioned_sweep/sweeps/scaling_sweep.sh all
# Override any axis:  REG_POOLS=262144 ./scripts/regioned_sweep/sweeps/scaling_sweep.sh
#
# Honors every REG_* knob (see benches/regioned_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=regioned_scaling
export REG_REGIONS="${REG_REGIONS:-1,2,4,8}"
export REG_LAYOUT="${REG_LAYOUT:-equal}"
export REG_POOLS="${REG_POOLS:-65536,262144}"
export REG_MIX="${REG_MIX:-kernel}"
export REG_CROSS="${REG_CROSS:-0,20}"
export REG_FLOWS="${REG_FLOWS:-symmetric}"
export REG_UTIL_PEAK="${REG_UTIL_PEAK:-70}"

source "$SCRIPT_DIR/_lib.sh"
reg_dispatch "${1:-all}"
