#!/usr/bin/env bash
#
# regioned_sweep — cross-region free flow.
#
#   1. bench — run the sweep      -> benches/data/regioned_crossflow/<machine>.csv
#   2. meta  — capture provenance -> benches/data/regioned_crossflow/<machine>.meta.json
#   3. plot  — render figures     -> figures/regioned_crossflow/
#
# Allocates on one CPU/home region and frees from another: a free routes by
# physical address back to its owning region, so a cross-CPU free is a cross-region
# free. Sweeps the handoff fraction (REG_CROSS) under both flow shapes — symmetric
# any->any routing and directional producer/consumer handoff (REG_FLOWS) — over a
# couple of region counts at the kernel mix. Read free-class p99/p99.9 latency and
# throughput against handoff_actual_pct; the local-only baseline is the REG_CROSS=0
# point.
#
# Per-machine files (named by $MACHINE, default: hostname slug).
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/regioned_sweep/sweeps/crossflow_sweep.sh            (or: all)
# One step:          ./scripts/regioned_sweep/sweeps/crossflow_sweep.sh bench|meta|plot
# Override machine:  MACHINE=desktop ./scripts/regioned_sweep/sweeps/crossflow_sweep.sh all
#
# Honors every REG_* knob (see benches/regioned_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=regioned_crossflow
export REG_REGIONS="${REG_REGIONS:-4,8}"
export REG_LAYOUT="${REG_LAYOUT:-equal}"
export REG_POOLS="${REG_POOLS:-262144}"
export REG_MIX="${REG_MIX:-kernel}"
export REG_CROSS="${REG_CROSS:-0,20,60}"
export REG_FLOWS="${REG_FLOWS:-symmetric,directional}"
export REG_UTIL_PEAK="${REG_UTIL_PEAK:-70}"

source "$SCRIPT_DIR/_lib.sh"
reg_dispatch "${1:-all}"
