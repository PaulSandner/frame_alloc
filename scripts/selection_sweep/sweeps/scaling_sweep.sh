#!/usr/bin/env bash
#
# selection_sweep - thread scaling / contention.
#
#   1. bench — run the sweep      -> benches/data/selection_scaling/<machine>.csv
#   2. meta  — capture provenance -> benches/data/selection_scaling/<machine>.meta.json
#   3. plot  — render figures     -> figures/selection_scaling/
#
# Isolates the thread axis at a fixed mid-fill target over two committed pools:
# 65536 (every candidate runs; a deliberately tight 8 MiB/core at 32 threads,
# exactly one llfree tree per core) and 1048576 (realistic per-core density;
# intrusive freelist/list run under the same RAM cap; TLSF is skipped because its
# doubled region would exceed the default cap). bare is included.
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/selection_sweep/sweeps/scaling_sweep.sh            (or: all)
# One step:          ./scripts/selection_sweep/sweeps/scaling_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/selection_sweep/sweeps/scaling_sweep.sh all
# Override any axis:  SEL_POOLS=32768 ./scripts/selection_sweep/sweeps/scaling_sweep.sh
#
# Honors every SEL_* knob (see benches/selection_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=selection_scaling
LABEL="selection_sweep thread scaling"
PLOT_SCRIPT=scaling_plot.py

export SEL_POOLS="${SEL_POOLS:-65536,1048576}"
export SEL_MIX="${SEL_MIX:-kernel}"
export SEL_CROSS="${SEL_CROSS:-0,20}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-70}"

source "$SCRIPT_DIR/_lib.sh"
KNOBS="pool=$SEL_POOLS mix=$SEL_MIX cross=$SEL_CROSS util=$SEL_UTIL_PEAK bare=$SEL_INCLUDE_BARE"
sel_dispatch "${1:-all}"
