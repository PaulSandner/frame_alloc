#!/usr/bin/env bash
#
# selection_sweep - size-mix attribution.
#
#   1. bench — run the sweep      -> benches/data/selection_mix/<machine>.csv
#   2. meta  — capture provenance -> benches/data/selection_mix/<machine>.meta.json
#   3. plot  — render figures     -> figures/selection_mix/
#
# Isolates the size-mix axis at a pool-size subset and fixed cross-CPU point,
# sampled at three contention regimes (1 thread / a quarter of the CPUs / all
# CPUs — on Zen4 the middle point is one CCD). base / multi / huge are the
# isolated single-class primitives (every alloc is that class); kernel is carried
# alongside as the realistic-mix reference. bare is included and anchors are on.
# The full pool x threads grid at the kernel mix lives in sweep.sh; this study
# subsets pools to keep the extra mixes affordable.
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/selection_sweep/sweeps/mix_sweep.sh            (or: all)
# One step:          ./scripts/selection_sweep/sweeps/mix_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/selection_sweep/sweeps/mix_sweep.sh all
# Override any axis:  SEL_MIX=base,kernel ./scripts/selection_sweep/sweeps/mix_sweep.sh
#
# Honors every SEL_* knob (see benches/selection_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=selection_mix
LABEL="selection_sweep size-mix attribution"
PLOT_SCRIPT=mix_plot.py

export SEL_POOLS="${SEL_POOLS:-65536,1048576,16777216}"
export SEL_MIX="${SEL_MIX:-base,multi,kernel,huge}"
export SEL_CROSS="${SEL_CROSS:-20}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-70}"

source "$SCRIPT_DIR/_lib.sh"
KNOBS="pool=$SEL_POOLS mix=$SEL_MIX cross=$SEL_CROSS util=$SEL_UTIL_PEAK bare=$SEL_INCLUDE_BARE"

# Three contention regimes: uncontended, a quarter of the CPUs (one CCD on
# Zen4), the full machine.
resolve_threads() {
    python3 -c 'import os
n=len(os.environ["BENCH_CPU_LIST"].split(","))
print(",".join(str(t) for t in sorted({1, max(2, n // 4), n} if n > 1 else {1})))'
}

sel_dispatch "${1:-all}"
