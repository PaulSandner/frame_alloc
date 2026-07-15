#!/usr/bin/env bash
#
# selection_sweep - cross-CPU flow sensitivity.
#
#   1. bench — run the sweep      -> benches/data/selection_crosscpu/<machine>.csv
#   2. meta  — capture provenance -> benches/data/selection_crosscpu/<machine>.meta.json
#   3. plot  — render figures     -> figures/selection_crosscpu/
#
# Isolates the handoff axis at two contended regimes (a quarter of the CPUs — one
# CCD on Zen4 — and the full machine); below that, cross-CPU routing is nearly
# meaningless. This is where llfree's remote put and the depot's magazine
# absorption differ most, so bare is included.
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running:
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/selection_sweep/sweeps/crosscpu_sweep.sh            (or: all)
# One step:          ./scripts/selection_sweep/sweeps/crosscpu_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/sweeps/selection_sweep/crosscpu_sweep.sh all
# Override any axis:  SEL_CROSS=0,50,100 ./scripts/sweeps/selection_sweep/crosscpu_sweep.sh
#
# Honors every SEL_* knob (see benches/selection_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=selection_crosscpu
LABEL="selection_sweep cross-CPU sensitivity"
PLOT_SCRIPT=crosscpu_plot.py

export SEL_POOLS="${SEL_POOLS:-65536,10485766}"
export SEL_CROSS="${SEL_CROSS:-0,25,50,75,100}"
export SEL_MIX="${SEL_MIX:-kernel}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-70}"

source "$SCRIPT_DIR/_lib.sh"
KNOBS="pool=$SEL_POOLS cross=$SEL_CROSS mix=$SEL_MIX util=$SEL_UTIL_PEAK bare=$SEL_INCLUDE_BARE"

# Two contended regimes: a quarter of the CPUs (one CCD on Zen4) and the full machine.
resolve_threads() {
    python3 -c 'import os
n=len(os.environ["BENCH_CPU_LIST"].split(","))
if n < 2: raise SystemExit("cross-CPU sweep requires at least two CPUs")
print(",".join(str(t) for t in sorted({max(2, n // 4), n})))'
}

sel_dispatch "${1:-all}"
