#!/usr/bin/env bash
#
# Depot_sweep - cross-CPU flow sensitivity.
#
#   1. bench — run the sweep      -> benches/data/depot_crosscpu/<machine>.csv
#   2. meta  — capture provenance -> benches/data/depot_crosscpu/<machine>.meta.json
#   3. plot  — render figures     -> figures/depot_crosscpu/
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/depot_sweep/sweeps/crosscpu_sweep.sh            (or: all)
# One step:          ./scripts/depot_sweep/sweeps/crosscpu_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/depot_sweep/sweeps/crosscpu_sweep.sh all
# Override any axis:  DEP_HANDOFF=0,50,100 ./scripts/depot_sweep/sweeps/crosscpu_sweep.sh
#
# Honors every DEP_* knob (see benches/depot_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=depot_crosscpu
LABEL="depot_sweep cross-CPU sensitivity"
PLOT_SCRIPT=crosscpu_plot.py

export DEP_BACKENDS="${DEP_BACKENDS:-summary}"
export DEP_POOLS="${DEP_POOLS:-65536,262144}"
export DEP_UTIL_PEAK="${DEP_UTIL_PEAK:-70}"
export DEP_CAPS="${DEP_CAPS:-64,128,256,512}"
export DEP_DCAPS="${DEP_DCAPS:-512}"
export DEP_MIX="${DEP_MIX:-kernel}"
export DEP_FLOWS="${DEP_FLOWS:-directional,symmetric}"
export DEP_HANDOFF="${DEP_HANDOFF:-0,25,50,75,100}"
export DEP_SYM="${DEP_SYM:-0,20,50}"
KNOBS="flows=$DEP_FLOWS handoff=$DEP_HANDOFF sym=$DEP_SYM"

source "$SCRIPT_DIR/_lib.sh"

# Cross-CPU routing needs at least two CPUs; ladder starts at two threads.
resolve_threads() {
    python3 -c 'import os
n=len(os.environ["BENCH_CPU_LIST"].split(","))
if n < 2: raise SystemExit("cross-CPU sweep requires at least two CPUs")
v=[]; x=2
while x <= n: v.append(str(x)); x *= 2
print(",".join(v))'
}

dep_dispatch "${1:-all}"
