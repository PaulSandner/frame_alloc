#!/usr/bin/env bash
#
# Depot_sweep - backend sensitivity.
#
#   1. bench — run the sweep      -> benches/data/depot_backend/<machine>.csv
#   2. meta  — capture provenance -> benches/data/depot_backend/<machine>.meta.json
#   3. plot  — render figures     -> figures/depot_backend/
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/depot_sweep/sweeps/backend_sweep.sh            (or: all)
# One step:          ./scripts/depot_sweep/sweeps/backend_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/depot_sweep/sweeps/backend_sweep.sh all
# Override any axis:  DEP_POOLS=65536 ./scripts/depot_sweep/sweeps/backend_sweep.sh
#
# Honors every DEP_* knob (see benches/depot_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=depot_backend
LABEL="depot_sweep backend sensitivity"
PLOT_SCRIPT=backend_plot.py

export DEP_BACKENDS="${DEP_BACKENDS:-summary,freelist,bitmap}"
export DEP_POOLS="${DEP_POOLS:-65536,1048576}"
export DEP_UTIL_PEAK="${DEP_UTIL_PEAK:-70}"
export DEP_CAPS="${DEP_CAPS:-128}"
export DEP_DCAPS="${DEP_DCAPS:-512}"
export DEP_MIX="${DEP_MIX:-kernel}"
export DEP_FLOWS="${DEP_FLOWS:-directional}"
export DEP_HANDOFF="${DEP_HANDOFF:-25}"
KNOBS="backends=$DEP_BACKENDS pools=$DEP_POOLS util=$DEP_UTIL_PEAK flow=$DEP_FLOWS handoff=$DEP_HANDOFF cap=$DEP_CAPS dcap=$DEP_DCAPS"

source "$SCRIPT_DIR/_lib.sh"

# Backend is the primary axis, so sample only the three contention regimes used
# by the focused selection sweeps: uncontended, a quarter of the CPUs (one CCD
# on Zen4), and the full machine.
resolve_threads() {
    python3 -c 'import os
n=len(os.environ["BENCH_CPU_LIST"].split(","))
print(",".join(str(t) for t in sorted({1, max(2, n // 4), n} if n > 1 else {1})))'
}

dep_dispatch "${1:-all}"
