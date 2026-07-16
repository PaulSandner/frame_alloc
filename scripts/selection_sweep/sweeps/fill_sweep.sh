#!/usr/bin/env bash
#
# selection_sweep - utilization + saturation (fill axis).
#
#   1. bench — run the sweep      -> benches/data/selection_fill/<machine>.csv
#   2. meta  — capture provenance -> benches/data/selection_fill/<machine>.meta.json
#   3. plot  — render figures     -> figures/selection_fill/
#
# Isolates the util_peak axis at three contention regimes (1 thread / a quarter
# of the CPUs / all CPUs — on Zen4 the middle point is one CCD) over two
# committed pools: 65536 (every candidate runs, but 99% fill leaves only ~655
# free frames — quantized headroom) and 1048576 (realistic absolute headroom at
# the same relative pressure; intrusive freelist/list run under the same RAM cap,
# while TLSF is skipped because its doubled region would exceed it). Near-full
# is llfree's reservation-churn regime and where the depot's sequestered frames
# cost the most, so bare is included.
#
# Per-machine files (named by $MACHINE, default: hostname slug) so a second
# machine's run drops in beside the first; `plot` unions all of them.
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/selection_sweep/sweeps/fill_sweep.sh            (or: all)
# One step:          ./scripts/selection_sweep/sweeps/fill_sweep.sh bench|plot
# Override machine:  MACHINE=desktop ./scripts/selection_sweep/sweeps/fill_sweep.sh all
# Override any axis:  SEL_UTIL_PEAK=80,95 ./scripts/selection_sweep/sweeps/fill_sweep.sh
#
# Honors every SEL_* knob (see benches/selection_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=selection_fill
LABEL="selection_sweep fill plane"
PLOT_SCRIPT=fill_plot.py

export SEL_POOLS="${SEL_POOLS:-65536,1048576}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-40,60,80,90,95,99}"
export SEL_MIX="${SEL_MIX:-kernel}"
export SEL_CROSS="${SEL_CROSS:-20}"

source "$SCRIPT_DIR/_lib.sh"
KNOBS="pools=$SEL_POOLS util=$SEL_UTIL_PEAK mix=$SEL_MIX cross=$SEL_CROSS bare=$SEL_INCLUDE_BARE"

# Three contention regimes: uncontended, a quarter of the CPUs (one CCD on
# Zen4), the full machine.
resolve_threads() {
    python3 -c 'import os
n=len(os.environ["BENCH_CPU_LIST"].split(","))
print(",".join(str(t) for t in sorted({1, max(2, n // 4), n} if n > 1 else {1})))'
}

sel_dispatch "${1:-all}"
