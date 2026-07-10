#!/usr/bin/env bash
#
# regioned_sweep — fallback pressure + contiguity (Profiles 2 & 5).
#
#   1. bench — run the sweep      -> benches/data/regioned_fallback/<machine>.csv
#   2. meta  — capture provenance -> benches/data/regioned_fallback/<machine>.meta.json
#
# Forces the home region to deplete while other regions still have space: few
# threads (few home regions) against a high region count means allocation piles on
# a handful of homes and work-steals round-robin through the rest. Combined with a
# huge-heavy mix at high fill it also drives the contiguity story — a single
# allocation cannot span regions, so as each smaller per-region pool fills the huge
# path can fail even though aggregate free memory is ample. This is the main
# negative-result profile: read hp_success_pct and huge_alloc_* against final fill.
# Equal vs. asymmetric layout exposes small-region starvation and hot->cold
# fallback.
#
# The region-internal fallback rate/depth are not directly observable (see the
# module header); they are inferred from the layout plus the latency cliff and
# huge-success collapse.
#
# Per-machine files (named by $MACHINE, default: hostname slug).
#
# Before running (quiet the CPU for stable tails):
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/regioned_sweep/sweeps/fallback_sweep.sh            (or: all)
# One step:          ./scripts/regioned_sweep/sweeps/fallback_sweep.sh bench|meta
# Override machine:  MACHINE=desktop ./scripts/regioned_sweep/sweeps/fallback_sweep.sh all
#
# Honors every REG_* knob (see benches/regioned_sweep.rs) and BENCH_MAX_THREADS /
# BENCH_CELL_BUDGET_S.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

STUDY=regioned_fallback
export REG_REGIONS="${REG_REGIONS:-8}"
export REG_LAYOUT="${REG_LAYOUT:-equal,asym}"
export REG_POOLS="${REG_POOLS:-262144}"
export REG_THREADS="${REG_THREADS:-1,4}"
export REG_MIX="${REG_MIX:-huge}"
export REG_CROSS="${REG_CROSS:-0}"
export REG_FLOWS="${REG_FLOWS:-symmetric}"
export REG_UTIL_PEAK="${REG_UTIL_PEAK:-90}"

source "$SCRIPT_DIR/_lib.sh"
reg_dispatch "${1:-all}"
