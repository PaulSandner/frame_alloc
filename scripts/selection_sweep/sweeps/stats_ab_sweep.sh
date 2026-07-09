#!/usr/bin/env bash
#
# Stats-feature overhead A/B (write-up plan §7.2).
#
# Every timed dataset is collected with `--features stats`, which gates the
# per-operation counters and fragmentation accounting in all backends and
# wrappers. This run quantifies the hot-path cost of exactly those gated
# counters by driving the SAME selection_sweep workload through two binaries —
# one built with `--features stats`, one without — over a hot-path-dominated
# cell set, and reporting the paired within-pass throughput ratio and tail
# deltas.
#
# The two binaries are built once up front and their executables are invoked
# directly (the benches are `harness = false`), so the two arms interleave
# without rebuilds. Seeds are BASE_SEED-derived, so both arms replay identical
# op streams and the comparison is paired by construction (per candidate × cell
# × rep × class).
#
# Arms are interleaved across three passes to bound thermal/frequency drift:
#   stats(p1) nostats(p1) stats(p2) nostats(p2) stats(p3) nostats(p3)
# Drift shows up as pass-to-pass movement within an arm; the quoted overhead is
# the paired within-pass ratio.
#
#   bench -> benches/data/stats_overhead/<machine>.{stats,nostats}.p<N>.csv
#   meta  -> benches/data/stats_overhead/<machine>.meta.json
#   plot  -> figures/stats_overhead/   (stats_overhead.py: table + bar figure)
#
# This run is TIMED, so — unlike the frag runs — BENCH_ALLOW_UNSTABLE_CPU must
# NOT be set: the standard preflight (pinned CPUs, performance governor, no
# turbo) is required.
#
# Before running:
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
#
# Run all steps:     ./scripts/selection_sweep/sweeps/stats_ab_sweep.sh          (or: all)
# One step:          ./scripts/selection_sweep/sweeps/stats_ab_sweep.sh bench|plot
# Override machine:  MACHINE=zen4 ./scripts/selection_sweep/sweeps/stats_ab_sweep.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

HERE=scripts/selection_sweep
DATA=benches/data/stats_overhead
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
META="$DATA/$MACHINE.meta.json"
FLOOR=""

# Number of interleaved passes (stats/nostats alternation).
PASSES="${AB_PASSES:-3}"

# Hot-path-dominated cell set, where the relative counter cost is largest. One
# committed pool; threads 1 + host max; base/kernel mixes; cross 0/20; fixed
# mid-fill; four bare backends + their depot wrappers (no external anchors).
export SEL_POOLS="${SEL_POOLS:-65536}"
export SEL_MIX="${SEL_MIX:-base,kernel}"
export SEL_CROSS="${SEL_CROSS:-0,20}"
export SEL_UTIL_PEAK="${SEL_UTIL_PEAK:-70}"
export SEL_UTIL_CYCLES="${SEL_UTIL_CYCLES:-0}"
export SEL_UTIL_FLOOR="${SEL_UTIL_FLOOR:-50}"
export SEL_DEATH="${SEL_DEATH:-30}"
export SEL_OPS_PER_FRAME="${SEL_OPS_PER_FRAME:-2}"
export SEL_MAX_OPS="${SEL_MAX_OPS:-4000000}"
export SEL_REPS="${SEL_REPS:-7}"
export SEL_INCLUDE_BARE="${SEL_INCLUDE_BARE:-1}"
export SEL_NO_ANCHORS="${SEL_NO_ANCHORS:-1}"
export SEL_RAM_CAP="${SEL_RAM_CAP:-1048576}"
export BENCH_MIN_RUNTIME_MS="${BENCH_MIN_RUNTIME_MS:-500}"
export BENCH_LATENCY_SAMPLES="${BENCH_LATENCY_SAMPLES:-10000}"
export BENCH_CELL_BUDGET_S="${BENCH_CELL_BUDGET_S:-90}"
export BENCH_IMPRACTICAL_SKIP="${BENCH_IMPRACTICAL_SKIP:-2}"
export BENCH_ORDER_SEED="${BENCH_ORDER_SEED:-2974628459203128626}"

# threads 1 + host max, unless SEL_THREADS is set explicitly.
default_threads() {
    python3 -c 'import os
n = len(os.environ["BENCH_CPU_LIST"].split(","))
print("1" if n <= 1 else f"1,{n}")'
}

# Resolve the compiled bench executable for a given feature set. The two feature
# sets hash to distinct artifacts under the shared target dir, so both coexist.
bench_bin() {
    cargo bench --no-run "$@" --bench selection_sweep --message-format=json 2>/dev/null \
        | jq -r 'select(.reason=="compiler-artifact" and .target.name=="selection_sweep" and .executable!=null) | .executable' \
        | tail -1
}

run_bench() {
    echo "== stats-feature overhead A/B -> $DATA/$MACHINE.{stats,nostats}.p*.csv =="
    echo "   pool=$SEL_POOLS mix=$SEL_MIX cross=$SEL_CROSS util=$SEL_UTIL_PEAK reps=$SEL_REPS passes=$PASSES"
    mkdir -p "$DATA"

    # Timed run: the standard preflight guards CPU state (no unstable-CPU override).
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST
    if [ -z "${SEL_THREADS:-}" ]; then
        SEL_THREADS="$(default_threads)"
        export SEL_THREADS
    fi

    echo "== build both arms up front =="
    local stats_bin nostats_bin
    stats_bin="$(bench_bin --features stats)"
    nostats_bin="$(bench_bin)"
    [ -n "$stats_bin" ] && [ -n "$nostats_bin" ] || { echo "failed to resolve bench binaries" >&2; exit 1; }
    [ "$stats_bin" != "$nostats_bin" ] || { echo "stats/nostats resolved to the same binary" >&2; exit 1; }
    echo "   stats   -> $stats_bin"
    echo "   nostats -> $nostats_bin"

    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local p
    for ((p = 1; p <= PASSES; p++)); do
        run_arm "stats"   "$stats_bin"   "$p"
        run_arm "nostats" "$nostats_bin" "$p"
    done
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

    # Provenance: the pass/arm layout is recorded in AB_-prefixed env so it lands
    # in the meta JSON.
    export AB_ARMS="stats,nostats"
    export AB_PASSES="$PASSES"
    export AB_LAYOUT="interleaved: stats(p1) nostats(p1) ... stats(p${PASSES}) nostats(p${PASSES})"
    export AB_STATS_BIN="$stats_bin"
    export AB_NOSTATS_BIN="$nostats_bin"
    run_meta
    echo "stats_overhead artifacts written for machine: $MACHINE"
}

# One arm of one pass: run the resolved binary, capture CSV + the instant floor.
run_arm() {
    local arm="$1" bin="$2" pass="$3"
    local out="$DATA/$MACHINE.$arm.p$pass.csv"
    echo "== pass $pass / arm $arm -> $out =="
    local tmp_csv tmp_log
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.$arm.p$pass.csv.XXXXXX")"
    tmp_log="$(mktemp "$DATA/.${MACHINE}.$arm.p$pass.log.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_log"' RETURN
    SEL_FORMAT=csv "$bin" > "$tmp_csv" 2> >(tee "$tmp_log" >&2)
    # Keep the stats-arm floor for the meta (nostats has no per-call clock note
    # of interest; either is representative of the host).
    local floor
    floor="$(grep -oP 'instant_floor_ns=\K[0-9]+' "$tmp_log" | head -1 || true)"
    [ -n "$floor" ] && FLOOR="$floor"
    mv "$tmp_csv" "$out"
    trap - RETURN
    echo "   $(($(wc -l < "$out") - 1)) rows"
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local args=(--name stats_overhead --env-prefix SEL_ --env-prefix BENCH_ --env-prefix AB_ --machine "$MACHINE")
    [ -n "$FLOOR" ] && args+=(--instant-floor-ns "$FLOOR")
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py "${args[@]}" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
}

run_plot() {
    echo "== paired analysis + figure (all machines in $DATA) -> figures/stats_overhead/ =="
    python3 "$HERE/plots/stats_overhead.py" "$DATA" figures/stats_overhead/
}

case "${1:-all}" in
    bench) run_bench ;;
    plot) run_plot ;;
    all)
        run_bench; run_plot
        ;;
    *)
        echo "usage: $0 [all|bench|plot]   (env: MACHINE, SEL_*, AB_PASSES)" >&2
        exit 2
        ;;
esac
