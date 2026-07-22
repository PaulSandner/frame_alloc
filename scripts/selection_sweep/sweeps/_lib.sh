# Shared bench/meta/plot plumbing for the selection_sweep profile scripts.
#
# A profile script sets STUDY (data-dir + default meta name) and its grid SEL_*
# defaults, then `source`s this file and calls `sel_dispatch "$@"`. Mirrors the
# regioned_sweep/depot_sweep sweep scripts: per-machine CSV/meta/log, host
# preflight, provenance capture. A profile customizes the banner/output via the
# LABEL / KNOBS / DONE_MSG / META_NAME / PLOT_SCRIPT vars, and the few profiles
# that need a non-standard step redefine resolve_threads (or run_bench/run_plot)
# after sourcing this file, before dispatch.
#
: "${STUDY:?_lib.sh: STUDY must be set by the caller}"
DATA="benches/data_new/$STUDY"
HERE=scripts/selection_sweep
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"
LOG="$DATA/$MACHINE.log"
FLOOR=""

# Per-profile presentation knobs (overridable by the caller before sourcing).
META_NAME="${META_NAME:-$STUDY}"
PLOT_SCRIPT="${PLOT_SCRIPT:-plot.py}"
LABEL="${LABEL:-$STUDY}"
DONE_MSG="${DONE_MSG:-$STUDY artifacts written}"
# KNOBS is optional — a second banner line describing the swept axes.

# Knob defaults common to every profile (the grid axes stay in each script).
export SEL_REPS="${SEL_REPS:-7}"
export SEL_UTIL_CYCLES="${SEL_UTIL_CYCLES:-0}"
export SEL_UTIL_FLOOR="${SEL_UTIL_FLOOR:-50}"
export SEL_OPS_PER_FRAME="${SEL_OPS_PER_FRAME:-2}"
export SEL_MAX_OPS="${SEL_MAX_OPS:-4000000}"
export SEL_DEATH="${SEL_DEATH:-30}"
export SEL_RAM_CAP="${SEL_RAM_CAP:-1048576}"
export SEL_INCLUDE_BARE="${SEL_INCLUDE_BARE:-1}"
export BENCH_MIN_RUNTIME_MS="${BENCH_MIN_RUNTIME_MS:-500}"
export BENCH_LATENCY_SAMPLES="${BENCH_LATENCY_SAMPLES:-10000}"
export BENCH_CELL_BUDGET_S="${BENCH_CELL_BUDGET_S:-90}"
export BENCH_WARMUP_PCT="${BENCH_WARMUP_PCT:-100}"
export BENCH_IMPRACTICAL_SKIP="${BENCH_IMPRACTICAL_SKIP:-2}"
export BENCH_ORDER_SEED="${BENCH_ORDER_SEED:-2974628459203128626}"

# Default thread ladder: powers of two up to the host CPU count. Profiles that
# need a different ladder redefine this after sourcing _lib.sh.
resolve_threads() {
    python3 -c 'import os
n=len(os.environ["BENCH_CPU_LIST"].split(",")); v=[]; x=1
while x <= n: v.append(str(x)); x *= 2
print(",".join(v))'
}

run_bench() {
    echo "== $LABEL -> $CSV =="
    [ -n "${KNOBS:-}" ] && echo "   $KNOBS"
    mkdir -p "$DATA"
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST
    if [ -z "${SEL_THREADS:-}" ]; then
        SEL_THREADS="$(resolve_threads)"
        export SEL_THREADS
    fi
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local tmp_csv tmp_log
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    tmp_log="$(mktemp "$DATA/.${MACHINE}.log.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_log"' RETURN
    SEL_FORMAT=csv cargo bench --features stats --bench selection_sweep \
        > "$tmp_csv" 2> >(tee "$tmp_log" >&2)
    FLOOR="$(grep -oP 'instant_floor_ns=\K[0-9]+' "$tmp_log" | head -1 || true)"
    export BENCH_RUN_FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mv "$tmp_csv" "$CSV"
    mv "$tmp_log" "$LOG"
    trap - RETURN
    echo "   $(($(wc -l < "$CSV") - 1)) rows  [machine: $MACHINE]  floor=${FLOOR:-?}ns"
    run_meta
}

run_meta() {
    echo "== capture provenance -> $META =="
    mkdir -p "$DATA"
    local args=(--name "$META_NAME" --env-prefix SEL_ --env-prefix BENCH_ --machine "$MACHINE")
    [ -n "$FLOOR" ] && args+=(--instant-floor-ns "$FLOOR")
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py "${args[@]}" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
}

run_plot() {
    echo "== render figures (all machines in $DATA) -> figures/$STUDY/ =="
    python3 "$HERE/plots/$PLOT_SCRIPT" "$DATA" "figures/$STUDY/"
}

sel_dispatch() {
    case "${1:-all}" in
        bench) run_bench ;;
        plot) run_plot ;;
        all)
            run_bench; run_plot
            echo "$DONE_MSG for machine: $MACHINE"
            ;;
        *)
            echo "usage: $0 [all|bench|plot]   (env: MACHINE, SEL_*, BENCH_MAX_THREADS)" >&2
            exit 2
            ;;
    esac
}
