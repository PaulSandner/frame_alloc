# Shared bench/meta plumbing for the regioned_sweep profile scripts.
#
# A profile script sets STUDY (data-dir + meta name) and its REG_* defaults, then
# `source`s this file and calls `reg_dispatch "$@"`. Mirrors the selection_sweep
# sweep scripts: per-machine CSV/meta/log, host preflight, provenance capture.
#
# There are no regioned plot scripts yet, so `plot`/`all` stop after bench+meta
# and note that figures are a follow-up.

: "${STUDY:?_lib.sh: STUDY must be set by the caller}"
DATA="benches/data/$STUDY"
MACHINE="${MACHINE:-$(hostname | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')}"
CSV="$DATA/$MACHINE.csv"
META="$DATA/$MACHINE.meta.json"
LOG="$DATA/$MACHINE.log"
FLOOR=""

# Shared knob defaults common to every profile.
export REG_REPS="${REG_REPS:-7}"
export REG_UTIL_FLOOR="${REG_UTIL_FLOOR:-50}"
export REG_UTIL_CYCLES="${REG_UTIL_CYCLES:-0}"
export REG_OPS_PER_FRAME="${REG_OPS_PER_FRAME:-2}"
export REG_MAX_OPS="${REG_MAX_OPS:-4000000}"
export REG_DEATH="${REG_DEATH:-30}"
export REG_RAM_CAP="${REG_RAM_CAP:-1048576}"
export REG_INCLUDE_BARE="${REG_INCLUDE_BARE:-1}"
export BENCH_MIN_RUNTIME_MS="${BENCH_MIN_RUNTIME_MS:-500}"
export BENCH_LATENCY_SAMPLES="${BENCH_LATENCY_SAMPLES:-10000}"
export BENCH_CELL_BUDGET_S="${BENCH_CELL_BUDGET_S:-90}"
export BENCH_IMPRACTICAL_SKIP="${BENCH_IMPRACTICAL_SKIP:-2}"
export BENCH_ORDER_SEED="${BENCH_ORDER_SEED:-2974628459203128626}"

run_bench() {
    echo "== regioned_sweep [$STUDY] -> $CSV =="
    echo "   regions=$REG_REGIONS layout=$REG_LAYOUT pools=$REG_POOLS mix=$REG_MIX \
cross=$REG_CROSS flows=${REG_FLOWS:-symmetric} util=$REG_UTIL_PEAK bare=$REG_INCLUDE_BARE"
    mkdir -p "$DATA"
    export BENCH_CPU_LIST="${BENCH_CPU_LIST:-}"
    BENCH_CPU_LIST="$(python3 scripts/bench_preflight.py)"
    export BENCH_CPU_LIST
    if [ -z "${REG_THREADS:-}" ]; then
        REG_THREADS="$(python3 -c 'import os
n=len(os.environ["BENCH_CPU_LIST"].split(",")); v=[]; x=1
while x <= n: v.append(str(x)); x *= 2
print(",".join(v))')"
        export REG_THREADS
    fi
    export BENCH_RUN_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local tmp_csv tmp_log
    tmp_csv="$(mktemp "$DATA/.${MACHINE}.csv.XXXXXX")"
    tmp_log="$(mktemp "$DATA/.${MACHINE}.log.XXXXXX")"
    trap 'rm -f "$tmp_csv" "$tmp_log"' RETURN
    REG_FORMAT=csv cargo bench --features stats --bench regioned_sweep \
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
    local args=(--name "$STUDY" --env-prefix REG_ --env-prefix BENCH_ --machine "$MACHINE")
    [ -n "$FLOOR" ] && args+=(--instant-floor-ns "$FLOOR")
    local tmp_meta
    tmp_meta="$(mktemp "$DATA/.${MACHINE}.meta.XXXXXX")"
    python3 scripts/capture_meta.py "${args[@]}" > "$tmp_meta"
    python3 -m json.tool "$tmp_meta" >/dev/null
    mv "$tmp_meta" "$META"
}

reg_dispatch() {
    case "${1:-all}" in
        bench) run_bench ;;
        meta) run_meta ;;
        plot)
            echo "regioned_sweep: no plot scripts yet — CSV is at $CSV (figures are a follow-up)." >&2
            ;;
        all)
            run_bench
            echo "$STUDY artifacts written for machine: $MACHINE (plotting is a follow-up)."
            ;;
        *)
            echo "usage: $0 [all|bench|meta]   (env: MACHINE, REG_*, BENCH_MAX_THREADS)" >&2
            exit 2
            ;;
    esac
}
