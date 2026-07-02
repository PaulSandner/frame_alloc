#!/usr/bin/env bash
#
# Pipeline for the deterministic footprint report.
#
# `benches/footprint.rs` is a pure metadata/accounting report, so this script
# does not persist per-machine CSVs under benches/data. It runs the bench into a
# temporary CSV and writes figures directly to figures/footprint/.
#
# Run and plot:      ./scripts/footprint/measure.sh          (or: all|plot)
# CSV only:          ./scripts/footprint/measure.sh csv > /tmp/footprint.csv
# Replot saved CSV:  python3 scripts/footprint/plot.py /tmp/footprint.csv figures/footprint/
#
# Honors FOOT_* knobs from benches/footprint.rs, primarily FOOT_POOLS.
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE=scripts/footprint
OUT=figures/footprint
TMP=""

cleanup() {
    [ -z "$TMP" ] || rm -f "$TMP"
}
trap cleanup EXIT

run_csv() {
    FOOT_FORMAT=csv cargo bench --features stats --bench footprint
}

run_plot() {
    echo "== footprint -> $OUT/ =="
    mkdir -p "$OUT"
    TMP="$(mktemp)"
    run_csv > "$TMP"
    echo "   $(($(wc -l < "$TMP") - 1)) rows"
    python3 "$HERE/plot.py" "$TMP" "$OUT"
}

case "${1:-all}" in
    all|plot)
        run_plot
        echo "footprint figures refreshed"
        ;;
    bench|csv)
        run_csv
        ;;
    *)
        echo "usage: $0 [all|plot|bench|csv]   (env: FOOT_POOLS)" >&2
        exit 2
        ;;
esac
