#!/usr/bin/env bash
#
# Layered concurrency-correctness verification for frame-alloc.
#
# Each layer covers what the others structurally cannot:
#
#   1. unit + doc tests (stable)   — functional correctness, sequential + a few
#                                    threaded stress tests.
#   2. ThreadSanitizer (real code) — runs the allocators over real pool memory and flags data
#                                    races on the schedules that actually execute.
#   3. Miri (UB / provenance)      — the only layer that checks the crate's core
#                                    unsafe contract: reinterpreting pool bytes as
#                                    AtomicUsize, the Provenance int<->ptr casts,
#                                    the builder's writes, and every base.add(idx)
#                                    being in-bounds / aligned / correctly
#                                    provenanced. Miri is ~100-1000x slow, so this runs
#                                    a curated subset; -Zmiri-permissive-provenance is
#                                    required because the *test harness* fakes
#                                    physical memory via exposed provenance.
#   4. audit (structural invariants) — compiles with --cfg audit, which enables
#                                    per-op assertions after every alloc/free,
#                                    across the unit tests AND the external
#                                    randomised occupancy oracle (the heaviest
#                                    sequence generator). Concurrent tests are skipped.
#
# Run all layers:   ./scripts/verify.sh
# Run one layer:    ./scripts/verify.sh tsan   (or: tests | miri | audit)
set -euo pipefail
cd "$(dirname "$0")/.."

run_tests() {
    echo "== unit + doc tests (stable) =="
    cargo test --features stats
}

run_tsan() {
    echo "== ThreadSanitizer — data-race check on the real allocators =="
    local target
    target=$(rustc -vV | sed -n 's/host: //p')
    # The concurrency tests live in the external `conformance` suite (one set,
    # run against all three allocators); `-- concurrent` restricts both the lib
    # and that binary to the threaded tests.
    RUSTFLAGS="-Zsanitizer=thread" \
        cargo +nightly test -Zbuild-std --target "$target" --features stats \
        --lib --test conformance -- concurrent
}

# Curated white-box unit tests (in src/tests, so reachable via --lib) that
# exercise the crate's core unsafe.
MIRI_TESTS=(
    coalesce_left_right_both
    hhdm_round_trip
    large_page_aligned_alloc
    managed_frames_not_written
    phantom_origin
)

run_miri() {
    echo "== Miri — UB / provenance check on the real allocators (curated subset) =="
    MIRIFLAGS="-Zmiri-permissive-provenance" \
        cargo +nightly miri test --lib --features stats -- "${MIRI_TESTS[@]}"
}

run_audit() {
    echo "== audit — per-op structural invariant check (sequential tests) =="
    # No --lib: the heaviest per-op exerciser is the external `property` oracle,
    # so audit spans the unit tests and the integration suites.
    RUSTFLAGS="--cfg audit" cargo test --features stats -- --skip concurrent
}

case "${1:-all}" in
    tests) run_tests ;;
    tsan) run_tsan ;;
    miri) run_miri ;;
    audit) run_audit ;;
    all)
        run_tests
        run_tsan
        run_miri
        run_audit
        echo "All verification layers passed."
        ;;
    *)
        echo "usage: $0 [all|tests|tsan|miri|audit]" >&2
        exit 2
        ;;
esac
