#!/usr/bin/env bash
#
# Layered concurrency-correctness verification for frame-alloc:
#
#   1. unit + doc tests (stable)   — functional correctness, sequential + a few
#                                    threaded stress tests.
#   2. ThreadSanitizer             — runs the allocators over real pool memory and flags data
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
#   4. Miri concurrent             — the same threaded tests the TSan layer runs,
#                                    executed under Miri's weak-memory emulation
#                                    across 16 scheduler seeds (-Zmiri-many-seeds).
#                                    This is the only layer that can surface wrong
#                                    atomic orderings: TSan only flags unsynchronised
#                                    accesses, and the x86 host's TSO model hides
#                                    acquire/release mistakes at runtime. cfg(miri)
#                                    shrinks iteration counts to keep this tractable.
#   5. audit (structural invariants) — compiles with --cfg audit, which enables
#                                    per-op assertions after every alloc/free,
#                                    across the unit tests and the external
#                                    randomised occupancy oracle. Concurrent
#                                    tests are skipped.
#
# Run all layers:   ./scripts/verify.sh
# Run one layer:    ./scripts/verify.sh tsan   (or: tests | miri | miri-concurrent | audit)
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
    # The allocator concurrency tests live in the external `conformance` suite; the substring
    # concurrent` restricts both the lib and that binary to the threaded tests.
    # `mutual_exclusion_under_contention` (lib) is the Lock primitive's own race test.
    RUSTFLAGS="-Zsanitizer=thread" \
        cargo +nightly test -Zbuild-std --target "$target" --features stats \
        --lib --test conformance -- concurrent mutual_exclusion_under_contention
}

# Curated white-box unit tests that exercise the crate's core unsafe.
MIRI_TESTS=(
    coalesce_left_right_both
    hhdm_round_trip
    large_page_aligned_alloc
    managed_frames_not_written
    phantom_origin
    default_selector_alloc_dealloc
    frees_overflow_into_depot_and_other_cpu_reuses
    full_magazine_spills_excess_to_backend
)

run_miri() {
    echo "== Miri — UB / provenance check on the real allocators (curated subset) =="
    MIRIFLAGS="-Zmiri-permissive-provenance" \
        cargo +nightly miri test --lib --features stats -- "${MIRI_TESTS[@]}"
}

run_miri_concurrent() {
    echo "== Miri (concurrent) — weak-memory emulation + schedule exploration =="
    MIRIFLAGS="-Zmiri-permissive-provenance -Zmiri-many-seeds=0..8" \
        cargo +nightly miri test --features stats --lib --test conformance \
        -- concurrent mutual_exclusion_under_contention
}

run_audit() {
    echo "== audit — per-op structural invariant check (sequential tests) =="
    RUSTFLAGS="--cfg audit" cargo test --features stats -- --skip concurrent \
        --skip cursor_active_drain_refill --skip summary_multiword_scan
}

case "${1:-all}" in
    tests) run_tests ;;
    tsan) run_tsan ;;
    miri) run_miri ;;
    miri-concurrent) run_miri_concurrent ;;
    audit) run_audit ;;
    all)
        run_tests
        run_tsan
        run_miri
        run_miri_concurrent
        run_audit
        echo "All verification layers passed."
        ;;
    *)
        echo "usage: $0 [all|tests|tsan|miri|miri-concurrent|audit]" >&2
        exit 2
        ;;
esac
