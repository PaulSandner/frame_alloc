#!/usr/bin/env python3
"""Fail if a workload-sweep CSV is truncated or structurally inconsistent."""

import csv
import sys
from collections import defaultdict


REQUIRED = {
    "alloc", "wrapper", "pool_frames", "threads", "mix", "class", "rep",
    "seed", "status", "observed", "samples", "attempt_mops", "success_mops",
    "workload_iter_mops", "prefill_fill_pct", "mean_fill_pct", "p50_fill_pct",
    "p95_fill_pct", "peak_fill_pct", "final_fill_pct",
    "handoff_actual_pct", "free_handoffs", "free_decisions",
}


def main(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED - set(reader.fieldnames or ())
        if missing:
            raise SystemExit(f"missing columns: {sorted(missing)}")
        n_cols = len(reader.fieldnames)
        rows = list(reader)
    if not rows:
        raise SystemExit("CSV contains no data rows")
    # DictReader signals a field-count mismatch two ways: a row with more fields
    # than the header collects the surplus under the key `None`; a short row
    # (e.g. a truncated final line) leaves the missing columns as `None` values.
    for i, row in enumerate(rows, start=2):  # data starts on physical line 2
        if None in row:
            raise SystemExit(f"line {i}: more fields than the {n_cols}-column header")
        if None in row.values():
            missing = [k for k, v in row.items() if v is None]
            raise SystemExit(f"line {i}: fewer fields than header (truncated row); "
                             f"missing {missing}")
        observed, retained = int(row["observed"]), int(row["samples"])
        handoffs, decisions = int(row["free_handoffs"]), int(row["free_decisions"])
        if handoffs > decisions:
            raise SystemExit(f"line {i}: handoffs {handoffs} exceed decisions {decisions}")
        actual = row["handoff_actual_pct"]
        expected_actual = "" if decisions == 0 else f"{100 * handoffs / decisions:.1f}"
        if actual != expected_actual:
            raise SystemExit(
                f"line {i}: handoff_actual_pct {actual!r}, expected {expected_actual!r}"
            )
        if retained > observed:
            raise SystemExit(
                f"line {i}: retained samples {retained} exceed observed {observed}"
            )
        if row["status"] == "ok":
            expected = (("p50_ns", 100), ("p99_ns", 1000), ("p999_ns", 10000))
            for field, minimum in expected:
                present = row[field] != ""
                if present != (retained >= minimum):
                    raise SystemExit(
                        f"line {i}: {field} presence is inconsistent with "
                        f"{retained} retained samples (threshold {minimum})"
                    )

    groups = defaultdict(list)
    axes = ["alloc", "wrapper", "pool_frames", "threads", "mix", "rep"]
    for row in rows:
        extra = (row.get("cross_cpu", ""), row.get("flow", ""),
                 row.get("handoff_pct", ""), row.get("util_peak_pct", ""))
        groups[tuple(row[k] for k in axes) + extra].append(row)
    bad = []
    for key, group in groups.items():
        classes = {row["class"] for row in group}
        statuses = {row["status"] for row in group}
        seeds = {row["seed"] for row in group}
        if len(group) != 9 or len(classes) != 9 or len(statuses) != 1 or len(seeds) != 1:
            bad.append((key, len(group), len(classes), statuses, seeds))
    if bad:
        raise SystemExit(f"{len(bad)} incomplete/inconsistent repetition groups; first={bad[0]}")
    print(f"validated {len(rows)} rows in {len(groups)} candidate repetitions")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: validate_sweep_csv.py FILE.csv")
    main(sys.argv[1])
