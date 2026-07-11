#!/usr/bin/env python3
"""Flatten target/criterion into one tidy CSV for the micro_init (boot-path) bench.

Specific to the init/cold-start bench: it knows that bench's group layout and
label encoding. Each row is one benchmark point: median/mean/CI from
estimates.json plus distribution columns (p50/p95/p99/max) from the raw per-sample
op-times in sample.json (time[i]/iters[i]).

Every init point is per-op (init mutates one-time state irreversibly), so its
p99/max *are* single-op tails and the Instant floor applies. The one exception is
`first_alloc`'s `*_warm` baseline rows, which sample state-restoring batch means
(`mode = batched`): their tails are not single-op and the floor does not apply.

Each Criterion point lives at
`<group>/<candidate>/<x>/new/{estimates,sample}.json`, where `candidate` is the
bench label (e.g. `bitmap`, `summary_end`, `bitmap_huge`, `sparse`) and `x` is
the numeric id swept for that label. The per-group axes are:

  * `series`   — the legend key (allocator base, or sparse/dense);
  * `variant`  — a secondary key where present (host placement, request size,
                 alloc kind), else empty;
  * `x` / `x_name` — the swept quantity (span frames, range count, occupancy %,
                 region count, donated frames).

The leading `machine` column lets per-machine CSVs be concatenated and faceted.

    python3 scripts/micro_init/to_csv.py --machine laptop \
        > benches/data/micro_init/laptop.csv
"""
import argparse, csv, json, re, signal, socket, sys
from pathlib import Path

signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # quiet `| head`

# group -> x_name (the swept quantity). All groups are per-op except the
# first_alloc `*_warm` rows, whose mode is decided per-candidate in `axes`.
GROUPS = {
    "init_span":       "span",
    "init_span_cold":  "span",
    "init_ranges":     "ranges",
    "init_host":       "ranges",
    "first_alloc":     "span",
    "alloc_scan":      "scan_order",
    "add_usable_boot": "donate_frames",
    "add_usable_live": "occupancy",
    "regioned_init":   "regions",
}

BASES = ("bitmap", "summary", "list", "freelist")
PLACES = ("start", "mid", "end")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def base_of(candidate):
    """The allocator base a candidate label starts with, or ''."""
    return next((b for b in BASES if candidate == b or candidate.startswith(b + "_")), "")


def axes(group, candidate, x):
    """Return (series, variant, mode) for a point.

    `series` is the primary legend key, `variant` a secondary key (placement /
    request size / alloc kind) or ''. `mode` is 'per_op' or 'batched'.
    """
    if group == "regioned_init":
        # candidate is `sparse` / `dense`; the swept id is REGIONS.
        return candidate, "", "per_op"
    base = base_of(candidate)
    suffix = candidate[len(base) + 1:] if candidate.startswith(base + "_") else ""
    if group == "first_alloc":
        # candidate `{base}_{base|huge|warm}`; warm is the batched baseline.
        mode = "batched" if suffix == "warm" else "per_op"
        return base, suffix, mode
    if group in ("init_host", "add_usable_boot"):
        # host placement (start/mid/end) or donated size (f1/m2/big).
        return base, suffix, "per_op"
    # init_span[_cold], init_ranges, add_usable_live: label is the base.
    return base, "", "per_op"


def pct(vals, q):
    if not vals:
        return ""
    return vals[min(len(vals) - 1, int(q * (len(vals) - 1)))]


def point(est_path, smp_path):
    est = json.loads(est_path.read_text())
    ci = est["median"]["confidence_interval"]
    smp = json.loads(smp_path.read_text())
    ops = sorted(t / it for t, it in zip(smp["times"], smp["iters"]) if it)
    return {
        "median_ns": est["median"]["point_estimate"], "mean_ns": est["mean"]["point_estimate"],
        "ci_lo_ns": ci["lower_bound"], "ci_hi_ns": ci["upper_bound"],
        "p50_ns": pct(ops, 0.50), "p95_ns": pct(ops, 0.95),
        "p99_ns": pct(ops, 0.99), "max_ns": ops[-1] if ops else "",
        "n_samples": len(ops),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("criterion_dir", nargs="?", default="target/criterion")
    ap.add_argument("--machine", help="machine nickname (default: hostname slug)")
    args = ap.parse_args()
    root = Path(args.criterion_dir)
    machine = args.machine or slug(socket.gethostname())

    cols = ["machine", "group", "mode", "candidate", "series", "variant",
            "x_name", "x", "median_ns", "mean_ns", "ci_lo_ns", "ci_hi_ns",
            "p50_ns", "p95_ns", "p99_ns", "max_ns", "n_samples"]
    w = csv.DictWriter(sys.stdout, fieldnames=cols, lineterminator="\n")
    w.writeheader()

    for gname, x_name in GROUPS.items():
        gdir = root / gname
        if not gdir.is_dir():
            continue
        for fdir in sorted(gdir.iterdir()):
            if not fdir.is_dir() or fdir.name == "report":
                continue
            for xdir in sorted(fdir.iterdir()):
                est, smp = xdir / "new" / "estimates.json", xdir / "new" / "sample.json"
                if not est.exists() or not smp.exists():
                    continue  # skips Criterion's per-value aggregate `report` dirs
                if not xdir.name.isdigit():
                    continue
                series, variant, mode = axes(gname, fdir.name, xdir.name)
                row = {"machine": machine, "group": gname, "mode": mode,
                       "candidate": fdir.name, "series": series, "variant": variant,
                       "x_name": x_name, "x": int(xdir.name)}
                row.update(point(est, smp))
                w.writerow(row)


if __name__ == "__main__":
    main()
