#!/usr/bin/env python3
"""Flatten target/criterion into one tidy CSV for the micro_regioned bench.

Specific to the regioned-wrapper bench (it knows that bench's group layout and
label encoding). Each row is one benchmark point: median/mean/CI from
estimates.json, plus distribution columns (p50/p95/p99/max) from the raw
per-sample op-times in sample.json (time[i]/iters[i]).

The distribution semantics differ by measurement mode: the batched groups
(state-restoring round trips or OOM probes) sample *batch means*, so their
p99/max are not single-op tails and the Instant floor does not apply; only
`free_route` and `add_usable_route` are per-op (single-op tails, floor applies).

Each Criterion point lives at
`<group>/<candidate>/<x>/new/{estimates,sample}.json`, where `candidate` is the
bench label (e.g. `owner_end`, `r8`, `fits_one`) and `x` is the numeric id
swept for that label. The regioned-bench axes are derived per group:

  * `regions`  — the region count (the sweep id for every group except
                 fallback_depth, where it is baked into the `r{N}` label);
  * `depth`    — the fallback probe depth (fallback_depth's sweep id);
  * `placement`— owner / hit / target position (start/mid/end), where present;
  * `series`   — the legend key for that group (candidate role / request size).

The leading `machine` column lets per-machine CSVs be concatenated and faceted.

    python3 scripts/micro_regioned/to_csv.py --machine laptop \
        > benches/data/micro_regioned/laptop.csv
"""
import argparse, csv, json, re, signal, socket, sys
from pathlib import Path

signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # quiet `| head`

# group -> (mode, primary x_name). `mode` is "batched" (batch-mean points) or
# "per_op" (single-op points: tail band + Instant floor apply).
GROUPS = {
    "local_hit":                ("batched", "regions"),
    "fallback_depth":           ("batched", "depth"),
    "fallback_fail":            ("batched", "regions"),
    "free_route":               ("per_op",  "regions"),
    "add_usable_route":         ("per_op",  "regions"),
    "chain_depth":              ("batched", "regions"),
    "pinned_region":            ("batched", "regions"),
    "largest_request_boundary": ("batched", "regions"),
}

PLACES = ("start", "mid", "end")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def axes(group, candidate, x):
    """series, placement, regions, depth from the group + label + swept id."""
    place = next((p for p in PLACES if candidate.endswith(p)), "")
    if group == "fallback_depth":
        # label `r{N}` encodes the region count; the swept id is the depth.
        regions = int(candidate[1:]) if candidate[1:].isdigit() else ""
        return f"R={regions}", "", regions, int(x)
    if group == "add_usable_route":
        # label `{size}_{place}`; size in {f1 (one frame), m2 (2 MiB)}.
        return candidate.split("_")[0], place, int(x), ""
    if group in ("free_route", "chain_depth", "pinned_region"):
        # placement-keyed (chain_depth also has a placement-less `fail` row).
        series = place if place else candidate
        return series, place, int(x), ""
    # local_hit {bare,regioned}, fallback_fail {base,huge},
    # largest_request_boundary {fits_one,spans_regions}: the label *is* the series.
    return candidate, "", int(x), ""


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

    cols = ["machine", "group", "mode", "candidate", "series", "placement",
            "regions", "depth", "x_name", "x", "median_ns", "mean_ns",
            "ci_lo_ns", "ci_hi_ns", "p50_ns", "p95_ns", "p99_ns", "max_ns",
            "n_samples"]
    w = csv.DictWriter(sys.stdout, fieldnames=cols, lineterminator="\n")
    w.writeheader()

    for gname, (mode, x_name) in GROUPS.items():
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
                series, placement, regions, depth = axes(gname, fdir.name, xdir.name)
                x = depth if x_name == "depth" else regions
                row = {"machine": machine, "group": gname, "mode": mode,
                       "candidate": fdir.name, "series": series, "placement": placement,
                       "regions": regions, "depth": depth, "x_name": x_name, "x": x}
                row.update(point(est, smp))
                w.writerow(row)


if __name__ == "__main__":
    main()
