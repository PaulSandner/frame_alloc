#!/usr/bin/env python3
"""Flatten target/criterion into one tidy CSV for the micro benches.

Covers all Criterion groups of the three targets `micro_buddy`,
`micro_freelist`, `micro_tiers` (they share one group namespace). Each row is
one benchmark point: median/mean/CI from estimates.json, plus distribution
columns (p50/p95/p99/max) from the raw per-sample op times in sample.json
(time[i]/iters[i]). Note the distribution semantics differ by mode: batched
(warm state-restoring) points sample *batch means*, per-op (cold / rebuilt)
points sample single ops — quote tails only from the latter.

The leading `machine` column lets per-machine CSVs be concatenated and faceted.

    python3 scripts/micro/to_csv.py --machine laptop \
        > benches/data/micro/laptop.csv
"""
import argparse, csv, json, re, signal, socket, sys
from pathlib import Path

signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # quiet `| head`

# group -> (study, temp, x_name)
GROUPS = {
    "scan_cost":        ("scan_cost",   "warm", "W"),
    "scan_cost_cold":   ("scan_cost",   "cold", "W"),
    "split_depth":      ("split_depth", "warm", "depth"),
    "split_depth_cold": ("split_depth", "cold", "depth"),
    "merge_scan":       ("merge_scan",  "warm", "L"),
    "merge_scan_cold":  ("merge_scan",  "cold", "L"),
    "ff_walk":          ("ff_walk",     "warm", "R"),
    "ff_walk_cold":     ("ff_walk",     "cold", "R"),
    "insert_pos":       ("insert_pos",  "warm", "R"),
    "coalesce":         ("coalesce",    "warm", "R"),
    "tier_hit":         ("tier_hit",    "warm", "cap"),
    "tier_period":      ("tier_period", "warm", "cap"),
    "depot_flush":      ("depot_flush", "warm", "depot_occ"),
}

PLACES = ("start", "mid", "end")
CASES = ("none", "left", "right", "both")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def parse_fn(name):
    """base, placement, case from the encoded function name."""
    toks = name.split("_")
    placement = next((t for t in toks if t in PLACES), "")
    case = next((t for t in toks if t in CASES), "")
    return toks[0], placement, case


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

    cols = ["machine", "group", "study", "temp", "candidate", "base", "placement",
            "case", "x_name", "x", "median_ns", "mean_ns", "ci_lo_ns", "ci_hi_ns",
            "p50_ns", "p95_ns", "p99_ns", "max_ns", "n_samples"]
    w = csv.DictWriter(sys.stdout, fieldnames=cols, lineterminator="\n")
    w.writeheader()

    for gname, (study, temp, x_name) in GROUPS.items():
        gdir = root / gname
        if not gdir.is_dir():
            continue
        for fdir in sorted(gdir.iterdir()):
            if not fdir.is_dir() or fdir.name == "report":
                continue
            base, placement, case = parse_fn(fdir.name)
            for xdir in sorted(fdir.iterdir()):
                est, smp = xdir / "new" / "estimates.json", xdir / "new" / "sample.json"
                if not est.exists() or not smp.exists():
                    continue
                row = {"machine": machine, "group": gname, "study": study, "temp": temp,
                       "candidate": fdir.name, "base": base, "placement": placement,
                       "case": case, "x_name": x_name, "x": xdir.name}
                row.update(point(est, smp))
                w.writerow(row)


if __name__ == "__main__":
    main()
