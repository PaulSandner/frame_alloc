#!/usr/bin/env python3
"""Flatten target/criterion into one tidy CSV for the summary_gate benches.

Specific to the summary_gate bench (it knows that bench's group layout and
function-name encoding). Each row is one benchmark point: median/mean/CI from
estimates.json, plus distribution columns (p50/p95/p99/max) from the raw
per-sample op-times in sample.json (time[i]/iters[i]).

The leading `machine` column lets per-machine CSVs be concatenated and faceted.

    python3 scripts/summary_gate/to_csv.py --machine laptop \
        > benches/data/summary_gate/laptop.csv
"""
import argparse, csv, json, re, signal, socket, sys
from pathlib import Path

signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # quiet `| head`

GROUPS = {
    "summary_scan":        ("summary", "warm", "W"),
    "summary_scan_cold":   ("summary", "cold", "W"),
    "cursor_scan":         ("cursor",  "warm", "S"),
    "summary_contention":  ("summary", "warm", "threads"),
    "cursor_contention":   ("cursor",  "warm", "threads"),
}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def parse_fn(name):
    """variant, placement, fill, s, w from the encoded function name."""
    variant = "on" if "_on" in name else "off"
    placement = next((p for p in ("start", "mid", "end") if p in name), "")
    fill = (re.search(r"_f(\d+)", name) or [None, ""])[1] if "_f" in name else ""
    s = (re.search(r"_s(\d+)", name) or [None, ""])[1] if "_s" in name else ""
    w = (re.search(r"_w(\d+)", name) or [None, ""])[1] if "_w" in name else ""
    return variant, placement, fill, s, w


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

    cols = ["machine", "group", "gate", "variant", "temp", "placement", "fill", "s", "w",
            "x_name", "x", "median_ns", "mean_ns", "ci_lo_ns", "ci_hi_ns",
            "p50_ns", "p95_ns", "p99_ns", "max_ns", "n_samples"]
    w = csv.DictWriter(sys.stdout, fieldnames=cols, lineterminator="\n")
    w.writeheader()

    for gname, (gate, temp, x_name) in GROUPS.items():
        gdir = root / gname
        if not gdir.is_dir():
            continue
        for fdir in sorted(gdir.iterdir()):
            if not fdir.is_dir() or fdir.name == "report":
                continue
            variant, placement, fill, s, w_value = parse_fn(fdir.name)
            for xdir in sorted(fdir.iterdir()):
                est, smp = xdir / "new" / "estimates.json", xdir / "new" / "sample.json"
                if not est.exists() or not smp.exists():
                    continue
                row = {"machine": machine, "group": gname, "gate": gate, "variant": variant,
                       "temp": temp, "placement": placement, "fill": fill, "s": s, "w": w_value,
                       "x_name": x_name, "x": xdir.name}
                row.update(point(est, smp))
                w.writerow(row)


if __name__ == "__main__":
    main()
