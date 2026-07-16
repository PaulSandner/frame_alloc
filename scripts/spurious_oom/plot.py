#!/usr/bin/env python3
"""Render spurious-OOM retry sweep figures from raw per-repetition CSV rows.

Reads either a single CSV or a directory of per-machine CSVs. The CSV is emitted
by the ignored `spurious_oom_retry_sweep` cargo test via
`scripts/spurious_oom/run.sh`.

    python3 scripts/spurious_oom/plot.py benches/data/spurious_oom/ figures/spurious_oom/

Figures:
  * retry_rate_all      all allocators, mean rate with min/max tail whiskers
  * retry_rate_focus    bitmap/summary only
  * retries<N>_scaling  bitmap/summary mean residual rate at production retries
"""
import csv
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

NUM = ("threads", "slack", "n_alloc", "retries", "rep", "iter", "spurious_oom")
ALLOC_ORDER = ("free_list", "list_buddy", "bitmap_buddy", "summary_buddy")
PRODUCTION_ALLOCATORS = ("bitmap_buddy", "summary_buddy")
PRODUCTION_RETRIES = 8
ALLOC_COLOR = {
    "free_list": "#7f7f7f",
    "list_buddy": "#ff7f0e",
    "bitmap_buddy": "#1f77b4",
    "summary_buddy": "#2ca02c",
}
ALLOC_MARKER = {
    "free_list": "D",
    "list_buddy": "^",
    "bitmap_buddy": "o",
    "summary_buddy": "s",
}
STYLES = ["-", "--", ":", "-."]
MEDIAN_PATH_EFFECTS = [pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()]


def load(path):
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    files = [fp for fp in files if fp.name != "summary.csv"]
    if not files:
        sys.exit(f"no CSV found at {path}")
    rows = []
    for fp in files:
        with open(fp, newline="") as f:
            for r in csv.DictReader(f):
                for k in NUM:
                    r[k] = int(r[k])
                if not r.get("machine"):
                    r["machine"] = fp.stem
                rows.append(r)
    return rows


def distinct(rows, key, order=None):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        return [v for v in order if v in vals]
    return sorted(vals)


def median(vals):
    return statistics.median(vals)


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        key = (
            r["machine"],
            r["allocator"],
            r["threads"],
            r["slack"],
            r["n_alloc"],
            r["retries"],
            r["iter"],
        )
        groups[key].append(r["spurious_oom"])

    out = []
    for (machine, alloc, threads, slack, n_alloc, retries, iters), vals in groups.items():
        vals = sorted(vals)
        attempts = threads * iters
        scale = 1_000_000.0 / attempts if attempts else 0.0
        out.append({
            "machine": machine,
            "allocator": alloc,
            "threads": threads,
            "slack": slack,
            "n_alloc": n_alloc,
            "retries": retries,
            "iter": iters,
            "reps": len(vals),
            "min": vals[0],
            "median": median(vals),
            "mean": statistics.mean(vals),
            "max": vals[-1],
            "min_rate": vals[0] * scale,
            "median_rate": median(vals) * scale,
            "mean_rate": statistics.mean(vals) * scale,
            "max_rate": vals[-1] * scale,
        })
    return out


def finish(fig, out):
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def plot_medians(ax, xs, ys):
    ax.plot(
        xs,
        ys,
        marker="_",
        ms=9,
        mew=1.7,
        color="0.05",
        ls="none",
        alpha=0.95,
        zorder=6,
        path_effects=MEDIAN_PATH_EFFECTS,
    )


def plot_retry_rate(stats, out, allocs, title):
    machines = distinct(stats, "machine")
    slacks = distinct(stats, "slack")
    threads = distinct(stats, "threads")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}
    fig, axes = plt.subplots(
        len(slacks),
        len(threads),
        figsize=(2.9 * len(threads) + 0.4, 2.65 * len(slacks) + 0.4),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for ri, slack in enumerate(slacks):
        for ci, n_threads in enumerate(threads):
            ax = axes[ri][ci]
            any_points = False
            for machine in machines:
                for alloc in allocs:
                    pts = sorted(
                        (
                            r for r in stats
                            if r["machine"] == machine
                            and r["allocator"] == alloc
                            and r["threads"] == n_threads
                            and r["slack"] == slack
                        ),
                        key=lambda r: r["retries"],
                    )
                    if not pts:
                        continue
                    any_points = True
                    xs = [r["retries"] for r in pts]
                    ys = [r["mean_rate"] for r in pts]
                    med = [r["median_rate"] for r in pts]
                    lo = [max(0.0, r["mean_rate"] - r["min_rate"]) for r in pts]
                    hi = [max(0.0, r["max_rate"] - r["mean_rate"]) for r in pts]
                    label = alloc + (f" · {machine}" if len(machines) > 1 else "")
                    ax.errorbar(
                        xs,
                        ys,
                        yerr=[lo, hi],
                        marker=ALLOC_MARKER.get(alloc, "o"),
                        ms=3.5,
                        lw=1.1,
                        capsize=2,
                        color=ALLOC_COLOR.get(alloc),
                        ls=style[machine],
                        label=label,
                        zorder=2,
                    )
                    plot_medians(ax, xs, med)
            ax.axvline(PRODUCTION_RETRIES, color="0.45", lw=0.9, ls=":", zorder=1)
            ax.set_yscale("symlog", linthresh=0.1)
            ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"{n_threads} threads", fontsize=8.5)
            if ri == len(slacks) - 1:
                ax.set_xlabel("max_retries", fontsize=8)
            if ci == 0:
                ax.set_ylabel(f"slack {slack}\nOOM / 1M", fontsize=8)
            if not any_points:
                ax.text(
                    0.5,
                    0.5,
                    "no data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="0.45",
                )

    axes[0][0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"{title}: mean line, median tick, min..max tail", fontsize=10)
    finish(fig, out)


def plot_production_retry_scaling(stats, out):
    rows = [
        r for r in stats
        if r["retries"] == PRODUCTION_RETRIES
        and r["allocator"] in PRODUCTION_ALLOCATORS
    ]
    if not rows:
        print(f"skip {out} — no max_retries={PRODUCTION_RETRIES} rows")
        return
    machines = distinct(rows, "machine")
    slacks = distinct(rows, "slack")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}
    fig, axes = plt.subplots(
        len(slacks),
        1,
        figsize=(5.8, 2.55 * len(slacks) + 0.4),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for ri, slack in enumerate(slacks):
        ax = axes[ri][0]
        for machine in machines:
            for alloc in PRODUCTION_ALLOCATORS:
                pts = sorted(
                    (
                        r for r in rows
                        if r["machine"] == machine
                        and r["allocator"] == alloc
                        and r["slack"] == slack
                    ),
                    key=lambda r: r["threads"],
                )
                if not pts:
                    continue
                label = alloc + (f" · {machine}" if len(machines) > 1 else "")
                xs = [r["threads"] for r in pts]
                ys = [r["mean_rate"] for r in pts]
                med = [r["median_rate"] for r in pts]
                lo = [max(0.0, r["mean_rate"] - r["min_rate"]) for r in pts]
                hi = [max(0.0, r["max_rate"] - r["mean_rate"]) for r in pts]
                ax.errorbar(
                    xs,
                    ys,
                    yerr=[lo, hi],
                    marker=ALLOC_MARKER[alloc],
                    ms=4,
                    color=ALLOC_COLOR[alloc],
                    ls=style[machine],
                    lw=1.2,
                    capsize=2,
                    label=label,
                    zorder=2,
                )
                plot_medians(ax, xs, med)
        ax.set_xscale("log", base=2)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
        ax.set_ylabel(f"slack {slack}\nOOM / 1M", fontsize=8)
        if ri == len(slacks) - 1:
            ax.set_xlabel("threads", fontsize=8)
    axes[0][0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(
        f"Residual spurious OOM at production max_retries={PRODUCTION_RETRIES}",
        fontsize=10,
    )
    finish(fig, out)


def write_summary(stats, out):
    fields = (
        "machine", "allocator", "threads", "slack", "n_alloc", "retries", "iter",
        "reps", "min", "median", "max", "mean", "min_rate", "median_rate",
        "mean_rate", "max_rate",
    )
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(stats, key=lambda r: (
            r["machine"], r["slack"], r["threads"],
            ALLOC_ORDER.index(r["allocator"]) if r["allocator"] in ALLOC_ORDER else 99,
            r["retries"],
        )):
            w.writerow({k: r[k] for k in fields})
    print(f"wrote {out}")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/spurious_oom"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/spurious_oom")
    outdir.mkdir(parents=True, exist_ok=True)
    raw = load(src)
    stats = aggregate(raw)
    write_summary(stats, outdir / "summary.csv")

    plot_retry_rate(
        stats,
        outdir / "retry_rate_all",
        distinct(stats, "allocator", ALLOC_ORDER),
        "Spurious OOM retry sweep (error bars: min..max over repetitions)",
    )
    plot_retry_rate(
        stats,
        outdir / "retry_rate_focus",
        [a for a in PRODUCTION_ALLOCATORS
         if any(r["allocator"] == a for r in stats)],
        "Bitmap vs summary buddy retry sweep",
    )
    plot_production_retry_scaling(
        stats,
        outdir / f"retries{PRODUCTION_RETRIES}_scaling",
    )


if __name__ == "__main__":
    main()
