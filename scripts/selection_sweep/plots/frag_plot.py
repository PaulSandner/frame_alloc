#!/usr/bin/env python3
"""Render the expected-fragmentation figures from frag_sweep.sh output.

Reads the frag-only projection (`<machine>.frag.csv`, one row per candidate)
emitted by scripts/selection_sweep/frag_sweep.sh — or a directory of per-machine
copies, unioned by the `machine` column derived from the file stem. The snapshot
is quiescent and deterministic, so cross-machine rows should agree; where several
are present we median-fold them. Pure matplotlib + stdlib csv (no pandas):
`pip install matplotlib`.

    python3 scripts/selection_sweep/frag_plot.py \
        benches/data/selection_frag/ figures/selection_frag/

Figures: external, internal, huge_index, huge_free, sequester
"""
import csv
import statistics
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Base frames per 2 MiB huge page (matches workload.rs HUGE_FRAMES).
HUGE_FRAMES = 512

# Numeric columns
NUM = (
    "pool_frames", "threads", "util_peak_pct", "prefill_fill_pct",
    "mean_fill_pct", "p50_fill_pct", "p95_fill_pct", "peak_fill_pct",
    "final_fill_pct",
    "int_frag_bytes", "int_frag_ratio", "ext_frag_ratio", "frag_index",
    "fragmentation_index", "huge_free", "seq_frames",
)

ALLOC_ORDER = ["bitmap", "summary", "list", "freelist"]
ALLOC_COLOR = {
    "bitmap": "#1f77b4",
    "summary": "#2ca02c",
    "list": "#ff7f0e",
    "freelist": "#d62728",
}
ALLOC_MARKER = {
    "bitmap": "o",
    "summary": "s",
    "list": "^",
    "freelist": "D",
}
MIX_ORDER = ["base", "kernel", "huge"]

STYLES = ["-", "--", ":", "-."]  # one per machine


def load(path):
    """Load the frag-only projection(s). Prefers `*.frag.csv`; falls back to any
    `*.csv` (minus the meta sidecars) so a hand-passed full CSV still works."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.frag.csv")) or [
            f for f in sorted(path.glob("*.csv")) if not f.name.endswith(".meta.json")
        ]
    else:
        files = [path]
    if not files:
        sys.exit(f"no CSV found at {path}")
    rows = []
    for fp in files:
        # `laptop.frag.csv` -> machine `laptop`.
        stem = fp.name[: -len(".frag.csv")] if fp.name.endswith(".frag.csv") else fp.stem
        with open(fp, newline="") as f:
            for r in csv.DictReader(f):
                for k in NUM:
                    v = r.get(k)
                    r[k] = float(v) if v not in (None, "") else None
                if r["final_fill_pct"] is None:
                    r["final_fill_pct"] = r["peak_fill_pct"]
                # Formable huge pages as a share of the pool's huge capacity, so the
                # absolute count is comparable across pool sizes (0..100%).
                if r["huge_free"] is not None and r["pool_frames"]:
                    cap = r["pool_frames"] / HUGE_FRAMES
                    r["huge_free_pct"] = 100.0 * r["huge_free"] / cap if cap else None
                else:
                    r["huge_free_pct"] = None
                if r.get("wrapper") == "depot-lazy-d2048":
                    r["wrapper"] = "depot-lazy-c128-d2048"
                r.setdefault("machine", stem)
                rows.append(r)
    return rows


def distinct(rows, key, order=None):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        return [v for v in order if v in vals]
    try:
        return sorted(vals, key=float)
    except (TypeError, ValueError):
        return sorted(vals)


def cellval(rows, field, **eq):
    """Median of `field` over rows matching all equality constraints. One cell is
    a single row per machine; the median folds machines and guards duplicates."""
    vs = [r[field] for r in rows
          if r.get(field) is not None
          and all(r.get(k) == v for k, v in eq.items())]
    return statistics.median(vs) if vs else nan


def machine_styles(rows):
    machines = distinct(rows, "machine")
    return machines, {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}


def finish(fig, out):
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def fig_metric(rows, out, metric, ylabel, title, wrapper, wrapper_desc,
               allocs=None, mixes=None, ylim=None, scale=1.0, per_pool=False):
    """Trace `metric` vs snapshot occupancy (`final_fill_pct`), one line per
    allocator, rows = size-mix, cols = pool. `wrapper` pins the tier; `scale`
    multiplies y (e.g. 100 for a ratio -> %); `per_pool` divides y by the pool
    frame count first (turning absolute frames into % of pool). Facets with no
    data for the requested allocs/metric are dropped so the grid stays dense."""
    allocs = distinct(rows, "alloc", allocs or ALLOC_ORDER)
    mixes = distinct(rows, "mix", mixes or MIX_ORDER)
    pools = distinct(rows, "pool_frames")
    utils = distinct(rows, "util_peak_pct")
    machines, style = machine_styles(rows)

    def series(a, mix, pool, m):
        xs, ys = [], []
        for u in utils:
            eq = dict(alloc=a, wrapper=wrapper, pool_frames=pool, mix=mix,
                      util_peak_pct=u, machine=m)
            x = cellval(rows, "final_fill_pct", **eq)
            y = cellval(rows, metric, **eq)
            if x == x and y == y:
                xs.append(x)
                ys.append(y / (pool if per_pool else 1.0) * scale)
        return xs, ys

    # Keep only mixes that carry at least one point for this metric.
    mixes = [mix for mix in mixes
             if any(series(a, mix, p, m)[0]
                    for a in allocs for p in pools for m in machines)]
    if not mixes:
        print(f"skip {out} — no data for {metric} at wrapper {wrapper}")
        return

    fig, axes = plt.subplots(len(mixes), len(pools),
                             figsize=(3.4 * len(pools) + 1.0,
                                      2.8 * len(mixes) + 0.6),
                             squeeze=False, sharex=True, sharey=True)
    for ri, mix in enumerate(mixes):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for m in machines:
                for a in allocs:
                    xs, ys = series(a, mix, pool, m)
                    if not xs:
                        continue
                    lbl = a + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(xs, ys, marker=ALLOC_MARKER[a], ms=4,
                            markerfacecolor="none", color=ALLOC_COLOR[a],
                            ls=style[m],
                            label=lbl if (ri == 0 and ci == 0) else None)
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == len(mixes) - 1:
                ax.set_xlabel("achieved occupancy (%)")
            if ci == 0:
                lead = f"{mix} mix\n" if len(mixes) > 1 else ""
                ax.set_ylabel(f"{lead}{ylabel}")
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{title} ({wrapper_desc})", fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/selection_frag"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/selection_frag")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load(src)

    fig_metric(rows, outdir / "external", "ext_frag_ratio",
               "external fragmentation",
               "External fragmentation vs fill — free memory outside the "
               "largest contiguous run", "bare",
               "freelist only",
               allocs=["freelist"], ylim=(0, 1.02))
    fig_metric(rows, outdir / "internal", "int_frag_ratio",
               "internal frag (share of occupied)",
               "Internal fragmentation vs fill — buddy rounding waste as a "
               "share of occupied bytes", "bare", "bare allocator")
    fig_metric(rows, outdir / "huge_index", "frag_index",
               "frag index (free below huge order)",
               "Huge-order fragmentation index vs fill — free bytes stranded "
               "below the huge order (blank where < 1 huge page is free)", "bare",
               "buddy allocators only",
               allocs=["bitmap", "summary", "list"], ylim=(0, 1.02))
    fig_metric(rows, outdir / "huge_free", "huge_free_pct",
               "huge pages free (% of pool capacity)",
               "Formable huge pages vs fill — 2 MiB pages still assemblable "
               "as a share of the pool's huge capacity", "bare",
               "buddy allocators only",
               allocs=["bitmap", "summary", "list"], ylim=(0, 102))
    fig_metric(rows, outdir / "sequester", "seq_frames",
               "sequestered frames (% of pool)",
               "Depot sequestration vs fill — frames held out of circulation",
               "depot-lazy-c128-d2048", "depot-lazy wrapper",
               per_pool=True, scale=100.0)


if __name__ == "__main__":
    main()
