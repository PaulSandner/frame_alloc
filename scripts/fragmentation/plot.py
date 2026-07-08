#!/usr/bin/env python3
"""Render the fragmentation figure (packing efficiency).

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column, derived from the file stem). The scenario is deterministic,
so cross-machine rows should agree; where several are present we median-fold
them. Pure matplotlib + stdlib csv (no pandas): `pip install matplotlib`.

    python3 scripts/fragmentation/plot.py benches/data/fragmentation/ figures/fragmentation/

Figures: packing, sprinkle
"""
import csv
import statistics
import sys
from math import log2, nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Base frames per 2 MiB huge page (matches workload.rs HUGE_FRAMES).
HUGE_FRAMES = 512

# Numeric columns (coerced to float on load). `block_frames` / `target_fill_pct`
# are deliberately kept as strings — they are sweep-axis keys matched by equality.
NUM = (
    "pool_frames", "free_frames", "live_frames", "largest_free_frames",
    "int_frag_bytes", "int_frag_ratio", "ext_frag_ratio", "frag_index",
    "fragmentation_index", "huge_free", "huge_ok", "pack_pct",
)

NPO2_GUIDE = "#c9a227"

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

STYLES = ["-", "--", ":", "-."]  # one per machine


def load(path):
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        sys.exit(f"no CSV found at {path}")
    rows = []
    for fp in files:
        with open(fp, newline="") as f:
            for r in csv.DictReader(f):
                for k in NUM:
                    v = r.get(k)
                    r[k] = float(v) if v not in (None, "") else None
                # Formable huge pages as a share of the pool's huge capacity, so the
                # absolute count is comparable across pool sizes (0..100%).
                if r["huge_free"] is not None and r["pool_frames"]:
                    cap = r["pool_frames"] / HUGE_FRAMES
                    r["huge_free_pct"] = 100.0 * r["huge_free"] / cap if cap else None
                else:
                    r["huge_free_pct"] = None
                r.setdefault("machine", fp.stem)
                rows.append(r)
    return rows


def scen(rows, scenario):
    return [r for r in rows if r.get("scenario") == scenario]


def distinct(rows, key, order=None):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        return [v for v in order if v in vals]
    try:
        return sorted(vals, key=float)
    except (TypeError, ValueError):
        return sorted(vals)


def agg(rows, field, **eq):
    """Median of `field` over rows matching all equality constraints (folds the
    per-machine copies of a deterministic cell and guards stray duplicates)."""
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

def fig_packing(rows, out):
    """Representative external fragmentation. One line per allocator vs block size S,
    faceted by target fill (rows) and pool (cols). S is on log2 spacing so the
    non-power-of-two sizes land between their po2 neighbours."""
    rows = scen(rows, "packing")
    pools = distinct(rows, "pool_frames")
    fills = distinct(rows, "target_fill_pct")
    allocs = distinct(rows, "alloc", ALLOC_ORDER)
    sizes = [int(s) for s in distinct(rows, "block_frames")]
    xs = [log2(s) for s in sizes]
    npo2 = [s for s in sizes if s & (s - 1)]  # non-powers-of-two
    machines, style = machine_styles(rows)
    fig, axes = plt.subplots(len(fills), len(pools),
                             figsize=(3.4 * len(pools) + 1.0, 3.0 * len(fills) + 0.6),
                             squeeze=False, sharey=True, sharex=True)
    for ri, fill in enumerate(fills):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for s in npo2:
                ax.axvline(log2(s), color=NPO2_GUIDE, lw=0.8, ls=":", alpha=0.7,
                           zorder=0)
            for m in machines:
                for a in allocs:
                    ys = [agg(rows, "pack_pct", pool_frames=pool, alloc=a,
                              target_fill_pct=fill, block_frames=str(s),
                              machine=m) for s in sizes]
                    lbl = a + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(xs, ys, marker=ALLOC_MARKER[a], ms=4,
                            markerfacecolor="none", color=ALLOC_COLOR[a],
                            ls=style[m],
                            label=lbl if (ri == 0 and ci == 0) else None)
            ax.axhline(100, color="#888", lw=1, ls="--", zorder=1)
            ax.set_xticks(xs)
            ax.set_xticklabels(sizes)
            if ri == len(fills) - 1:
                ax.set_xlabel("block size S (frames, log2 spacing)")
            if ci == 0:
                lead = f"fill {int(fill)}%\n" if len(fills) > 1 else ""
                ax.set_ylabel(f"{lead}packing efficiency (%)")
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=NPO2_GUIDE, lw=0.8, ls=":"))
    labels.append("non-po2 S (buddy rounds up)")
    axes[0][0].legend(handles, labels, fontsize=7, frameon=False)
    fill_desc = "/".join(str(int(f)) for f in fills) + "%"
    fig.suptitle("packing — external fragmentation via S-frame block placement "
                 f"(churn to {fill_desc} occupancy)",
                 fontsize=11)
    finish(fig, out)


def fig_sprinkle(rows, out):
    """Adversarial sprinkle: huge-page availability vs pin coverage. Rows = metric
    (formable huge pages, then the huge-order frag index), cols = pool, x = coverage
    (% of 2 MiB regions holding one immortal frame). One line per allocator. These
    metrics are block-size-independent (the state is fixed before probing), so the
    per-S rows fold to one value per (alloc, coverage)."""
    rows = scen(rows, "sprinkle")
    if not rows:
        print(f"skip {out} — no sprinkle rows")
        return
    pools = distinct(rows, "pool_frames")
    covs = [int(c) for c in distinct(rows, "target_fill_pct")]
    allocs = distinct(rows, "alloc", ALLOC_ORDER)
    machines, style = machine_styles(rows)
    # (field, ylabel, ylim) — buddy-only metrics; freelist rows carry neither.
    metrics = [
        ("huge_free_pct", "huge pages free\n(% of capacity)", (0, 102)),
        ("frag_index", "frag index\n(free below huge order)", (0, 1.02)),
    ]

    def series(a, pool, field, m):
        xs, ys = [], []
        for c in covs:
            y = agg(rows, field, alloc=a, pool_frames=pool,
                    target_fill_pct=str(c), machine=m)
            if y == y:
                xs.append(c)
                ys.append(y)
        return xs, ys

    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.4 * len(pools) + 1.0,
                                      2.8 * len(metrics) + 0.6),
                             squeeze=False, sharex=True)
    for ri, (field, ylabel, ylim) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for m in machines:
                for a in allocs:
                    xs, ys = series(a, pool, field, m)
                    if not xs:
                        continue
                    lbl = a + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(xs, ys, marker=ALLOC_MARKER[a], ms=4,
                            markerfacecolor="none", color=ALLOC_COLOR[a],
                            ls=style[m],
                            label=lbl if (ri == 0 and ci == 0) else None)
            ax.set_ylim(*ylim)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == len(metrics) - 1:
                ax.set_xlabel("sprinkle coverage (% of regions pinned)")
            if ci == 0:
                ax.set_ylabel(ylabel)
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle("sprinkle — huge-page availability collapses as immortal frames "
                 "pin 2 MiB regions", fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/fragmentation"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/fragmentation")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load(src)
    fig_packing(rows, outdir / "packing")
    fig_sprinkle(rows, outdir / "sprinkle")


if __name__ == "__main__":
    main()
