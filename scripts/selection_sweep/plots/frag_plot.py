#!/usr/bin/env python3
"""Render the expected-fragmentation figures from frag_sweep.sh output.

Reads the frag-only projection (`<machine>.frag.csv`, one row per candidate × rep)
emitted by scripts/selection_sweep/frag_sweep.sh — or a directory of per-machine
copies, unioned by the `machine` column derived from the file stem (one line
style per machine). Each cell holds one row per rep; the rep with the median
metric represents the cell (keeping fill and frag from the same snapshot
paired) and whiskers span the rep min–max in both axes. Pure matplotlib +
stdlib csv (no pandas):
`pip install matplotlib`.

    python3 scripts/selection_sweep/frag_plot.py \
        benches/data/selection_frag/ figures/selection_frag/

Canonical figures (from `<machine>.frag.csv`): external, internal, huge_index,
huge_free, sequester — each fragmentation metric vs achieved fill.

Sensitivity figures (from `<machine>.sens.frag.csv`, if present):
`sens_death_<metric>_pool<N>` traces each metric against the task-death
probability, and `sens_orders_<metric>_pool<N>` shows the paired per-seed effect
of widening the multi-frame order range (1-3 -> 3-5). These defend the
fragmentation ranking against changes to the lifetime/size assumptions.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

# Base frames per 2 MiB huge page (matches workload.rs HUGE_FRAMES).
HUGE_FRAMES = 512

# Numeric columns
NUM = (
    "pool_frames", "threads", "util_peak_pct", "prefill_fill_pct",
    "mean_fill_pct", "p50_fill_pct", "p95_fill_pct", "peak_fill_pct",
    "final_fill_pct",
    "int_frag_bytes", "int_frag_ratio", "ext_frag_ratio", "frag_index",
    "fragmentation_index", "huge_free", "seq_frames",
    # Sensitivity-study axes (present only in *.sens.frag.csv). `seed` stays a
    # string so it can key the per-seed pairing.
    "death_pct", "multi_min_order", "multi_max_order",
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


def load(path, sens=False):
    """Load the frag-only projection(s). With `sens=False` (default) reads the
    canonical fill-sweep files (`*.frag.csv`, excluding the `*.sens.frag.csv`
    siblings), falling back to any `*.csv` (minus meta/sens sidecars) so a
    hand-passed full CSV still works. With `sens=True` reads only the
    `*.sens.frag.csv` sensitivity projections. Returns [] when no file of the
    requested kind exists."""
    path = Path(path)
    suffix = ".sens.frag.csv" if sens else ".frag.csv"
    if path.is_dir():
        if sens:
            files = sorted(path.glob("*.sens.frag.csv"))
        else:
            files = sorted(
                f for f in path.glob("*.frag.csv")
                if not f.name.endswith(".sens.frag.csv")
            ) or [
                f for f in sorted(path.glob("*.csv"))
                if not f.name.endswith(".meta.json")
                and not f.name.endswith(".sens.csv")
                and not f.name.endswith(".sens.frag.csv")
            ]
    else:
        # A single file only counts for the requested kind.
        is_sens = path.name.endswith(".sens.frag.csv")
        files = [path] if is_sens == sens else []
    if not files:
        return []
    rows = []
    for fp in files:
        # `laptop.frag.csv` -> machine `laptop`; `laptop.sens.frag.csv` -> `laptop`.
        stem = fp.name[: -len(suffix)] if fp.name.endswith(suffix) else fp.stem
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


def cellreps(rows, xfield, yfield, **eq):
    """All (x, y) rep pairs for one cell, sorted by y. Both fields are read at
    the same quiescent barrier, so the pair must stay coupled — medianing the
    two fields independently could splice x from one rep with y from another."""
    pts = [(r[xfield], r[yfield]) for r in rows
           if r.get(xfield) is not None and r.get(yfield) is not None
           and all(r.get(k) == v for k, v in eq.items())]
    return sorted(pts, key=lambda p: p[1])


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
    frame count first (turning absolute frames into % of pool). Mix rows and
    pool columns with no data for the requested allocs/metric are dropped so
    the grid stays dense."""
    allocs = distinct(rows, "alloc", allocs or ALLOC_ORDER)
    mixes = distinct(rows, "mix", mixes or MIX_ORDER)
    pools = distinct(rows, "pool_frames")
    utils = distinct(rows, "util_peak_pct")
    machines, style = machine_styles(rows)

    def series(a, mix, pool, m):
        """One point per cell — the median-`metric` rep — plus the rep spread
        as (lo, hi) whisker extents to the min/max across reps, in both axes."""
        cells = []
        for u in utils:
            eq = dict(alloc=a, wrapper=wrapper, pool_frames=pool, mix=mix,
                      util_peak_pct=u, machine=m)
            pts = cellreps(rows, "final_fill_pct", metric, **eq)
            if not pts:
                continue
            x, y = pts[len(pts) // 2]
            rx = [p[0] for p in pts]
            cells.append((x, y, x - min(rx), max(rx) - x,
                          y - pts[0][1], pts[-1][1] - y))
        # Achieved fill is not monotone in the util target (huge mix at small
        # pools especially); order by x so the trace doesn't double back.
        cells.sort()
        k = scale / (pool if per_pool else 1.0)
        xs = [c[0] for c in cells]
        ys = [c[1] * k for c in cells]
        xerr = [[c[2] for c in cells], [c[3] for c in cells]]
        yerr = [[c[4] * k for c in cells], [c[5] * k for c in cells]]
        return xs, ys, xerr, yerr

    # Keep only mixes and pools that carry at least one point for this metric.
    mixes = [mix for mix in mixes
             if any(series(a, mix, p, m)[0]
                    for a in allocs for p in pools for m in machines)]
    if not mixes:
        print(f"skip {out} — no data for {metric} at wrapper {wrapper}")
        return
    pools = [p for p in pools
             if any(series(a, mix, p, m)[0]
                    for a in allocs for mix in mixes for m in machines)]

    fig, axes = plt.subplots(len(mixes), len(pools),
                             figsize=(3.4 * len(pools) + 1.0,
                                      2.8 * len(mixes) + 0.6),
                             squeeze=False, sharex=True, sharey=True)
    for ri, mix in enumerate(mixes):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for m in machines:
                for a in allocs:
                    xs, ys, xerr, yerr = series(a, mix, pool, m)
                    if not xs:
                        continue
                    lbl = a + (f" · {m}" if len(machines) > 1 else "")
                    ax.errorbar(xs, ys, xerr=xerr, yerr=yerr,
                                marker=ALLOC_MARKER[a], ms=4,
                                markerfacecolor="none", color=ALLOC_COLOR[a],
                                ls=style[m], elinewidth=0.8, capsize=1.5,
                                ecolor=to_rgba(ALLOC_COLOR[a], 0.4),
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


# --- Sensitivity study (from *.sens.frag.csv) -------------------------------

# Canonical multi-frame order range; the sens run perturbs it to a wider band.
CANON_ORDER = (1.0, 3.0)

# (metric, ylabel, title, allocs) — the fragmentation metrics whose ranking the
# sensitivity study defends. huge_free_pct/fragmentation_index are buddy-only;
# ext_frag_ratio is freelist-only (exact largest run).
SENS_METRICS = [
    ("huge_free_pct", "huge pages free (% of pool cap)",
     "Formable huge pages", ["bitmap", "summary", "list"]),
    ("fragmentation_index", "frag index (huge order)",
     "Huge-order fragmentation index", ["bitmap", "summary", "list"]),
    ("ext_frag_ratio", "external fragmentation",
     "External fragmentation", ["freelist"]),
]


def agg_metric(rows, metric, **eq):
    """Median `metric` over the matching reps plus the (lo, hi) whisker extents
    to the rep min/max, or None when no rep matches."""
    ys = sorted(r[metric] for r in rows
                if r.get(metric) is not None
                and all(r.get(k) == v for k, v in eq.items()))
    if not ys:
        return None
    m = ys[len(ys) // 2]
    return m, m - ys[0], ys[-1] - m


def _sens_grid(rows, allocs):
    """Shared axis extraction for the per-pool sensitivity figures."""
    allocs = distinct(rows, "alloc", allocs)
    mixes = distinct(rows, "mix", MIX_ORDER)
    pools = distinct(rows, "pool_frames")
    utils = distinct(rows, "util_peak_pct")
    deaths = distinct(rows, "death_pct")
    machines, style = machine_styles(rows)
    return allocs, mixes, pools, utils, deaths, machines, style


def fig_sens_death(rows, outbase, metric, ylabel, title, allocs):
    """Trace `metric` vs task-death probability, one line per backend, faceted
    rows = size-mix, cols = fill target, one figure per pool. The order range is
    pinned to the canonical band so the death axis is isolated."""
    rows = [r for r in rows
            if (r.get("multi_min_order"), r.get("multi_max_order")) == CANON_ORDER]
    allocs, mixes, pools, utils, deaths, machines, style = _sens_grid(rows, allocs)
    if not deaths or not pools:
        print(f"skip {outbase} — no sens death data for {metric}")
        return
    for pool in pools:
        pmixes = [mx for mx in mixes
                  if any(agg_metric(rows, metric, alloc=a, mix=mx, pool_frames=pool,
                                    util_peak_pct=u, death_pct=d, machine=m)
                         for a in allocs for u in utils for d in deaths
                         for m in machines)]
        if not pmixes:
            continue
        fig, axes = plt.subplots(len(pmixes), len(utils),
                                 figsize=(3.2 * len(utils) + 1.0,
                                          2.6 * len(pmixes) + 0.6),
                                 squeeze=False, sharex=True, sharey=True)
        for ri, mix in enumerate(pmixes):
            for ci, u in enumerate(utils):
                ax = axes[ri][ci]
                for m in machines:
                    for a in allocs:
                        xs, ys, lo, hi = [], [], [], []
                        for d in deaths:
                            r = agg_metric(rows, metric, alloc=a, mix=mix,
                                           pool_frames=pool, util_peak_pct=u,
                                           death_pct=d, machine=m)
                            if r is None:
                                continue
                            xs.append(d)
                            ys.append(r[0])
                            lo.append(r[1])
                            hi.append(r[2])
                        if not xs:
                            continue
                        lbl = a + (f" · {m}" if len(machines) > 1 else "")
                        ax.errorbar(xs, ys, yerr=[lo, hi],
                                    marker=ALLOC_MARKER[a], ms=4,
                                    markerfacecolor="none", color=ALLOC_COLOR[a],
                                    ls=style[m], elinewidth=0.8, capsize=1.5,
                                    ecolor=to_rgba(ALLOC_COLOR[a], 0.4),
                                    label=lbl if (ri == 0 and ci == 0) else None)
                ax.grid(True, ls=":", lw=0.5, alpha=0.6)
                if ri == len(pmixes) - 1:
                    ax.set_xlabel("task-death probability (%)")
                if ci == 0:
                    lead = f"{mix} mix\n" if len(pmixes) > 1 else ""
                    ax.set_ylabel(f"{lead}{ylabel}")
                if ri == 0:
                    ax.set_title(f"fill target {int(u)}%", fontsize=9)
        axes[0][0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"{title} vs task-death rate — pool {int(pool)} frames "
                     f"(orders {int(CANON_ORDER[0])}-{int(CANON_ORDER[1])})",
                     fontsize=11)
        finish(fig, f"{outbase}_pool{int(pool)}")


def paired_delta(rows, metric, **eq):
    """Per-seed deltas metric(wide order range) − metric(canonical range) for the
    matching cell. Baseline and variant rows are joined on `seed`, so each delta
    holds the size-range assumption constant on everything else."""
    base = {r["seed"]: r[metric] for r in rows
            if r.get(metric) is not None and r.get("seed") not in (None, "")
            and (r.get("multi_min_order"), r.get("multi_max_order")) == CANON_ORDER
            and all(r.get(k) == v for k, v in eq.items())}
    out = []
    for r in rows:
        if (r.get(metric) is not None and r.get("seed") in base
                and (r.get("multi_min_order"), r.get("multi_max_order")) != CANON_ORDER
                and all(r.get(k) == v for k, v in eq.items())):
            out.append(r[metric] - base[r["seed"]])
    return sorted(out)


def fig_sens_orders(rows, outbase, metric, ylabel, title, allocs):
    """Paired per-seed effect of widening the multi-frame order range, as
    metric(3-5) − metric(1-3) vs task-death rate. One line per backend, faceted
    rows = size-mix (multi-bearing mixes only), cols = fill target, per pool."""
    rows = [r for r in rows if r.get("mix") in ("kernel", "huge")]
    allocs, mixes, pools, utils, deaths, machines, style = _sens_grid(rows, allocs)
    if not deaths or not pools:
        print(f"skip {outbase} — no sens order data for {metric}")
        return
    for pool in pools:
        cells = {}  # (mix, u, a, m) -> [(x, med, lo, hi)]
        for mix in mixes:
            for u in utils:
                for m in machines:
                    for a in allocs:
                        pts = []
                        for d in deaths:
                            ds = paired_delta(rows, metric, alloc=a, mix=mix,
                                              pool_frames=pool, util_peak_pct=u,
                                              death_pct=d, machine=m)
                            if not ds:
                                continue
                            md = ds[len(ds) // 2]
                            pts.append((d, md, md - ds[0], ds[-1] - md))
                        if pts:
                            cells[(mix, u, a, m)] = pts
        pmixes = [mx for mx in mixes if any(k[0] == mx for k in cells)]
        if not pmixes:
            continue
        fig, axes = plt.subplots(len(pmixes), len(utils),
                                 figsize=(3.2 * len(utils) + 1.0,
                                          2.6 * len(pmixes) + 0.6),
                                 squeeze=False, sharex=True, sharey=True)
        for ri, mix in enumerate(pmixes):
            for ci, u in enumerate(utils):
                ax = axes[ri][ci]
                ax.axhline(0, color="0.6", lw=0.8, ls="-", zorder=0)
                for m in machines:
                    for a in allocs:
                        pts = cells.get((mix, u, a, m))
                        if not pts:
                            continue
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        yerr = [[p[2] for p in pts], [p[3] for p in pts]]
                        lbl = a + (f" · {m}" if len(machines) > 1 else "")
                        ax.errorbar(xs, ys, yerr=yerr,
                                    marker=ALLOC_MARKER[a], ms=4,
                                    markerfacecolor="none", color=ALLOC_COLOR[a],
                                    ls=style[m], elinewidth=0.8, capsize=1.5,
                                    ecolor=to_rgba(ALLOC_COLOR[a], 0.4),
                                    label=lbl if (ri == 0 and ci == 0) else None)
                ax.grid(True, ls=":", lw=0.5, alpha=0.6)
                if ri == len(pmixes) - 1:
                    ax.set_xlabel("task-death probability (%)")
                if ci == 0:
                    lead = f"{mix} mix\n" if len(pmixes) > 1 else ""
                    ax.set_ylabel(f"{lead}Δ {ylabel}\n(orders 3-5 − 1-3)")
                if ri == 0:
                    ax.set_title(f"fill target {int(u)}%", fontsize=9)
        axes[0][0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"{title}: order-range effect (3-5 vs 1-3), paired by seed — "
                     f"pool {int(pool)} frames", fontsize=11)
        finish(fig, f"{outbase}_pool{int(pool)}")


def render_sensitivity(rows, outdir):
    """Both sensitivity figure families across the study metrics."""
    for metric, ylabel, title, allocs in SENS_METRICS:
        fig_sens_death(rows, outdir / f"sens_death_{metric}", metric,
                       ylabel, title, allocs)
        fig_sens_orders(rows, outdir / f"sens_orders_{metric}", metric,
                        ylabel, title, allocs)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/selection_frag"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/selection_frag")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load(src)
    sens_rows = load(src, sens=True)
    if not rows and not sens_rows:
        sys.exit(f"no CSV found at {src}")

    if sens_rows:
        render_sensitivity(sens_rows, outdir)
    if not rows:
        return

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
