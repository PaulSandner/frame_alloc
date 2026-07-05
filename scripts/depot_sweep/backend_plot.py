#!/usr/bin/env python3
"""Render the depot_backend figures (allocator-backend sensitivity).

depot_backend sweeps `alloc` (summary/bitmap/freelist) x util_peak_pct
(50/70) x pool_frames x threads, at shipping cap/dcap. Reads either a single
CSV or a directory of per-machine CSVs (unioned by the `machine` column,
derived from the file stem), so a second machine's run drops straight in.
Reuses the depot_sweep loader/helpers. Pure matplotlib + numpy + stdlib csv
(no pandas): `pip install matplotlib`.

    python3 scripts/depot_sweep/backend_plot.py benches/data/depot_backend/ figures/depot_backend/

Figures: dep_crossover/dep_crossover_alloc, dep_crossover/dep_crossover_free,
        dep_crossover/dep_crossover_throughput,
        mag_crossover/mag_crossover_alloc, mag_crossover/mag_crossover_free,
        mag_crossover/mag_crossover_throughput,
        contention_control_<backend>, quality/*_health,
        quality/*_absolute_throughput, backend_comparison,
        tuning/flush_comparison
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Shared loader/helpers from the depot_sweep plotter.
from plot import (MAX_COMPARISON_FILL_DELTA_PP, MIN_OPERATION_SUCCESS_PCT,
                  STYLES, cat_axis, cell_fraction, cellval, distinct, finish,
                  graded_cell, grade_proxies, load, mark_excluded_cell,
                  plot_graded, relative_cell, shades)

BACKENDS = ["summary", "bitmap", "freelist"]
BACKEND_COLOR = {"summary": "#2ca02c", "bitmap": "#1f77b4", "freelist": "#d62728"}

# Shipping cap/dcap (this sweep pins one of each), and a representative fill
# for the figures that need a single pin (fill itself varies 50/70 here).
CAP = "128"
DCAP = "512"
UTIL_MID = "70"
ALLOC_CLASSES = ("base alloc", "multi alloc", "huge alloc")


def depot_wrapper(rows):
    """The depot-lazy wrapper present in the data (backend_sweep pins one
    cap/dcap, so there is exactly one); auto-detected so the figure tracks
    whatever cap the study was run at rather than hard-coding it."""
    for w in distinct(rows, "wrapper"):
        if w.startswith("depot-lazy-"):
            return w
    raise SystemExit("no depot-lazy wrapper in data")


def mag_wrapper(rows):
    """The magazine wrapper present in the data (one cap, auto-detected)."""
    for w in distinct(rows, "wrapper"):
        if w.startswith("mag-"):
            return w
    raise SystemExit("no mag wrapper in data")


def cell_speedup(rows, wrapper, backend, pool, threads, util, machine, cls,
                 metric, higher_better):
    """Quality-gated cached-tier speed-up vs bare for one comparable cell."""
    base = dict(alloc=backend, pool_frames=pool, threads=threads,
                util_peak_pct=str(util), machine=machine)
    base["class"] = cls
    return relative_cell(rows, metric, dict(wrapper="bare", **base),
                         dict(wrapper=wrapper, **base), higher_better)


def cell_speedup_raw(rows, wrapper, backend, pool, threads, util, machine,
                     cls, metric, higher_better):
    """Same ratio as `cell_speedup`, but from raw (status-only, ungated)
    values. `relative_cell` is strict — it only returns a value when both
    sides independently grade healthy — so this is what backs the excluded-
    point marker in line plots (the heatmaps get the analogous treatment via
    `mark_excluded_cell`, but a line has no cell to hatch)."""
    base = dict(alloc=backend, pool_frames=pool, threads=threads,
                util_peak_pct=str(util), machine=machine)
    base["class"] = cls
    b = cellval(rows, metric, quality="status", wrapper="bare", **base)
    v = cellval(rows, metric, quality="status", wrapper=wrapper, **base)
    if not (b and b == b and v == v):
        return nan
    return 100.0 * (v - b) / b if higher_better else 100.0 * (b - v) / b


def fig_crossover_heatmap(rows, out, wrapper, wlabel, classes, metric,
                          higher_better, op, machine, clamp):
    """Healthy speed-up vs bare over the complete pool x target-fill plane.

    Backends are columns, size classes are rows (throughput collapses to one
    row), threads are x, and every measured pool/fill pair is shown on y.
    """
    backends = [b for b in BACKENDS if b in distinct(rows, "alloc")]
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    pools = distinct(rows, "pool_frames")
    utils = distinct(rows, "util_peak_pct")
    combos = [(pool, fill) for pool in pools for fill in utils]
    ylabels = [f"p{int(p)}·f{f}%" for p, f in combos]
    fig, axes = plt.subplots(len(classes), len(backends),
                             figsize=(4.2 * len(backends), 5.4 * len(classes)),
                             squeeze=False)
    for ri, (clabel, pin) in enumerate(classes):
        for ci, backend in enumerate(backends):
            ax = axes[ri][ci]
            g = np.full((len(combos), len(threads)), nan)
            for yi, (pool, fill) in enumerate(combos):
                for ti, t in enumerate(threads):
                    g[yi][ti] = cell_speedup(rows, wrapper, backend, pool, t,
                                             fill, machine, pin, metric,
                                             higher_better)
            im = ax.imshow(g, cmap="RdYlGn", vmin=-clamp, vmax=clamp,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=7)
            if ri == 0:
                ax.set_title(backend, fontsize=9)
            if ri == len(classes) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{clabel}\npool · fill", fontsize=9)
            for yi, (pool, fill) in enumerate(combos):
                for ti, t in enumerate(threads):
                    val = g[yi][ti]
                    if val == val:
                        ax.text(ti, yi, f"{val:+.0f}", ha="center", va="center",
                                fontsize=7,
                                color="white" if abs(val) > 0.55 * clamp
                                else "black")
                    else:
                        grade = graded_cell(rows, metric, alloc=backend,
                                            wrapper=wrapper, pool_frames=pool,
                                            threads=t, util_peak_pct=str(fill),
                                            machine=machine, **{"class": pin})[0]
                        mark_excluded_cell(ax, ti, yi, grade)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Healthy {wlabel} crossover ({op}): speed-up vs bare over "
                 f"the complete pool x target-fill plane ({wrapper}, "
                 f"directional, kernel, handoff=50%, {machine}); >="
                 f"{MIN_OPERATION_SUCCESS_PCT:.0f}% success, achieved fill "
                 f"matched within {MAX_COMPARISON_FILL_DELTA_PP:g} pp",
                 fontsize=11)
    finish(fig, out)


def fig_contention_control(rows, machines, style, out, wrapper, wlabel,
                           classes, backend):
    """Speed-up vs threads, one line per fill, faceted by pool (cols) and
    metric (rows: base / multi / huge alloc + throughput). t=1 is the
    no-contention control. `classes` is (row label, class to pin, metric,
    higher_better)."""
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    utils = distinct(rows, "util_peak_pct")
    ucol = shades(utils, "plasma")
    fig, axes = plt.subplots(len(classes), len(pools),
                             figsize=(3.4 * len(pools), 2.9 * len(classes)),
                             squeeze=False, sharex=True, sharey="row")
    excl = dict(marker="x", color="#d62728", s=36, linewidths=1.2, zorder=6)
    for ri, (clabel, pin, metric, higher) in enumerate(classes):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for m in machines:
                for u in utils:
                    ys = [cell_speedup(rows, wrapper, backend, pool, t, u, m,
                                       pin, metric, higher) for t in threads]
                    lbl = f"fill~{u}%" + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(range(len(threads)), ys, marker="o", ms=4,
                            color=ucol[u], ls=style[m], label=lbl)
                    # `relative_cell` is strict (nan unless both sides grade
                    # healthy); show excluded points at their real, ungated
                    # ratio instead of a bare gap, flagged untrustworthy.
                    ex_x, ex_y = [], []
                    for i, (t, y) in enumerate(zip(threads, ys)):
                        if y == y:
                            continue
                        raw = cell_speedup_raw(rows, wrapper, backend, pool,
                                               t, u, m, pin, metric, higher)
                        if raw == raw:
                            ex_x.append(i)
                            ex_y.append(raw)
                    if ex_x:
                        ax.scatter(ex_x, ex_y, **excl)
            ax.axhline(0, color="#888", lw=1, ls="--")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(classes) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{clabel}\nspeed-up vs bare (%)", fontsize=9)
    handles, _ = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls="none", marker="x", color="#d62728",
                              label="excluded (raw, untrustworthy ratio)"))
    axes[0][0].legend(handles=handles, fontsize=6, frameon=False)
    fig.suptitle(f"Healthy contention control ({backend}, {wlabel} vs bare), "
                 f"lines = target fill, cols = pool; >="
                 f"{MIN_OPERATION_SUCCESS_PCT:.0f}% success and matched achieved fill "
                 f"({wrapper}, directional, kernel, handoff=50%)",
                 fontsize=11)
    finish(fig, out)


def fig_health_plane(rows, out, wrapper, wlabel, machine):
    """Capacity diagnostics over every pool x target-fill x thread cell.

    Unlike performance figures, these panels retain saturated but status-ok
    repetitions so failure cliffs remain visible rather than becoming huge
    relative speed-ups or disappearing silently.
    """
    backends = [b for b in BACKENDS if b in distinct(rows, "alloc")]
    threads = distinct([r for r in rows if r.get("machine") == machine], "threads")
    pools = distinct(rows, "pool_frames")
    utils = distinct(rows, "util_peak_pct")
    combos = [(pool, fill) for pool in pools for fill in utils]
    ylabels = [f"p{int(p)}·f{f}%" for p, f in combos]
    metrics = [
        ("valid reps", None),
        ("successful ops", "operation_success_pct"),
        ("base alloc success", "base_success_pct"),
        ("huge alloc success", "huge_success_pct"),
        ("achieved mean fill", "mean_fill_pct"),
    ]
    fig, axes = plt.subplots(len(metrics), len(backends),
                             figsize=(4.4 * len(backends), 5.2 * len(metrics)),
                             squeeze=False)
    for ri, (label, metric) in enumerate(metrics):
        for ci, backend in enumerate(backends):
            ax = axes[ri][ci]
            g = np.full((len(combos), len(threads)), nan)
            for yi, (pool, fill) in enumerate(combos):
                for ti, thread in enumerate(threads):
                    pin = {"alloc": backend, "wrapper": wrapper,
                           "pool_frames": pool, "threads": thread,
                           "util_peak_pct": str(fill), "machine": machine,
                           "class": "base alloc"}
                    if metric is None:
                        g[yi][ti] = cell_fraction(
                            rows, lambda r: r.get("_status_ok", True), **pin)
                    else:
                        g[yi][ti] = cellval(rows, metric, quality="status", **pin)
            im = ax.imshow(g, cmap="RdYlGn", vmin=0, vmax=100,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=7)
            if ri == 0:
                ax.set_title(backend, fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)\npool · target fill", fontsize=8)
            for yi in range(len(combos)):
                for ti in range(len(threads)):
                    value = g[yi][ti]
                    if value == value:
                        ax.text(ti, yi, f"{value:.0f}", ha="center", va="center",
                                fontsize=6, color="white" if value < 30 else "black")
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, label="percent")
    fig.suptitle(f"{wlabel} workload health/capacity ({wrapper}, {machine}); "
                 "these diagnostics include saturated status-ok cells",
                 fontsize=11)
    finish(fig, out)


def fig_absolute_throughput(rows, out, wrapper, wlabel, machine):
    """Absolute successful throughput for bare and one cached tier, one row
    per backend.

    This intentionally includes saturated status-ok cells. It prevents a tiny
    bare denominator from masquerading as a cached-tier throughput increase.
    """
    backends = [b for b in BACKENDS if b in distinct(rows, "alloc")]
    pools = distinct(rows, "pool_frames")
    threads = distinct([r for r in rows if r.get("machine") == machine], "threads")
    utils = distinct(rows, "util_peak_pct")
    colours = shades(utils, "plasma")
    fig, axes = plt.subplots(len(backends), len(pools),
                             figsize=(3.5 * len(pools), 2.8 * len(backends)),
                             squeeze=False, sharex=True)
    for ri, backend in enumerate(backends):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for util in utils:
                common = {"alloc": backend, "pool_frames": pool,
                          "util_peak_pct": str(util), "machine": machine,
                          "class": "multi alloc"}
                for candidate, ls in (("bare", "--"), (wrapper, "-")):
                    ys = [cellval(rows, "success_mops", quality="status",
                                  wrapper=candidate, threads=t, **common)
                          for t in threads]
                    label = f"fill {util}% · " + (wlabel if candidate == wrapper else "bare")
                    ax.plot(range(len(threads)), ys, marker="o", ms=3,
                            color=colours[util], ls=ls, label=label)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(backends) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{backend}\nsuccessful Mops")
    axes[0][0].legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle(f"Absolute successful allocator throughput: {wlabel} vs bare "
                 f"({machine}); saturated cells retained—interpret with health panels",
                 fontsize=11)
    finish(fig, out)


def fig_backend_comparison(rows, machines, style, out):
    """Raw backend cost at the **bare** tier: which backend (summary / bitmap
    / freelist) is fastest before any caching tier is applied. The crossover
    heatmaps above only ever show a cached tier vs bare *within* one backend,
    so they never answer this — a direct backend-vs-backend comparison,
    pinned at a representative fill since fill also varies in this sweep."""
    backends = [b for b in BACKENDS if b in distinct(rows, "alloc")]
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    fig, axes = plt.subplots(len(ALLOC_CLASSES), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(ALLOC_CLASSES)),
                             squeeze=False, sharex=True)
    for ri, cls in enumerate(ALLOC_CLASSES):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_data = False
            for m in machines:
                base = {"class": cls, "wrapper": "bare", "flow": "directional",
                        "mix": "kernel", "handoff_pct": 50.0,
                        "util_peak_pct": UTIL_MID, "pool_frames": pool,
                        "machine": m}
                for backend in backends:
                    cells = [graded_cell(rows, "p99_ns", alloc=backend,
                                         threads=t, **base) for t in threads]
                    had_data |= any(c[1] == c[1] for c in cells)
                    lbl = backend + (f" · {m}" if len(machines) > 1 else "")
                    plot_graded(ax, range(len(threads)), cells,
                                BACKEND_COLOR[backend], ls=style[m], label=lbl,
                                show_spread=True)
            if had_data:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(ALLOC_CLASSES) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{cls}\np99 (ns)")
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Backend comparison at the bare tier (no caching): p99 by "
                 f"backend (directional, kernel, handoff=50%, fill~"
                 f"{UTIL_MID}%)", fontsize=11)
    finish(fig, out)


def fig_flush_comparison(rows, machines, style, out):
    """Depot flush policy at the shipping cap/dcap: LazyFlush vs FullFlush,
    across every backend, pinned at a representative fill. Mirrors
    depot_sweep's `fig_flush_comparison` (throughput / huge worst-case tail /
    flush_per_huge), with backend as an added column facet."""
    backends = [b for b in BACKENDS if b in distinct(rows, "alloc")]
    threads = distinct(rows, "threads")
    policies = [("depot-lazy", "lazy", "#2ca02c"), ("depot-full", "full", "#ff7f0e")]
    metrics = [("throughput", "success_mops", "base alloc", "million ops/s", False),
               ("huge worst-case", "max_ns", "huge alloc", "max (ns)", True),
               ("flush per huge", "flush_per_huge", "base alloc", "frames", False)]
    fig, axes = plt.subplots(len(metrics), len(backends),
                             figsize=(3.4 * len(backends), 2.7 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (label, metric, cls, unit, is_log) in enumerate(metrics):
        for ci, backend in enumerate(backends):
            ax = axes[ri][ci]
            had_data = False
            for m in machines:
                for plabel, flush, color in policies:
                    wrapper = f"depot-{flush}-c{CAP}-d{DCAP}"
                    cells = [graded_cell(rows, metric, alloc=backend,
                                         wrapper=wrapper, threads=t,
                                         **{"class": cls}, flow="directional",
                                         mix="kernel", handoff_pct=50.0,
                                         util_peak_pct=UTIL_MID, machine=m)
                            for t in threads]
                    had_data |= any(c[1] == c[1] for c in cells)
                    lbl = plabel + (f" · {m}" if len(machines) > 1 else "")
                    plot_graded(ax, range(len(threads)), cells, color,
                                ls=style[m], label=lbl, show_spread=True)
            if is_log and had_data:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(backend, fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}")
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Depot flush policy — lazy vs full (c{CAP}-d{DCAP}, "
                 f"directional, kernel, handoff=50%, fill~{UTIL_MID}%): higher "
                 "throughput and lower huge worst-case tail are better",
                 fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_backend"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_backend")
    outdir.mkdir(parents=True, exist_ok=True)
    crossdirs = {
        "dep": outdir / "dep_crossover",
        "mag": outdir / "mag_crossover",
    }
    for d in crossdirs.values():
        d.mkdir(exist_ok=True)
    quality_dir = outdir / "quality"
    quality_dir.mkdir(exist_ok=True)
    (outdir / "tuning").mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}
    depot = depot_wrapper(rows)
    mag = mag_wrapper(rows)
    backends = [b for b in BACKENDS if b in distinct(rows, "alloc")]

    alloc_classes = [("base alloc", "base alloc"), ("multi alloc", "multi alloc"),
                     ("huge alloc", "huge alloc")]
    free_classes = [("base free", "base free"), ("multi free", "multi free"),
                    ("huge free", "huge free")]
    thr_classes = [("throughput", "multi alloc")]
    for m in machines:
        sfx = "" if len(machines) == 1 else f"_{m}"
        for tier, wlabel in [(depot, "depot-lazy"), (mag, "mag")]:
            tag = "dep" if wlabel == "depot-lazy" else "mag"
            crossdir = crossdirs[tag]
            fig_crossover_heatmap(rows, crossdir / f"{tag}_crossover_alloc{sfx}",
                                  tier, wlabel, alloc_classes, "p99_ns", False,
                                  "alloc", m, 100.0)
            fig_crossover_heatmap(rows,
                                  crossdir / f"{tag}_crossover_free{sfx}",
                                  tier, wlabel, free_classes, "p99_ns", False,
                                  "free", m, 100.0)
            fig_crossover_heatmap(rows,
                                  crossdir / f"{tag}_crossover_throughput{sfx}",
                                  tier, wlabel, thr_classes, "success_mops", True,
                                  "throughput", m, 150.0)
            fig_health_plane(rows, quality_dir / f"{tag}_health{sfx}", tier,
                             wlabel, m)
            fig_absolute_throughput(
                rows, quality_dir / f"{tag}_absolute_throughput{sfx}", tier,
                wlabel, m)

    cont_classes = [("base alloc", "base alloc", "p99_ns", False),
                    ("multi alloc", "multi alloc", "p99_ns", False),
                    ("huge alloc", "huge alloc", "p99_ns", False),
                    ("throughput", "multi alloc", "success_mops", True)]
    for backend in backends:
        fig_contention_control(rows, machines, style,
                               outdir / f"contention_control_{backend}", depot,
                               "depot-lazy", cont_classes, backend)
    fig_backend_comparison(rows, machines, style, outdir / "backend_comparison")
    fig_flush_comparison(rows, machines, style, outdir / "tuning" / "flush_comparison")


if __name__ == "__main__":
    main()
