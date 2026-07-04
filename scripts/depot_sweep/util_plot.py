#!/usr/bin/env python3
"""Render the depot_util figures.

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column, derived from the file stem), so a second machine's run drops
straight in. Reuses the depot_sweep loader/helpers.  Pure matplotlib + numpy +
stdlib csv (no pandas):
`pip install matplotlib`.

    python3 scripts/depot_sweep/util_plot.py benches/data/depot_util/ figures/depot_util/

Figures: dep_crossover/dep_crossover_alloc, dep_crossover/dep_crossover_free,
        dep_crossover/dep_crossover_throughput,
        mag_crossover/mag_crossover_alloc, mag_crossover/mag_crossover_free,
        mag_crossover/mag_crossover_throughput,
        contention_control, quality/*_health, quality/*_absolute_throughput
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
                  load, relative_cell, shades)

BACKENDS = ["summary", "bitmap", "freelist"]


def depot_wrapper(rows):
    """The depot-lazy wrapper present in the data (util_sweep pins one cap/dcap,
    so there is exactly one); auto-detected so the figure tracks whatever cap the
    study was run at rather than hard-coding it."""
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
    # Keep the complete plane. The old four-corner summary hid the saturation
    # transition moving from t=4 to t=8 as pool size changed.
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
            for yi in range(len(combos)):
                for ti in range(len(threads)):
                    val = g[yi][ti]
                    if val == val:
                        ax.text(ti, yi, f"{val:+.0f}", ha="center", va="center",
                                fontsize=7,
                                color="white" if abs(val) > 0.55 * clamp
                                else "black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Healthy {wlabel} crossover ({op}): speed-up vs bare over "
                 f"the complete pool x target-fill plane ({wrapper}, "
                 f"directional, kernel, handoff=50%, {machine}); >="
                 f"{MIN_OPERATION_SUCCESS_PCT:.0f}% success, achieved fill "
                 f"matched within {MAX_COMPARISON_FILL_DELTA_PP:g} pp",
                 fontsize=11)
    finish(fig, out)


def fig_contention_control(rows, machines, style, out, wrapper, wlabel, classes,
                           backend="summary"):
    """Speed-up vs threads, one line per fill, faceted by pool (cols) and metric
    (rows: base / multi / huge alloc + throughput). t=1 is the no-contention
    control. `classes` is (row label, class to pin, metric, higher_better)."""
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    utils = distinct(rows, "util_peak_pct")
    ucol = shades(utils, "plasma")
    fig, axes = plt.subplots(len(classes), len(pools),
                             figsize=(3.4 * len(pools), 2.9 * len(classes)),
                             squeeze=False, sharex=True, sharey="row")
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
            ax.axhline(0, color="#888", lw=1, ls="--")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(classes) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{clabel}\nspeed-up vs bare (%)", fontsize=9)
    axes[0][0].legend(fontsize=6, frameon=False)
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
    """Absolute successful throughput for bare and one cached tier.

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


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_util"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_util")
    outdir.mkdir(parents=True, exist_ok=True)
    crossdirs = {
        "dep": outdir / "dep_crossover",
        "mag": outdir / "mag_crossover",
    }
    for d in crossdirs.values():
        d.mkdir(exist_ok=True)
    quality_dir = outdir / "quality"
    quality_dir.mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}
    depot = depot_wrapper(rows)
    mag = mag_wrapper(rows)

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
    fig_contention_control(rows, machines, style, outdir / "contention_control",
                           depot, "depot-lazy", cont_classes)


if __name__ == "__main__":
    main()
