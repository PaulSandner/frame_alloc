#!/usr/bin/env python3
"""Render the depot_util (crossover) figures from the tidy CSV(s).

`util_sweep.sh` collapses every second-order axis (one cap/dcap, kernel mix,
directional flow, handoff=50) and sweeps the (pool x util_peak) plane across all
three backends. These figures answer: where does the cached tier (depot-lazy /
mag) cross over from loss to win vs bare, and does that crossover sit at the same
pool for every backend?

    python3 scripts/depot_sweep/util_plot.py benches/data/depot_util/ figures/depot_util/

Reuses the depot_sweep loader/helpers (same binary, same schema). Needs the
`util_peak_pct` column (the swept fill target).

Multi-machine handling follows scripts/depot_sweep/plot.py: the contention line
figure overlays machines, one line *style* per machine (colour stays reserved
for the discrete knob — fill), the machine named in the legend, and its
categorical thread x-axis is the union of every machine's thread set so each line
stops where its data ends. Heatmaps can't overlay machines, so the crossover
figures emit one figure per machine (file suffixed with the machine name when
there is more than one), and each takes its threads axis from that machine.

Figures (all crossover figures land in a backend_crossover/ subdirectory):

  1. backend_crossover/dep_crossover_alloc  — depot-lazy speed-up vs bare as a
     backend_crossover/dep_crossover_throughput  heatmap per backend (cols), rows
                          = size class (base / multi / huge alloc); each heatmap
                          is threads (x, all measured) x the four (pool x fill)
                          corners (y: min/max pool x min/max fill). The
                          throughput twin keeps a single throughput row (a
                          cell-level scalar, identical across classes).
  2. backend_crossover/mag_crossover_alloc  — same, for the magazine tier.
     backend_crossover/mag_crossover_throughput
  3. contention_control — speed-up vs threads, one line per fill, faceted by pool
                          (cols) and metric (rows: base / multi / huge alloc +
                          throughput). t=1 is the no-contention control: the
                          crossover should collapse there and open up with cores.
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Shared loader/helpers from the depot_sweep plotter (same dir, import-safe: its
# work is behind a __main__ guard).
from plot import STYLES, cat_axis, cellval, distinct, finish, load, shades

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
    """Cached-tier speed-up vs bare (%) for one cell; nan if either side absent.
    p99 is lower-is-better ((bare-v)/bare); throughput is higher-is-better
    ((v-bare)/bare)."""
    base = dict(alloc=backend, pool_frames=pool, threads=threads,
                util_peak_pct=str(util), machine=machine)
    base["class"] = cls
    b = cellval(rows, metric, wrapper="bare", **base)
    v = cellval(rows, metric, wrapper=wrapper, **base)
    if not (b and v == v and b == b):
        return nan
    return 100.0 * (v - b) / b if higher_better else 100.0 * (b - v) / b


# ---------------------------------------------------------------- figures -----

def fig_crossover_heatmap(rows, out, wrapper, wlabel, classes, metric,
                          higher_better, op, machine, clamp):
    """Speed-up vs bare as one heatmap per backend (cols), faceted by size class
    (rows; throughput collapses to one row). Each heatmap spans threads (x, all
    measured on this machine) x the four (pool x fill) corners (y: min/max pool x
    min/max fill). Diverging RdYlGn (green beats bare), colour clamped to
    +/-`clamp`% with the true value annotated. `classes` is (row label, class to
    pin) — throughput pins a class purely to select the cell. One figure per
    machine (a heatmap can't overlay them)."""
    backends = [b for b in BACKENDS if b in distinct(rows, "alloc")]
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    pools = distinct(rows, "pool_frames")
    utils = distinct(rows, "util_peak_pct")
    pmin, pmax = pools[0], pools[-1]
    fmin, fmax = utils[0], utils[-1]
    combos = [(pmin, fmin), (pmin, fmax), (pmax, fmin), (pmax, fmax)]
    ylabels = [f"p{int(p)}·f{f}%" for p, f in combos]
    fig, axes = plt.subplots(len(classes), len(backends),
                             figsize=(3.8 * len(backends), 2.9 * len(classes)),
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
                           aspect="auto")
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
    fig.suptitle(f"{wlabel} crossover ({op}): speed-up vs bare over threads x "
                 f"(pool x fill) corners, one heatmap per backend "
                 f"({wrapper}, directional, kernel, handoff=50%, {machine}); "
                 f"colour clamped to +/-{clamp:.0f}%", fontsize=11)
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
    fig.suptitle(f"Contention control ({backend}, {wlabel} vs bare): the "
                 f"crossover vanishes at t=1 and grows with cores; lines = fill, "
                 f"cols = pool ({wrapper}, directional, kernel, handoff=50%)",
                 fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_util"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_util")
    outdir.mkdir(parents=True, exist_ok=True)
    crossdir = outdir / "backend_crossover"
    crossdir.mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}
    depot = depot_wrapper(rows)
    mag = mag_wrapper(rows)

    alloc_classes = [("base alloc", "base alloc"), ("multi alloc", "multi alloc"),
                     ("huge alloc", "huge alloc")]
    thr_classes = [("throughput", "multi alloc")]
    # Heatmaps can't overlay machines, so emit one figure per machine (suffixed
    # only when there is more than one to disambiguate).
    for m in machines:
        sfx = "" if len(machines) == 1 else f"_{m}"
        for tier, wlabel in [(depot, "depot-lazy"), (mag, "mag")]:
            tag = "dep" if wlabel == "depot-lazy" else "mag"
            fig_crossover_heatmap(rows, crossdir / f"{tag}_crossover_alloc{sfx}",
                                  tier, wlabel, alloc_classes, "p99_ns", False,
                                  "alloc", m, 100.0)
            fig_crossover_heatmap(rows,
                                  crossdir / f"{tag}_crossover_throughput{sfx}",
                                  tier, wlabel, thr_classes, "thrpt_mops", True,
                                  "throughput", m, 150.0)

    cont_classes = [("base alloc", "base alloc", "p99_ns", False),
                    ("multi alloc", "multi alloc", "p99_ns", False),
                    ("huge alloc", "huge alloc", "p99_ns", False),
                    ("throughput", "multi alloc", "thrpt_mops", True)]
    fig_contention_control(rows, machines, style, outdir / "contention_control",
                           depot, "depot-lazy", cont_classes)


if __name__ == "__main__":
    main()
