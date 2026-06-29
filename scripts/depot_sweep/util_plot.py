#!/usr/bin/env python3
"""Render the depot_util (crossover-disentangling) figures from the tidy CSV(s).

`util_sweep.sh` collapses every second-order axis (one cap/dcap, kernel mix,
directional flow, handoff=50) and sweeps the (pool x util_peak) plane across all
three backends. The question it exists to answer: is the depot-vs-bare crossover
a function of **pool size**, **fill %**, or **absolute free frames**? — i.e.
which x-axis collapses the family of per-pool curves onto one.

    python3 scripts/depot_sweep/util_plot.py benches/data/depot_util/ figures/depot_util/

Reuses the depot_sweep loader/helpers (same binary, same schema). Needs the
`util_peak_pct` column (the swept fill target); older CSVs without it can be
backfilled from the four peak_fill bands.

Figures:

  1. disentangle        — depot-lazy multi-alloc p99 speed-up vs bare plotted
                          against each candidate x-axis (pool / fill / free
                          frames), one row per backend, at t=8. The panel that
                          collapses the per-pool curves names the controlling
                          variable.
  2. contention_control — speed-up vs threads, one line per pool, faceted by
                          fill: the crossover should vanish at t=1 (no
                          contention) and grow with cores.
  3. backend_crossover  — speed-up vs pool, one line per backend, faceted by
                          fill: does the crossover sit at the same pool for
                          summary / bitmap / freelist?
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Shared loader/helpers from the depot_sweep plotter (same dir, import-safe: its
# work is behind a __main__ guard).
from plot import cellval, distinct, finish, load, shades

BACKENDS = ["summary", "bitmap", "freelist"]
UTILS = [40, 60, 80, 99]
THREADS = [1.0, 2.0, 4.0, 8.0]
CLS = "multi alloc"                # the class where the crossover lives


def depot_wrapper(rows):
    """The depot-lazy wrapper present in the data (util_sweep pins one cap/dcap,
    so there is exactly one); auto-detected so the figure tracks whatever cap the
    study was run at rather than hard-coding it."""
    for w in distinct(rows, "wrapper"):
        if w.startswith("depot-lazy-"):
            return w
    raise SystemExit("no depot-lazy wrapper in data")


def speedup(rows, depot, backend, pool, threads, util, q="p99_ns"):
    """depot-lazy speed-up vs bare (%) for one cell; nan if either side absent."""
    base = dict(alloc=backend, pool_frames=pool, threads=threads,
                util_peak_pct=str(util))
    base["class"] = CLS
    b = cellval(rows, q, wrapper="bare", **base)
    v = cellval(rows, q, wrapper=depot, **base)
    return 100.0 * (b - v) / b if b and v == v and b == b else nan


def fill_of(rows, backend, pool, threads, util):
    """Actual peak fill (%) of the bare run at this operating point."""
    base = dict(alloc=backend, pool_frames=pool, threads=threads,
                util_peak_pct=str(util))
    base["class"] = CLS
    return cellval(rows, "peak_fill_pct", wrapper="bare", **base)


# ---------------------------------------------------------------- figures -----

def fig_disentangle(rows, out, threads=8.0):
    """The collapse test. For each backend (rows), plot the depot-vs-bare
    speed-up against pool, fill, and free frames (cols). Whichever panel lines
    the per-pool curves up onto one master curve identifies the controlling
    variable; the others fan out."""
    pools = distinct(rows, "pool_frames")
    depot = depot_wrapper(rows)
    pcol = shades(pools, "viridis")
    ucol = shades(UTILS, "plasma")
    backends = [b for b in BACKENDS if b in distinct(rows, "alloc")]
    ncol = 3
    fig, axes = plt.subplots(len(backends), ncol,
                             figsize=(4.2 * ncol, 3.2 * len(backends)),
                             squeeze=False)
    for ri, backend in enumerate(backends):
        ax_pool, ax_fill, ax_free = axes[ri]
        # vs pool: one line per util (does pool matter at fixed fill?)
        for u in UTILS:
            ys = [speedup(rows, depot, backend, p, threads, u) for p in pools]
            ax_pool.plot([int(p) for p in pools], ys, marker="o", ms=4,
                         color=ucol[u], label=f"fill~{u}")
        # vs fill / vs free: one line per pool (do the pools collapse?)
        for p in pools:
            fills = [fill_of(rows, backend, p, threads, u) for u in UTILS]
            sp = [speedup(rows, depot, backend, p, threads, u) for u in UTILS]
            pts = [(f, s, p * (1 - f / 100.0)) for f, s in zip(fills, sp)
                   if f == f]
            if not pts:
                continue
            pts.sort()
            ax_fill.plot([f for f, _, _ in pts], [s for _, s, _ in pts],
                         marker="o", ms=4, color=pcol[p], label=f"{int(p)}")
            free_sorted = sorted(pts, key=lambda x: x[2])
            ax_free.plot([fr for _, _, fr in free_sorted],
                         [s for _, s, _ in free_sorted],
                         marker="o", ms=4, color=pcol[p])
        for ax in (ax_pool, ax_fill, ax_free):
            ax.axhline(0, color="#888", lw=1, ls="--")
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
        ax_pool.set_xscale("log")
        ax_free.set_xscale("log")
        ax_pool.set_ylabel(f"{backend}\nspeed-up vs bare (%)", fontsize=9)
        if ri == 0:
            ax_pool.set_title("vs pool size", fontsize=9)
            ax_fill.set_title("vs fill %", fontsize=9)
            ax_free.set_title("vs free frames", fontsize=9)
            ax_pool.legend(fontsize=6, frameon=False, title="util", title_fontsize=6)
            ax_fill.legend(fontsize=6, frameon=False, title="pool", title_fontsize=6)
        if ri == len(backends) - 1:
            ax_pool.set_xlabel("pool (frames)")
            ax_fill.set_xlabel("peak fill (%)")
            ax_free.set_xlabel("free frames (pool x (1-fill))")
    fig.suptitle(f"Crossover disentangling — depot-lazy {CLS} p99 vs bare "
                 f"(t={int(threads)}, cap=64, dcap=2048, directional, kernel): "
                 f"which axis collapses the per-pool curves?", fontsize=11)
    finish(fig, out)


def fig_contention_control(rows, out, backend="summary"):
    """speed-up vs threads, one line per pool, faceted by fill. t=1 is the
    no-contention control: the crossover should collapse to ~0 there and open up
    as cores are added."""
    pools = distinct(rows, "pool_frames")
    depot = depot_wrapper(rows)
    pcol = shades(pools, "viridis")
    fig, axes = plt.subplots(1, len(UTILS), figsize=(3.4 * len(UTILS), 3.4),
                             squeeze=False, sharey=True)
    for ci, u in enumerate(UTILS):
        ax = axes[0][ci]
        for p in pools:
            ys = [speedup(rows, depot, backend, p, t, u) for t in THREADS]
            ax.plot(range(len(THREADS)), ys, marker="o", ms=4, color=pcol[p],
                    label=f"{int(p)}")
        ax.axhline(0, color="#888", lw=1, ls="--")
        ax.set_xticks(range(len(THREADS)))
        ax.set_xticklabels([int(t) for t in THREADS])
        ax.grid(True, ls=":", lw=0.5, alpha=0.6)
        ax.set_title(f"fill ~ {u}%", fontsize=9)
        ax.set_xlabel("threads")
        if ci == 0:
            ax.set_ylabel("speed-up vs bare (%)")
    axes[0][0].legend(fontsize=6, frameon=False, title="pool", title_fontsize=6)
    fig.suptitle(f"Contention control ({backend}, depot-lazy {CLS} p99): the "
                 f"crossover vanishes at t=1 and grows with cores", fontsize=11)
    finish(fig, out)


def fig_backend_crossover(rows, out, threads=8.0):
    """speed-up vs pool, one line per backend, faceted by fill: do summary /
    bitmap / freelist cross zero at the same pool? (freelist is gated to the
    three smaller pools.)"""
    pools = distinct(rows, "pool_frames")
    depot = depot_wrapper(rows)
    backends = [b for b in BACKENDS if b in distinct(rows, "alloc")]
    bcol = shades(backends, "tab10") if len(backends) <= 10 else \
        shades(backends, "viridis")
    fig, axes = plt.subplots(1, len(UTILS), figsize=(3.4 * len(UTILS), 3.4),
                             squeeze=False, sharey=True)
    for ci, u in enumerate(UTILS):
        ax = axes[0][ci]
        for backend in backends:
            ys = [speedup(rows, depot, backend, p, threads, u) for p in pools]
            ax.plot([int(p) for p in pools], ys, marker="o", ms=4,
                    color=bcol[backend], label=backend)
        ax.axhline(0, color="#888", lw=1, ls="--")
        ax.set_xscale("log")
        ax.grid(True, ls=":", lw=0.5, alpha=0.6)
        ax.set_title(f"fill ~ {u}%", fontsize=9)
        ax.set_xlabel("pool (frames)")
        if ci == 0:
            ax.set_ylabel("speed-up vs bare (%)")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Backend crossover (depot-lazy {CLS} p99 vs bare, "
                 f"t={int(threads)}): where each backend crosses zero",
                 fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_util"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_util")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load(src)
    fig_disentangle(rows, outdir / "disentangle")
    fig_contention_control(rows, outdir / "contention_control")
    fig_backend_crossover(rows, outdir / "backend_crossover")


if __name__ == "__main__":
    main()
