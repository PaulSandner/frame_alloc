#!/usr/bin/env python3
"""Render the depot_crosscpu figures (cross-CPU free hand-off sensitivity).

depot_crosscpu sweeps `flow` x `handoff_pct` (directional: 0/25/50/75/100,
symmetric: 0/20/50) x pool_frames x threads, at shipping cap/dcap and a
fixed target fill. This is the one axis `plot.py`'s own figures only sample
at 2-3 curated points (`FLOW_VARIANTS`) — here every swept (flow, handoff)
pair gets its own row, so the full sensitivity curve is visible rather than
blended into a single median (which is what naively reusing `util_plot.py`'s
`cell_speedup`, which never pins flow/handoff, silently did).

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column, derived from the file stem). Reuses the depot_sweep
loader/helpers. Pure matplotlib + numpy + stdlib csv (no pandas):
`pip install matplotlib`.

    python3 scripts/depot_sweep/crosscpu_plot.py benches/data/depot_crosscpu/ figures/depot_crosscpu/

Figures: alloc_comparison, free_comparison, alloc_fail_comparison,
        throughput_comparison, workload_health_<machine>,
        scaling/handoff_heatmap_<flow>_<machine>
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Shared loader/helpers from the depot_sweep plotter.
from plot import (MIN_OPERATION_SUCCESS_PCT, STYLES, TIER_COLOR, cat_axis,
                  cellval, distinct, finish, grade_proxies, graded_cell,
                  load, mark_excluded_cell, plot_graded, relative_cell)

# Shipping cap/dcap and workload mix (this sweep pins all of these; flow x
# handoff_pct is the swept axis).
CAP = "128"
DCAP = "512"
MIX = "kernel"

TIERS = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
         ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
CACHED_TIERS = [("mag", f"mag-c{CAP}"), ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
ALLOC_CLASSES = [("base alloc", "base alloc"), ("multi alloc", "multi alloc"),
                 ("huge alloc", "huge alloc")]

# One representative size class per headline figure (mirrors `plot.py`'s own
# choice of pinning FLOW/HANDOFF/MIX as a single representative operating
# point elsewhere): base alloc/free is where the cached tiers earn their
# keep, and is the class with the richest fail-path sample count.
REP_CLASS = {"alloc": "base alloc", "free": "base free", "fail": "base alloc fail"}


def flow_handoff_pairs(rows):
    """Every (flow, handoff_pct) pair actually swept, directional first (in
    ascending handoff), then symmetric."""
    pairs = {(r["flow"], r["handoff_pct"]) for r in rows
             if r.get("flow") is not None and r.get("handoff_pct") is not None}
    order = {"directional": 0, "symmetric": 1}
    return sorted(pairs, key=lambda p: (order.get(p[0], 2), p[1]))


def fig_class_comparison(rows, machines, style, out, cls, op, metric="p99_ns",
                         metric_label="p99"):
    """`metric` vs threads, one line per tier, rows = every swept
    (flow, handoff) pair, cols = pool. `cls` pins one representative size
    class (see `REP_CLASS`) so the (flow, handoff) axis — the actual point of
    this sweep — can occupy the row facet instead."""
    pools = distinct(rows, "pool_frames")
    pairs = flow_handoff_pairs(rows)
    threads = distinct(rows, "threads")
    is_tail = metric == "max_ns"
    fig, axes = plt.subplots(len(pairs), len(pools),
                             figsize=(3.4 * len(pools), 2.3 * len(pairs)),
                             squeeze=False, sharex=True)
    for ri, (flow, handoff) in enumerate(pairs):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_data = False
            for m in machines:
                base = {"class": cls, "flow": flow, "mix": MIX,
                        "handoff_pct": handoff, "pool_frames": pool, "machine": m}
                for label, wrapper in TIERS:
                    cells = [graded_cell(rows, metric, wrapper=wrapper,
                                         threads=t, **base) for t in threads]
                    had_data |= any(c[1] == c[1] for c in cells)
                    lbl = label + (f" · {m}" if len(machines) > 1 else "")
                    plot_graded(ax, range(len(threads)), cells,
                                TIER_COLOR[label], ls=style[m], label=lbl,
                                show_spread=True)
            if is_tail and had_data:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(pairs) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{flow} {handoff:g}%\n{metric_label} (ns)",
                              fontsize=8)
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Cross-CPU sensitivity ({op}, class={cls}): {metric_label} "
                 f"vs threads by flow x handoff_pct (cap={CAP}, dcap={DCAP}, "
                 f"{MIX})", fontsize=11)
    finish(fig, out)


def fig_throughput_comparison(rows, machines, style, out):
    """Successful allocator calls/s vs threads, one line per tier, rows =
    every swept (flow, handoff) pair, cols = pool."""
    pools = distinct(rows, "pool_frames")
    pairs = flow_handoff_pairs(rows)
    threads = distinct(rows, "threads")
    fig, axes = plt.subplots(len(pairs), len(pools),
                             figsize=(3.4 * len(pools), 2.3 * len(pairs)),
                             squeeze=False, sharex=True)
    for ri, (flow, handoff) in enumerate(pairs):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for m in machines:
                base = {"class": "multi alloc", "flow": flow, "mix": MIX,
                        "handoff_pct": handoff, "pool_frames": pool, "machine": m}
                for label, wrapper in TIERS:
                    cells = [graded_cell(rows, "success_mops", wrapper=wrapper,
                                         threads=t, **base) for t in threads]
                    lbl = label + (f" · {m}" if len(machines) > 1 else "")
                    plot_graded(ax, range(len(threads)), cells,
                                TIER_COLOR[label], ls=style[m], label=lbl,
                                show_spread=True)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(pairs) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{flow} {handoff:g}%\nsuccessful Mops",
                              fontsize=8)
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Cross-CPU sensitivity: successful-op throughput vs threads "
                 f"by flow x handoff_pct (cap={CAP}, dcap={DCAP}, {MIX})",
                 fontsize=11)
    finish(fig, out)


def fig_workload_health(rows, out, machine):
    """Two harness-validation questions, x = requested handoff_pct, one panel
    per (flow, pool): does the achieved cross-CPU hand-off rate track the
    requested one (a tier that satisfies frees locally from its own cache
    would under-shoot it), and does operation success hold up as the
    requested rate rises. Lines = tier x thread count (machine is one file
    per machine instead, freeing up linestyle for thread)."""
    pools = distinct(rows, "pool_frames")
    flows = distinct(rows, "flow")
    threads = distinct([r for r in rows if r.get("machine") == machine], "threads")
    tstyle = {t: STYLES[i % len(STYLES)] for i, t in enumerate(threads)}
    metrics = [("achieved handoff", "handoff_actual_pct", True),
               ("successful operations", "operation_success_pct", False)]
    cols = [(flow, pool) for flow in flows for pool in pools]
    fig, axes = plt.subplots(len(metrics), len(cols),
                             figsize=(3.6 * len(cols), 2.8 * len(metrics)),
                             squeeze=False)
    for ri, (mlabel, metric, is_diag) in enumerate(metrics):
        for ci, (flow, pool) in enumerate(cols):
            ax = axes[ri][ci]
            handoffs = sorted({r["handoff_pct"] for r in rows
                               if r.get("flow") == flow})
            for label, wrapper in TIERS:
                for t in threads:
                    base = {"class": "base alloc", "flow": flow, "mix": MIX,
                            "pool_frames": pool, "threads": t,
                            "machine": machine, "wrapper": wrapper}
                    ys = [cellval(rows, metric, quality="status",
                                 handoff_pct=h, **base) for h in handoffs]
                    ax.plot(handoffs, ys, marker="o", ms=3,
                            color=TIER_COLOR[label], ls=tstyle[t],
                            label=f"{label} · t{int(t)}")
            if is_diag:
                ax.plot([0, 100], [0, 100], ls=":", color="#aa4444", lw=1)
                ax.set_ylim(-2, 103)
            else:
                ax.axhline(MIN_OPERATION_SUCCESS_PCT, color="#aa4444", lw=0.8,
                          ls=":")
                ax.set_ylim(-2, 103)
            if ri == 0:
                ax.set_title(f"{flow}, pool {int(pool)}", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("requested handoff_pct")
            if ci == 0:
                ax.set_ylabel(f"{mlabel} (%)", fontsize=9)
    axes[0][0].legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle(f"Workload health vs requested cross-CPU hand-off rate "
                 f"({machine}, cap={CAP}, dcap={DCAP}, {MIX}); dotted = "
                 "y=x diagonal (top row) / success threshold (bottom row)",
                 fontsize=10)
    finish(fig, out)


def fig_handoff_heatmap(rows, out, flow, machine):
    """Speed-up vs bare over the pool x handoff_pct plane (y) x threads (x),
    for one flow. Direct analogue of the fill-plane crossover heatmaps in
    `util_plot.py`/`backend_plot.py` with `handoff_pct` swapped in for
    "fill"."""
    pools = distinct(rows, "pool_frames")
    handoffs = sorted({r["handoff_pct"] for r in rows if r.get("flow") == flow})
    combos = [(pool, h) for pool in pools for h in handoffs]
    ylabels = [f"p{int(p)}·h{h:g}%" for p, h in combos]
    threads = distinct([r for r in rows if r.get("machine") == machine], "threads")
    fig, axes = plt.subplots(len(ALLOC_CLASSES), len(CACHED_TIERS),
                             figsize=(4.2 * len(CACHED_TIERS),
                                     3.4 * len(ALLOC_CLASSES)),
                             squeeze=False)
    for ri, (clabel, pin) in enumerate(ALLOC_CLASSES):
        for ci, (label, wrapper) in enumerate(CACHED_TIERS):
            ax = axes[ri][ci]
            g = np.full((len(combos), len(threads)), nan)
            for yi, (pool, h) in enumerate(combos):
                for ti, t in enumerate(threads):
                    common = dict(pool_frames=pool, threads=t, flow=flow,
                                  mix=MIX, handoff_pct=h, machine=machine,
                                  **{"class": pin})
                    g[yi][ti] = relative_cell(
                        rows, "p99_ns", dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common), higher_better=False)
            im = ax.imshow(g, cmap="RdYlGn", vmin=-100, vmax=100,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=7)
            if ri == 0:
                ax.set_title(label, fontsize=9)
            if ri == len(ALLOC_CLASSES) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{clabel}\npool · handoff", fontsize=9)
            for yi, (pool, h) in enumerate(combos):
                for ti, t in enumerate(threads):
                    val = g[yi][ti]
                    if val == val:
                        ax.text(ti, yi, f"{val:+.0f}", ha="center", va="center",
                                fontsize=7, color="white" if abs(val) > 55
                                else "black")
                    else:
                        common = dict(pool_frames=pool, threads=t, flow=flow,
                                      mix=MIX, handoff_pct=h, machine=machine,
                                      **{"class": pin})
                        grade = graded_cell(rows, "p99_ns", wrapper=wrapper,
                                            **common)[0]
                        mark_excluded_cell(ax, ti, yi, grade)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Speed-up vs bare on the pool x handoff_pct plane ({flow}, "
                 f"p99 alloc, cap={CAP}, dcap={DCAP}, {MIX}, {machine}); "
                 "healthy cells only", fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_crosscpu"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_crosscpu")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "scaling").mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}

    fig_class_comparison(rows, machines, style, outdir / "alloc_comparison",
                         REP_CLASS["alloc"], "alloc")
    fig_class_comparison(rows, machines, style, outdir / "free_comparison",
                         REP_CLASS["free"], "free")
    fig_class_comparison(rows, machines, style,
                         outdir / "alloc_fail_comparison", REP_CLASS["fail"],
                         "failed alloc", metric="max_ns", metric_label="max")
    fig_throughput_comparison(rows, machines, style,
                              outdir / "throughput_comparison")
    for m in machines:
        fig_workload_health(rows, outdir / f"workload_health_{m}", m)
        for flow in distinct(rows, "flow"):
            fig_handoff_heatmap(rows, outdir / "scaling" /
                                f"handoff_heatmap_{flow}_{m}", flow, m)


if __name__ == "__main__":
    main()
