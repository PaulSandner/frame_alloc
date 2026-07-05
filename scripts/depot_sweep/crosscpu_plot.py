#!/usr/bin/env python3
"""Render cross-CPU hand-off sensitivity with handoff on the primary x-axis.

The compact headline figure replaces one row per handoff value with direct
sensitivity curves.  Per-flow heatmaps retain every pool/thread/handoff cell.
Measured but excluded cells are demoted to markers or hatched, never erased.

    python3 scripts/depot_sweep/crosscpu_plot.py benches/data/depot_crosscpu/ figures/depot_crosscpu/

Figures:
  handoff_sensitivity
  workload_health_<machine>
  performance_map_<flow>_<machine>
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot import (MIN_OPERATION_SUCCESS_PCT, STYLES, TIER_COLOR, cellval,
                  distinct, finish, grade_proxies, graded_cell, load,
                  mark_excluded_cell, mark_relative_excluded_cell,
                  matching_rows, plot_graded,
                  prepare_output_dir, relative_cell)

CAP = "128"
DCAP = "512"
MIX = "kernel"
THREAD_REP = 8.0

TIERS = [
    ("bare", "bare", TIER_COLOR["bare"]),
    ("mag", f"mag-c{CAP}", TIER_COLOR["mag"]),
    ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}", TIER_COLOR["depot-lazy"]),
    ("depot-full", f"depot-full-c{CAP}-d{DCAP}", "#ff7f0e"),
]
CACHED_TIERS = TIERS[1:]
METRICS = [
    ("base alloc p99", "base alloc", "p99_ns", False, 100.0, "ns"),
    ("huge alloc p99", "huge alloc", "p99_ns", False, 100.0, "ns"),
    ("base free p99", "base free", "p99_ns", False, 100.0, "ns"),
    ("successful throughput", "multi alloc", "success_mops", True, 150.0,
     "million ops/s"),
]


def flows(rows):
    order = ("directional", "symmetric")
    return distinct(rows, "flow", order=order)


def handoffs(rows, flow):
    return sorted({r["handoff_pct"] for r in rows if r.get("flow") == flow})


def measured_grade(rows, metric, **pin):
    matched, _ = matching_rows(rows, quality="all", **pin)
    if not matched:
        return "missing"
    return graded_cell(rows, metric, **pin)[0]


def fig_handoff_sensitivity(rows, machines, style, out):
    """Headline view: absolute performance vs requested cross-CPU handoff."""
    pools = distinct(rows, "pool_frames")
    flow_values = flows(rows)
    columns = [(flow, pool) for flow in flow_values for pool in pools]
    fig, axes = plt.subplots(len(METRICS), len(columns),
                             figsize=(3.45 * len(columns),
                                     2.7 * len(METRICS)), squeeze=False)
    for ri, (label, cls, metric, _, _, unit) in enumerate(METRICS):
        for ci, (flow, pool) in enumerate(columns):
            ax = axes[ri][ci]
            hs = handoffs(rows, flow)
            for machine in machines:
                for tier, wrapper, color in TIERS:
                    cells = [
                        graded_cell(
                            rows, metric, alloc="summary", wrapper=wrapper,
                            pool_frames=pool, threads=THREAD_REP, flow=flow,
                            mix=MIX, handoff_pct=h, machine=machine,
                            **{"class": cls},
                        )
                        for h in hs
                    ]
                    legend = tier + (f" · {machine}" if len(machines) > 1 else "")
                    plot_graded(ax, hs, cells, color, ls=style[machine],
                                label=legend, show_spread=True)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"{flow}\npool {int(pool)}", fontsize=9)
            if ri == len(METRICS) - 1:
                ax.set_xlabel("requested handoff (%)")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=6,
                      frameon=False)
    fig.suptitle(f"Cross-CPU handoff sensitivity at {int(THREAD_REP)} threads "
                 f"(cap={CAP}, dcap={DCAP}, {MIX})", fontsize=11)
    finish(fig, out)


def fig_workload_health(rows, out, machine):
    """Validate achieved handoff and progress over the complete handoff axis."""
    pools = distinct(rows, "pool_frames")
    flow_values = flows(rows)
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    tstyle = {t: STYLES[i % len(STYLES)] for i, t in enumerate(threads)}
    columns = [(flow, pool) for flow in flow_values for pool in pools]
    metrics = [
        ("achieved handoff", "handoff_actual_pct", True),
        ("successful operations", "operation_success_pct", False),
    ]
    fig, axes = plt.subplots(len(metrics), len(columns),
                             figsize=(3.55 * len(columns), 2.8 * len(metrics)),
                             squeeze=False)
    for ri, (label, metric, diagonal) in enumerate(metrics):
        for ci, (flow, pool) in enumerate(columns):
            ax = axes[ri][ci]
            hs = handoffs(rows, flow)
            for tier, wrapper, color in TIERS:
                for thread in threads:
                    ys = [
                        cellval(
                            rows, metric, quality="status", alloc="summary",
                            wrapper=wrapper, pool_frames=pool, threads=thread,
                            flow=flow, mix=MIX, handoff_pct=h, machine=machine,
                            **{"class": "base alloc"},
                        )
                        for h in hs
                    ]
                    ax.plot(hs, ys, marker="o", ms=3, color=color,
                            ls=tstyle[thread], label=f"{tier} · t{int(thread)}")
            if diagonal:
                ax.plot([0, 100], [0, 100], ls=":", color="#aa4444", lw=1)
            else:
                ax.axhline(MIN_OPERATION_SUCCESS_PCT, color="#aa4444",
                           lw=0.8, ls=":")
            ax.set_ylim(-2, 103)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"{flow}, pool {int(pool)}", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("requested handoff (%)")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)", fontsize=9)
    axes[0][0].legend(fontsize=5.5, frameon=False, ncol=2)
    fig.suptitle(f"Cross-CPU workload health ({machine}); dotted = y=x "
                 "handoff target / operation-success threshold", fontsize=10)
    finish(fig, out)


def fig_performance_map(rows, out, flow, machine):
    """All pool x handoff x thread cells, including free and throughput."""
    pools = distinct(rows, "pool_frames")
    hs = handoffs(rows, flow)
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    combos = [(pool, h) for pool in pools for h in hs]
    ylabels = [f"p{int(pool)} · h{h:g}%" for pool, h in combos]
    fig, axes = plt.subplots(len(METRICS), len(CACHED_TIERS),
                             figsize=(4.15 * len(CACHED_TIERS),
                                     3.8 * len(METRICS)), squeeze=False)
    for ri, (mlabel, cls, metric, higher, clamp, _) in enumerate(METRICS):
        for ci, (tier, wrapper, _) in enumerate(CACHED_TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(combos), len(threads)), nan)
            for yi, (pool, handoff) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    common = dict(alloc="summary", pool_frames=pool,
                                  threads=thread, flow=flow, mix=MIX,
                                  handoff_pct=handoff, machine=machine,
                                  **{"class": cls})
                    grid[yi][xi] = relative_cell(
                        rows, metric, dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common), higher)
            im = ax.imshow(grid, cmap="RdYlGn", vmin=-clamp, vmax=clamp,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=7)
            if ri == 0:
                ax.set_title(tier, fontsize=9)
            if ri == len(METRICS) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{mlabel}\npool · handoff", fontsize=8)
            for yi, (pool, handoff) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    value = grid[yi][xi]
                    if value == value:
                        ax.text(xi, yi, f"{value:+.0f}", ha="center",
                                va="center", fontsize=6,
                                color="white" if abs(value) > 0.55 * clamp
                                else "black")
                    else:
                        common = dict(alloc="summary", pool_frames=pool,
                                      threads=thread, flow=flow, mix=MIX,
                                      handoff_pct=handoff, machine=machine,
                                      **{"class": cls})
                        mark_relative_excluded_cell(
                            ax, xi, yi, rows, metric,
                            dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common), higher)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Complete cross-CPU performance map ({flow}, {machine}); "
                 "hatched cells were measured but are not comparable",
                 fontsize=11)
    finish(fig, out)


def main():
    src = (sys.argv[1] if len(sys.argv) > 1
           else "benches/data/depot_crosscpu")
    outdir = Path(sys.argv[2] if len(sys.argv) > 2
                  else "figures/depot_crosscpu")
    prepare_output_dir(outdir)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}

    fig_handoff_sensitivity(rows, machines, style,
                            outdir / "handoff_sensitivity")
    for machine in machines:
        fig_workload_health(rows, outdir / f"workload_health_{machine}",
                            machine)
        for flow in flows(rows):
            fig_performance_map(
                rows, outdir / f"performance_map_{flow}_{machine}",
                flow, machine)


if __name__ == "__main__":
    main()
