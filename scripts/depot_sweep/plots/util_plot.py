#!/usr/bin/env python3
"""Render a compact, sweep-focused view of target-fill sensitivity.

The primary axis is requested fill.  The headline curves therefore put fill on
x; complete pool x fill x thread coverage is retained in per-machine heatmaps.
Measured cells that fail the performance gate are never silently omitted:
line plots demote them to open/cross markers and heatmaps hatch them.

    python3 scripts/depot_sweep/plots/util_plot.py benches/data/depot_util/ figures/depot_util/

Figures:
  fill_sensitivity_<machine>
  performance_map_<machine>
  workload_health_<machine>
  flush_sensitivity
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (CAP, DCAP, FULL_COLOR, TIER_COLOR, cellval, cycle_styles,
                    distinct, finish, grade_proxies, graded_cell, load,
                    machine_threads, mark_excluded_cell,
                    mark_relative_excluded_cell, matching_rows, plot_graded,
                    prepare_output_dir, relative_cell)

THREAD_REP = 8.0

TIERS = [
    ("bare", "bare", TIER_COLOR["bare"]),
    ("mag", f"mag-c{CAP}", TIER_COLOR["mag"]),
    ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}", TIER_COLOR["depot-lazy"]),
]
ALL_TIERS = TIERS + [
    ("depot-full", f"depot-full-c{CAP}-d{DCAP}", FULL_COLOR),
]
CACHED_TIERS = TIERS[1:]
METRICS = [
    ("base alloc p99", "base alloc", "p99_ns", False, 100.0, "ns"),
    ("huge alloc p99", "huge alloc", "p99_ns", False, 100.0, "ns"),
    ("base free p99", "base free", "p99_ns", False, 100.0, "ns"),
    ("huge free p99", "huge free", "p99_ns", False, 100.0, "ns"),
    ("successful throughput", "multi alloc", "success_mops", True, 150.0,
     "million ops/s"),
]


def fig_fill_sensitivity(rows, out, machine):
    """Headline view: absolute performance vs the axis this sweep varies.

    One figure per machine.  Every row uses a log y-scale so tiers spanning an
    order of magnitude stay legible against bare's near-saturation blow-up.
    """
    pools = distinct(rows, "pool_frames")
    fills = distinct(rows, "util_peak_pct")
    x = [float(v) for v in fills]
    fig, axes = plt.subplots(len(METRICS), len(pools),
                             figsize=(3.25 * len(pools), 2.6 * len(METRICS)),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, _, _, unit) in enumerate(METRICS):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            has_positive = False
            for tier, wrapper, color in TIERS:
                cells = [
                    graded_cell(
                        rows, metric, alloc="summary", wrapper=wrapper,
                        pool_frames=pool, threads=THREAD_REP,
                        util_peak_pct=fill, machine=machine,
                        **{"class": cls},
                    )
                    for fill in fills
                ]
                has_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, x, cells, color, label=tier, show_spread=True)
            # An all-missing cell leaves the axis with no positive data, which a
            # log scale cannot draw; such an axis is empty anyway, so leave it
            # linear.
            if has_positive:
                ax.set_yscale("log")
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(METRICS) - 1:
                ax.set_xlabel("target fill (%)")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}, log", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=6,
                      frameon=False)
    fig.suptitle(f"Target-fill sensitivity ({machine}) at {int(THREAD_REP)} "
                 f"threads (cap={CAP}, dcap={DCAP}, directional, kernel, "
                 f"handoff=50%)", fontsize=11)
    finish(fig, out)


def fig_performance_map(rows, out, machine):
    """Complete relative-performance coverage over fill, pool, and threads."""
    pools = distinct(rows, "pool_frames")
    fills = distinct(rows, "util_peak_pct")
    threads = machine_threads(rows, machine)
    combos = [(pool, fill) for pool in pools for fill in fills]
    ylabels = [f"p{int(pool)} · f{fill}%" for pool, fill in combos]
    fig, axes = plt.subplots(len(METRICS), len(CACHED_TIERS),
                             figsize=(4.6 * len(CACHED_TIERS),
                                     4.3 * len(METRICS)),
                             squeeze=False)
    for ri, (mlabel, cls, metric, higher, clamp, _) in enumerate(METRICS):
        for ci, (tier, wrapper, _) in enumerate(CACHED_TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(combos), len(threads)), nan)
            for yi, (pool, fill) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    common = dict(alloc="summary", pool_frames=pool,
                                  threads=thread, util_peak_pct=fill,
                                  machine=machine, **{"class": cls})
                    grid[yi][xi] = relative_cell(
                        rows, metric, dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common), higher)
            im = ax.imshow(grid, cmap="RdYlGn", vmin=-clamp, vmax=clamp,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=6)
            if ri == 0:
                ax.set_title(tier, fontsize=9)
            if ri == len(METRICS) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{mlabel}\npool · target fill", fontsize=8)
            for yi, (pool, fill) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    value = grid[yi][xi]
                    if value == value:
                        ax.text(xi, yi, f"{value:+.0f}", ha="center",
                                va="center", fontsize=6,
                                color="white" if abs(value) > 0.55 * clamp
                                else "black")
                    else:
                        common = dict(alloc="summary", pool_frames=pool,
                                      threads=thread, util_peak_pct=fill,
                                      machine=machine, **{"class": cls})
                        mark_relative_excluded_cell(
                            ax, xi, yi, rows, metric,
                            dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common), higher)
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Complete target-fill performance map ({machine}); rows are "
                 "the non-redundant latency/throughput views, hatched cells "
                 "were measured but are not comparable", fontsize=11)
    finish(fig, out)


def fig_workload_health(rows, out, machine):
    """Why a measured cell is excluded, for every tier and operating point."""
    pools = distinct(rows, "pool_frames")
    fills = distinct(rows, "util_peak_pct")
    threads = machine_threads(rows, machine)
    combos = [(pool, fill) for pool in pools for fill in fills]
    ylabels = [f"p{int(pool)} · f{fill}%" for pool, fill in combos]
    metrics = [
        ("successful operations", "operation_success_pct", 0.0, 100.0),
        ("huge-allocation success", "huge_success_pct", 0.0, 100.0),
        ("achieved mean fill", "mean_fill_pct", 0.0, 100.0),
    ]
    fig, axes = plt.subplots(len(metrics), len(ALL_TIERS),
                             figsize=(4.0 * len(ALL_TIERS),
                                     4.2 * len(metrics)), squeeze=False)
    for ri, (label, metric, vmin, vmax) in enumerate(metrics):
        for ci, (tier, wrapper, _) in enumerate(ALL_TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(combos), len(threads)), nan)
            for yi, (pool, fill) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    grid[yi][xi] = cellval(
                        rows, metric, quality="status", alloc="summary",
                        wrapper=wrapper, pool_frames=pool, threads=thread,
                        util_peak_pct=fill, machine=machine,
                        **{"class": "base alloc"})
            im = ax.imshow(grid, cmap="RdYlGn", vmin=vmin, vmax=vmax,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=6)
            if ri == 0:
                ax.set_title(tier, fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)\npool · target fill", fontsize=8)
            for yi, (pool, fill) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    value = grid[yi][xi]
                    if value == value:
                        ax.text(xi, yi, f"{value:.0f}", ha="center",
                                va="center", fontsize=6,
                                color="white" if value < 30 else "black")
                    else:
                        pin = dict(alloc="summary", wrapper=wrapper,
                                   pool_frames=pool, threads=thread,
                                   util_peak_pct=fill, machine=machine,
                                   **{"class": "base alloc"})
                        matched, _ = matching_rows(rows, quality="all", **pin)
                        if matched:
                            mark_excluded_cell(ax, xi, yi, "saturated")
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025,
                         label="percent")
    fig.suptitle(f"Target-fill workload health ({machine}); × hatch means "
                 "measured but no status-valid metric, blank means never run",
                 fontsize=11)
    finish(fig, out)


def fig_flush_sensitivity(rows, machines, style, out):
    """Flush-policy trade-off over target fill instead of at one arbitrary fill."""
    pools = distinct(rows, "pool_frames")
    fills = distinct(rows, "util_peak_pct")
    x = [float(v) for v in fills]
    policies = [("depot-lazy", "lazy", TIER_COLOR["depot-lazy"]),
                ("depot-full", "full", FULL_COLOR)]
    metrics = [
        ("successful throughput", "success_mops", "base alloc", "million ops/s",
         False),
        ("huge alloc p99", "p99_ns", "huge alloc", "p99 (ns)", True),
        ("huge alloc worst case", "max_ns", "huge alloc", "max (ns)", True),
        ("cached frames reclaimed / huge", "flush_per_huge", "base alloc", "frames",
         False),
    ]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.25 * len(pools), 2.7 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (label, metric, cls, unit, logy) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for machine in machines:
                for policy, flush, color in policies:
                    wrapper = f"depot-{flush}-c{CAP}-d{DCAP}"
                    cells = [
                        graded_cell(
                            rows, metric, alloc="summary", wrapper=wrapper,
                            pool_frames=pool, threads=THREAD_REP,
                            util_peak_pct=fill, machine=machine,
                            **{"class": cls},
                        )
                        for fill in fills
                    ]
                    legend = policy + (f" · {machine}"
                                       if len(machines) > 1 else "")
                    plot_graded(ax, x, cells, color, ls=style[machine],
                                label=legend, show_spread=True)
            if logy:
                ax.set_yscale("log")
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("target fill (%)")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=6,
                      frameon=False)
    fig.suptitle(f"Flush-policy sensitivity to target fill at "
                 f"{int(THREAD_REP)} threads (c{CAP}-d{DCAP})", fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_util"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_util")
    prepare_output_dir(outdir)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = cycle_styles(machines)

    for machine in machines:
        fig_fill_sensitivity(rows, outdir / f"fill_sensitivity_{machine}",
                             machine)
        fig_performance_map(rows, outdir / f"performance_map_{machine}",
                            machine)
        fig_workload_health(rows, outdir / f"workload_health_{machine}",
                            machine)
    fig_flush_sensitivity(rows, machines, style,
                          outdir / "flush_sensitivity")


if __name__ == "__main__":
    main()
