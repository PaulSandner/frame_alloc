#!/usr/bin/env python3
"""Render allocator-backend sensitivity around the backend axis itself.

The headline uses backend as the categorical x-axis.  Per-machine maps retain
all backend x pool x fill x thread cells without splitting alloc/free/throughput
into a large family of near-duplicate files.

    python3 scripts/depot_sweep/plots/backend_plot.py benches/data/depot_backend/ figures/depot_backend/

Figures:
  backend_sensitivity_<machine>
  performance_map_<tier>_<machine>
  workload_health_<machine>
  flush_mechanism
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (CAP, DCAP, FULL_COLOR, TIER_COLOR, cat_axis, cellval,
                    cycle_styles, distinct, finish, grade_proxies, graded_cell,
                    load, machine_threads, mark_excluded_cell,
                    mark_relative_excluded_cell, matching_rows, plot_graded,
                    prepare_output_dir, relative_cell)

BACKENDS = ("summary", "bitmap", "freelist")
UTIL_REP = "70"
THREAD_REP = 8.0

TIERS = [
    ("bare", "bare", TIER_COLOR["bare"]),
    ("mag", f"mag-c{CAP}", TIER_COLOR["mag"]),
    ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}", TIER_COLOR["depot-lazy"]),
    ("depot-full", f"depot-full-c{CAP}-d{DCAP}", FULL_COLOR),
]
CACHED_TIERS = TIERS[1:3]
METRICS = [
    ("base alloc p99", "base alloc", "p99_ns", False, 100.0, "ns"),
    ("huge alloc p99", "huge alloc", "p99_ns", False, 100.0, "ns"),
    ("base free p99", "base free", "p99_ns", False, 100.0, "ns"),
    ("huge free p99", "huge free", "p99_ns", False, 100.0, "ns"),
    ("successful throughput", "multi alloc", "success_mops", True, 150.0,
     "million ops/s"),
]


def available_backends(rows):
    present = set(distinct(rows, "alloc"))
    return [backend for backend in BACKENDS if backend in present]


def fig_backend_sensitivity(rows, out, machine):
    """Headline: absolute cost and throughput over the actual backend axis.

    One figure per machine.  Every row uses a log y-scale (throughput included)
    so tiers spanning an order of magnitude stay legible against bare.
    """
    backends = available_backends(rows)
    pools = distinct(rows, "pool_frames")
    fig, axes = plt.subplots(len(METRICS), len(pools),
                             figsize=(3.15 * len(pools), 2.6 * len(METRICS)),
                             squeeze=False, sharex=True)
    xs = range(len(backends))
    for ri, (label, cls, metric, _, _, unit) in enumerate(METRICS):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            has_positive = False
            for tier, wrapper, color in TIERS:
                cells = [
                    graded_cell(
                        rows, metric, alloc=backend, wrapper=wrapper,
                        pool_frames=pool, threads=THREAD_REP,
                        util_peak_pct=UTIL_REP, machine=machine,
                        **{"class": cls},
                    )
                    for backend in backends
                ]
                has_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, xs, cells, color, label=tier, show_spread=True)
            # An all-missing cell leaves the axis with no positive data, which a
            # log scale cannot draw; such an axis is empty anyway, so leave it
            # linear.
            if has_positive:
                ax.set_yscale("log")
            cat_axis(ax, backends)
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(METRICS) - 1:
                ax.set_xlabel("allocator backend")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}, log", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=6,
                      frameon=False)
    fig.suptitle(f"Allocator-backend sensitivity ({machine}) at fill "
                 f"{UTIL_REP}% and {int(THREAD_REP)} threads "
                 f"(cap={CAP}, dcap={DCAP})", fontsize=11)
    finish(fig, out)


def fig_performance_map(rows, out, tier, wrapper, machine):
    """Complete cached-tier speed-up over backend, pool, fill, and threads."""
    backends = available_backends(rows)
    pools = distinct(rows, "pool_frames")
    fills = distinct(rows, "util_peak_pct")
    threads = machine_threads(rows, machine)
    combos = [(pool, fill) for pool in pools for fill in fills]
    ylabels = [f"p{int(pool)} · f{fill}%" for pool, fill in combos]
    fig, axes = plt.subplots(len(METRICS), len(backends),
                             figsize=(4.05 * len(backends),
                                     4.0 * len(METRICS)), squeeze=False)
    for ri, (mlabel, cls, metric, higher, clamp, _) in enumerate(METRICS):
        for ci, backend in enumerate(backends):
            ax = axes[ri][ci]
            grid = np.full((len(combos), len(threads)), nan)
            for yi, (pool, fill) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    common = dict(alloc=backend, pool_frames=pool,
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
            ax.set_yticklabels(ylabels, fontsize=7)
            if ri == 0:
                ax.set_title(backend, fontsize=9)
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
                        common = dict(alloc=backend, pool_frames=pool,
                                      threads=thread, util_peak_pct=fill,
                                      machine=machine, **{"class": cls})
                        mark_relative_excluded_cell(
                            ax, xi, yi, rows, metric,
                            dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common), higher)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Complete backend performance map: {tier} vs bare "
                 f"({machine}); hatched cells were measured but are not "
                 "comparable", fontsize=11)
    finish(fig, out)


def fig_workload_health(rows, out, machine):
    """Health coverage with backend in columns and tier in the y-axis."""
    backends = available_backends(rows)
    pools = distinct(rows, "pool_frames")
    fills = distinct(rows, "util_peak_pct")
    threads = machine_threads(rows, machine)
    combos = [(tier, wrapper, pool, fill)
              for tier, wrapper, _ in TIERS
              for pool in pools for fill in fills]
    ylabels = [f"{tier} · p{int(pool)} · f{fill}%"
               for tier, _, pool, fill in combos]
    metrics = [
        ("successful operations", "operation_success_pct"),
        ("huge-allocation success", "huge_success_pct"),
        ("achieved mean fill", "mean_fill_pct"),
    ]
    fig, axes = plt.subplots(len(metrics), len(backends),
                             figsize=(4.5 * len(backends),
                                     7.5 * len(metrics)), squeeze=False)
    for ri, (label, metric) in enumerate(metrics):
        for ci, backend in enumerate(backends):
            ax = axes[ri][ci]
            grid = np.full((len(combos), len(threads)), nan)
            for yi, (_, wrapper, pool, fill) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    grid[yi][xi] = cellval(
                        rows, metric, quality="status", alloc=backend,
                        wrapper=wrapper, pool_frames=pool, threads=thread,
                        util_peak_pct=fill, machine=machine,
                        **{"class": "base alloc"})
            im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=5.5)
            if ri == 0:
                ax.set_title(backend, fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)\ntier · pool · fill", fontsize=8)
            for yi, (_, wrapper, pool, fill) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    value = grid[yi][xi]
                    if value == value:
                        ax.text(xi, yi, f"{value:.0f}", ha="center",
                                va="center", fontsize=5,
                                color="white" if value < 30 else "black")
                    else:
                        pin = dict(alloc=backend, wrapper=wrapper,
                                   pool_frames=pool, threads=thread,
                                   util_peak_pct=fill, machine=machine,
                                   **{"class": "base alloc"})
                        matched, _ = matching_rows(rows, quality="all", **pin)
                        if matched:
                            mark_excluded_cell(ax, xi, yi, "saturated")
            fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02,
                         label="percent")
    fig.suptitle(f"Backend workload health ({machine}); × hatch means measured "
                 "but no status-valid metric, blank means never run",
                 fontsize=11)
    finish(fig, out)


def fig_flush_mechanism(rows, machines, style, out):
    """The one flush-specific metric not already present in the headline."""
    backends = available_backends(rows)
    pools = distinct(rows, "pool_frames")
    policies = [("depot-lazy", "lazy", TIER_COLOR["depot-lazy"]),
                ("depot-full", "full", FULL_COLOR)]
    xs = range(len(backends))
    fig, axes = plt.subplots(1, len(pools), figsize=(3.15 * len(pools), 3.0),
                             squeeze=False)
    for ci, pool in enumerate(pools):
        ax = axes[0][ci]
        for machine in machines:
            for policy, flush, color in policies:
                wrapper = f"depot-{flush}-c{CAP}-d{DCAP}"
                cells = [
                    graded_cell(
                        rows, "flush_per_huge", alloc=backend, wrapper=wrapper,
                        pool_frames=pool, threads=THREAD_REP,
                        util_peak_pct=UTIL_REP, machine=machine,
                        **{"class": "base alloc"},
                    )
                    for backend in backends
                ]
                legend = policy + (f" · {machine}" if len(machines) > 1 else "")
                plot_graded(ax, xs, cells, color, ls=style[machine],
                            label=legend, show_spread=True)
        cat_axis(ax, backends)
        ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
        ax.set_xlabel("allocator backend")
        if ci == 0:
            ax.set_ylabel("cached frames reclaimed per huge allocation")
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=6,
                      frameon=False)
    fig.suptitle(f"Flush mechanism by backend at fill {UTIL_REP}% and "
                 f"{int(THREAD_REP)} threads", fontsize=11)
    finish(fig, out)


def main():
    src = (sys.argv[1] if len(sys.argv) > 1
           else "benches/data/depot_backend")
    outdir = Path(sys.argv[2] if len(sys.argv) > 2
                  else "figures/depot_backend")
    prepare_output_dir(outdir)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = cycle_styles(machines)

    for machine in machines:
        fig_backend_sensitivity(
            rows, outdir / f"backend_sensitivity_{machine}", machine)
        for tier, wrapper, _ in CACHED_TIERS:
            fig_performance_map(
                rows, outdir / f"performance_map_{tier}_{machine}",
                tier, wrapper, machine)
        fig_workload_health(rows, outdir / f"workload_health_{machine}",
                            machine)
    fig_flush_mechanism(rows, machines, style, outdir / "flush_mechanism")


if __name__ == "__main__":
    main()
