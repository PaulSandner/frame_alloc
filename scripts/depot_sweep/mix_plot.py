#!/usr/bin/env python3
"""Render workload-mix sensitivity with mix and cap as explicit x-axes.

Headline curves compare the two workload mixes directly.  Per-machine maps
retain every pool/thread cell at the shipping cap, while a separate cap figure
shows the only other swept knob.  Excluded measured cells remain marked.

    python3 scripts/depot_sweep/mix_plot.py benches/data/depot_mix/ figures/depot_mix/

Figures:
  mix_sensitivity
  performance_map_<machine>
  workload_health_<machine>
  cap_sensitivity
  flush_sensitivity
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot import (STYLES, TIER_COLOR, cat_axis, cellval, distinct, finish,
                  grade_proxies, graded_cell, load, mark_excluded_cell,
                  mark_relative_excluded_cell, matching_rows, plot_graded,
                  prepare_output_dir,
                  relative_cell)

CAP = "128"
DCAP = "512"
CAP_VALS = ("64", "128", "512")
MIX_ORDER = ("kernel", "huge")
THREAD_REP = 8.0

TIERS = [
    ("bare", "bare", TIER_COLOR["bare"]),
    ("mag", f"mag-c{CAP}", TIER_COLOR["mag"]),
    ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}", TIER_COLOR["depot-lazy"]),
]
ALL_TIERS = TIERS + [
    ("depot-full", f"depot-full-c{CAP}-d{DCAP}", "#ff7f0e"),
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


def mixes(rows):
    return distinct(rows, "mix", order=MIX_ORDER)


def measured_grade(rows, metric, **pin):
    matched, _ = matching_rows(rows, quality="all", **pin)
    if not matched:
        return "missing"
    return graded_cell(rows, metric, **pin)[0]


def fig_mix_sensitivity(rows, machines, style, out):
    """Headline: absolute performance over the workload-mix axis."""
    mix_values = mixes(rows)
    pools = distinct(rows, "pool_frames")
    xs = range(len(mix_values))
    fig, axes = plt.subplots(len(METRICS), len(pools),
                             figsize=(3.2 * len(pools), 2.65 * len(METRICS)),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, _, _, unit) in enumerate(METRICS):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for machine in machines:
                for tier, wrapper, color in TIERS:
                    cells = [
                        graded_cell(
                            rows, metric, alloc="summary", wrapper=wrapper,
                            pool_frames=pool, threads=THREAD_REP, mix=mix,
                            flow="directional", handoff_pct=50.0,
                            machine=machine, **{"class": cls},
                        )
                        for mix in mix_values
                    ]
                    legend = tier + (f" · {machine}" if len(machines) > 1 else "")
                    plot_graded(ax, xs, cells, color, ls=style[machine],
                                label=legend, show_spread=True)
            cat_axis(ax, mix_values)
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(METRICS) - 1:
                ax.set_xlabel("workload mix")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=6,
                      frameon=False)
    fig.suptitle(f"Workload-mix sensitivity at {int(THREAD_REP)} threads "
                 f"(cap={CAP}, dcap={DCAP}, directional, handoff=50%)",
                 fontsize=11)
    finish(fig, out)


def fig_performance_map(rows, out, machine):
    """Complete default-cap coverage over mix, pool, and threads."""
    mix_values = mixes(rows)
    pools = distinct(rows, "pool_frames")
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    combos = [(mix, pool) for mix in mix_values for pool in pools]
    ylabels = [f"{mix} · p{int(pool)}" for mix, pool in combos]
    fig, axes = plt.subplots(len(METRICS), len(CACHED_TIERS),
                             figsize=(4.4 * len(CACHED_TIERS),
                                     3.4 * len(METRICS)), squeeze=False)
    for ri, (mlabel, cls, metric, higher, clamp, _) in enumerate(METRICS):
        for ci, (tier, wrapper, _) in enumerate(CACHED_TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(combos), len(threads)), nan)
            for yi, (mix, pool) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    common = dict(alloc="summary", pool_frames=pool,
                                  threads=thread, mix=mix, flow="directional",
                                  handoff_pct=50.0, machine=machine,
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
                ax.set_ylabel(f"{mlabel}\nmix · pool", fontsize=8)
            for yi, (mix, pool) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    value = grid[yi][xi]
                    if value == value:
                        ax.text(xi, yi, f"{value:+.0f}", ha="center",
                                va="center", fontsize=7,
                                color="white" if abs(value) > 0.55 * clamp
                                else "black")
                    else:
                        common = dict(alloc="summary", pool_frames=pool,
                                      threads=thread, mix=mix,
                                      flow="directional", handoff_pct=50.0,
                                      machine=machine, **{"class": cls})
                        mark_relative_excluded_cell(
                            ax, xi, yi, rows, metric,
                            dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common), higher)
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Complete workload-mix performance map ({machine}); "
                 "hatched cells were measured but are not comparable",
                 fontsize=11)
    finish(fig, out)


def fig_workload_health(rows, out, machine):
    """Progress and achieved fill for every tier/mix/pool/thread cell."""
    mix_values = mixes(rows)
    pools = distinct(rows, "pool_frames")
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    combos = [(mix, pool) for mix in mix_values for pool in pools]
    ylabels = [f"{mix} · p{int(pool)}" for mix, pool in combos]
    metrics = [
        ("successful operations", "operation_success_pct"),
        ("huge-allocation success", "huge_success_pct"),
        ("achieved mean fill", "mean_fill_pct"),
    ]
    fig, axes = plt.subplots(len(metrics), len(ALL_TIERS),
                             figsize=(3.8 * len(ALL_TIERS),
                                     3.5 * len(metrics)), squeeze=False)
    for ri, (label, metric) in enumerate(metrics):
        for ci, (tier, wrapper, _) in enumerate(ALL_TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(combos), len(threads)), nan)
            for yi, (mix, pool) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    grid[yi][xi] = cellval(
                        rows, metric, quality="status", alloc="summary",
                        wrapper=wrapper, pool_frames=pool, threads=thread,
                        mix=mix, flow="directional", handoff_pct=50.0,
                        machine=machine, **{"class": "base alloc"})
            im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=7)
            if ri == 0:
                ax.set_title(tier, fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)\nmix · pool", fontsize=8)
            for yi, (mix, pool) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    value = grid[yi][xi]
                    if value == value:
                        ax.text(xi, yi, f"{value:.0f}", ha="center",
                                va="center", fontsize=6,
                                color="white" if value < 30 else "black")
                    else:
                        pin = dict(alloc="summary", wrapper=wrapper,
                                   pool_frames=pool, threads=thread, mix=mix,
                                   flow="directional", handoff_pct=50.0,
                                   machine=machine,
                                   **{"class": "base alloc"})
                        matched, _ = matching_rows(rows, quality="all", **pin)
                        if matched:
                            mark_excluded_cell(ax, xi, yi, "saturated")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025,
                         label="percent")
    fig.suptitle(f"Workload-mix health ({machine}); × hatch means measured "
                 "but no status-valid metric, blank means never run",
                 fontsize=11)
    finish(fig, out)


def fig_cap_sensitivity(rows, machines, style, out):
    """Depot-lazy sensitivity over cap, the second axis in this sweep."""
    mix_values = mixes(rows)
    pools = distinct(rows, "pool_frames")
    columns = [(mix, pool) for mix in mix_values for pool in pools]
    caps = [cap for cap in CAP_VALS
            if any(r.get("cap") == cap for r in rows)]
    x = [float(cap) for cap in caps]
    metrics = [
        ("base alloc p99", "base alloc", "p99_ns", "ns"),
        ("huge alloc p99", "huge alloc", "p99_ns", "ns"),
        ("successful throughput", "multi alloc", "success_mops",
         "million ops/s"),
    ]
    fig, axes = plt.subplots(len(metrics), len(columns),
                             figsize=(2.9 * len(columns), 2.7 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, unit) in enumerate(metrics):
        for ci, (mix, pool) in enumerate(columns):
            ax = axes[ri][ci]
            for machine in machines:
                cells = [
                    graded_cell(
                        rows, metric, alloc="summary", tier="depot",
                        flush="lazy", cap=cap, dcap=DCAP, pool_frames=pool,
                        threads=THREAD_REP, mix=mix, flow="directional",
                        handoff_pct=50.0, machine=machine, **{"class": cls},
                    )
                    for cap in caps
                ]
                plot_graded(ax, x, cells, TIER_COLOR["depot-lazy"],
                            ls=style[machine], label=machine,
                            show_spread=True)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"{mix}\npool {int(pool)}", fontsize=8)
            if ri == len(metrics) - 1:
                ax.set_xlabel("magazine cap")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=6,
                      frameon=False)
    fig.suptitle(f"Depot-lazy cap sensitivity at {int(THREAD_REP)} threads "
                 f"(dcap={DCAP})", fontsize=11)
    finish(fig, out)


def fig_flush_sensitivity(rows, machines, style, out):
    """Flush-policy trade-off over the workload-mix axis."""
    mix_values = mixes(rows)
    pools = distinct(rows, "pool_frames")
    xs = range(len(mix_values))
    policies = [("depot-lazy", "lazy", "#2ca02c"),
                ("depot-full", "full", "#ff7f0e")]
    metrics = [
        ("successful throughput", "success_mops", "base alloc", "million ops/s",
         False),
        ("huge alloc worst case", "max_ns", "huge alloc", "max (ns)", True),
        ("frames flushed / huge", "flush_per_huge", "base alloc", "frames",
         False),
    ]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.2 * len(pools), 2.7 * len(metrics)),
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
                            pool_frames=pool, threads=THREAD_REP, mix=mix,
                            flow="directional", handoff_pct=50.0,
                            machine=machine, **{"class": cls},
                        )
                        for mix in mix_values
                    ]
                    legend = policy + (f" · {machine}"
                                       if len(machines) > 1 else "")
                    plot_graded(ax, xs, cells, color, ls=style[machine],
                                label=legend, show_spread=True)
            if logy:
                ax.set_yscale("log")
            cat_axis(ax, mix_values)
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("workload mix")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=6,
                      frameon=False)
    fig.suptitle(f"Flush-policy sensitivity to workload mix at "
                 f"{int(THREAD_REP)} threads (c{CAP}-d{DCAP})", fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_mix"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_mix")
    prepare_output_dir(outdir)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}

    fig_mix_sensitivity(rows, machines, style, outdir / "mix_sensitivity")
    for machine in machines:
        fig_performance_map(rows, outdir / f"performance_map_{machine}",
                            machine)
        fig_workload_health(rows, outdir / f"workload_health_{machine}",
                            machine)
    fig_cap_sensitivity(rows, machines, style, outdir / "cap_sensitivity")
    fig_flush_sensitivity(rows, machines, style,
                          outdir / "flush_sensitivity")


if __name__ == "__main__":
    main()
