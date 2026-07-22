#!/usr/bin/env python3
"""Render allocator-backend figures for depot_sweep.

The backend sweep fixes the kernel workload and varies the allocator backend,
pool size, thread count, and cache tier.  Backend is therefore treated like the
workload axis in mix_plot.py: each backend gets a complete performance figure
and a matching tail figure, with bare, magazine, and depot as the compared
series.

The old categorical eight-thread headline hid scaling, while its two cached-
tier heatmaps split one comparison across separate files.  They are replaced by
per-backend thread curves and a compact cached-tier speed-up map.  Workload
health is also per backend and retains only achieved fill and handoff: operation
and huge-allocation success are uniformly 100% in this sweep and add no signal.

    python3 scripts/depot_sweep/plots/backend_plot.py \
        benches/data/depot_backend/ figures/depot_backend/

Figures:
  performance/<backend>_performance_<machine>
      Base/multi/huge alloc/free p99 latency and successful throughput over
      threads; columns are pool sizes and lines are bare/mag/depot.
  performance/<backend>_tail_<machine>
      The same panels with p50..p999 shaded behind each p99 latency line.
  scaling/<backend>_speedup_map_<machine>
      Pool x thread speed-up against bare, with mag and depot side by side.
  workload_health/<backend>_health_<machine>
      Achieved fill and handoff for every tier, pool, and thread cell.
"""
import os
import sys
from math import nan
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (
    CAP, DCAP, TIER_COLOR, cat_axis, cellval, distinct, finish,
    grade_proxies, graded_cell, heat_cmap, load, mark_excluded_cell,
    mark_relative_excluded_cell, matching_rows, plot_graded,
    prepare_output_dir, relative_cell,
)

BACKEND_ORDER = ("freelist", "bitmap", "summary")
MIX = "kernel"
FLOW = "directional"
HANDOFF = 25.0
# common.load() keeps util_peak_pct as its CSV spelling, unlike the numeric
# handoff/pool/thread fields.  Use that spelling for row pins and a numeric copy
# for labels and health-map scales.
UTIL = "70"
UTIL_VALUE = float(UTIL)

TIERS = (
    ("bare", "bare", TIER_COLOR["bare"]),
    ("mag", f"mag-c{CAP}", TIER_COLOR["mag"]),
    ("depot", f"depot-c{CAP}-d{DCAP}", TIER_COLOR["depot"]),
)
CACHED_TIERS = TIERS[1:]


def latency_metric(label, cls):
    return (label, cls, "p99_ns", False, 100.0, "ns", True)


def throughput_metric():
    return ("successful throughput", "multi alloc", "success_mops", True,
            150.0, "million ops/s", False)


PERFORMANCE_METRICS = (
    latency_metric("base alloc p99", "base alloc"),
    latency_metric("multi alloc p99", "multi alloc"),
    latency_metric("huge alloc p99", "huge alloc"),
    latency_metric("base free p99", "base free"),
    latency_metric("multi free p99", "multi free"),
    latency_metric("huge free p99", "huge free"),
    throughput_metric(),
)

# Free latency largely tracks allocation latency and would double the map size.
# The full alloc/free picture remains visible in the performance figures.
MAP_METRICS = (
    PERFORMANCE_METRICS[0],
    PERFORMANCE_METRICS[1],
    PERFORMANCE_METRICS[2],
    PERFORMANCE_METRICS[-1],
)


def rows_for(rows, machine=None, backend=None):
    selected = rows
    if machine is not None:
        selected = [r for r in selected if r.get("machine") == machine]
    if backend is not None:
        selected = [r for r in selected if r.get("alloc") == backend]
    return selected


def present_backends(rows, machine):
    return distinct(rows_for(rows, machine), "alloc", order=BACKEND_ORDER)


def backend_pools(rows, machine, backend):
    return distinct(rows_for(rows, machine, backend), "pool_frames")


def backend_threads(rows, machine, backend):
    return distinct(rows_for(rows, machine, backend), "threads")


def metric_available(rows, machine, backend, metric, cls):
    return any(
        r.get("machine") == machine
        and r.get("alloc") == backend
        and r.get("class") == cls
        and r.get(metric) is not None
        for r in rows
    )


def available_metrics(rows, machine, backend, specs):
    return [
        spec for spec in specs
        if metric_available(rows, machine, backend, spec[2], spec[1])
    ]


def fixed_pin(machine, backend, pool, cls):
    return dict(
        machine=machine,
        alloc=backend,
        pool_frames=pool,
        mix=MIX,
        flow=FLOW,
        handoff_pct=HANDOFF,
        util_peak_pct=UTIL,
        **{"class": cls},
    )


def grade_legend(ax, fontsize=6):
    handles, labels = ax.get_legend_handles_labels()
    by_label = {}
    for handle, label in zip(handles, labels):
        by_label.setdefault(label, handle)
    ax.legend(handles=list(by_label.values()) + grade_proxies(),
              fontsize=fontsize, frameon=False)


def percent_cmap(name="RdYlGn"):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("#e6e6e6")
    return cmap


def fig_backend_performance(rows, machine, backend, out, tail=False):
    """Tier performance for one backend over the complete thread axis."""
    pools = backend_pools(rows, machine, backend)
    threads = backend_threads(rows, machine, backend)
    metrics = available_metrics(rows, machine, backend, PERFORMANCE_METRICS)
    if not pools or not threads or not metrics:
        print(f"skip {out} - no data")
        return

    xs = range(len(threads))
    fig, axes = plt.subplots(
        len(metrics), len(pools),
        figsize=(3.35 * len(pools), 2.35 * len(metrics) + 0.5),
        squeeze=False, sharex=True,
    )
    for ri, (label, cls, metric, _, _, unit, logy) in enumerate(metrics):
        band = tail and unit == "ns"
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            has_positive = False
            for tier, wrapper, color in TIERS:
                pin = fixed_pin(machine, backend, pool, cls)
                pin["wrapper"] = wrapper
                cells = [
                    graded_cell(rows, metric, threads=thread, **pin)
                    for thread in threads
                ]
                has_positive |= any(
                    cell[1] == cell[1] and cell[1] > 0 for cell in cells
                )
                if band:
                    lo = [
                        graded_cell(rows, "p50_ns", threads=thread, **pin)[1]
                        for thread in threads
                    ]
                    hi = [
                        graded_cell(rows, "p999_ns", threads=thread, **pin)[1]
                        for thread in threads
                    ]
                    ax.fill_between(list(xs), lo, hi, color=color,
                                    alpha=0.13, lw=0, zorder=1)
                plot_graded(ax, xs, cells, color, label=tier,
                            show_spread=not band)
            if logy and has_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(thread) for thread in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                suffix = ", log" if logy else ""
                ax.set_ylabel(f"{label}\n{unit}{suffix}", fontsize=8)

    if tail:
        handles, _ = axes[0][0].get_legend_handles_labels()
        spread = plt.Rectangle((0, 0), 1, 1, facecolor="#888", alpha=0.3,
                               edgecolor="none", label="p50-p999 spread")
        axes[0][0].legend(handles=handles + [spread], fontsize=6,
                          frameon=False)
    else:
        grade_legend(axes[0][0])

    legend_note = (
        "line = p99, shaded band = p50 (typical) to p999 (deep tail); "
        if tail else ""
    )
    fig.suptitle(
        f"Backend {'latency tail' if tail else 'performance'}: {backend} "
        f"({machine}); {legend_note}mag c{CAP}, depot c{CAP}-d{DCAP}, "
        f"{MIX}, target fill={UTIL_VALUE:g}%, handoff={HANDOFF:g}%",
        fontsize=11,
    )
    finish(fig, out)


def fig_speedup_map(rows, machine, backend, out):
    """Pool x thread cached-tier speed-up map for one backend."""
    pools = backend_pools(rows, machine, backend)
    threads = backend_threads(rows, machine, backend)
    metrics = available_metrics(rows, machine, backend, MAP_METRICS)
    if not pools or not threads or not metrics:
        print(f"skip {out} - no data")
        return

    fig, axes = plt.subplots(
        len(metrics), len(CACHED_TIERS),
        figsize=(4.35 * len(CACHED_TIERS), 3.0 * len(metrics)),
        squeeze=False,
    )
    for ri, (label, cls, metric, higher, clamp, _, _) in enumerate(metrics):
        for ci, (tier, wrapper, _) in enumerate(CACHED_TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(pools), len(threads)), nan)
            for pi, pool in enumerate(pools):
                for ti, thread in enumerate(threads):
                    common = fixed_pin(machine, backend, pool, cls)
                    common["threads"] = thread
                    grid[pi][ti] = relative_cell(
                        rows, metric,
                        dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common),
                        higher,
                    )
            # Draw explicit vector cells.  Some PDF renderers interpolate the
            # tiny 2x3 raster produced by imshow into diagonal colour bands.
            im = ax.pcolormesh(
                np.arange(len(threads) + 1) - 0.5,
                np.arange(len(pools) + 1) - 0.5,
                grid, cmap=heat_cmap(), vmin=-clamp, vmax=clamp,
                shading="flat",
            )
            ax.set_xlim(-0.5, len(threads) - 0.5)
            ax.set_ylim(len(pools) - 0.5, -0.5)
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(thread) for thread in threads])
            ax.set_yticks(range(len(pools)))
            ax.set_yticklabels([int(pool) for pool in pools])
            if ri == 0:
                ax.set_title(tier, fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label}\npool (frames)", fontsize=8)
            for pi, pool in enumerate(pools):
                for ti, thread in enumerate(threads):
                    value = grid[pi][ti]
                    if value == value:
                        ax.text(
                            ti, pi, f"{value:+.0f}", ha="center", va="center",
                            fontsize=7,
                            color="white" if abs(value) > 0.55 * clamp
                            else "black",
                        )
                    else:
                        common = fixed_pin(machine, backend, pool, cls)
                        common["threads"] = thread
                        mark_relative_excluded_cell(
                            ax, ti, pi, rows, metric,
                            dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common), higher,
                        )
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03,
                         label="speed-up vs bare (%)")
    fig.suptitle(
        f"Cached-tier speed-up for {backend} ({machine}); hatched cells were "
        "measured but are not comparison-grade",
        fontsize=11,
    )
    finish(fig, out)


def fig_workload_health(rows, machine, backend, out):
    """Workload-shape diagnostics that can explain performance exclusions."""
    pools = backend_pools(rows, machine, backend)
    threads = backend_threads(rows, machine, backend)
    if not pools or not threads:
        print(f"skip {out} - no data")
        return

    metrics = (
        ("achieved mean fill", "mean_fill_pct", percent_cmap("RdYlGn"),
         max(0.0, UTIL_VALUE - 20.0), UTIL_VALUE, ".1f"),
        ("achieved handoff", "handoff_actual_pct", percent_cmap("Blues"),
         0.0, HANDOFF, ".1f"),
    )
    fig, axes = plt.subplots(
        len(metrics), len(TIERS),
        figsize=(3.95 * len(TIERS), 3.0 * len(metrics)),
        squeeze=False,
    )
    for ri, (label, metric, cmap, vmin, vmax, fmt) in enumerate(metrics):
        for ci, (tier, wrapper, _) in enumerate(TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(pools), len(threads)), nan)
            for pi, pool in enumerate(pools):
                for ti, thread in enumerate(threads):
                    pin = fixed_pin(machine, backend, pool, "base alloc")
                    pin.update(wrapper=wrapper, threads=thread)
                    grid[pi][ti] = cellval(
                        rows, metric, quality="status", **pin
                    )
            im = ax.pcolormesh(
                np.arange(len(threads) + 1) - 0.5,
                np.arange(len(pools) + 1) - 0.5,
                grid, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat",
            )
            ax.set_xlim(-0.5, len(threads) - 0.5)
            ax.set_ylim(len(pools) - 0.5, -0.5)
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(thread) for thread in threads])
            ax.set_yticks(range(len(pools)))
            ax.set_yticklabels([int(pool) for pool in pools])
            if ri == 0:
                ax.set_title(tier, fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)\npool (frames)", fontsize=8)
            for pi, pool in enumerate(pools):
                for ti, thread in enumerate(threads):
                    value = grid[pi][ti]
                    if value == value:
                        rgba = cmap(np.clip((value - vmin) / (vmax - vmin),
                                            0.0, 1.0))
                        luminance = (0.2126 * rgba[0] + 0.7152 * rgba[1]
                                     + 0.0722 * rgba[2])
                        ax.text(ti, pi, format(value, fmt), ha="center",
                                va="center", fontsize=7,
                                color="white" if luminance < 0.48
                                else "black")
                    else:
                        pin = fixed_pin(machine, backend, pool, "base alloc")
                        pin.update(wrapper=wrapper, threads=thread)
                        matched, _ = matching_rows(rows, quality="all", **pin)
                        if matched:
                            mark_excluded_cell(ax, ti, pi, "saturated")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025,
                         label="percent")
    fig.suptitle(
        f"Workload health for {backend} ({machine}); "
        f"target fill={UTIL_VALUE:g}%, "
        f"requested handoff={HANDOFF:g}% (blank means never run)",
        fontsize=11,
    )
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_backend"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else
                  "figures/depot_backend")
    prepare_output_dir(outdir)
    out = {
        "performance": outdir / "performance",
        "scaling": outdir / "scaling",
        "workload_health": outdir / "workload_health",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load(src)
    if not rows:
        sys.exit(f"no rows found in {src}")

    for machine in distinct(rows, "machine"):
        for backend in present_backends(rows, machine):
            fig_backend_performance(
                rows, machine, backend,
                out["performance"] / f"{backend}_performance_{machine}",
            )
            fig_backend_performance(
                rows, machine, backend,
                out["performance"] / f"{backend}_tail_{machine}", tail=True,
            )
            fig_speedup_map(
                rows, machine, backend,
                out["scaling"] / f"{backend}_speedup_map_{machine}",
            )
            fig_workload_health(
                rows, machine, backend,
                out["workload_health"] / f"{backend}_health_{machine}",
            )


if __name__ == "__main__":
    main()
