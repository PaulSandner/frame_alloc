#!/usr/bin/env python3
"""Render workload-size attribution figures for depot_sweep.

The mix sweep is not a categorical "which mix wins" experiment.  The base,
multi, and huge entries are pure single-size primitives, so this plotter reports
them as separate primitive workloads with only their active alloc/free latency
and whole-run throughput.  The realistic workloads, kernel and huge-heavy, are
compared on the thread axis with mix encoded as line style rather than as an
x-axis category.

The sweep pins flow, handoff, fill, backend, and depot capacity; it varies
workload shape, pool size, thread count, and magazine cap.  Figures therefore
keep pool/thread coverage explicit, and put cap on its own tuning figure.

    python3 scripts/depot_sweep/plots/mix_plot.py \
        benches/data/depot_mix/ figures/depot_mix/

Figures:
  performance/<mix>_performance_<machine>
      Per-workload latency/throughput curves over threads.  Primitive mixes use
      only their active size class; realistic mixes show base/multi/huge class
      latencies plus throughput.
  performance/realistic_comparison_<machine>
      kernel vs huge-heavy over threads; colour = tier, line style = workload.
  scaling/<mix>_speedup_map_<machine>
      Pool x thread heatmaps for cached tiers vs bare, one file per workload.
  workload_health/<mix>_health_<machine>
      Diagnostics explaining excluded cells, again one file per workload.
  tuning/<mix>_cap_sensitivity_<machine>
      Depot-lazy magazine-cap sensitivity over threads.
  tuning/flush_pressure_<machine>
      LazyFlush vs FullFlush for kernel and huge-heavy under the same axes.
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
    CAP, DCAP, FULL_COLOR, TIER_COLOR, cat_axis, cellval, distinct, finish,
    grade_proxies, graded_cell, heat_cmap, load, mark_excluded_cell,
    mark_relative_excluded_cell, matching_rows, plot_graded,
    prepare_output_dir, relative_cell,
)

FLOW = "directional"
HANDOFF = 50.0
ALLOC = "summary"

MIX_ORDER = ("base", "multi", "kernel", "huge", "huge-heavy")
PRIMITIVE_MIXES = ("base", "multi", "huge")
REALISTIC_MIXES = ("kernel", "huge-heavy")
CAP_VALS = ("64", "128", "512")

TIERS = (
    ("bare", "bare", TIER_COLOR["bare"]),
    ("mag", f"mag-c{CAP}", TIER_COLOR["mag"]),
    ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}", TIER_COLOR["depot-lazy"]),
)
ALL_TIERS = TIERS + (
    ("depot-full", f"depot-full-c{CAP}-d{DCAP}", FULL_COLOR),
)
CACHED_TIERS = TIERS[1:]
FLUSH_POLICIES = (
    ("lazy", f"depot-lazy-c{CAP}-d{DCAP}", TIER_COLOR["depot-lazy"]),
    ("full", f"depot-full-c{CAP}-d{DCAP}", FULL_COLOR),
)

REALISTIC_STYLE = {"kernel": "-", "huge-heavy": "--"}


def rows_for(rows, machine=None, mix=None):
    out = rows
    if machine is not None:
        out = [r for r in out if r.get("machine") == machine]
    if mix is not None:
        out = [r for r in out if r.get("mix") == mix]
    return out


def present_mixes(rows, machine=None, order=MIX_ORDER):
    return distinct(rows_for(rows, machine), "mix", order=order)


def present_realistic_mixes(rows, machine):
    return present_mixes(rows, machine, REALISTIC_MIXES)


def mix_pools(rows, machine, mix):
    return distinct(rows_for(rows, machine, mix), "pool_frames")


def mix_threads(rows, machine, mix):
    return distinct(rows_for(rows, machine, mix), "threads")


def subset_pools(rows, machine, mixes):
    return distinct([r for r in rows_for(rows, machine)
                     if r.get("mix") in mixes], "pool_frames")


def subset_threads(rows, machine, mixes):
    return distinct([r for r in rows_for(rows, machine)
                     if r.get("mix") in mixes], "threads")


def active_prefix(mix):
    return {"base": "base", "multi": "multi", "huge": "huge"}.get(mix)


def throughput_class(mix):
    prefix = active_prefix(mix)
    return f"{prefix} alloc" if prefix is not None else "multi alloc"


def latency_metric(label, cls, field="p99_ns", unit="ns"):
    return (label, cls, field, False, 100.0, unit, True)


def throughput_metric(mix):
    return ("successful throughput", throughput_class(mix), "success_mops",
            True, 150.0, "million ops/s", False)


def performance_metrics_for_mix(mix):
    prefix = active_prefix(mix)
    if prefix is not None:
        return [
            latency_metric(f"{prefix} alloc p99", f"{prefix} alloc"),
            latency_metric(f"{prefix} free p99", f"{prefix} free"),
            throughput_metric(mix),
        ]
    return [
        latency_metric("base alloc p99", "base alloc"),
        latency_metric("multi alloc p99", "multi alloc"),
        latency_metric("huge alloc p99", "huge alloc"),
        latency_metric("base free p99", "base free"),
        latency_metric("multi free p99", "multi free"),
        latency_metric("huge free p99", "huge free"),
        throughput_metric(mix),
    ]


def map_metrics_for_mix(mix):
    prefix = active_prefix(mix)
    if prefix is not None:
        return [
            latency_metric(f"{prefix} alloc p99", f"{prefix} alloc"),
            latency_metric(f"{prefix} free p99", f"{prefix} free"),
            throughput_metric(mix),
        ]
    return [
        latency_metric("base alloc p99", "base alloc"),
        latency_metric("multi alloc p99", "multi alloc"),
        latency_metric("huge alloc p99", "huge alloc"),
        throughput_metric(mix),
    ]


def realistic_comparison_metrics():
    return [
        latency_metric("base alloc p99", "base alloc"),
        latency_metric("multi alloc p99", "multi alloc"),
        latency_metric("huge alloc p99", "huge alloc"),
        throughput_metric("kernel"),
    ]


def flush_metrics():
    return [
        ("throughput", "base alloc", "success_mops", True,
         "million ops/s", False),
        ("depot occupancy", "base alloc", "depot_occ_pct", True,
         "% of dcap", False),
        ("base p99.9", "base alloc", "p999_ns", False,
         "p99.9 (ns)", True),
        ("huge worst-case", "huge alloc", "max_ns", False,
         "max (ns)", True),
        ("cached frames reclaimed / huge", "base alloc", "flush_per_huge", False,
         "frames", False),
    ]


def health_metrics_for_mix(mix):
    prefix = active_prefix(mix)
    if prefix is not None:
        return [
            ("successful operations", "operation_success_pct"),
            (f"{prefix} alloc success", f"{prefix}_success_pct"),
            ("achieved mean fill", "mean_fill_pct"),
            ("achieved handoff", "handoff_actual_pct"),
        ]
    return [
        ("successful operations", "operation_success_pct"),
        ("huge alloc success", "huge_success_pct"),
        ("achieved mean fill", "mean_fill_pct"),
        ("achieved handoff", "handoff_actual_pct"),
    ]


def metric_available(rows, machine, mix, metric, cls):
    return any(
        r.get("machine") == machine
        and r.get("mix") == mix
        and r.get("class") == cls
        and r.get(metric) is not None
        for r in rows
    )


def available_metrics(rows, machine, mix, specs):
    return [spec for spec in specs
            if metric_available(rows, machine, mix, spec[2], spec[1])]


def cap_values(rows, machine, mix):
    values = []
    for cap in CAP_VALS:
        if any(
            r.get("machine") == machine
            and r.get("mix") == mix
            and r.get("tier") == "depot"
            and r.get("flush") == "lazy"
            and r.get("dcap") == DCAP
            and r.get("cap") == cap
            for r in rows
        ):
            values.append(cap)
    return values


def grade_legend(ax, fontsize=6, ncol=1):
    handles, labels = ax.get_legend_handles_labels()
    by_label = {}
    for handle, label in zip(handles, labels):
        by_label.setdefault(label, handle)
    ax.legend(handles=list(by_label.values()) + grade_proxies(),
              fontsize=fontsize, frameon=False, ncol=ncol)


def percent_cmap():
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#e6e6e6")
    return cmap


def fig_mix_performance(rows, machine, mix, out):
    """Per-workload performance over threads.

    Pure primitives intentionally use only their active class.  A base-only run
    has no meaningful "multi latency"; plotting those blank classes beside the
    active one would make a primitive control look like a realistic mix.
    """
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    metrics = available_metrics(rows, machine, mix,
                                performance_metrics_for_mix(mix))
    if not pools or not threads or not metrics:
        print(f"skip {out} - no data")
        return

    xs = range(len(threads))
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.35 * len(pools),
                                      2.35 * len(metrics) + 0.5),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, _, _, unit, logy) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            has_positive = False
            for tier, wrapper, color in TIERS:
                cells = [
                    graded_cell(
                        rows, metric, alloc=ALLOC, wrapper=wrapper,
                        pool_frames=pool, threads=thread, mix=mix, flow=FLOW,
                        handoff_pct=HANDOFF, machine=machine, **{"class": cls},
                    )
                    for thread in threads
                ]
                has_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, xs, cells, color, label=tier,
                            show_spread=True)
            if logy and has_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                suffix = ", log" if logy else ""
                ax.set_ylabel(f"{label}\n{unit}{suffix}", fontsize=8)
    grade_legend(axes[0][0], fontsize=6)
    kind = "Primitive" if mix in PRIMITIVE_MIXES else "Realistic"
    fig.suptitle(f"{kind} workload performance: {mix} ({machine}); "
                 f"cap={CAP}, dcap={DCAP}, {FLOW}, handoff={HANDOFF:g}%",
                 fontsize=11)
    finish(fig, out)


def fig_realistic_comparison(rows, machine, out):
    """kernel vs huge-heavy without putting mix on the x-axis."""
    mix_values = present_realistic_mixes(rows, machine)
    pools = subset_pools(rows, machine, mix_values)
    threads = subset_threads(rows, machine, mix_values)
    metrics = realistic_comparison_metrics()
    if not mix_values or not pools or not threads:
        print(f"skip {out} - no data")
        return

    xs = range(len(threads))
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.55 * len(pools),
                                      2.45 * len(metrics) + 0.5),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, _, _, unit, logy) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            has_positive = False
            for mix in mix_values:
                ls = REALISTIC_STYLE.get(mix, "-")
                for tier, wrapper, color in TIERS:
                    cells = [
                        graded_cell(
                            rows, metric, alloc=ALLOC, wrapper=wrapper,
                            pool_frames=pool, threads=thread, mix=mix,
                            flow=FLOW, handoff_pct=HANDOFF, machine=machine,
                            **{"class": cls},
                        )
                        for thread in threads
                    ]
                    has_positive |= any(c[1] == c[1] and c[1] > 0
                                        for c in cells)
                    plot_graded(ax, xs, cells, color, ls=ls,
                                label=f"{tier} / {mix}",
                                show_spread=True)
            if logy and has_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                suffix = ", log" if logy else ""
                ax.set_ylabel(f"{label}\n{unit}{suffix}", fontsize=8)
    grade_legend(axes[0][0], fontsize=5.4, ncol=2)
    fig.suptitle("Realistic workload comparison over threads "
                 f"({machine}); colour = tier, line style = workload "
                 f"(cap={CAP}, dcap={DCAP}, {FLOW}, handoff={HANDOFF:g}%)",
                 fontsize=11)
    finish(fig, out)


def fig_speedup_map(rows, machine, mix, out):
    """Complete pool x thread speed-up map for one workload."""
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    metrics = available_metrics(rows, machine, mix, map_metrics_for_mix(mix))
    if not pools or not threads or not metrics:
        print(f"skip {out} - no data")
        return

    fig, axes = plt.subplots(len(metrics), len(CACHED_TIERS),
                             figsize=(4.35 * len(CACHED_TIERS),
                                      3.0 * len(metrics)),
                             squeeze=False)
    for ri, (label, cls, metric, higher, clamp, _, _) in enumerate(metrics):
        for ci, (tier, wrapper, _) in enumerate(CACHED_TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(pools), len(threads)), nan)
            for pi, pool in enumerate(pools):
                for ti, thread in enumerate(threads):
                    common = dict(alloc=ALLOC, pool_frames=pool,
                                  threads=thread, mix=mix, flow=FLOW,
                                  handoff_pct=HANDOFF, machine=machine,
                                  **{"class": cls})
                    grid[pi][ti] = relative_cell(
                        rows, metric, dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common), higher)
            im = ax.imshow(grid, cmap=heat_cmap(), vmin=-clamp, vmax=clamp,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(pools)))
            ax.set_yticklabels([int(p) for p in pools])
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
                        ax.text(ti, pi, f"{value:+.0f}", ha="center",
                                va="center", fontsize=7,
                                color="white" if abs(value) > 0.55 * clamp
                                else "black")
                    else:
                        common = dict(alloc=ALLOC, pool_frames=pool,
                                      threads=thread, mix=mix, flow=FLOW,
                                      handoff_pct=HANDOFF, machine=machine,
                                      **{"class": cls})
                        mark_relative_excluded_cell(
                            ax, ti, pi, rows, metric,
                            dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common), higher)
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Cached-tier speed-up map for {mix} ({machine}); "
                 "hatched cells were measured but are not comparison-grade",
                 fontsize=11)
    finish(fig, out)


def fig_workload_health(rows, machine, mix, out):
    """Diagnostics for every default-cap tier/pool/thread cell."""
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    metrics = health_metrics_for_mix(mix)
    if not pools or not threads:
        print(f"skip {out} - no data")
        return

    fig, axes = plt.subplots(len(metrics), len(ALL_TIERS),
                             figsize=(3.95 * len(ALL_TIERS),
                                      2.8 * len(metrics)),
                             squeeze=False)
    for ri, (label, metric) in enumerate(metrics):
        for ci, (tier, wrapper, _) in enumerate(ALL_TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(pools), len(threads)), nan)
            for pi, pool in enumerate(pools):
                for ti, thread in enumerate(threads):
                    grid[pi][ti] = cellval(
                        rows, metric, quality="status", alloc=ALLOC,
                        wrapper=wrapper, pool_frames=pool, threads=thread,
                        mix=mix, flow=FLOW, handoff_pct=HANDOFF,
                        machine=machine, **{"class": "base alloc"})
            im = ax.imshow(grid, cmap=percent_cmap(), vmin=0, vmax=100,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(pools)))
            ax.set_yticklabels([int(p) for p in pools])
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
                        ax.text(ti, pi, f"{value:.0f}", ha="center",
                                va="center", fontsize=7,
                                color="white" if value < 30 else "black")
                    else:
                        pin = dict(alloc=ALLOC, wrapper=wrapper,
                                   pool_frames=pool, threads=thread, mix=mix,
                                   flow=FLOW, handoff_pct=HANDOFF,
                                   machine=machine,
                                   **{"class": "base alloc"})
                        matched, _ = matching_rows(rows, quality="all", **pin)
                        if matched:
                            mark_excluded_cell(ax, ti, pi, "saturated")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025,
                         label="percent")
    fig.suptitle(f"Workload health for {mix} ({machine}); x hatch means "
                 "measured but no status-valid value, blank means never run",
                 fontsize=11)
    finish(fig, out)


def fig_cap_sensitivity(rows, machine, mix, out):
    """Depot-lazy magazine-cap sensitivity for one workload."""
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    caps = cap_values(rows, machine, mix)
    metrics = available_metrics(rows, machine, mix, map_metrics_for_mix(mix))
    if len(caps) < 2 or not pools or not threads or not metrics:
        print(f"skip {out} - no cap sweep data")
        return

    ramp = plt.get_cmap("Greens")
    span = max(1, len(caps) - 1)
    colors = [ramp(0.35 + 0.55 * i / span) for i in range(len(caps))]
    xs = range(len(threads))
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.35 * len(pools),
                                      2.35 * len(metrics) + 0.5),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, _, _, unit, logy) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            has_positive = False
            for cap, color in zip(caps, colors):
                wrapper = f"depot-lazy-c{cap}-d{DCAP}"
                cells = [
                    graded_cell(
                        rows, metric, alloc=ALLOC, wrapper=wrapper,
                        pool_frames=pool, threads=thread, mix=mix, flow=FLOW,
                        handoff_pct=HANDOFF, machine=machine, **{"class": cls},
                    )
                    for thread in threads
                ]
                has_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, xs, cells, color, label=f"cap={cap}",
                            show_spread=True)
            if logy and has_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                suffix = ", log" if logy else ""
                ax.set_ylabel(f"{label}\n{unit}{suffix}", fontsize=8)
    grade_legend(axes[0][0], fontsize=6)
    fig.suptitle(f"Depot-lazy magazine-cap sensitivity for {mix} ({machine}); "
                 f"dcap={DCAP}, {FLOW}, handoff={HANDOFF:g}%", fontsize=11)
    finish(fig, out)


def fig_flush_pressure(rows, machine, out):
    """Lazy vs full flushing for realistic mixed workloads."""
    mix_values = present_realistic_mixes(rows, machine)
    pools = subset_pools(rows, machine, mix_values)
    threads = subset_threads(rows, machine, mix_values)
    if not mix_values or not pools or not threads:
        print(f"skip {out} - no realistic workload data")
        return

    xs = range(len(threads))
    metrics = flush_metrics()
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.55 * len(pools),
                                      2.35 * len(metrics) + 0.5),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, _, unit, logy) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            has_positive = False
            for mix in mix_values:
                ls = REALISTIC_STYLE.get(mix, "-")
                for policy, wrapper, color in FLUSH_POLICIES:
                    cells = [
                        graded_cell(
                            rows, metric, alloc=ALLOC, wrapper=wrapper,
                            pool_frames=pool, threads=thread, mix=mix,
                            flow=FLOW, handoff_pct=HANDOFF, machine=machine,
                            **{"class": cls},
                        )
                        for thread in threads
                    ]
                    has_positive |= any(c[1] == c[1] and c[1] > 0
                                        for c in cells)
                    plot_graded(ax, xs, cells, color, ls=ls,
                                label=f"{policy} / {mix}",
                                show_spread=True)
            if logy and has_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                suffix = ", log" if logy else ""
                ax.set_ylabel(f"{label}\n{unit}{suffix}", fontsize=8)
    grade_legend(axes[0][0], fontsize=5.6, ncol=2)
    fig.suptitle("Flush pressure for realistic workloads "
                 f"({machine}); colour = policy, line style = workload "
                 f"(cap={CAP}, dcap={DCAP})", fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_mix"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_mix")
    prepare_output_dir(outdir)
    out = {
        "performance": outdir / "performance",
        "scaling": outdir / "scaling",
        "workload_health": outdir / "workload_health",
        "tuning": outdir / "tuning",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load(src)
    if not rows:
        sys.exit(f"no rows found in {src}")
    machines = distinct(rows, "machine")

    for machine in machines:
        for mix in present_mixes(rows, machine):
            fig_mix_performance(
                rows, machine, mix,
                out["performance"] / f"{mix}_performance_{machine}")
            fig_speedup_map(
                rows, machine, mix,
                out["scaling"] / f"{mix}_speedup_map_{machine}")
            fig_workload_health(
                rows, machine, mix,
                out["workload_health"] / f"{mix}_health_{machine}")
            fig_cap_sensitivity(
                rows, machine, mix,
                out["tuning"] / f"{mix}_cap_sensitivity_{machine}")
        fig_realistic_comparison(
            rows, machine,
            out["performance"] / f"realistic_comparison_{machine}")
        fig_flush_pressure(
            rows, machine,
            out["tuning"] / f"flush_pressure_{machine}")


if __name__ == "__main__":
    main()
