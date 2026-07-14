#!/usr/bin/env python3
"""Render fallback-pressure and contiguity figures for regioned_sweep.

The fallback profile deliberately uses few home threads, many regions, high
fill, and the huge/huge-heavy mixes. The key question is whether the regioned
layouts preserve huge-page success and avoid a latency cliff when the home
region is depleted and allocation must walk other regions.

    python3 scripts/regioned_sweep/plots/fallback_plot.py \
        benches/data/regioned_fallback/ figures/regioned_fallback/

Figures:
  fallback_pressure/<mix>_p<pool>_<machine>
      Huge success, fill, huge-tail latency, failed huge-allocation latency,
      and throughput over the thread axis.
  layout_effect/<mix>_p<pool>_<machine>
      Regioned speed-up/slowdown vs bare/depot baseline.
  workload_health/<mix>_p<pool>_<machine>
      Standard progress/fill/handoff diagnostics.
"""
import sys
from pathlib import Path

from common import (
    MAX_TARGET_FILL_ERROR_PP, MIN_OPERATION_SUCCESS_PCT, candidate_color,
    candidate_label, candidate_line, candidate_wrappers, cat_axis, distinct,
    fig_relative_region_map, fig_workload_health, finish, fmt_num,
    grade_proxies, graded_cell, load, plot_graded, plt, prepare_output_dir,
    safe_num,
)

FALLBACK_METRICS = [
    ("huge allocation success", "base alloc", "hp_success_pct", "%",
     False, False, "hundred"),
    ("successful operations", "base alloc", "operation_success_pct", "%",
     False, False, "success"),
    ("achieved mean fill", "base alloc", "mean_fill_pct", "%",
     False, False, "fill"),
    ("huge alloc p99", "huge alloc", "p99_ns", "ns", False, True, None),
    ("huge alloc fail p99", "huge alloc fail", "p99_ns", "ns", False, True,
     None),
    ("successful throughput", "multi alloc", "success_mops",
     "million ops/s", True, False, None),
]


def fallback_points(rows, machine):
    points = {
        (r.get("mix"), r.get("cross_cpu"), r.get("flow"),
         r.get("util_peak_pct"), r.get("pool_frames"))
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") not in (None, "")
        and r.get("cross_cpu") is not None
        and r.get("flow") not in (None, "")
        and r.get("util_peak_pct") is not None
        and r.get("pool_frames") is not None
    }
    mix_order = {
        m: i for i, m in enumerate(
            ("base", "multi", "kernel", "huge", "huge-heavy")
        )
    }
    return sorted(points, key=lambda p: (mix_order.get(p[0], 99),
                                         float(p[4]), float(p[1]),
                                         str(p[2]), float(p[3])))


def point_rows(rows, machine, mix, cross, flow, util, pool):
    return [
        r for r in rows
        if r.get("machine") == machine
        and r.get("mix") == mix
        and r.get("cross_cpu") == cross
        and r.get("flow") == flow
        and r.get("util_peak_pct") == util
        and r.get("pool_frames") == pool
    ]


def point_threads(rows, machine, mix, cross, flow, util, pool):
    return distinct(point_rows(rows, machine, mix, cross, flow, util, pool),
                    "threads")


def point_wrappers(rows, machine, mix, cross, flow, util, pool):
    return candidate_wrappers(rows, machine=machine, mix=mix, cross_cpu=cross,
                              flow=flow, util_peak_pct=util,
                              pool_frames=pool)


def tag_for_fallback(rows, machines, machine, mix, cross, flow, util, pool):
    parts = [mix]
    if len(distinct(rows, "pool_frames")) > 1:
        parts.append(f"p{safe_num(pool)}")
    if len(distinct(rows, "cross_cpu")) > 1:
        parts.append(f"c{safe_num(cross)}")
    if len(distinct(rows, "flow")) > 1:
        parts.append(flow)
    if len(distinct(rows, "util_peak_pct")) > 1:
        parts.append(f"u{safe_num(util)}")
    if len(machines) > 1:
        parts.append(str(machine))
    return "_".join(parts)


def fig_fallback_pressure(rows, machine, mix, cross, flow, util, pool, out):
    threads = point_threads(rows, machine, mix, cross, flow, util, pool)
    wrappers = point_wrappers(rows, machine, mix, cross, flow, util, pool)
    if not threads or not wrappers:
        print(f"skip {out} - no data")
        return
    xs = range(len(threads))
    fig, axes = plt.subplots(len(FALLBACK_METRICS), 1,
                             figsize=(7.5, 2.25 * len(FALLBACK_METRICS) + 0.8),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, unit, _, logy, ref_kind) in enumerate(
            FALLBACK_METRICS):
        ax = axes[ri][0]
        if ref_kind == "hundred":
            ax.axhline(100.0, color="#aa4444", lw=0.8, ls=":")
        elif ref_kind == "success":
            ax.axhline(MIN_OPERATION_SUCCESS_PCT, color="#aa4444", lw=0.8,
                       ls=":")
        elif ref_kind == "fill":
            ax.axhspan(util - MAX_TARGET_FILL_ERROR_PP,
                       util + MAX_TARGET_FILL_ERROR_PP,
                       color="#2ca02c", alpha=0.10, lw=0)
            ax.axhline(util, color="#aa4444", lw=0.8, ls=":")
        had_positive = False
        for wrapper in wrappers:
            cells = [
                graded_cell(rows, metric, alloc="summary", wrapper=wrapper,
                            machine=machine, mix=mix, cross_cpu=cross,
                            flow=flow, util_peak_pct=util, pool_frames=pool,
                            threads=thread, **{"class": cls})
                for thread in threads
            ]
            had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
            plot_graded(ax, xs, cells, candidate_color(wrapper),
                        ls=candidate_line(wrapper),
                        label=candidate_label(wrapper), show_spread=True)
        if logy and had_positive:
            ax.set_yscale("log")
        if unit == "%":
            ax.set_ylim(-2, 103)
        cat_axis(ax, [int(t) for t in threads])
        if ri == len(FALLBACK_METRICS) - 1:
            ax.set_xlabel("threads")
        unit_note = f"{unit}, log" if logy else unit
        ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.5,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Fallback and contiguity pressure ({machine}, mix={mix}, "
        f"pool={int(pool)} frames, target fill={fmt_num(util)}%). Dotted = "
        "target/threshold; green band = achieved-fill tolerance.",
        fontsize=10,
    )
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/regioned_fallback"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2
                  else "figures/regioned_fallback")
    prepare_output_dir(outdir)
    out = {
        "fallback_pressure": outdir / "fallback_pressure",
        "layout_effect": outdir / "layout_effect",
        "workload_health": outdir / "workload_health",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load(src)
    if not rows:
        sys.exit(f"no rows found in {src}")
    machines = distinct(rows, "machine")
    for machine in machines:
        for mix, cross, flow, util, pool in fallback_points(rows, machine):
            tag = tag_for_fallback(rows, machines, machine, mix, cross, flow,
                                   util, pool)
            fig_fallback_pressure(rows, machine, mix, cross, flow, util, pool,
                                  out["fallback_pressure"] / tag)
            fig_relative_region_map(rows, machine, mix, cross, flow, util, pool,
                                    out["layout_effect"] / tag)
            fig_workload_health(rows, machine, mix, cross, flow, util,
                                out["workload_health"] / tag)


if __name__ == "__main__":
    main()
