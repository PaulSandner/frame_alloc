#!/usr/bin/env python3
"""Render cross-CPU flow-sensitivity figures for selection_sweep.

The cross-CPU sweep varies `cross_cpu`, the fraction of frees returned on a
different CPU than the one that allocated the frame, across the full thread
grid with pool, mix, and target fill fixed. Handoff traffic is the pressure
these figures put on the x-axis; per-CPU cache and depot designs are the ones
expected to bend under it, so cross-CPU is the primary swept axis and threads
(contention) is the second.

    python3 scripts/selection_sweep/plots/crosscpu_plot.py \
        benches/data/selection_crosscpu/ figures/selection_crosscpu/

Figures:
  cross_sensitivity/<mix>[_pX_uY]_<machine>
      Absolute latency/throughput vs cross-CPU handoff rate, per thread count.
  winner_map/<mix>[_pX_uY]_<machine>
      Best candidate for each cross-CPU x thread cell across headline metrics.
  workload_health/<mix>[_pX_uY]_<machine>
      Valid reps, operation success, achieved fill, huge success, and the
      achieved-vs-target cross-CPU diagonal.
  side_effects/<mix>[_pX_uY]_<machine>
      Cache footprint and fragmentation vs cross-CPU handoff rate.
"""
import sys
from math import nan
from pathlib import Path

from common import (
    MAX_TARGET_FILL_ERROR_PP, MIN_OPERATION_SUCCESS_PCT, PERF_METRICS,
    SIDE_METRICS, candidate_color, candidate_label, candidate_line,
    candidate_sort_key, cellval, distinct, draw_candidate_split_cell, finish,
    fmt_num, grade_proxies, graded_cell, instant_floor_ns, load,
    matching_rows, plot_graded, prepare_output_dir, safe_num,
    text_color_for, winner_candidates, winner_value_label,
)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

MIX_ORDER = ("base", "kernel", "huge")


def cross_points(rows, machine):
    """Fixed (mix, pool, fill) contexts; cross-CPU is swept inside each."""
    points = {
        (r.get("mix"), r.get("pool_frames"), r.get("util_peak_pct"))
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") not in (None, "")
        and r.get("pool_frames") is not None
        and r.get("util_peak_pct") is not None
    }
    mix_rank = {m: i for i, m in enumerate(MIX_ORDER)}
    return sorted(points, key=lambda p: (mix_rank.get(p[0], 99),
                                         float(p[1]), float(p[2])))


def axis_rows(rows, machine, mix, pool, util):
    return [
        r for r in rows
        if r.get("machine") == machine
        and r.get("mix") == mix
        and r.get("pool_frames") == pool
        and r.get("util_peak_pct") == util
    ]


def axis_threads(rows, machine, mix, pool, util):
    return distinct(axis_rows(rows, machine, mix, pool, util), "threads")


def axis_crosses(rows, machine, mix, pool, util):
    return distinct(axis_rows(rows, machine, mix, pool, util), "cross_cpu")


def cross_candidates(rows, machine, mix, pool, util):
    cs = {
        (r["alloc"], r["wrapper"])
        for r in axis_rows(rows, machine, mix, pool, util)
        if r.get("alloc") and r.get("wrapper")
    }
    return sorted(cs, key=candidate_sort_key)


def candidate_has_metric(context_rows, metric, cand):
    alloc, wrapper = cand
    return any(
        r.get(metric) is not None
        for r in context_rows
        if r.get("alloc") == alloc and r.get("wrapper") == wrapper
    )


def cross_pin(machine, mix, pool, util, cross, thread=None, cls=None):
    pin = dict(machine=machine, mix=mix, pool_frames=pool, util_peak_pct=util,
               cross_cpu=cross)
    if thread is not None:
        pin["threads"] = thread
    if cls is not None:
        pin["class"] = cls
    return pin


def tag_for_cross(rows, machines, machine, mix, pool, util):
    parts = [mix]
    if len(distinct(rows, "pool_frames")) > 1:
        parts.append(f"p{int(pool)}")
    if len(distinct(rows, "util_peak_pct")) > 1:
        parts.append(f"u{safe_num(util)}")
    if len(machines) > 1:
        parts.append(str(machine))
    return "_".join(parts)


def status_valid_pct(rows, **pin):
    matched, _ = matching_rows(rows, quality="all", **pin)
    if not matched:
        return nan
    return 100.0 * sum(bool(r.get("_status_ok")) for r in matched) / len(matched)


def fig_cross_sensitivity(rows, machine, mix, pool, util, out):
    """Headline: absolute performance over the cross-CPU axis, per thread."""
    crosses = axis_crosses(rows, machine, mix, pool, util)
    threads = axis_threads(rows, machine, mix, pool, util)
    cs = cross_candidates(rows, machine, mix, pool, util)
    if not crosses or not threads or not cs:
        print(f"skip {out} - no data")
        return

    x = [float(c) for c in crosses]
    fig, axes = plt.subplots(len(PERF_METRICS), len(threads),
                             figsize=(2.75 * len(threads) + 1.0,
                                      2.5 * len(PERF_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, unit, _, logy) in enumerate(PERF_METRICS):
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            had_positive = False
            for cand in cs:
                alloc, wrapper = cand
                cells = [
                    graded_cell(rows, metric, alloc=alloc, wrapper=wrapper,
                                **cross_pin(machine, mix, pool, util, cross,
                                            thread, cls))
                    for cross in crosses
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, x, cells, candidate_color(cand),
                            ls=candidate_line(cand),
                            label=candidate_label(cand), show_spread=True)
            if logy and had_positive:
                ax.set_yscale("log")
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(PERF_METRICS) - 1:
                ax.set_xlabel("cross-CPU frees (%)")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.5,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Cross-CPU flow sensitivity ({machine}, mix={mix}, "
        f"pool={int(pool)} frames, fill={fmt_num(util)}%). x is the share of "
        "frees returned on a foreign CPU. Solid = comparison-grade; dashed/open "
        "= low-confidence; x = saturated; triangle = measured but unavailable "
        "metric.",
        fontsize=10,
    )
    finish(fig, out)


def fig_winner_map(rows, machine, mix, pool, util, out):
    """Best candidate for each cross-CPU x thread cell, per headline metric."""
    crosses = axis_crosses(rows, machine, mix, pool, util)
    threads = axis_threads(rows, machine, mix, pool, util)
    cs = cross_candidates(rows, machine, mix, pool, util)
    if not crosses or not threads or not cs:
        print(f"skip {out} - no data")
        return
    floor_ns = instant_floor_ns(rows, machine)

    cmap = ListedColormap([candidate_color(c) for c in cs])
    cmap.set_bad("#e6e6e6")
    norm = BoundaryNorm(np.arange(-0.5, len(cs) + 0.5, 1), cmap.N)
    fig, axes = plt.subplots(len(PERF_METRICS), 1,
                             figsize=(6.9, 2.15 * len(PERF_METRICS) + 1.0),
                             squeeze=False)
    for ri, (label, cls, metric, unit, higher, _) in enumerate(PERF_METRICS):
        ax = axes[ri][0]
        grid = np.full((len(crosses), len(threads)), nan)
        winners = [[[] for _ in threads] for _ in crosses]
        values = [[nan for _ in threads] for _ in crosses]
        for yi, cross in enumerate(crosses):
            for xi, thread in enumerate(threads):
                pin = cross_pin(machine, mix, pool, util, cross, thread)
                cell_winners, value = winner_candidates(
                    rows, cs, metric, cls, higher, pin)
                if not cell_winners:
                    continue
                winners[yi][xi] = cell_winners
                grid[yi][xi] = cs.index(cell_winners[0])
                values[yi][xi] = value
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto",
                  interpolation="nearest")
        ax.set_xticks(range(len(threads)))
        ax.set_xticklabels([int(t) for t in threads])
        ax.set_yticks(range(len(crosses)))
        ax.set_yticklabels([f"{fmt_num(c)}%" for c in crosses])
        ax.set_ylabel(f"{label}\ncross-CPU frees", fontsize=8)
        if ri == len(PERF_METRICS) - 1:
            ax.set_xlabel("threads")
        for yi in range(len(crosses)):
            for xi in range(len(threads)):
                idx = grid[yi][xi]
                if idx != idx:
                    continue
                cell_winners = winners[yi][xi]
                cand = cell_winners[0]
                draw_candidate_split_cell(ax, xi, yi, cell_winners)
                text = winner_value_label(metric, values[yi][xi], floor_ns)
                bbox = (dict(facecolor="white", alpha=0.55, edgecolor="none",
                             pad=0.25)
                        if len(cell_winners) > 1 else None)
                ax.text(xi, yi, text, ha="center", va="center", fontsize=6,
                        color=("#111" if len(cell_winners) > 1
                               else text_color_for(candidate_color(cand))),
                        bbox=bbox, zorder=4)
        ax.set_title(f"best {unit}; {'higher' if higher else 'lower'} is better",
                     fontsize=9)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=candidate_color(c),
                      label=candidate_label(c))
        for c in cs
    ]
    axes[0][0].legend(handles=handles, fontsize=6, frameon=False,
                      bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.suptitle(
        f"Winner map over cross-CPU flow ({machine}, mix={mix}, "
        f"pool={int(pool)} frames, fill={fmt_num(util)}%). Gray cells have no "
        "comparison-grade candidate; split cells are exact ties; floor = "
        "latency at or below 2x the measured timer floor.",
        fontsize=10,
    )
    finish(fig, out)


def fig_workload_health(rows, machine, mix, pool, util, out):
    """Harness diagnostics over the cross-CPU axis, per thread count."""
    crosses = axis_crosses(rows, machine, mix, pool, util)
    threads = axis_threads(rows, machine, mix, pool, util)
    cs = cross_candidates(rows, machine, mix, pool, util)
    if not crosses or not threads or not cs:
        print(f"skip {out} - no data")
        return

    x = [float(c) for c in crosses]
    metrics = [
        ("valid reps", None, "status", 100.0),
        ("successful operations", "operation_success_pct", "threshold",
         MIN_OPERATION_SUCCESS_PCT),
        ("achieved mean fill", "mean_fill_pct", "threshold", util),
        ("huge allocation success", "hp_success_pct", None, None),
        ("achieved cross-CPU", "handoff_actual_pct", "diagonal", None),
    ]
    fig, axes = plt.subplots(len(metrics), len(threads),
                             figsize=(2.75 * len(threads) + 1.0,
                                      2.35 * len(metrics) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, metric, ref_kind, ref) in enumerate(metrics):
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            if ref_kind == "diagonal" and x:
                ax.plot([min(x), max(x)], [min(x), max(x)],
                        color="#aa4444", lw=0.8, ls=":")
            elif ref_kind in ("status", "threshold") and ref is not None:
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            for cand in cs:
                alloc, wrapper = cand
                ys = []
                for cross in crosses:
                    pin = cross_pin(machine, mix, pool, util, cross, thread,
                                    "base alloc")
                    y = (status_valid_pct(rows, **pin) if metric is None
                         else cellval(rows, metric, quality="all", **pin))
                    ys.append(y)
                ax.plot(x, ys, marker="o", ms=3.0,
                        color=candidate_color(cand),
                        ls=candidate_line(cand),
                        label=candidate_label(cand))
            ax.set_ylim(-2, 103)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("cross-CPU frees (%)")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles, fontsize=5.4, frameon=False, ncol=2)
    fig.suptitle(
        f"Workload health vs cross-CPU flow ({machine}, mix={mix}, "
        f"pool={int(pool)} frames, fill={fmt_num(util)}%). Dotted = target or "
        "threshold; achieved cross-CPU should track the diagonal (measured "
        "handoff rate == requested).",
        fontsize=10,
    )
    finish(fig, out)


def fig_side_effects(rows, machine, mix, pool, util, out):
    """Footprint and fragmentation over the cross-CPU axis, per thread count."""
    crosses = axis_crosses(rows, machine, mix, pool, util)
    threads = axis_threads(rows, machine, mix, pool, util)
    cs_all = cross_candidates(rows, machine, mix, pool, util)
    if not crosses or not threads or not cs_all:
        print(f"skip {out} - no data")
        return

    x = [float(c) for c in crosses]
    context = axis_rows(rows, machine, mix, pool, util)
    fig, axes = plt.subplots(len(SIDE_METRICS), len(threads),
                             figsize=(2.75 * len(threads) + 1.0,
                                      2.35 * len(SIDE_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, metric, unit, logy) in enumerate(SIDE_METRICS):
        cs = [c for c in cs_all
              if candidate_has_metric(context, metric, c)]
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            had_positive = False
            for cand in cs:
                alloc, wrapper = cand
                cells = [
                    graded_cell(rows, metric, alloc=alloc, wrapper=wrapper,
                                **cross_pin(machine, mix, pool, util, cross,
                                            thread, "base alloc"))
                    for cross in crosses
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, x, cells, candidate_color(cand),
                            ls=candidate_line(cand),
                            label=candidate_label(cand), show_spread=True)
            if logy and had_positive:
                ax.set_yscale("log")
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(SIDE_METRICS) - 1:
                ax.set_xlabel("cross-CPU frees (%)")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.5,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Footprint and fragmentation vs cross-CPU flow ({machine}, mix={mix}, "
        f"pool={int(pool)} frames, fill={fmt_num(util)}%). Candidates without "
        "snapshot support are omitted.",
        fontsize=10,
    )
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/selection_crosscpu"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2
                  else "figures/selection_crosscpu")
    prepare_output_dir(outdir)
    out = {
        "cross_sensitivity": outdir / "cross_sensitivity",
        "winner_map": outdir / "winner_map",
        "workload_health": outdir / "workload_health",
        "side_effects": outdir / "side_effects",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load(src)
    if not rows:
        sys.exit(f"no rows found in {src}")
    machines = distinct(rows, "machine")
    for machine in machines:
        for mix, pool, util in cross_points(rows, machine):
            tag = tag_for_cross(rows, machines, machine, mix, pool, util)
            fig_cross_sensitivity(rows, machine, mix, pool, util,
                                  out["cross_sensitivity"] / tag)
            fig_winner_map(rows, machine, mix, pool, util,
                           out["winner_map"] / tag)
            fig_workload_health(rows, machine, mix, pool, util,
                                out["workload_health"] / tag)
            fig_side_effects(rows, machine, mix, pool, util,
                             out["side_effects"] / tag)


if __name__ == "__main__":
    main()
