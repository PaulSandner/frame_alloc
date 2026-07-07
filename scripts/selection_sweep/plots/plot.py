#!/usr/bin/env python3
"""Render the primary selection_sweep figures.

Reads either one CSV or a directory of per-machine CSVs from
benches/data/selection_sweep. The primary sweep fixes cross_cpu and target fill
by default, but the plotter keeps those axes explicit: every figure is rendered
per machine, mix, cross_cpu, and util_peak_pct operating point.

    python3 scripts/selection_sweep/plots/plot.py \
        benches/data/selection_sweep/ figures/selection_sweep/

Figures:
  performance/<mix>[_cX_uY]_<machine>
      Absolute latency/throughput curves by allocator candidate.
  winner_map/<mix>[_cX_uY]_<machine>
      Which candidate wins each pool x thread cell for headline metrics.
  workload_health/<mix>[_cX_uY]_<machine>
      Progress, fill, huge-page success, and achieved cross-CPU diagnostics.
  side_effects/<mix>[_cX_uY]_<machine>
      Cache footprint and fragmentation snapshots for candidates that expose them.
"""
import sys
from math import nan
from pathlib import Path

from common import (
    HEALTH_METRICS, MAX_TARGET_FILL_ERROR_PP, PERF_METRICS, SIDE_METRICS,
    candidates, candidate_color, candidate_label, candidate_line, cat_axis,
    cellval, common_pin, distinct, draw_candidate_split_cell,
    finish, fmt_num, grade_proxies, graded_cell, load, metric_has_data,
    op_pools, op_threads, operating_points, perf_eligible,
    plot_graded, prepare_output_dir, tag_for, text_color_for,
    instant_floor_ns, winner_candidates, winner_value_label,
)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap


def fig_candidate_comparison(rows, machine, mix, cross, util, out):
    """Absolute performance curves over the primary pool x thread grid."""
    pools = op_pools(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs = candidates(rows, machine, mix, cross, util)
    fig, axes = plt.subplots(len(PERF_METRICS), len(pools),
                             figsize=(3.25 * len(pools) + 1.0,
                                      2.45 * len(PERF_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    xs = range(len(threads))
    for ri, (label, cls, metric, unit, _, logy) in enumerate(PERF_METRICS):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_positive = False
            for cand in cs:
                alloc, wrapper = cand
                cells = [
                    graded_cell(rows, metric, alloc=alloc, wrapper=wrapper,
                                pool_frames=pool, threads=t, machine=machine,
                                mix=mix, cross_cpu=cross, util_peak_pct=util,
                                **{"class": cls})
                    for t in threads
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, xs, cells, candidate_color(cand),
                            ls=candidate_line(cand),
                            label=candidate_label(cand), show_spread=True)
            if logy and had_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(PERF_METRICS) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.7,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Allocator selection performance ({machine}, mix={mix}, "
        f"cross={fmt_num(cross)}%, target fill={fmt_num(util)}%). "
        "Solid = comparison-grade; dashed/open = low-confidence; "
        "x = saturated; triangle = measured but unavailable metric.",
        fontsize=10,
    )
    finish(fig, out)


def fig_winner_map(rows, machine, mix, cross, util, out):
    """Categorical best-candidate map for the headline metrics."""
    pools = op_pools(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs = candidates(rows, machine, mix, cross, util)
    floor_ns = instant_floor_ns(rows, machine)
    cmap = ListedColormap([candidate_color(c) for c in cs])
    cmap.set_bad("#e6e6e6")
    norm = BoundaryNorm(np.arange(-0.5, len(cs) + 0.5, 1), cmap.N)
    fig, axes = plt.subplots(len(PERF_METRICS), 1,
                             figsize=(6.9, 2.15 * len(PERF_METRICS) + 1.0),
                             squeeze=False)
    for ri, (label, cls, metric, unit, higher, _) in enumerate(PERF_METRICS):
        ax = axes[ri][0]
        grid = np.full((len(pools), len(threads)), nan)
        winners = [[[] for _ in threads] for _ in pools]
        values = [[nan for _ in threads] for _ in pools]
        for pi, pool in enumerate(pools):
            for ti, thread in enumerate(threads):
                pin = common_pin(machine, mix, cross, util, pool, thread)
                cell_winners, value = winner_candidates(
                    rows, cs, metric, cls, higher, pin)
                if not cell_winners:
                    continue
                winners[pi][ti] = cell_winners
                grid[pi][ti] = cs.index(cell_winners[0])
                values[pi][ti] = value
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto",
                  interpolation="nearest")
        ax.set_xticks(range(len(threads)))
        ax.set_xticklabels([int(t) for t in threads])
        ax.set_yticks(range(len(pools)))
        ax.set_yticklabels([int(p) for p in pools])
        ax.set_ylabel(f"{label}\npool frames", fontsize=8)
        if ri == len(PERF_METRICS) - 1:
            ax.set_xlabel("threads")
        for pi in range(len(pools)):
            for ti in range(len(threads)):
                idx = grid[pi][ti]
                if idx != idx:
                    continue
                cell_winners = winners[pi][ti]
                cand = cell_winners[0]
                draw_candidate_split_cell(ax, ti, pi, cell_winners)
                label = winner_value_label(metric, values[pi][ti], floor_ns)
                bbox = (dict(facecolor="white", alpha=0.55, edgecolor="none",
                             pad=0.25)
                        if len(cell_winners) > 1 else None)
                ax.text(ti, pi,
                        label,
                        ha="center", va="center", fontsize=6,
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
        f"Winner map ({machine}, mix={mix}, cross={fmt_num(cross)}%, "
        f"target fill={fmt_num(util)}%). Gray cells have no comparison-grade "
        "candidate; split cells are exact ties; floor = latency at or below "
        "2x the measured timer floor.",
        fontsize=10,
    )
    finish(fig, out)


def fig_workload_health(rows, machine, mix, cross, util, out):
    """Show why cells are excluded from performance comparisons."""
    pools = op_pools(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs = candidates(rows, machine, mix, cross, util)
    fig, axes = plt.subplots(len(HEALTH_METRICS), len(pools),
                             figsize=(3.25 * len(pools) + 1.0,
                                      2.35 * len(HEALTH_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    xs = range(len(threads))
    for ri, (label, metric, unit, ref, fill_band) in enumerate(HEALTH_METRICS):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            if fill_band:
                ax.axhspan(util - MAX_TARGET_FILL_ERROR_PP,
                           util + MAX_TARGET_FILL_ERROR_PP,
                           color="#2ca02c", alpha=0.10, lw=0)
                ref = util
            if metric == "handoff_actual_pct":
                ref = cross
            if ref is not None:
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            for cand in cs:
                alloc, wrapper = cand
                ys, ex_x, ex_y = [], [], []
                for ti, thread in enumerate(threads):
                    pin = dict(alloc=alloc, wrapper=wrapper,
                               pool_frames=pool, threads=thread,
                               machine=machine, mix=mix, cross_cpu=cross,
                               util_peak_pct=util, **{"class": "base alloc"})
                    y = cellval(rows, metric, quality="status", **pin)
                    ys.append(y)
                    if not perf_eligible(rows, **pin):
                        ex_x.append(ti)
                        ex_y.append(y)
                ax.plot(xs, ys, marker="o", ms=3.4,
                        color=candidate_color(cand),
                        ls=candidate_line(cand),
                        label=candidate_label(cand))
                good_ex = [(x, y) for x, y in zip(ex_x, ex_y) if y == y]
                if good_ex:
                    ax.scatter([x for x, _ in good_ex], [y for _, y in good_ex],
                               facecolors="none",
                               edgecolors=candidate_color(cand), marker="o",
                               s=50, linewidths=1.1, zorder=4)
            ax.set_ylim(-2, 103)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(HEALTH_METRICS) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label}\n({unit})", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    ring = plt.Line2D([], [], color="#555", marker="o", ls="none",
                      mfc="white", label="excluded from performance")
    axes[0][0].legend(handles=handles + [ring], fontsize=5.8,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Workload health ({machine}, mix={mix}, cross={fmt_num(cross)}%, "
        f"target fill={fmt_num(util)}%). Dotted = target/threshold; green band "
        f"= fill tolerance (+/-{MAX_TARGET_FILL_ERROR_PP:g} pp); hollow rings "
        "mark cells dropped from performance figures.",
        fontsize=10,
    )
    finish(fig, out)


def fig_side_effects(rows, machine, mix, cross, util, out):
    """Footprint and fragmentation diagnostics for candidates with snapshots."""
    pools = op_pools(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs_all = candidates(rows, machine, mix, cross, util)
    fig, axes = plt.subplots(len(SIDE_METRICS), len(pools),
                             figsize=(3.25 * len(pools) + 1.0,
                                      2.35 * len(SIDE_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    xs = range(len(threads))
    for ri, (label, metric, unit, logy) in enumerate(SIDE_METRICS):
        cs = [c for c in cs_all
              if metric_has_data(rows, metric, c, machine, mix, cross, util)]
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_positive = False
            for cand in cs:
                alloc, wrapper = cand
                cells = [
                    graded_cell(rows, metric, alloc=alloc, wrapper=wrapper,
                                pool_frames=pool, threads=t, machine=machine,
                                mix=mix, cross_cpu=cross, util_peak_pct=util,
                                **{"class": "base alloc"})
                    for t in threads
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, xs, cells, candidate_color(cand),
                            ls=candidate_line(cand),
                            label=candidate_label(cand), show_spread=True)
            if logy and had_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(SIDE_METRICS) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.8,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Footprint and fragmentation side effects ({machine}, mix={mix}, "
        f"cross={fmt_num(cross)}%, target fill={fmt_num(util)}%). "
        "Candidates without snapshot support are omitted.",
        fontsize=10,
    )
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/selection_sweep"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/selection_sweep")
    prepare_output_dir(outdir)
    out = {
        "performance": outdir / "performance",
        "winner_map": outdir / "winner_map",
        "workload_health": outdir / "workload_health",
        "side_effects": outdir / "side_effects",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")
    if not rows:
        sys.exit(f"no rows found in {src}")
    for machine in machines:
        for mix, cross, util in operating_points(rows, machine):
            tag = tag_for(rows, machines, machine, mix, cross, util)
            fig_candidate_comparison(rows, machine, mix, cross, util,
                                     out["performance"] / tag)
            fig_winner_map(rows, machine, mix, cross, util,
                           out["winner_map"] / tag)
            fig_workload_health(rows, machine, mix, cross, util,
                                out["workload_health"] / tag)
            fig_side_effects(rows, machine, mix, cross, util,
                             out["side_effects"] / tag)


if __name__ == "__main__":
    main()
