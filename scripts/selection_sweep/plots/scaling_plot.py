#!/usr/bin/env python3
"""Render thread-scaling figures for selection_sweep.

The scaling sweep isolates the thread axis: pool, mix, cross_cpu, and target
fill are pinned to a single committed operating point (small enough that every
candidate runs, bare included) and only the thread count is swept. The grid
therefore collapses to contention (threads) at one operating point, so these
figures put threads on the primary axis and add the scaling-specific view that
the fixed-thread sweeps cannot show: how throughput scales against ideal linear.

    python3 scripts/selection_sweep/plots/scaling_plot.py \
        benches/data/selection_scaling/ figures/selection_scaling/

Figures:
  performance/<mix>[_cX_uY]_<machine>
      Absolute latency/throughput curves by candidate over the thread axis.
  scalability/<mix>[_cX_uY]_<machine>
      Throughput, speedup vs ideal linear, and parallel efficiency vs threads.
  winner_map/<mix>[_cX_uY]_<machine>
      Which candidate wins each pool x thread cell for the headline metrics.
  workload_health/<mix>[_cX_uY]_<machine>
      Progress, fill, huge-page success, and achieved cross-CPU diagnostics.
  side_effects/<mix>[_cX_uY]_<machine>
      Cache footprint and fragmentation snapshots for candidates that expose them.
"""
import sys
from math import nan
from pathlib import Path

from common import (
    candidates, candidate_color, candidate_label, candidate_line, cat_axis,
    cellval, distinct, finish, fmt_num, grade_proxies, graded_cell,
    load, op_pools, op_threads, operating_points, plot_graded,
    prepare_output_dir, tag_for,
)
# The performance, winner-map, health, and side-effect views are the same
# candidate-vs-thread renders the primary plotter already builds; reuse them so
# this script only owns the scaling-specific figure.
from plot import (
    fig_candidate_comparison, fig_side_effects, fig_winner_map,
    fig_workload_health,
)
import matplotlib.pyplot as plt

# Throughput is a run-level aggregate; read it off the multi-alloc rows to match
# the "successful throughput" entry in PERF_METRICS.
THROUGHPUT_CLASS = "multi alloc"
THROUGHPUT_FIELD = "success_mops"
IDEAL_COLOR = "#888888"


def fig_scalability(rows, machine, mix, cross, util, out):
    """Throughput scaling against ideal linear over the thread axis."""
    pools = op_pools(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs = candidates(rows, machine, mix, cross, util)
    if not pools or len(threads) < 2 or not cs:
        print(f"skip {out} - no data")
        return
    base_t = threads[0]
    xs = range(len(threads))
    ideal = [t / base_t for t in threads]

    def throughput(cand, pool, thread):
        alloc, wrapper = cand
        return cellval(rows, THROUGHPUT_FIELD, alloc=alloc, wrapper=wrapper,
                       pool_frames=pool, threads=thread, machine=machine,
                       mix=mix, cross_cpu=cross, util_peak_pct=util,
                       **{"class": THROUGHPUT_CLASS})

    rows_spec = ("throughput", "speedup", "efficiency")
    fig, axes = plt.subplots(len(rows_spec), len(pools),
                             figsize=(3.4 * len(pools) + 1.0,
                                      2.55 * len(rows_spec) + 0.7),
                             squeeze=False, sharex=True)
    for ci, pool in enumerate(pools):
        # Absolute successful throughput, graded like the other perf figures.
        ax = axes[0][ci]
        for cand in cs:
            alloc, wrapper = cand
            cells = [
                graded_cell(rows, THROUGHPUT_FIELD, alloc=alloc, wrapper=wrapper,
                            pool_frames=pool, threads=t, machine=machine,
                            mix=mix, cross_cpu=cross, util_peak_pct=util,
                            **{"class": THROUGHPUT_CLASS})
                for t in threads
            ]
            plot_graded(ax, xs, cells, candidate_color(cand),
                        ls=candidate_line(cand),
                        label=candidate_label(cand), show_spread=True)
        cat_axis(ax, [int(t) for t in threads])
        ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
        if ci == 0:
            ax.set_ylabel("successful throughput\nmillion ops/s", fontsize=8)

        # Speedup and parallel efficiency relative to the smallest thread count.
        ax_sp = axes[1][ci]
        ax_eff = axes[2][ci]
        ax_sp.plot(xs, ideal, color=IDEAL_COLOR, ls="--", lw=1.0,
                   label="ideal linear", zorder=1)
        ax_eff.axhline(100.0, color=IDEAL_COLOR, ls="--", lw=1.0, zorder=1)
        for cand in cs:
            base = throughput(cand, pool, base_t)
            if base != base or base <= 0:
                continue
            speedup, eff = [], []
            for t in threads:
                val = throughput(cand, pool, t)
                s = val / base if val == val else nan
                speedup.append(s)
                eff.append(100.0 * s / (t / base_t) if s == s else nan)
            ax_sp.plot(xs, speedup, marker="o", ms=3.4,
                       color=candidate_color(cand), ls=candidate_line(cand),
                       label=candidate_label(cand))
            ax_eff.plot(xs, eff, marker="o", ms=3.4,
                        color=candidate_color(cand), ls=candidate_line(cand),
                        label=candidate_label(cand))
        cat_axis(ax_sp, [int(t) for t in threads])
        cat_axis(ax_eff, [int(t) for t in threads])
        ax_eff.set_ylim(bottom=0)
        ax_eff.set_xlabel("threads")
        if ci == 0:
            ax_sp.set_ylabel(f"throughput speedup\nx vs {int(base_t)} thread"
                             f"{'s' if base_t != 1 else ''}", fontsize=8)
            ax_eff.set_ylabel("parallel efficiency\n% of ideal linear",
                              fontsize=8)

    handles, _ = axes[0][0].get_legend_handles_labels()
    ideal_proxy = plt.Line2D([], [], color=IDEAL_COLOR, ls="--",
                             label="ideal linear")
    axes[0][0].legend(handles=handles + grade_proxies() + [ideal_proxy],
                      fontsize=5.5, frameon=False, ncol=2)
    fig.suptitle(
        f"Throughput scaling ({machine}, mix={mix}, cross={fmt_num(cross)}%, "
        f"target fill={fmt_num(util)}%). Speedup and efficiency are relative to "
        f"the {int(base_t)}-thread throughput; dashed grey = ideal linear "
        "scaling. Only comparison-grade throughput is ratioed.",
        fontsize=10,
    )
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/selection_scaling"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2
                  else "figures/selection_scaling")
    prepare_output_dir(outdir)
    out = {
        "performance": outdir / "performance",
        "scalability": outdir / "scalability",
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
        for mix, cross, util in operating_points(rows, machine):
            tag = tag_for(rows, machines, machine, mix, cross, util)
            fig_candidate_comparison(rows, machine, mix, cross, util,
                                     out["performance"] / tag)
            fig_scalability(rows, machine, mix, cross, util,
                            out["scalability"] / tag)
            fig_winner_map(rows, machine, mix, cross, util,
                           out["winner_map"] / tag)
            fig_workload_health(rows, machine, mix, cross, util,
                                out["workload_health"] / tag)
            fig_side_effects(rows, machine, mix, cross, util,
                             out["side_effects"] / tag)


if __name__ == "__main__":
    main()
