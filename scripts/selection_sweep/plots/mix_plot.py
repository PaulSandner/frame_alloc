#!/usr/bin/env python3
"""Render size-mix attribution figures for selection_sweep.

The mix sweep pins pool size, target fill, and cross-CPU handoff, then runs the
same candidate set under isolated size classes plus the realistic kernel mix at
a few contention regimes. These figures put the workload mix on the primary
axis and keep the thread count visible, so the attribution reads as "which
allocator changes when the workload starts asking for larger contiguous runs?"

    python3 scripts/selection_sweep/plots/mix_plot.py \
        benches/data/selection_mix/ figures/selection_mix/

Figures:
  mix_sensitivity/[pX_][cX_][uY_]<machine>
      Absolute latency/throughput curves over the workload-mix axis.
  winner_map/[pX_][cX_][uY_]<machine>
      Best candidate for each mix x thread cell.
  mix_effect/[pX_][cX_][uY_]<mix>_vs_base_<machine>
      Per-candidate performance change from base mix to each non-base mix.
  workload_health/[pX_][cX_][uY_]<machine>
      Valid reps, operation success, fill, huge success, and achieved handoff.
"""
import sys
from math import nan
from pathlib import Path

from common import (
    MAX_TARGET_FILL_ERROR_PP, MIN_OPERATION_SUCCESS_PCT, PERF_METRICS,
    candidate_color, candidate_label, candidate_line, candidate_sort_key,
    cat_axis, cellval, distinct, finish, fmt_num, grade_proxies, graded_cell,
    instant_floor_ns, load, mark_relative_excluded_cell, plot_graded, plt,
    prepare_output_dir, relative_cell, render_winner_map, safe_num,
    status_valid_pct,
)

MIX_ORDER = ("base", "multi", "kernel", "huge", "huge-heavy")


def mix_points(rows, machine):
    points = {
        (r.get("pool_frames"), r.get("cross_cpu"), r.get("util_peak_pct"))
        for r in rows
        if r.get("machine") == machine
        and r.get("pool_frames") is not None
        and r.get("cross_cpu") is not None
        and r.get("util_peak_pct") is not None
    }
    return sorted(points, key=lambda p: (float(p[0]), float(p[1]), float(p[2])))


def axis_rows(rows, machine, pool, cross, util):
    return [
        r for r in rows
        if r.get("machine") == machine
        and r.get("pool_frames") == pool
        and r.get("cross_cpu") == cross
        and r.get("util_peak_pct") == util
    ]


def axis_mixes(rows, machine, pool, cross, util):
    return distinct(axis_rows(rows, machine, pool, cross, util), "mix",
                    MIX_ORDER)


def axis_threads(rows, machine, pool, cross, util):
    return distinct(axis_rows(rows, machine, pool, cross, util), "threads")


def mix_candidates(rows, machine, pool, cross, util):
    cs = {
        (r["alloc"], r["wrapper"])
        for r in axis_rows(rows, machine, pool, cross, util)
        if r.get("alloc") and r.get("wrapper")
    }
    return sorted(cs, key=candidate_sort_key)


def mix_pin(machine, pool, cross, util, mix, thread=None, cls=None):
    pin = dict(machine=machine, pool_frames=pool, cross_cpu=cross,
               util_peak_pct=util, mix=mix)
    if thread is not None:
        pin["threads"] = thread
    if cls is not None:
        pin["class"] = cls
    return pin


def tag_for_mix(rows, machines, machine, pool, cross, util):
    parts = []
    if len(distinct(rows, "pool_frames")) > 1:
        parts.append(f"p{safe_num(pool)}")
    if len(distinct(rows, "cross_cpu")) > 1:
        parts.append(f"c{safe_num(cross)}")
    if len(distinct(rows, "util_peak_pct")) > 1:
        parts.append(f"u{safe_num(util)}")
    if len(machines) > 1:
        parts.append(str(machine))
    return "_".join(parts) if parts else "mix"


def fig_mix_sensitivity(rows, machine, pool, cross, util, out):
    """Headline: absolute performance over the workload-mix axis."""
    mixes = axis_mixes(rows, machine, pool, cross, util)
    threads = axis_threads(rows, machine, pool, cross, util)
    cs = mix_candidates(rows, machine, pool, cross, util)
    if not mixes or not threads or not cs:
        print(f"skip {out} - no data")
        return

    xs = range(len(mixes))
    fig, axes = plt.subplots(len(PERF_METRICS), len(threads),
                             figsize=(3.0 * len(threads) + 1.0,
                                      2.45 * len(PERF_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, unit, _, logy) in enumerate(PERF_METRICS):
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            had_positive = False
            for cand in cs:
                alloc, wrapper = cand
                cells = [
                    graded_cell(rows, metric, alloc=alloc, wrapper=wrapper,
                                **mix_pin(machine, pool, cross, util, mix,
                                          thread, cls))
                    for mix in mixes
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, xs, cells, candidate_color(cand),
                            ls=candidate_line(cand),
                            label=candidate_label(cand), show_spread=True)
            if logy and had_positive:
                ax.set_yscale("log")
            cat_axis(ax, mixes)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(PERF_METRICS) - 1:
                ax.set_xlabel("workload mix")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.3,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Size-mix sensitivity ({machine}, pool={int(pool)} frames, "
        f"cross={fmt_num(cross)}%, target fill={fmt_num(util)}%). Solid = "
        "comparison-grade; dashed/open = low-confidence; x = saturated; "
        "triangle = measured but unavailable metric.",
        fontsize=10,
    )
    finish(fig, out)


def fig_winner_map(rows, machine, pool, cross, util, out):
    """Best candidate for each mix x thread cell."""
    mixes = axis_mixes(rows, machine, pool, cross, util)
    threads = axis_threads(rows, machine, pool, cross, util)
    cs = mix_candidates(rows, machine, pool, cross, util)
    if not mixes or not threads or not cs:
        print(f"skip {out} - no data")
        return
    render_winner_map(
        rows, cs, mixes, threads, out,
        pin_fn=lambda mix, thread: mix_pin(machine, pool, cross, util, mix,
                                           thread),
        y_ticklabels=mixes, y_axis_note="workload mix",
        floor_ns=instant_floor_ns(rows, machine),
        suptitle=(
            f"Winner map over workload mix ({machine}, pool={int(pool)} frames, "
            f"cross={fmt_num(cross)}%, target fill={fmt_num(util)}%). Gray "
            "cells have no comparison-grade candidate; split cells are exact "
            "ties; floor = latency at or below 2x the measured timer floor."),
        fig_width=7.2, row_height=2.05,
    )


def fig_mix_effect(rows, machine, pool, cross, util, target_mix, out):
    """Per-candidate change from base mix to `target_mix` over threads."""
    mixes = axis_mixes(rows, machine, pool, cross, util)
    threads = axis_threads(rows, machine, pool, cross, util)
    cs = mix_candidates(rows, machine, pool, cross, util)
    if "base" not in mixes or target_mix not in mixes or not threads or not cs:
        print(f"skip {out} - no paired base/{target_mix} data")
        return

    clamp = 150.0
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#e6e6e6")
    fig, axes = plt.subplots(len(PERF_METRICS), 1,
                             figsize=(7.6, 2.25 * len(PERF_METRICS) + 1.0),
                             squeeze=False)
    for ri, (label, cls, metric, _, higher, _) in enumerate(PERF_METRICS):
        ax = axes[ri][0]
        grid = [[nan for _ in threads] for _ in cs]
        for yi, cand in enumerate(cs):
            alloc, wrapper = cand
            for xi, thread in enumerate(threads):
                common = dict(alloc=alloc, wrapper=wrapper, threads=thread,
                              **mix_pin(machine, pool, cross, util, "base",
                                        cls=cls))
                target = dict(common, mix=target_mix)
                grid[yi][xi] = relative_cell(
                    rows, metric, common, target, higher)
        im = ax.imshow(grid, cmap=cmap, vmin=-clamp, vmax=clamp,
                       aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(threads)))
        ax.set_xticklabels([int(t) for t in threads])
        ax.set_yticks(range(len(cs)))
        ax.set_yticklabels([candidate_label(c) for c in cs], fontsize=6.2)
        if ri == len(PERF_METRICS) - 1:
            ax.set_xlabel("threads")
        ax.set_ylabel(label, fontsize=8)
        ax.set_title(f"{target_mix} vs base mix performance change (%)",
                     fontsize=9)
        for yi, cand in enumerate(cs):
            alloc, wrapper = cand
            for xi, thread in enumerate(threads):
                value = grid[yi][xi]
                common = dict(alloc=alloc, wrapper=wrapper, threads=thread,
                              **mix_pin(machine, pool, cross, util, "base",
                                        cls=cls))
                target = dict(common, mix=target_mix)
                if value == value:
                    ax.text(xi, yi, f"{value:+.0f}", ha="center", va="center",
                            fontsize=6,
                            color="white" if abs(value) > 0.55 * clamp
                            else "black")
                else:
                    mark_relative_excluded_cell(
                        ax, xi, yi, rows, metric, common, target, higher)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02,
                     label="change vs base mix (%)")
    fig.suptitle(
        f"Size-mix effect ({target_mix} vs base, {machine}, "
        f"pool={int(pool)} frames, cross={fmt_num(cross)}%, "
        f"target fill={fmt_num(util)}%). Positive means the target mix is "
        "faster/higher-throughput than base for that candidate; hatched cells "
        "were measured but are not comparison-grade.",
        fontsize=10,
    )
    finish(fig, out)


def fig_workload_health(rows, machine, pool, cross, util, out):
    """Harness diagnostics over the workload-mix axis."""
    mixes = axis_mixes(rows, machine, pool, cross, util)
    threads = axis_threads(rows, machine, pool, cross, util)
    cs = mix_candidates(rows, machine, pool, cross, util)
    if not mixes or not threads or not cs:
        print(f"skip {out} - no data")
        return

    xs = range(len(mixes))
    metrics = [
        ("valid reps", None, "status", 100.0),
        ("successful operations", "operation_success_pct", "threshold",
         MIN_OPERATION_SUCCESS_PCT),
        ("achieved mean fill", "mean_fill_pct", "fill", util),
        ("huge allocation success", "hp_success_pct", None, None),
        ("achieved cross-CPU", "handoff_actual_pct", "threshold", cross),
    ]
    fig, axes = plt.subplots(len(metrics), len(threads),
                             figsize=(3.0 * len(threads) + 1.0,
                                      2.35 * len(metrics) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, metric, ref_kind, ref) in enumerate(metrics):
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            if ref_kind == "fill":
                ax.axhspan(ref - MAX_TARGET_FILL_ERROR_PP,
                           ref + MAX_TARGET_FILL_ERROR_PP,
                           color="#2ca02c", alpha=0.10, lw=0)
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            elif ref_kind in ("status", "threshold") and ref is not None:
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            for cand in cs:
                alloc, wrapper = cand
                ys = []
                for mix in mixes:
                    pin = dict(alloc=alloc, wrapper=wrapper,
                               **mix_pin(machine, pool, cross, util, mix,
                                         thread, "base alloc"))
                    y = (status_valid_pct(rows, **pin) if metric is None
                         else cellval(rows, metric, quality="all", **pin))
                    ys.append(y)
                ax.plot(xs, ys, marker="o", ms=3.0,
                        color=candidate_color(cand),
                        ls=candidate_line(cand),
                        label=candidate_label(cand))
            ax.set_ylim(-2, 103)
            cat_axis(ax, mixes)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("workload mix")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles, fontsize=5.2, frameon=False, ncol=2)
    fig.suptitle(
        f"Workload health vs size mix ({machine}, pool={int(pool)} frames, "
        f"cross={fmt_num(cross)}%, target fill={fmt_num(util)}%). Dotted = "
        "target or threshold; green band = achieved-fill tolerance.",
        fontsize=10,
    )
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/selection_mix"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/selection_mix")
    prepare_output_dir(outdir)
    out = {
        "mix_sensitivity": outdir / "mix_sensitivity",
        "winner_map": outdir / "winner_map",
        "mix_effect": outdir / "mix_effect",
        "workload_health": outdir / "workload_health",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load(src)
    if not rows:
        sys.exit(f"no rows found in {src}")
    machines = distinct(rows, "machine")
    for machine in machines:
        for pool, cross, util in mix_points(rows, machine):
            tag = tag_for_mix(rows, machines, machine, pool, cross, util)
            fig_mix_sensitivity(rows, machine, pool, cross, util,
                                out["mix_sensitivity"] / tag)
            fig_winner_map(rows, machine, pool, cross, util,
                           out["winner_map"] / tag)
            for target_mix in (m for m in axis_mixes(rows, machine, pool,
                                                     cross, util)
                               if m != "base"):
                fig_mix_effect(rows, machine, pool, cross, util, target_mix,
                               out["mix_effect"] /
                               f"{target_mix}_vs_base_{tag}")
            fig_workload_health(rows, machine, pool, cross, util,
                                out["workload_health"] / tag)


if __name__ == "__main__":
    main()
