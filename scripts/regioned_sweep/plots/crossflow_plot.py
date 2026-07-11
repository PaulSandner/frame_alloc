#!/usr/bin/env python3
"""Render cross-region free-flow figures for regioned_sweep.

This profile sweeps the requested cross-region free fraction under symmetric
and directional flow shapes. The headline puts requested handoff on the x-axis
and keeps threads as the contention facet; the health view shows the achieved
handoff rate, because directional producer/consumer flow can produce a lower
measured foreign-free share than the nominal request.

    python3 scripts/regioned_sweep/plots/crossflow_plot.py \
        benches/data/regioned_crossflow/ figures/regioned_crossflow/

Figures:
  cross_sensitivity/<mix>_<flow>[_pX]_<machine>
      Free-tail latency and throughput vs requested cross-region frees.
  winner_map/<mix>_<flow>[_pX]_<machine>
      Best wrapper for each cross-rate x thread cell.
  workload_health/<mix>_<flow>[_pX]_<machine>
      Valid reps, operation success, fill, and achieved handoff diagnostics.
"""
import sys
from math import nan
from pathlib import Path

from common import (
    FLOW_METRICS, MAX_TARGET_FILL_ERROR_PP, MIN_OPERATION_SUCCESS_PCT,
    candidate_color, candidate_label, candidate_line, candidate_wrappers,
    cellval, distinct, finish, fmt_num, grade_proxies, graded_cell, load,
    plot_graded, plt, prepare_output_dir, render_winner_map, safe_num,
    status_valid_pct,
)

MIX_ORDER = ("base", "kernel", "huge")
FLOW_ORDER = ("symmetric", "directional")


def cross_points(rows, machine):
    points = {
        (r.get("mix"), r.get("pool_frames"), r.get("flow"),
         r.get("util_peak_pct"))
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") not in (None, "")
        and r.get("pool_frames") is not None
        and r.get("flow") not in (None, "")
        and r.get("util_peak_pct") is not None
    }
    mix_rank = {m: i for i, m in enumerate(MIX_ORDER)}
    flow_rank = {f: i for i, f in enumerate(FLOW_ORDER)}
    return sorted(points, key=lambda p: (mix_rank.get(p[0], 99),
                                         float(p[1]),
                                         flow_rank.get(p[2], 99),
                                         float(p[3])))


def axis_rows(rows, machine, mix, pool, flow, util):
    return [
        r for r in rows
        if r.get("machine") == machine
        and r.get("mix") == mix
        and r.get("pool_frames") == pool
        and r.get("flow") == flow
        and r.get("util_peak_pct") == util
    ]


def axis_threads(rows, machine, mix, pool, flow, util):
    return distinct(axis_rows(rows, machine, mix, pool, flow, util), "threads")


def axis_crosses(rows, machine, mix, pool, flow, util):
    return distinct(axis_rows(rows, machine, mix, pool, flow, util), "cross_cpu")


def cross_wrappers(rows, machine, mix, pool, flow, util):
    return candidate_wrappers(rows, machine=machine, mix=mix, pool_frames=pool,
                              flow=flow, util_peak_pct=util)


def cross_pin(machine, mix, pool, flow, util, cross, thread=None, cls=None):
    pin = dict(machine=machine, mix=mix, pool_frames=pool, flow=flow,
               util_peak_pct=util, cross_cpu=cross)
    if thread is not None:
        pin["threads"] = thread
    if cls is not None:
        pin["class"] = cls
    return pin


def tag_for_cross(rows, machines, machine, mix, pool, flow, util):
    parts = [mix, flow]
    if len(distinct(rows, "pool_frames")) > 1:
        parts.append(f"p{safe_num(pool)}")
    if len(distinct(rows, "util_peak_pct")) > 1:
        parts.append(f"u{safe_num(util)}")
    if len(machines) > 1:
        parts.append(str(machine))
    return "_".join(parts)


def fig_cross_sensitivity(rows, machine, mix, pool, flow, util, out):
    crosses = axis_crosses(rows, machine, mix, pool, flow, util)
    threads = axis_threads(rows, machine, mix, pool, flow, util)
    wrappers = cross_wrappers(rows, machine, mix, pool, flow, util)
    if not crosses or not threads or not wrappers:
        print(f"skip {out} - no data")
        return
    x = [float(c) for c in crosses]
    fig, axes = plt.subplots(len(FLOW_METRICS), len(threads),
                             figsize=(2.85 * len(threads) + 1.0,
                                      2.45 * len(FLOW_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, unit, _, logy) in enumerate(FLOW_METRICS):
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            had_positive = False
            for wrapper in wrappers:
                cells = [
                    graded_cell(rows, metric, alloc="summary", wrapper=wrapper,
                                **cross_pin(machine, mix, pool, flow, util,
                                            cross, thread, cls))
                    for cross in crosses
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, x, cells, candidate_color(wrapper),
                            ls=candidate_line(wrapper),
                            label=candidate_label(wrapper), show_spread=True)
            if logy and had_positive:
                ax.set_yscale("log")
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(FLOW_METRICS) - 1:
                ax.set_xlabel("requested cross-region frees (%)")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.4,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Cross-region flow sensitivity ({machine}, mix={mix}, flow={flow}, "
        f"pool={int(pool)} frames, target fill={fmt_num(util)}%). x is the "
        "requested foreign-free share; see health plots for achieved handoff.",
        fontsize=10,
    )
    finish(fig, out)


def fig_winner_map(rows, machine, mix, pool, flow, util, out):
    crosses = axis_crosses(rows, machine, mix, pool, flow, util)
    threads = axis_threads(rows, machine, mix, pool, flow, util)
    wrappers = cross_wrappers(rows, machine, mix, pool, flow, util)
    if not crosses or not threads or not wrappers:
        print(f"skip {out} - no data")
        return
    render_winner_map(
        rows, wrappers, crosses, threads, out,
        pin_fn=lambda cross, thread: cross_pin(machine, mix, pool, flow, util,
                                               cross, thread),
        y_ticklabels=[f"{fmt_num(c)}%" for c in crosses],
        y_axis_note="requested cross-region frees",
        floor_ns=None, metrics=FLOW_METRICS,
        suptitle=(
            f"Winner map over cross-region flow ({machine}, mix={mix}, "
            f"flow={flow}, pool={int(pool)} frames). Gray cells have no "
            "comparison-grade candidate; split cells are exact ties."),
    )


def fig_workload_health(rows, machine, mix, pool, flow, util, out):
    crosses = axis_crosses(rows, machine, mix, pool, flow, util)
    threads = axis_threads(rows, machine, mix, pool, flow, util)
    wrappers = cross_wrappers(rows, machine, mix, pool, flow, util)
    if not crosses or not threads or not wrappers:
        print(f"skip {out} - no data")
        return
    x = [float(c) for c in crosses]
    metrics = [
        ("valid reps", None, "status", 100.0),
        ("successful operations", "operation_success_pct", "threshold",
         MIN_OPERATION_SUCCESS_PCT),
        ("achieved mean fill", "mean_fill_pct", "fill", util),
        ("huge allocation success", "hp_success_pct", None, None),
        ("achieved cross-region", "handoff_actual_pct", "diagonal", None),
    ]
    fig, axes = plt.subplots(len(metrics), len(threads),
                             figsize=(2.85 * len(threads) + 1.0,
                                      2.35 * len(metrics) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, metric, ref_kind, ref) in enumerate(metrics):
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            if ref_kind == "diagonal" and x:
                ax.plot([min(x), max(x)], [min(x), max(x)],
                        color="#aa4444", lw=0.8, ls=":")
            elif ref_kind == "fill":
                ax.axhspan(ref - MAX_TARGET_FILL_ERROR_PP,
                           ref + MAX_TARGET_FILL_ERROR_PP,
                           color="#2ca02c", alpha=0.10, lw=0)
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            elif ref_kind in ("status", "threshold") and ref is not None:
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            for wrapper in wrappers:
                ys = []
                for cross in crosses:
                    cell_pin = dict(alloc="summary", wrapper=wrapper,
                                    **cross_pin(machine, mix, pool, flow, util,
                                                cross, thread, "base alloc"))
                    y = (status_valid_pct(rows, **cell_pin) if metric is None
                         else cellval(rows, metric, quality="status",
                                      **cell_pin))
                    ys.append(y)
                ax.plot(x, ys, marker="o", ms=3.0,
                        color=candidate_color(wrapper),
                        ls=candidate_line(wrapper),
                        label=candidate_label(wrapper))
            ax.set_ylim(-2, 103)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("requested cross-region frees (%)")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles, fontsize=5.2, frameon=False, ncol=2)
    fig.suptitle(
        f"Workload health vs cross-region flow ({machine}, mix={mix}, "
        f"flow={flow}, pool={int(pool)} frames). Dotted = requested handoff "
        "or threshold; green band = achieved-fill tolerance.",
        fontsize=10,
    )
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/regioned_crossflow"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2
                  else "figures/regioned_crossflow")
    prepare_output_dir(outdir)
    out = {
        "cross_sensitivity": outdir / "cross_sensitivity",
        "winner_map": outdir / "winner_map",
        "workload_health": outdir / "workload_health",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load(src)
    if not rows:
        sys.exit(f"no rows found in {src}")
    machines = distinct(rows, "machine")
    for machine in machines:
        for mix, pool, flow, util in cross_points(rows, machine):
            tag = tag_for_cross(rows, machines, machine, mix, pool, flow, util)
            fig_cross_sensitivity(rows, machine, mix, pool, flow, util,
                                  out["cross_sensitivity"] / tag)
            fig_winner_map(rows, machine, mix, pool, flow, util,
                           out["winner_map"] / tag)
            fig_workload_health(rows, machine, mix, pool, flow, util,
                                out["workload_health"] / tag)


if __name__ == "__main__":
    main()
