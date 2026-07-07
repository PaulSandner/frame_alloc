#!/usr/bin/env python3
"""Render churn-resilience figures for selection_sweep.

The dynamics sweep drives occupancy as a triangle wave, floor -> peak -> floor,
`util_cycles` times across a run (`util_cycles == 0` is the steady control that
holds `util_peak`). Each cycle count is captured in its own file
(`<machine>.c<N>.csv`), so churn intensity is the primary swept axis and lives
in the filename rather than a column; this plotter re-attaches it as
`util_cycles`. With pool, mix, cross_cpu, and util_peak fixed, the operating
grid collapses to churn (cycles) x contention (threads).

    python3 scripts/selection_sweep/plots/dynamics_plot.py \
        benches/data/selection_dynamics/ figures/selection_dynamics/

Grading note: under churn the mean fill is meant to sit well below `util_peak`
(a floor->peak->floor sweep averages toward the midpoint), so - unlike the
fixed-fill sweeps - fill drift is not a saturation signal here. This plotter
uses a dedicated grader that keeps operation success as the only capacity gate
and never disqualifies a cell for running below peak.

Figures:
  churn_resilience/<mix>[_cX_uY]_<machine>
      Absolute latency/throughput vs churn cycles, per thread count.
  winner_map/<mix>[_cX_uY]_<machine>
      Best candidate for each churn x thread cell across the headline metrics.
  workload_health/<mix>[_cX_uY]_<machine>
      Valid reps, operation success, achieved fill, huge success, and achieved
      cross-CPU vs churn cycles.
  side_effects/<mix>[_cX_uY]_<machine>
      Footprint and fragmentation growth under churn.
"""
import re
import sys
from math import nan
from pathlib import Path

import common
from common import (
    INDEX_FIELDS, MAX_COMPARISON_FILL_DELTA_PP, MIN_HEALTHY_REP_FRACTION,
    MIN_METRIC_REPS, MIN_OPERATION_SUCCESS_PCT, PERCENTILE_MIN_SAMPLES,
    PERF_METRICS, SIDE_METRICS, candidates, candidate_color, candidate_label,
    candidate_line, distinct, draw_candidate_split_cell, finish, fmt_num,
    grade_proxies, instant_floor_ns, metric_has_data, op_rows, op_threads,
    operating_points, plot_graded, prepare_output_dir, tag_for, text_color_for,
    winner_value_label,
)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from plot_util import Grader

# Churn runs deliberately oscillate below `util_peak`, so the fixed-fill grader
# would flag every cell saturated on fill drift. This grader adds churn to the
# cell index and keeps operation success as the only capacity gate.
GRADER = Grader(
    index_fields=INDEX_FIELDS + ("util_cycles",),
    status_field="_status_ok",
    performance_field="_performance_ok",
    rep_field="rep",
    min_metric_reps=MIN_METRIC_REPS,
    min_healthy_rep_fraction=MIN_HEALTHY_REP_FRACTION,
    sample_floor_field="samples",
    sample_floors=PERCENTILE_MIN_SAMPLES,
    comparability_field="mean_fill_pct",
    comparability_tolerance=MAX_COMPARISON_FILL_DELTA_PP,
    saturation_when_any=(
        ("operation_success_pct", "below", MIN_OPERATION_SUCCESS_PCT),
    ),
)
matching_rows = GRADER.matching_rows
cellval = GRADER.cellval
graded_cell = GRADER.graded_cell

CYCLE_RE = re.compile(r"\.c(\d+)$")


def load_dynamics(src):
    """Load per-cycle CSVs, tag each row with its churn count, and re-grade.

    Reuses `common.load` for the per-row derivations, then overrides the
    performance flag so a cell is only excluded for real progress failures, not
    for the intentional sub-peak fill of a churn schedule.
    """
    src = Path(src)
    files = sorted(src.glob("*.csv")) if src.is_dir() else [src]
    if not files:
        sys.exit(f"no CSV found at {src}")
    rows = []
    for fp in files:
        match = CYCLE_RE.search(fp.stem)
        if match is None:
            print(f"skip {fp.name} - no .c<N> churn tag in name")
            continue
        cycles = float(match.group(1))
        machine_stem = fp.stem[: match.start()]
        floor = common.load_instant_floor_ns(src / f"{machine_stem}.meta.json")
        for r in common.load(fp):
            # common.load defaults machine to the file stem when the CSV omits
            # the column; strip the .c<N> churn tag so all cycles share one
            # machine and churn becomes an in-figure axis.
            if not r.get("machine") or r["machine"] == fp.stem:
                r["machine"] = machine_stem
            r["util_cycles"] = cycles
            if floor is not None:
                r["_instant_floor_ns"] = floor
            osp = r.get("operation_success_pct")
            progress_ok = osp is None or osp >= MIN_OPERATION_SUCCESS_PCT
            if str(r.get("class", "")).endswith(" fail"):
                r["_performance_ok"] = r["_status_ok"]
            else:
                r["_performance_ok"] = r["_status_ok"] and progress_ok
            rows.append(r)
    return rows


def op_cycles(rows, machine, mix, cross, util):
    return distinct(op_rows(rows, machine, mix, cross, util), "util_cycles")


def dyn_pin(machine, mix, cross, util, cyc, thread=None, cls=None):
    pin = dict(machine=machine, mix=mix, cross_cpu=cross, util_peak_pct=util,
               util_cycles=cyc)
    if thread is not None:
        pin["threads"] = thread
    if cls is not None:
        pin["class"] = cls
    return pin


def winner_candidates(rows, cs, metric, cls, higher_better, pin):
    scored = []
    for cand in cs:
        alloc, wrapper = cand
        value = cellval(rows, metric, alloc=alloc, wrapper=wrapper,
                        **pin, **{"class": cls})
        if value == value:
            scored.append((value, cand))
    if not scored:
        return [], nan
    best_val = (max(v for v, _ in scored) if higher_better
                else min(v for v, _ in scored))
    return [cand for value, cand in scored if value == best_val], best_val


def status_valid_pct(rows, **pin):
    matched, _ = matching_rows(rows, quality="all", **pin)
    if not matched:
        return nan
    return 100.0 * sum(bool(r.get("_status_ok")) for r in matched) / len(matched)


def fig_churn_resilience(rows, machine, mix, cross, util, out):
    """Headline: absolute performance over the churn axis, per thread count."""
    cycles = op_cycles(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs = candidates(rows, machine, mix, cross, util)
    if not cycles or not threads or not cs:
        print(f"skip {out} - no data")
        return

    xs = range(len(cycles))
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
                                **dyn_pin(machine, mix, cross, util, cyc,
                                          thread, cls))
                    for cyc in cycles
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, xs, cells, candidate_color(cand),
                            ls=candidate_line(cand),
                            label=candidate_label(cand), show_spread=True)
            if logy and had_positive:
                ax.set_yscale("log")
            cat_cycle_axis(ax, cycles)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(PERF_METRICS) - 1:
                ax.set_xlabel("fill/drain cycles")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.5,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Churn resilience ({machine}, mix={mix}, cross={fmt_num(cross)}%, "
        f"peak fill={fmt_num(util)}%). x=0 is the steady control; higher cycle "
        "counts fill and drain faster. Solid = comparison-grade; dashed/open = "
        "low-confidence; x = saturated; triangle = measured but unavailable "
        "metric.",
        fontsize=10,
    )
    finish(fig, out)


def fig_winner_map(rows, machine, mix, cross, util, out):
    """Best candidate for each churn x thread cell, per headline metric."""
    cycles = op_cycles(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs = candidates(rows, machine, mix, cross, util)
    if not cycles or not threads or not cs:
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
        grid = np.full((len(cycles), len(threads)), nan)
        winners = [[[] for _ in threads] for _ in cycles]
        values = [[nan for _ in threads] for _ in cycles]
        for yi, cyc in enumerate(cycles):
            for xi, thread in enumerate(threads):
                pin = dyn_pin(machine, mix, cross, util, cyc, thread)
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
        ax.set_yticks(range(len(cycles)))
        ax.set_yticklabels([int(c) for c in cycles])
        ax.set_ylabel(f"{label}\nfill/drain cycles", fontsize=8)
        if ri == len(PERF_METRICS) - 1:
            ax.set_xlabel("threads")
        for yi in range(len(cycles)):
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
        f"Winner map under churn ({machine}, mix={mix}, "
        f"cross={fmt_num(cross)}%, peak fill={fmt_num(util)}%). Gray cells have "
        "no comparison-grade candidate; split cells are exact ties; floor = "
        "latency at or below 2x the measured timer floor.",
        fontsize=10,
    )
    finish(fig, out)


def fig_workload_health(rows, machine, mix, cross, util, out):
    """Harness diagnostics over the churn axis, per thread count."""
    cycles = op_cycles(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs = candidates(rows, machine, mix, cross, util)
    if not cycles or not threads or not cs:
        print(f"skip {out} - no data")
        return

    xs = range(len(cycles))
    metrics = [
        ("valid reps", None, 100.0),
        ("successful operations", "operation_success_pct",
         MIN_OPERATION_SUCCESS_PCT),
        ("achieved mean fill", "mean_fill_pct", None),
        ("huge allocation success", "hp_success_pct", None),
        ("achieved cross-CPU", "handoff_actual_pct", cross),
    ]
    fig, axes = plt.subplots(len(metrics), len(threads),
                             figsize=(2.75 * len(threads) + 1.0,
                                      2.35 * len(metrics) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, metric, ref) in enumerate(metrics):
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            if ref is not None:
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            for cand in cs:
                alloc, wrapper = cand
                ys = []
                for cyc in cycles:
                    pin = dyn_pin(machine, mix, cross, util, cyc, thread,
                                  "base alloc")
                    y = (status_valid_pct(rows, **pin) if metric is None
                         else cellval(rows, metric, quality="all", **pin))
                    ys.append(y)
                ax.plot(xs, ys, marker="o", ms=3.0,
                        color=candidate_color(cand),
                        ls=candidate_line(cand),
                        label=candidate_label(cand))
            ax.set_ylim(-2, 103)
            cat_cycle_axis(ax, cycles)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("fill/drain cycles")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles, fontsize=5.4, frameon=False, ncol=2)
    fig.suptitle(
        f"Workload health under churn ({machine}, mix={mix}, "
        f"cross={fmt_num(cross)}%, peak fill={fmt_num(util)}%). Dotted = target "
        "or threshold; achieved mean fill is expected to fall as churn rises "
        "(a floor->peak->floor sweep averages below peak).",
        fontsize=10,
    )
    finish(fig, out)


def fig_side_effects(rows, machine, mix, cross, util, out):
    """Footprint and fragmentation growth under churn, per thread count."""
    cycles = op_cycles(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs_all = candidates(rows, machine, mix, cross, util)
    if not cycles or not threads or not cs_all:
        print(f"skip {out} - no data")
        return

    xs = range(len(cycles))
    fig, axes = plt.subplots(len(SIDE_METRICS), len(threads),
                             figsize=(2.75 * len(threads) + 1.0,
                                      2.35 * len(SIDE_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, metric, unit, logy) in enumerate(SIDE_METRICS):
        cs = [c for c in cs_all
              if metric_has_data(rows, metric, c, machine, mix, cross, util)]
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            had_positive = False
            for cand in cs:
                alloc, wrapper = cand
                cells = [
                    graded_cell(rows, metric, alloc=alloc, wrapper=wrapper,
                                **dyn_pin(machine, mix, cross, util, cyc,
                                          thread, "base alloc"))
                    for cyc in cycles
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                plot_graded(ax, xs, cells, candidate_color(cand),
                            ls=candidate_line(cand),
                            label=candidate_label(cand), show_spread=True)
            if logy and had_positive:
                ax.set_yscale("log")
            cat_cycle_axis(ax, cycles)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=9)
            if ri == len(SIDE_METRICS) - 1:
                ax.set_xlabel("fill/drain cycles")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.5,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Footprint and fragmentation under churn ({machine}, mix={mix}, "
        f"cross={fmt_num(cross)}%, peak fill={fmt_num(util)}%). Candidates "
        "without snapshot support are omitted.",
        fontsize=10,
    )
    finish(fig, out)


def cat_cycle_axis(ax, cycles):
    ax.set_xticks(range(len(cycles)))
    ax.set_xticklabels([int(c) for c in cycles])
    ax.set_xlim(-0.25, len(cycles) - 0.75)
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/selection_dynamics"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2
                  else "figures/selection_dynamics")
    prepare_output_dir(outdir)
    out = {
        "churn_resilience": outdir / "churn_resilience",
        "winner_map": outdir / "winner_map",
        "workload_health": outdir / "workload_health",
        "side_effects": outdir / "side_effects",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load_dynamics(src)
    if not rows:
        sys.exit(f"no rows found in {src}")
    machines = distinct(rows, "machine")
    for machine in machines:
        for mix, cross, util in operating_points(rows, machine):
            tag = tag_for(rows, machines, machine, mix, cross, util)
            fig_churn_resilience(rows, machine, mix, cross, util,
                                 out["churn_resilience"] / tag)
            fig_winner_map(rows, machine, mix, cross, util,
                           out["winner_map"] / tag)
            fig_workload_health(rows, machine, mix, cross, util,
                                out["workload_health"] / tag)
            fig_side_effects(rows, machine, mix, cross, util,
                             out["side_effects"] / tag)


if __name__ == "__main__":
    main()
