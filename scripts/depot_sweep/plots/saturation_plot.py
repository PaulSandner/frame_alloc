#!/usr/bin/env python3
"""Render the depot_sat figures (capacity-saturation sensitivity).

depot_sat sweeps `util_peak_pct` (90/95/97/99 — approaching total capacity)
x pool_frames x threads, at shipping cap/dcap. A quick grade-distribution
check (`graded_cell` over pool x util x thread for depot-lazy) shows that by
util_peak_pct=97-99% most cells grade `saturated` (operation success has
collapsed), so a relative speed-up-vs-bare framing — the lens every other
sweep in this directory uses — comes out mostly hatched/blank here. The
question this sweep exists to answer is instead: at what target fill does
each tier's success rate fall off, and does a caching tier (frames parked in
a magazine/depot are unavailable to satisfy new allocations) hit that cliff
at a *lower* fill than bare. So tier is treated as an absolute-comparison
axis throughout, and `util_peak_pct` — the actual swept knob — gets the
x-axis in the headline figure instead of threads.

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column, derived from the file stem). Reuses the depot_sweep
loader/helpers. Pure matplotlib + numpy + stdlib csv (no pandas):
`pip install matplotlib`.

    python3 scripts/depot_sweep/plots/saturation_plot.py benches/data/depot_sat/ figures/depot_sat/

Figures: capacity_health_<machine>, capacity_absolute_throughput,
        fail_latency_<machine>, capacity_cliff, tuning/flush_comparison
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Shared loader/helpers from the depot_sweep plotting helper.
from common import (CAP, DCAP, FULL_COLOR, MIN_OPERATION_SUCCESS_PCT,
                    TIER_COLOR, cat_axis, cellval, cycle_styles, distinct,
                    finish, grade_proxies, graded_cell, load,
                    machine_threads, mark_excluded_cell, matching_rows,
                    plot_graded, prepare_output_dir)


def cell_fraction(rows, predicate, **eq):
    """Percent of a cell's runs (any status, so prefill failures count) that
    satisfy `predicate` — the "valid reps" diagnostic. Local to this sweep;
    depot_sweep's plotter dropped it when its figures moved to graded cells."""
    matched, _ = matching_rows(rows, quality="all", **eq)
    return (100.0 * sum(bool(predicate(r)) for r in matched) / len(matched)
            if matched else nan)

# Representative near-saturation fill for the flush comparison (shipping
# cap/dcap come from `common`; util_peak_pct is the swept axis here).
UTIL_HIGH = "95"
# Fill pinned for the failure-latency figure: allocation failures are only
# sampled meaningfully once the pool is nearly full — at 95% the base/multi
# "* fail" classes barely fire, so use the highest swept fill.
UTIL_FAIL = "99"
FAIL_CLASSES = ("base alloc fail", "multi alloc fail", "huge alloc fail")
# Representative thread count for `workload_health`.
THREAD_REP = 4.0

TIERS = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
         ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}"),
         ("depot-full", f"depot-full-c{CAP}-d{DCAP}")]
TIER_COLOR_EXT = {**TIER_COLOR, "depot-full": FULL_COLOR}


def fig_capacity_health(rows, out, machine):
    """Capacity diagnostics over every pool x target-fill x thread cell, cols
    = tier (not backend — there's only one backend here, but four tiers,
    which is the axis this figure needs to answer "does caching change the
    achievable ceiling"). Retains saturated status-ok cells so the failure
    cliff stays visible."""
    threads = machine_threads(rows, machine)
    pools = distinct(rows, "pool_frames")
    utils = distinct(rows, "util_peak_pct")
    combos = [(pool, fill) for pool in pools for fill in utils]
    ylabels = [f"p{int(p)}·f{f}%" for p, f in combos]
    metrics = [
        ("valid reps", None),
        ("successful ops", "operation_success_pct"),
        ("huge alloc success", "huge_success_pct"),
        ("achieved mean fill", "mean_fill_pct"),
    ]
    fig, axes = plt.subplots(len(metrics), len(TIERS),
                             figsize=(4.4 * len(TIERS), 5.2 * len(metrics)),
                             squeeze=False)
    for ri, (label, metric) in enumerate(metrics):
        for ci, (tlabel, wrapper) in enumerate(TIERS):
            ax = axes[ri][ci]
            g = np.full((len(combos), len(threads)), nan)
            for yi, (pool, fill) in enumerate(combos):
                for ti, thread in enumerate(threads):
                    pin = {"wrapper": wrapper, "pool_frames": pool,
                           "threads": thread, "util_peak_pct": str(fill),
                           "machine": machine, "class": "base alloc"}
                    if metric is None:
                        g[yi][ti] = cell_fraction(
                            rows, lambda r: r.get("_status_ok", True), **pin)
                    else:
                        g[yi][ti] = cellval(rows, metric, quality="status", **pin)
            im = ax.imshow(g, cmap="RdYlGn", vmin=0, vmax=100,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=7)
            if ri == 0:
                ax.set_title(tlabel, fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)\npool · target fill", fontsize=8)
            for yi, (pool, fill) in enumerate(combos):
                for ti, thread in enumerate(threads):
                    value = g[yi][ti]
                    if value == value:
                        ax.text(ti, yi, f"{value:.0f}", ha="center", va="center",
                                fontsize=6, color="white" if value < 30 else "black")
                    elif metric is not None:
                        # nan here (unlike the "valid reps" row, which shows a
                        # real 0 in this case) means zero status-ok reps to
                        # average — distinguish "measured, but every rep hit
                        # e.g. prefill-failed" from a cell that was simply
                        # never run (left blank).
                        pin = {"wrapper": wrapper, "pool_frames": pool,
                               "threads": thread, "util_peak_pct": str(fill),
                               "machine": machine, "class": "base alloc"}
                        matched, _ = matching_rows(rows, quality="all", **pin)
                        if matched:
                            # Keep the number visible like plot.py's excluded
                            # heatmap cells: the all-reps empirical median (incl.
                            # prefill-failed reps) sits in the centre, the ×
                            # grade symbol in the corner.
                            empirical = cellval(rows, metric, quality="all", **pin)
                            label = (f"{empirical:.0f}" if empirical == empirical
                                     else None)
                            mark_excluded_cell(ax, ti, yi, "saturated", label)
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, label="percent")
    fig.suptitle(f"Capacity-saturation health ({machine}, cap={CAP}, "
                 f"dcap={DCAP}, directional, kernel, handoff=50%); these "
                 "diagnostics include saturated status-ok cells; × hatch = "
                 "measured but zero status-ok repetitions (e.g. prefill "
                 "failed every rep), number is the all-reps empirical value; "
                 "blank = cell never run", fontsize=11)
    finish(fig, out)


def fig_fail_latency(rows, out, machine):
    """Failure-path p99 latency — the cost of a *rejected* allocation — vs
    threads, one line per tier, faceted by pool, one row per size class.
    Mirrors plot.py's `alloc_comparison` (`fig_class_comparison`): log y and
    graded points (solid healthy, dashed low-confidence, x saturated, floor
    triangle when the metric is unavailable). Pinned at the highest swept fill
    (`UTIL_FAIL`%), where the pool is full enough that allocations actually
    fail and the "* fail" classes are sampled."""
    pools = distinct(rows, "pool_frames")
    threads = machine_threads(rows, machine)
    fig, axes = plt.subplots(len(FAIL_CLASSES), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(FAIL_CLASSES)),
                             squeeze=False, sharex=True)
    for ri, cls in enumerate(FAIL_CLASSES):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_data = False
            base = {"class": cls, "flow": "directional", "mix": "kernel",
                    "handoff_pct": 50.0, "util_peak_pct": UTIL_FAIL,
                    "pool_frames": pool, "machine": machine}
            for tlabel, wrapper in TIERS:
                cells = [graded_cell(rows, "p99_ns", wrapper=wrapper,
                                     threads=t, **base) for t in threads]
                had_data |= any(c[1] == c[1] for c in cells)
                plot_graded(ax, range(len(threads)), cells,
                            TIER_COLOR_EXT[tlabel], label=tlabel,
                            show_spread=True)
            if had_data:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(FAIL_CLASSES) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{cls}\np99 (ns)")
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Allocation-failure latency ({machine}): rejected-call p99 "
                 f"vs threads, by pool and size class (log y; solid healthy, "
                 f"dashed low-confidence, x saturated; cap={CAP}, dcap={DCAP}, "
                 f"directional, kernel, handoff=50%, fill={UTIL_FAIL}%)",
                 fontsize=11)
    finish(fig, out)


def fig_capacity_absolute_throughput(rows, out, machine):
    """Absolute successful throughput near saturation, rows = target fill,
    cols = pool, lines = every tier. All four tiers absolute (not a
    bare/wrapper pair): a tiny denominator at 99% fill would otherwise turn a
    real throughput collapse into a misleading relative speed-up. Points are
    graded like the depot_sweep comparisons (`plot.py`'s alloc_comparison):
    solid healthy, dashed low-confidence, x saturated, floor triangle when the
    metric is unavailable — so fill-not-reached / undersampled cells stay
    visible instead of dropping out as line gaps."""
    pools = distinct(rows, "pool_frames")
    threads = machine_threads(rows, machine)
    utils = distinct(rows, "util_peak_pct")
    fig, axes = plt.subplots(len(utils), len(pools),
                             figsize=(3.5 * len(pools), 2.8 * len(utils)),
                             squeeze=False, sharex=True)
    for ri, util in enumerate(utils):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            common = {"pool_frames": pool, "util_peak_pct": str(util),
                      "machine": machine, "class": "multi alloc"}
            for tlabel, wrapper in TIERS:
                cells = [graded_cell(rows, "success_mops", wrapper=wrapper,
                                     threads=t, **common) for t in threads]
                plot_graded(ax, range(len(threads)), cells,
                            TIER_COLOR_EXT[tlabel], label=tlabel,
                            show_spread=True)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(utils) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"fill target {util}%\nsuccessful Mops")
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Absolute successful allocator throughput near saturation "
                 f"({machine}); graded (solid healthy, dashed low-confidence, "
                 "x saturated)—interpret with capacity_health", fontsize=11)
    finish(fig, out)


def fig_capacity_cliff(rows, machines, style, out):
    """The headline figure: operation-success-pct vs util_peak_pct (the
    actual swept knob) on the x-axis, rows = pool, cols = threads, lines =
    tier. Shows directly whether a caching tier's success rate falls off the
    cliff at a lower target fill than bare — the central question a
    capacity-saturation study exists to answer."""
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    utils = distinct(rows, "util_peak_pct")
    util_x = [float(u) for u in utils]
    fig, axes = plt.subplots(len(pools), len(threads),
                             figsize=(2.6 * len(threads), 2.6 * len(pools)),
                             squeeze=False, sharex=True, sharey=True)
    for ri, pool in enumerate(pools):
        for ci, t in enumerate(threads):
            ax = axes[ri][ci]
            for m in machines:
                common = {"pool_frames": pool, "threads": t, "machine": m,
                          "class": "base alloc"}
                for tlabel, wrapper in TIERS:
                    ys = [cellval(rows, "operation_success_pct",
                                 quality="status", wrapper=wrapper,
                                 util_peak_pct=u, **common) for u in utils]
                    lbl = tlabel + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(util_x, ys, marker="o", ms=3,
                            color=TIER_COLOR_EXT[tlabel], ls=style[m],
                            label=lbl)
            ax.axhline(MIN_OPERATION_SUCCESS_PCT, color="#aa4444", lw=0.8,
                      ls=":")
            ax.set_ylim(-2, 103)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"threads: {int(t)}", fontsize=9)
            if ri == len(pools) - 1:
                ax.set_xlabel("target fill (%)")
            if ci == 0:
                ax.set_ylabel(f"pool: {int(pool)}\nsuccessful ops (%)",
                              fontsize=8)
    axes[0][0].legend(fontsize=6, frameon=False)
    fig.suptitle("Capacity cliff: operation success vs target fill, by pool "
                 f"and threads (cap={CAP}, dcap={DCAP}, directional, kernel, "
                 "handoff=50%); dotted = success threshold", fontsize=11)
    finish(fig, out)


def fig_workload_health(rows, machines, style, out):
    """Harness-validation battery vs the swept target fill (analogous to
    `plot.py`'s own `workload_health` and `crosscpu_plot.py`'s
    `fig_workload_health`, with `util_peak_pct` on the x-axis since that's
    the knob this sweep varies). Pinned at a representative thread count
    (`THREAD_REP`, present on every machine) — per-thread detail already
    lives in `capacity_health`/`capacity_cliff`; this one is about *why* a
    cell disappears there: valid reps collapsing to zero (every rep hit
    e.g. prefill-failed) is a harsher failure mode than operation success
    merely dropping, and shows up here before it does there."""
    pools = distinct(rows, "pool_frames")
    util_strs = distinct(rows, "util_peak_pct")
    util_x = [float(u) for u in util_strs]
    metrics = [
        ("valid reps", None, None),
        ("successful operations", "operation_success_pct",
         MIN_OPERATION_SUCCESS_PCT),
        ("achieved mean fill", "mean_fill_pct", "diag"),
    ]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.4 * len(pools), 2.6 * len(metrics)),
                             squeeze=False)
    for ri, (label, metric, ref) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            if ref == "diag":
                ax.plot([util_x[0], util_x[-1]], [util_x[0], util_x[-1]],
                        ls=":", color="#aa4444", lw=1)
            elif ref is not None:
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            for m in machines:
                for tlabel, wrapper in TIERS:
                    common = {"wrapper": wrapper, "pool_frames": pool,
                              "threads": THREAD_REP, "machine": m,
                              "class": "base alloc"}
                    if metric is None:
                        ys = [cell_fraction(rows,
                                            lambda r: r.get("_status_ok", True),
                                            util_peak_pct=u, **common)
                             for u in util_strs]
                    else:
                        ys = [cellval(rows, metric, quality="status",
                                     util_peak_pct=u, **common)
                             for u in util_strs]
                    lbl = tlabel + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(util_x, ys, marker="o", ms=3,
                            color=TIER_COLOR_EXT[tlabel], ls=style[m],
                            label=lbl)
            ax.set_ylim(-2, 103)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("target fill (%)")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)", fontsize=9)
    axes[0][0].legend(fontsize=6, frameon=False)
    fig.suptitle(f"Workload health vs target fill (threads={int(THREAD_REP)}, "
                 f"cap={CAP}, dcap={DCAP}, directional, kernel, handoff=50%); "
                 "dotted = success threshold (middle row) / y=x diagonal "
                 "(bottom row)", fontsize=10)
    finish(fig, out)


def fig_flush_comparison(rows, machines, style, out):
    """Depot flush policy at the shipping cap/dcap: LazyFlush vs FullFlush,
    pinned at a representative near-saturation fill. Mirrors depot_sweep's
    own `fig_flush_comparison` (throughput / huge worst-case tail /
    flush_per_huge)."""
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    policies = [("depot-lazy", "lazy", TIER_COLOR["depot-lazy"]),
                ("depot-full", "full", FULL_COLOR)]
    metrics = [("throughput", "success_mops", "base alloc", "million ops/s", False),
               ("huge p99", "p99_ns", "huge alloc", "p99 (ns)", True),
               ("huge worst-case", "max_ns", "huge alloc", "max (ns)", True),
               ("cached frames reclaimed / huge", "flush_per_huge", "base alloc", "frames", False)]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (label, metric, cls, unit, is_log) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_data = False
            for m in machines:
                for plabel, flush, color in policies:
                    wrapper = f"depot-{flush}-c{CAP}-d{DCAP}"
                    cells = [graded_cell(rows, metric, wrapper=wrapper,
                                         threads=t, **{"class": cls},
                                         flow="directional", mix="kernel",
                                         handoff_pct=50.0,
                                         util_peak_pct=UTIL_HIGH,
                                         pool_frames=pool, machine=m)
                            for t in threads]
                    had_data |= any(c[1] == c[1] for c in cells)
                    lbl = plabel + (f" · {m}" if len(machines) > 1 else "")
                    plot_graded(ax, range(len(threads)), cells, color,
                                ls=style[m], label=lbl, show_spread=True)
            if is_log and had_data:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}")
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Depot flush policy — lazy vs full (c{CAP}-d{DCAP}, "
                 f"directional, kernel, handoff=50%, fill~{UTIL_HIGH}%): "
                 "higher throughput and lower huge worst-case tail are "
                 "better", fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_sat"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_sat")
    prepare_output_dir(outdir)
    (outdir / "tuning").mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = cycle_styles(machines)

    for m in machines:
        sfx = "" if len(machines) == 1 else f"_{m}"
        fig_capacity_health(rows, outdir / f"capacity_health{sfx}", m)
        fig_capacity_absolute_throughput(
            rows, outdir / f"capacity_absolute_throughput{sfx}", m)
        fig_fail_latency(rows, outdir / f"fail_latency{sfx}", m)
    fig_capacity_cliff(rows, machines, style, outdir / "capacity_cliff")
    fig_flush_comparison(rows, machines, style,
                         outdir / "tuning" / "flush_comparison")


if __name__ == "__main__":
    main()
