#!/usr/bin/env python3
"""Render the depot_sweep figures.

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column, derived from the file stem). Every comparison is rendered once
per machine (suffixed `_<machine>` when more than one is present), so absolute
scales stay honest instead of squashing a slower machine against a faster one.
Pure matplotlib + numpy + stdlib csv (no pandas): `pip install matplotlib`.

    python3 scripts/depot_sweep/plots/plot.py benches/data/depot_sweep/ figures/depot_sweep/

Shared loading/grading/rendering come from `common`; this file holds only the
depot_sweep headline figures.

Figures (each `_<mix>` and `_<machine>` when >1 machine):
        performance/{alloc,free}_comparison,
        performance/{alloc,free}_tail (p99 line with p50..p999 band),
        performance/throughput_comparison, workload_health/workload_health,
        footprint/footprint, scaling/{speedup,throughput}_heatmap,
        tuning/{depot_cap,mag_cap,dcap}_sensitivity, tuning/flush_comparison,
        tuning/knee (per-knob throughput knees across flow variants),
        tuning/pareto (throughput vs footprint, faceted by pool)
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

from common import (CAP, DCAP, FULL_COLOR, MAX_TARGET_FILL_ERROR_PP,
                    MIN_HEALTHY_REP_FRACTION, MIN_OPERATION_SUCCESS_PCT,
                    TIER_COLOR, cat_axis, cellval, distinct, finish, geomean,
                    grade_proxies, graded_cell, graded_relative_cell, heat_cmap,
                    load, mark_relative_excluded_cell, perf_eligible,
                    plot_graded, prepare_output_dir, relative_cell)

THROUGHPUT_NAME = "successful operations"

FLOW = "directional"
HANDOFF = 50.0
CAP_VALS = ["64", "128", "256", "512"]
DCAP_VALS = ["256", "512", "1024", "2048"]

FLOW_VARIANTS = [("directional", HANDOFF), ("symmetric", 20.0), ("symmetric", 50.0), ("symmetric", 0.0)]


def rows_for(rows, machine, mix):
    return [r for r in rows if r.get("machine") == machine and r.get("mix") == mix]


def mixes(rows):
    return distinct(rows, "mix", order=("kernel", "huge"))


def mix_threads(rows, machine, mix):
    return distinct(rows_for(rows, machine, mix), "threads")


def mix_pools(rows, machine, mix):
    return distinct(rows_for(rows, machine, mix), "pool_frames")


def flow_variants(rows, machine, mix):
    """The FLOW_VARIANTS actually present in the data (handoff 0% only exists as
    symmetric, so a sweep that lacks it drops gracefully)."""
    present = {(r.get("flow"), r.get("handoff_pct"))
               for r in rows_for(rows, machine, mix)}
    return [(f, h) for f, h in FLOW_VARIANTS if (f, h) in present]


def fig_class_comparison(rows, machine, mix, out, classes, op,
                         metric="p99_ns", metric_label="p99", tail=False):
    """`metric` vs threads, one line per tier, faceted by pool, one row per size
    class.

    Log y: the tail spans the ~40 ns instrument floor to the multi-microsecond
    stalls `bare` hits under contention, so on a linear axis bare's blow-up
    flattens the cache tiers onto the floor and the mag-vs-depot difference
    vanishes. `p99` reads the headline tail. With `tail=True`, the p99 line gets
    the same p50..p999 shaded band used by selection_sweep's tail plots: p50
    shows the cache-hit floor, p999 exposes rare refill/flush stalls, and
    undersampled bands simply drop out where the grader cannot support them."""
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    fig, axes = plt.subplots(len(classes), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(classes)),
                             squeeze=False, sharex=True)
    for ri, cls in enumerate(classes):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_data = False
            base = {"class": cls, "flow": FLOW, "mix": mix,
                    "handoff_pct": HANDOFF, "pool_frames": pool, "machine": machine}
            for label, wrapper in tiers:
                eq = dict(wrapper=wrapper, **base)
                cells = [graded_cell(rows, metric, wrapper=wrapper,
                                     threads=t, **base) for t in threads]
                had_data |= any(c[1] == c[1] for c in cells)
                if tail:
                    lo = [graded_cell(rows, "p50_ns", threads=t, **eq)[1]
                          for t in threads]
                    hi = [graded_cell(rows, "p999_ns", threads=t, **eq)[1]
                          for t in threads]
                    ax.fill_between(list(range(len(threads))), lo, hi,
                                    color=TIER_COLOR[label], alpha=0.13,
                                    lw=0, zorder=1)
                plot_graded(ax, range(len(threads)), cells, TIER_COLOR[label],
                            label=label, show_spread=not tail)
            if had_data:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(classes) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{cls}\n{metric_label} (ns)")
    handles, _ = axes[0][0].get_legend_handles_labels()
    extra = (
        [plt.Rectangle((0, 0), 1, 1, facecolor="#888", alpha=0.3,
                       edgecolor="none", label="p50-p999 spread")]
        if tail else grade_proxies()
    )
    axes[0][0].legend(handles=handles + extra, fontsize=7, frameon=False)
    legend_note = (
        "line = p99; shaded band = p50 (typical) to p999 (deep tail)"
        if tail else
        "solid = healthy, dashed = low-confidence, x = saturated"
    )
    fig.suptitle(f"Tier comparison ({op}): successful-call {metric_label} latency, "
                 f"pool and size class (log y; {legend_note}; "
                 f"{FLOW}, cap={CAP}, dcap={DCAP}, "
                 f"{mix}, handoff={HANDOFF:g}%, {machine})", fontsize=11)
    finish(fig, out)


def fig_throughput_comparison(rows, machine, mix, out):
    """Successful allocator calls/s vs threads, one line per tier (bare / mag /
    depot-lazy), faceted by pool (cols) and flow variant (rows)."""
    pools = mix_pools(rows, machine, mix)
    variants = flow_variants(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    fig, axes = plt.subplots(len(variants), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(variants)),
                             squeeze=False, sharex=True)
    for ri, (flow, handoff) in enumerate(variants):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            base = {"class": "multi alloc", "flow": flow, "mix": mix,
                    "handoff_pct": handoff, "pool_frames": pool,
                    "machine": machine}
            for label, wrapper in tiers:
                cells = [graded_cell(rows, "success_mops", wrapper=wrapper,
                                     threads=t, **base) for t in threads]
                plot_graded(ax, range(len(threads)), cells,
                            TIER_COLOR[label], label=label, show_spread=True)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(variants) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{flow} {handoff:g}%\n{THROUGHPUT_NAME} (million/s)")
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Tier comparison: {THROUGHPUT_NAME} (solid = healthy; dashed = "
                 "low-confidence; x = saturated), pool and flow variant "
                 f"(cap={CAP}, dcap={DCAP}, {mix}, {machine})", fontsize=11)
    finish(fig, out)

def fig_speedup_heatmap(rows, out, classes, op, machine, mix):
    """% speed-up vs bare on the pool x threads plane. Rows = size class (base,
    where the cache earns its keep; multi, its weakest class; huge), cols =
    cached tier. One figure per machine."""
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    tiers = [("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    base = {"flow": FLOW, "mix": mix, "handoff_pct": HANDOFF, "machine": machine}
    fig, axes = plt.subplots(len(classes), len(tiers),
                             figsize=(4.2 * len(tiers), 3.4 * len(classes)),
                             squeeze=False)
    for ri, cls in enumerate(classes):
        for ci, (label, wrapper) in enumerate(tiers):
            ax = axes[ri][ci]
            g = np.full((len(pools), len(threads)), nan)
            for pi, pool in enumerate(pools):
                for ti, t in enumerate(threads):
                    common = dict(pool_frames=pool, threads=t,
                                  **{"class": cls}, **base)
                    g[pi][ti] = relative_cell(
                        rows, "p99_ns",
                        dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common),
                        higher_better=False,
                    )
            im = ax.imshow(g, cmap=heat_cmap(), vmin=-100, vmax=100,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(pools)))
            ax.set_yticklabels([int(p) for p in pools])
            if ri == len(classes) - 1:
                ax.set_xlabel("threads")
            ax.set_ylabel(f"{cls}\npool (frames)")
            ax.set_title(label, fontsize=9)
            for pi, pool in enumerate(pools):
                for ti, t in enumerate(threads):
                    val = g[pi][ti]
                    if val == val:
                        ax.text(ti, pi, f"{val:+.0f}", ha="center", va="center",
                                fontsize=7,
                                color="white" if abs(val) > 55 else "black")
                    else:
                        common = dict(pool_frames=pool, threads=t,
                                      **{"class": cls}, **base)
                        mark_relative_excluded_cell(
                            ax, ti, pi, rows, "p99_ns",
                            dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common), False)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Speed-up vs bare on the pool x threads plane "
                 f"({op} p99, cap={CAP}, dcap={DCAP}, flow={FLOW}, "
                 f"handoff={HANDOFF:g}%, {mix}, {machine}); healthy cells only, "
                 "excluded hatched (x saturated, ~ low-conf, != incomparable); "
                 "colour clamped to +/-100%", fontsize=11)
    finish(fig, out)


def fig_throughput_heatmap(rows, out, machine, mix):
    """Successful-call throughput speed-up vs bare on the pool x threads plane, rows =
    flow variant (directional / symmetric at the shipping handoff, plus the
    symmetric 0%-handoff baseline), cols = cached tier. One figure per machine."""
    pools = mix_pools(rows, machine, mix)
    variants = flow_variants(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    tiers = [("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    clamp = 150.0
    tp_name = THROUGHPUT_NAME
    fig, axes = plt.subplots(len(variants), len(tiers),
                             figsize=(4.2 * len(tiers), 3.4 * len(variants)),
                             squeeze=False)
    for ri, (flow, handoff) in enumerate(variants):
        base = {"class": "multi alloc", "flow": flow, "mix": mix,
                "handoff_pct": handoff, "machine": machine}
        for ci, (label, wrapper) in enumerate(tiers):
            ax = axes[ri][ci]
            g = np.full((len(pools), len(threads)), nan)
            for pi, pool in enumerate(pools):
                for ti, t in enumerate(threads):
                    common = dict(pool_frames=pool, threads=t, **base)
                    g[pi][ti] = relative_cell(
                        rows, "success_mops",
                        dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common),
                        higher_better=True,
                    )
            im = ax.imshow(g, cmap=heat_cmap(), vmin=-clamp, vmax=clamp,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(pools)))
            ax.set_yticklabels([int(p) for p in pools])
            if ri == len(variants) - 1:
                ax.set_xlabel("threads")
            ax.set_ylabel(f"{flow} {handoff:g}%\npool (frames)")
            if ri == 0:
                ax.set_title(label, fontsize=9)
            for pi, pool in enumerate(pools):
                for ti, t in enumerate(threads):
                    val = g[pi][ti]
                    if val == val:
                        ax.text(ti, pi, f"{val:+.0f}", ha="center", va="center",
                                fontsize=7,
                                color="white" if abs(val) > 80 else "black")
                    else:
                        common = dict(pool_frames=pool, threads=t, **base)
                        mark_relative_excluded_cell(
                            ax, ti, pi, rows, "success_mops",
                            dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common), True)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         label=f"{tp_name} vs bare (%)")
    fig.suptitle(f"{tp_name} vs bare on the pool x threads plane "
                 f"(cap={CAP}, dcap={DCAP}, {mix}, {machine}); healthy cells only, "
                 "excluded hatched (x saturated, ~ low-conf, != incomparable); "
                 f"colour clamped to +/-{clamp:.0f}%",
                 fontsize=11)
    finish(fig, out)


def fig_quality_comparison(rows, machine, mix, out):
    """Why cells are excluded from the performance figures, at the operating point.

    Three rows, one per continuous gate/characterisation quantity: op-success
    (the >= 95% gate), achieved mean fill (the +/- tolerance gate), and achieved
    handoff (workload shape, not a gate). A hollow ring marks every (tier,
    threads) cell that the performance gate drops, so a ~100%-success point that
    still vanishes downstream points the reader to the row that failed it."""
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    util_target = next((float(t) for t in distinct(rows_for(rows, machine, mix),
                                                   "util_peak_pct")), None)
    metrics = [
        ("successful operations", "operation_success_pct", "%",
         MIN_OPERATION_SUCCESS_PCT),
        ("achieved mean fill", "mean_fill_pct", "%", util_target),
        ("achieved handoff", "handoff_actual_pct", "%", HANDOFF),
    ]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.4 * len(pools), 2.5 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (label, metric, unit, ref) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            # Fill row: shade the +/- tolerance acceptance band the performance
            # gate enforces, so a line leaving it visibly explains the drop.
            if metric == "mean_fill_pct" and ref is not None:
                ax.axhspan(ref - MAX_TARGET_FILL_ERROR_PP,
                           ref + MAX_TARGET_FILL_ERROR_PP,
                           color="#2ca02c", alpha=0.10, lw=0)
            common = {"class": "base alloc", "flow": FLOW, "mix": mix,
                      "handoff_pct": HANDOFF, "pool_frames": pool,
                      "machine": machine}
            for tier, wrapper in tiers:
                ys, ex_x, ex_y = [], [], []
                for ti, t in enumerate(threads):
                    pin = dict(wrapper=wrapper, threads=t, **common)
                    y = cellval(rows, metric, quality="status", **pin)
                    ys.append(y)
                    # Same cell is dropped from every performance figure; mark it
                    # on every row so a ~100% success point that is still excluded
                    # points the reader to the failing row.
                    if not perf_eligible(rows, **pin):
                        ex_x.append(ti)
                        ex_y.append(y)
                ax.plot(range(len(threads)), ys, marker="o", ms=4,
                        color=TIER_COLOR[tier], label=wrapper)
                if ex_x:
                    ax.scatter(ex_x, ex_y, facecolors="none",
                               edgecolors=TIER_COLOR[tier], marker="o", s=55,
                               linewidths=1.2, zorder=4)
            if ref is not None:
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            ax.set_ylim(-2, 103)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                yl = f"{label} ({unit})"
                if metric == "handoff_actual_pct":
                    yl += f"\n{FLOW}, target {HANDOFF:g}%"
                ax.set_ylabel(yl)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles, fontsize=7, frameon=False)
    fig.suptitle("Workload health at the operating point "
                 f"({FLOW}, handoff {HANDOFF:g}%, cap={CAP}, dcap={DCAP}, {mix}, "
                 "base alloc). Dotted = row target; green band = fill acceptance "
                 "window; hollow ring = cell excluded from the performance figures "
                 f"(needs >= {MIN_HEALTHY_REP_FRACTION:.0%} of reps with fill "
                 f"+/-{MAX_TARGET_FILL_ERROR_PP:g} pp of target and "
                 f">= {MIN_OPERATION_SUCCESS_PCT:.0f}% ops succeeding). {machine}.",
                 fontsize=9)
    finish(fig, out)


def fig_footprint(rows, machine, mix, out):
    """Cache footprint: base frames the front-end holds out of the pool.

    The counterpart cost to every speed-up figure — a warm cache is fast because
    it keeps frames in magazines/depot instead of the shared pool. Row 1 is the
    absolute frame count (log — it spans single frames to ~10k); row 2 is the
    same as a fraction of the pool, so a fixed depth reads as an expensive hold on
    a small pool and a cheap one on a large pool. Cols = pool, x = threads, one
    line per tier (bare sequesters nothing and is omitted)."""
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    tiers = [("mag", f"mag-c{CAP}", TIER_COLOR["mag"]),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}", TIER_COLOR["depot-lazy"]),
             ("depot-full", f"depot-full-c{CAP}-d{DCAP}", FULL_COLOR)]
    metrics = [("sequestered frames", "seq_frames", "frames", True),
               ("footprint", "seq_frames_pct", "% of pool", False)]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (label, metric, unit, is_log) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_data = False
            for tlabel, wrapper, color in tiers:
                cells = [graded_cell(rows, metric, wrapper=wrapper, threads=t,
                                     **{"class": "base alloc"}, flow=FLOW, mix=mix,
                                     handoff_pct=HANDOFF, pool_frames=pool,
                                     machine=machine) for t in threads]
                had_data |= any(c[1] == c[1] for c in cells)
                plot_graded(ax, range(len(threads)), cells, color,
                            label=tlabel, show_spread=True)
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
    fig.suptitle(f"Cache footprint — base frames sequestered by the front-end "
                 f"(c{CAP}-d{DCAP}, {FLOW}, {mix}, handoff={HANDOFF:g}%, {machine}): "
                 "lower is cheaper", fontsize=11)
    finish(fig, out)


def fig_flush_comparison(rows, machine, mix, out):
    """Depot flush policy at the shipping cap/dcap: LazyFlush vs FullFlush.

    The policy governs the contiguous-flush path. Rows expose the trade it makes:
    whole-run throughput; peak depot occupancy (the mechanism — lazy keeps the
    shared depot near-full, full drains it); the common-path stable tail (base
    p99.9 — flush should not disturb it); the huge worst-case (max, where eager
    compaction is paid — a single-sample extreme, so its rep spread is drawn); and
    `flush_per_huge` (frames drained per huge). p99.9 rides the base class because
    huge allocations are too rare to fill the p99.9 reservoir. Cols = pool. Both
    policies are graded (solid healthy / dashed low-confidence / x saturated)."""
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    policies = [("depot-lazy", "lazy", TIER_COLOR["depot-lazy"]),
                ("depot-full", "full", FULL_COLOR)]
    # (row label, column, size class the metric is read from, unit, log axis).
    metrics = [("throughput", "success_mops", "base alloc", "million ops/s", False),
               ("depot occupancy", "depot_occ_pct", "base alloc", "% of dcap", False),
               ("base p99.9", "p999_ns", "base alloc", "p99.9 (ns)", True),
               ("huge worst-case", "max_ns", "huge alloc", "max (ns)", True),
               ("flush per huge", "flush_per_huge", "base alloc", "frames", False)]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.4 * len(pools), 2.4 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (label, metric, cls, unit, is_log) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_data = False
            for plabel, flush, color in policies:
                wrapper = f"depot-{flush}-c{CAP}-d{DCAP}"
                cells = [graded_cell(rows, metric, wrapper=wrapper, threads=t,
                                     **{"class": cls}, flow=FLOW, mix=mix,
                                     handoff_pct=HANDOFF, pool_frames=pool,
                                     machine=machine) for t in threads]
                had_data |= any(c[1] == c[1] for c in cells)
                plot_graded(ax, range(len(threads)), cells, color,
                            label=plabel, show_spread=True)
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
    fig.suptitle(f"Depot flush policy — lazy vs full (c{CAP}-d{DCAP}, {FLOW}, "
                 f"{mix}, handoff={HANDOFF:g}%, {machine}): higher throughput and "
                 "occupancy, lower huge worst-case tail are better", fontsize=11)
    finish(fig, out)


# Sequential ramp per tier: the knob values are ordered (a bigger cap is "more"),
# so they read as one hue light->dark, keyed to the tier's own hue.
KNOB_RAMP = {"depot-lazy": "Greens", "mag": "Blues"}


def fig_knob_sensitivity(rows, machine, mix, out, vary, values, fixed,
                         tier_pin, tier_label):
    """Tuning view: threads on x, one line per `vary` value, faceted by pool.

    The knob's payoff is contention-dependent -- a larger depot cap only pulls
    ahead once enough threads contend to keep the depot pinned at its ceiling --
    so threads stay on the x-axis. Collapsing to one pinned contention level (as
    an earlier version did at 8 threads) hides exactly that thread dependence."""
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    # Keep only knob values actually present for this tier/machine/mix.
    values = [value for value in values
              if any(r.get(vary) == value and r.get("machine") == machine and
                     r.get("mix") == mix and
                     all(r.get(k) == v for k, v in tier_pin.items())
                     for r in rows)]
    ramp = plt.get_cmap(KNOB_RAMP.get(tier_label, "Greens"))
    span = max(1, len(values) - 1)
    colors = [ramp(0.35 + 0.55 * i / span) for i in range(len(values))]
    # Baseline for the relative-throughput row: the shipping cap for this knob.
    chosen = DCAP if vary == "dcap" else CAP
    # (label, class, metric, unit, log_y, relative). Latency tails span orders of
    # magnitude across contention, so p99 rows use log y. The last row restates
    # throughput as % vs the chosen cap, so the knob's payoff (a thin modulation
    # on the absolute row above) becomes the whole vertical signal.
    metrics = [
        ("base alloc p99", "base alloc", "p99_ns", "ns", True, False),
        ("multi alloc p99", "multi alloc", "p99_ns", "ns", True, False),
        ("huge alloc p99", "huge alloc", "p99_ns", "ns", True, False),
        ("throughput", "multi alloc", "success_mops", "million ops/s",
         False, False),
    ]
    if chosen in values:
        metrics.append(("throughput", "multi alloc", "success_mops",
                        f"% vs {vary}={chosen}", False, True))
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.4 * len(pools), 2.2 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, unit, logy, relative) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            base = dict(mix=mix, flow=FLOW, handoff_pct=HANDOFF, pool_frames=pool,
                        machine=machine, **tier_pin, **fixed, **{"class": cls})
            if relative:
                ax.axhline(0, ls="--", lw=0.8, color="#888", alpha=0.6, zorder=1)
            for value, color in zip(values, colors):
                if relative:
                    cells = [graded_relative_cell(
                        rows, metric,
                        {**base, "threads": t, vary: chosen},
                        {**base, "threads": t, vary: value},
                        True) for t in threads]
                else:
                    cells = [graded_cell(rows, metric, threads=t,
                                         **{vary: value}, **base)
                             for t in threads]
                plot_graded(ax, range(len(threads)), cells, color,
                            label=f"{vary}={value}", show_spread=True)
            cat_axis(ax, [int(t) for t in threads])
            if logy:
                ax.set_yscale("log")
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label}\n{unit}", fontsize=8)
    # One legend entry per knob value (de-duped across facets), then the grade key.
    handles, labels = axes[0][0].get_legend_handles_labels()
    by_label = {}
    for handle, lab in zip(handles, labels):
        by_label.setdefault(lab, handle)
    axes[0][0].legend(handles=list(by_label.values()) + grade_proxies(),
                      fontsize=6, frameon=False)
    fixed_text = ", ".join(f"{key}={value}" for key, value in fixed.items())
    fig.suptitle(f"{tier_label} {vary} sensitivity vs threads "
                 f"({mix}, {machine})" + (f" ({fixed_text})" if fixed_text else ""),
                 fontsize=11)
    finish(fig, out)


# The depot-cap knee the tuning figures argue for; the mag-cap-under-depot views
# are read at this depot cap (the mag-cap ranking is stable across d512/d1024).
KNEE_DCAP = "1024"
# Single-hue ramp keying the ordered thread counts light -> dark, so the
# high-contention lines that carry the tuning decision are the most saturated.
THREAD_RAMP = "Blues"


def thread_colors(threads):
    ramp = plt.get_cmap(THREAD_RAMP)
    span = max(1, len(threads) - 1)
    return {t: ramp(0.32 + 0.68 * i / span) for i, t in enumerate(threads)}


def tuning_variants(rows, machine, mix):
    """(flow, handoff, label) present in the data, ordered stress -> control:
    directional first, then symmetric by descending handoff. Handoff 0% is the
    no-handoff control that isolates the depot's cross-CPU contribution."""
    present = {(r.get("flow"), r.get("handoff_pct"))
               for r in rows_for(rows, machine, mix)
               if r.get("flow") and r.get("handoff_pct") is not None}
    ordered = sorted(present, key=lambda fh: (fh[0] != "directional", -float(fh[1])))
    out = []
    for flow, handoff in ordered:
        label = f"{flow} {float(handoff):g}%" + (" (control)" if float(handoff) == 0
                                                 else "")
        out.append((flow, float(handoff), label))
    return out


def healthy_tp(rows, wrapper, machine, mix, flow, handoff, pool, t):
    """Healthy median throughput for one cell, else nan (multi alloc, the class the
    headline throughput figure reads; success_mops is class-invariant)."""
    grade, val, _, _ = graded_cell(
        rows, "success_mops", wrapper=wrapper, threads=t,
        **{"class": "multi alloc"}, flow=flow, mix=mix, handoff_pct=handoff,
        pool_frames=pool, machine=machine)
    return val if grade == "healthy" else nan


# (row label, knob values, knob -> wrapper family to pool, x label). The depot-cap
# row pools every magazine cap so the knee does not hang on a pinned mag cap.
KNEE_ROWS = [
    ("depot cap\n(mag caps pooled)", DCAP_VALS,
     lambda k: [f"depot-lazy-c{c}-d{k}" for c in CAP_VALS], "depot cap (frames)"),
    (f"mag cap under\ndepot d{KNEE_DCAP}", CAP_VALS,
     lambda k: [f"depot-lazy-c{k}-d{KNEE_DCAP}"], "magazine cap (frames)"),
    ("mag cap,\nmagazine-only", CAP_VALS,
     lambda k: [f"mag-c{k}"], "magazine cap (frames)"),
]


def fig_knee(rows, machine, mix, out):
    """Tuning knees: throughput payoff per knob step, normalised to the smallest
    knob; one line per thread count (light -> dark = low -> high contention), rows =
    the three tuning questions, cols = flow/handoff variant.

    The cap you want is where a line stops rising -- the flattening point is the
    knee. y is shared per row and normalised, so a family that stays flat means the
    knob does not matter in that regime: most tellingly the handoff-0% control
    column of the depot-cap row, where with no cross-CPU handoff the depot cap earns
    nothing, in contrast to the rise it shows under directional handoff. Throughput
    is a geometric mean over pools (and over magazine caps for the depot-cap row) so
    no single large pool dominates; only healthy cells contribute."""
    variants = tuning_variants(rows, machine, mix)
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    tcolor = thread_colors(threads)
    fig, axes = plt.subplots(len(KNEE_ROWS), len(variants),
                             figsize=(4.2 * len(variants), 3.2 * len(KNEE_ROWS)),
                             squeeze=False, sharey="row")
    for ri, (rlabel, knobs, wrappers_for, xlabel) in enumerate(KNEE_ROWS):
        xk = [float(k) for k in knobs]
        for ci, (flow, handoff, vlabel) in enumerate(variants):
            ax = axes[ri][ci]
            ax.axhline(100, color="#999", lw=0.8, ls=":", zorder=1)
            for t in threads:
                ys = [geomean([healthy_tp(rows, w, machine, mix, flow, handoff, p, t)
                               for w in wrappers_for(k) for p in pools])
                      for k in knobs]
                base = next((y for y in ys if y == y), nan)
                if base != base:
                    continue
                norm = [100.0 * y / base if y == y else nan for y in ys]
                ax.plot(xk, norm, "-o", ms=4, lw=1.8, color=tcolor[t], zorder=3)
            ax.set_xscale("log", base=2)
            ax.set_xticks(xk)
            ax.set_xticklabels([int(k) for k in xk])
            ax.grid(True, ls=":", lw=0.5, alpha=0.5)
            ax.minorticks_off()
            if ri == 0:
                ax.set_title(vlabel, fontsize=9)
            if ri == len(KNEE_ROWS) - 1:
                ax.set_xlabel(xlabel, fontsize=9)
            if ci == 0:
                ax.set_ylabel(f"{rlabel}\nthroughput vs smallest (%)", fontsize=8)
    handles = [plt.Line2D([], [], color=tcolor[t], marker="o", ms=4, lw=1.8,
                          label=f"{int(t)}T") for t in threads]
    axes[0][-1].legend(handles=handles, title="threads", fontsize=7,
                       title_fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Cap knee curves -- throughput payoff per knob step, normalised to "
                 f"the smallest cap ({mix}, {machine}); knee = flattening point, a "
                 "flat family = knob irrelevant in that regime", fontsize=11)
    finish(fig, out)


def fig_pareto(rows, machine, mix, out):
    """Throughput vs cache footprint, rows = flow variant, cols = pool.

    up-and-left dominates (faster and cheaper). Footprint is the frames the
    front-end sequesters as a fraction of the pool, so the same cap reads as an
    expensive hold on a small pool and a cheap one on a large one -- the small-pool
    column is where an oversized magazine visibly costs. The three paths separate
    the knobs: magazine-only and mag-under-depot both spend footprint as they grow
    (the depot path stops climbing after the first step -- a bigger magazine under a
    depot is pure cost), while the depot-cap path barely moves right (the depot buys
    throughput at almost no footprint). Throughput is the healthy hi-thread geomean;
    footprint is the peak-thread hold."""
    variants = tuning_variants(rows, machine, mix)
    pools = mix_pools(rows, machine, mix)
    threads = mix_threads(rows, machine, mix)
    hi = threads[-2:] if len(threads) >= 2 else threads
    peak = threads[-1]
    # (label, colour, [(wrapper, tag)], label_all). Endpoint-only labels for the
    # tight depot-cap cluster, every point for the two magazine sweeps.
    paths = [
        ("magazine-only", TIER_COLOR["mag"],
         [(f"mag-c{c}", c) for c in CAP_VALS], True),
        (f"depot: mag cap @ d{KNEE_DCAP}", TIER_COLOR["depot-lazy"],
         [(f"depot-lazy-c{c}-d{KNEE_DCAP}", c) for c in CAP_VALS], True),
        (f"depot: depot cap @ c{CAP}", FULL_COLOR,
         [(f"depot-lazy-c{CAP}-d{d}", d) for d in DCAP_VALS], False),
    ]
    fig, axes = plt.subplots(len(variants), len(pools),
                             figsize=(4.2 * len(pools), 3.3 * len(variants)),
                             squeeze=False)
    for ri, (flow, handoff, vlabel) in enumerate(variants):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for label, color, configs, label_all in paths:
                xs, ys, tags = [], [], []
                for wrapper, tag in configs:
                    foot = cellval(rows, "seq_frames_pct", quality="status",
                                   wrapper=wrapper, threads=peak,
                                   **{"class": "base alloc"}, flow=flow, mix=mix,
                                   handoff_pct=handoff, pool_frames=pool,
                                   machine=machine)
                    tp = geomean([healthy_tp(rows, wrapper, machine, mix, flow,
                                             handoff, pool, t) for t in hi])
                    if foot == foot and tp == tp:
                        xs.append(foot); ys.append(tp); tags.append(tag)
                if not xs:
                    continue
                ax.plot(xs, ys, "-", color=color, lw=1.5, alpha=0.7, zorder=2)
                ax.scatter(xs, ys, s=38, color=color, zorder=3, edgecolors="white",
                           linewidths=1.0,
                           label=label if (ri == 0 and ci == 0) else None)
                # Label the two magazine sweeps above their points and the tight
                # depot-cap cluster (endpoints only) below, so the two families do
                # not collide where they plateau at the same throughput.
                for i, (x, y, tag) in enumerate(zip(xs, ys, tags)):
                    if not label_all and i not in (0, len(xs) - 1):
                        continue
                    dy = 6 if label_all else -12
                    ax.annotate(tag, (x, y), textcoords="offset points",
                                xytext=(3, dy), fontsize=6, color=color)
            ax.set_xscale("log", base=2)
            ax.margins(x=0.22, y=0.10)
            ax.grid(True, ls=":", lw=0.5, alpha=0.5)
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(variants) - 1:
                ax.set_xlabel(f"footprint: sequestered frames "
                              f"(% of pool, {int(peak)}T)", fontsize=8)
            if ci == 0:
                ax.set_ylabel(f"{vlabel}\nthroughput, hi-thread geomean\n"
                              "(million ops/s)", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Throughput vs cache footprint -- up = faster, left = cheaper "
                 f"({mix}, {machine}); depot cap (orange) is cheap throughput, "
                 "magazine cap (blue/green) is dear", fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_sweep"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_sweep")
    prepare_output_dir(outdir)
    out = {
        "performance": outdir / "performance",
        "workload_health": outdir / "workload_health",
        "footprint": outdir / "footprint",
        "scaling": outdir / "scaling",
        "tuning": outdir / "tuning",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")

    alloc_classes = ["base alloc", "multi alloc", "huge alloc"]
    free_classes = ["base free", "multi free", "huge free"]
    for m in machines:
        for mix in mixes([r for r in rows if r.get("machine") == m]):
            tag = f"{mix}" + ("" if len(machines) == 1 else f"_{m}")
            fig_class_comparison(rows, m, mix,
                                 out["performance"] / f"alloc_comparison_{tag}",
                                 alloc_classes, "alloc")
            fig_class_comparison(rows, m, mix,
                                 out["performance"] / f"free_comparison_{tag}",
                                 free_classes, "free")
            fig_class_comparison(rows, m, mix,
                                 out["performance"] / f"alloc_tail_{tag}",
                                 alloc_classes, "alloc", tail=True)
            fig_class_comparison(rows, m, mix,
                                 out["performance"] / f"free_tail_{tag}",
                                 free_classes, "free", tail=True)
            fig_throughput_comparison(
                rows, m, mix,
                out["performance"] / f"throughput_comparison_{tag}")
            fig_quality_comparison(
                rows, m, mix, out["workload_health"] / f"workload_health_{tag}")
            fig_footprint(rows, m, mix, out["footprint"] / f"footprint_{tag}")
            fig_speedup_heatmap(
                rows, out["scaling"] / f"speedup_heatmap_{tag}",
                alloc_classes, "alloc", m, mix)
            fig_throughput_heatmap(
                rows, out["scaling"] / f"throughput_heatmap_{tag}", m, mix)
            fig_knob_sensitivity(
                rows, m, mix, out["tuning"] / f"depot_cap_sensitivity_{tag}",
                "cap", CAP_VALS, {"dcap": DCAP},
                {"tier": "depot", "flush": "lazy"}, "depot-lazy")
            fig_knob_sensitivity(
                rows, m, mix, out["tuning"] / f"mag_cap_sensitivity_{tag}",
                "cap", CAP_VALS, {}, {"tier": "mag"}, "mag")
            fig_knob_sensitivity(
                rows, m, mix, out["tuning"] / f"dcap_sensitivity_{tag}",
                "dcap", DCAP_VALS, {"cap": CAP},
                {"tier": "depot", "flush": "lazy"}, "depot-lazy")
            fig_flush_comparison(
                rows, m, mix, out["tuning"] / f"flush_comparison_{tag}")
            fig_knee(rows, m, mix, out["tuning"] / f"knee_{tag}")
            fig_pareto(rows, m, mix, out["tuning"] / f"pareto_{tag}")


if __name__ == "__main__":
    main()
