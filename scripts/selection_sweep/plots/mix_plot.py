#!/usr/bin/env python3
"""Render size-mix attribution figures for selection_sweep.

The mix sweep pins target fill and cross-CPU handoff, then runs the same
candidate set under isolated base-, multi-, and huge-allocation workloads at the
measured pool sizes. The main figures are now per workload mix: each one keeps
the two measured pools next to each other and splits candidates into the same
depot/native groups as plot.py.

Quantiles follow plot.py: the headline performance figures use p99 latency,
while the matching *_tail figures keep the p99 line and shade p50..p999 for the
finalist backends. That keeps the main comparison legible without hiding the
typical-vs-tail spread.

    python3 scripts/selection_sweep/plots/mix_plot.py \
        benches/data/selection_mix/ figures/selection_mix/

Figures:
  performance/<mix>_performance[_cX][_uY][_machine]_{depot,native}
      Mix-specific alloc/free latency and throughput curves over threads, with
      the measured pool sizes shown side by side.
  performance/<mix>_performance[_cX][_uY][_machine]_{depot,native}_tail
      Same shape, restricted to finalists, with p50..p999 shaded around p99.
  winner_map/[pX_][cX_][uY_]<machine>
      Best candidate for each mix x thread cell; latency winners are shown for
      p50, p99, and p999.
  workload_health/[pX_][cX_][uY_]<machine>
      Valid reps, operation success, fill, huge success, and achieved handoff.
"""
import sys
from pathlib import Path

from common import (
    CANDIDATE_GROUPS, GROUP_DESC, LATENCY_FIELDS, MAX_TARGET_FILL_ERROR_PP,
    MIN_OPERATION_SUCCESS_PCT, TAIL_ALLOCS, candidate_color, candidate_group,
    candidate_label, candidate_line, candidate_sort_key, candidates, cat_axis,
    cellval, distinct, finish, fmt_num, grade_proxies, graded_cell,
    instant_floor_ns, load, op_pools, op_threads, plot_graded, plt,
    prepare_output_dir, render_winner_map, safe_num, status_valid_pct,
)

MIX_ORDER = ("base", "multi", "huge")
PERFORMANCE_MIXES = ("base", "multi", "huge")
MIX_LATENCY_CLASSES = {
    "base": ("base",),
    "multi": ("multi",),
    "huge": ("huge",),
}
ACTIVE_WINNER_METRICS = [
    ("active alloc p99", "active alloc", "p99_ns", "ns", False, True),
    ("active free p99", "active free", "p99_ns", "ns", False, True),
    ("successful throughput", "throughput", "success_mops",
     "million ops/s", True, False),
]


def throughput_class(mix):
    if mix == "multi":
        return "multi alloc"
    if mix == "huge":
        return "huge alloc"
    return "base alloc"


def performance_metrics_for_mix(mix):
    metrics = []
    for prefix in MIX_LATENCY_CLASSES.get(mix, ("base", "multi", "huge")):
        metrics.append((f"{prefix} alloc p99", f"{prefix} alloc",
                        "p99_ns", "ns", False, True))
        metrics.append((f"{prefix} free p99", f"{prefix} free",
                        "p99_ns", "ns", False, True))
    metrics.append(("successful throughput", throughput_class(mix),
                    "success_mops", "million ops/s", True, False))
    return metrics


def metric_available(rows, metric, machine, mix, cross, util, cls):
    return any(
        r.get(metric) is not None
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") == mix
        and r.get("cross_cpu") == cross
        and r.get("util_peak_pct") == util
        and r.get("class") == cls
    )


def available_performance_metrics(rows, machine, mix, cross, util):
    return [
        spec for spec in performance_metrics_for_mix(mix)
        if metric_available(rows, spec[2], machine, mix, cross, util, spec[1])
    ]


def mix_performance_points(rows, machine):
    points = {
        (r.get("mix"), r.get("cross_cpu"), r.get("util_peak_pct"))
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") in PERFORMANCE_MIXES
        and r.get("cross_cpu") is not None
        and r.get("util_peak_pct") is not None
    }
    rank = {m: i for i, m in enumerate(PERFORMANCE_MIXES)}
    return sorted(points, key=lambda p: (rank.get(p[0], 99),
                                         float(p[1]), float(p[2])))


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


def active_class(mix, kind):
    prefix = {"base": "base", "multi": "multi", "huge": "huge"}.get(mix)
    if prefix is None:
        prefix = "base"
    return f"{prefix} {kind}"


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


def tag_for_performance(rows, machines, machine, mix, cross, util):
    parts = [f"{mix}_performance"]
    if len(distinct(rows, "cross_cpu")) > 1:
        parts.append(f"c{safe_num(cross)}")
    if len(distinct(rows, "util_peak_pct")) > 1:
        parts.append(f"u{safe_num(util)}")
    if len(machines) > 1:
        parts.append(str(machine))
    return "_".join(parts)


def fig_mix_performance(rows, machine, mix, cross, util, out, *,
                        group=None, stat="p99"):
    """Mix-specific alloc/free latency and throughput over threads."""
    tail = stat == "tail"
    pools = op_pools(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    metrics = available_performance_metrics(rows, machine, mix, cross, util)
    all_cs = candidates(rows, machine, mix, cross, util)
    cs = all_cs
    if group is not None:
        cs = [c for c in all_cs if candidate_group(c) == group]
        if group == "depot":
            anchor = ("llfree", "lf")
            if anchor in all_cs and anchor not in cs:
                cs = sorted(cs + [anchor], key=candidate_sort_key)
    if tail:
        cs = [c for c in cs if c[0] in TAIL_ALLOCS]
    if not pools or not threads or not metrics or not cs:
        print(f"skip {out} - no data")
        return

    xs = range(len(threads))
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.25 * len(pools) + 1.0,
                                      2.35 * len(metrics) + 0.8),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, unit, _, logy) in enumerate(metrics):
        band = tail and metric in LATENCY_FIELDS
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_positive = False
            for cand in cs:
                alloc, wrapper = cand
                eq = dict(alloc=alloc, wrapper=wrapper, pool_frames=pool,
                          machine=machine, mix=mix, cross_cpu=cross,
                          util_peak_pct=util, **{"class": cls})
                cells = [graded_cell(rows, metric, threads=t, **eq)
                         for t in threads]
                had_positive |= any(c[1] == c[1] and c[1] > 0
                                    for c in cells)
                if band:
                    lo = [graded_cell(rows, "p50_ns", threads=t, **eq)[1]
                          for t in threads]
                    hi = [graded_cell(rows, "p999_ns", threads=t, **eq)[1]
                          for t in threads]
                    ax.fill_between(list(xs), lo, hi,
                                    color=candidate_color(cand), alpha=0.13,
                                    lw=0, zorder=1)
                plot_graded(ax, xs, cells, candidate_color(cand),
                            ls=candidate_line(cand),
                            label=candidate_label(cand),
                            show_spread=not band)
            if logy and had_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)

    handles, _ = axes[0][0].get_legend_handles_labels()
    extra = grade_proxies()
    legend_note = (
        "Solid = comparison-grade; dashed/open = low-confidence; "
        "x = saturated; triangle = measured but unavailable metric."
    )
    if tail:
        extra = [plt.Rectangle((0, 0), 1, 1, facecolor="#888", alpha=0.3,
                               edgecolor="none", label="p50-p999 spread")]
        legend_note = (
            "Line = p99; shaded band = p50 (typical) to p999 (deep tail)."
        )
    axes[0][0].legend(handles=handles + extra, fontsize=5.7,
                      frameon=False, ncol=2)
    scope = f" - {GROUP_DESC[group]}" if group is not None else ""
    fig.suptitle(
        f"Mix performance: {mix}{scope} ({machine}, "
        f"cross={fmt_num(cross)}%, target fill={fmt_num(util)}%). "
        + legend_note,
        fontsize=10,
    )
    finish(fig, out)


def fig_winner_map(rows, machine, pool, cross, util, out):
    """Best candidate for each active isolated class x thread cell."""
    mixes = axis_mixes(rows, machine, pool, cross, util)
    threads = axis_threads(rows, machine, pool, cross, util)
    cs = mix_candidates(rows, machine, pool, cross, util)
    if not mixes or not threads or not cs:
        print(f"skip {out} - no data")
        return
    def active_winners(rows, cs, metric, cls, higher, pin):
        mix = pin["mix"]
        if cls == "active alloc":
            cls = active_class(mix, "alloc")
        elif cls == "active free":
            cls = active_class(mix, "free")
        elif cls == "throughput":
            cls = throughput_class(mix)
        winners, best_value = [], None
        for cand in cs:
            alloc, wrapper = cand
            value = cellval(rows, metric, alloc=alloc, wrapper=wrapper,
                            **pin, **{"class": cls})
            if value != value:
                continue
            if best_value is None:
                winners, best_value = [cand], value
            elif value == best_value:
                winners.append(cand)
            elif higher and value > best_value:
                winners, best_value = [cand], value
            elif not higher and value < best_value:
                winners, best_value = [cand], value
        return winners, best_value if best_value is not None else float("nan")

    render_winner_map(
        rows, cs, mixes, threads, out,
        pin_fn=lambda mix, thread: mix_pin(machine, pool, cross, util, mix,
                                           thread),
        y_ticklabels=mixes, y_axis_note="workload mix",
        floor_ns=instant_floor_ns(rows, machine),
        winner_fn=active_winners,
        metrics=ACTIVE_WINNER_METRICS,
        percentiles=[("p50_ns", "p50"), ("p99_ns", "p99"),
                     ("p999_ns", "p999")],
        suptitle=(
            f"Winner map over workload mix ({machine}, pool={int(pool)} frames, "
            f"cross={fmt_num(cross)}%, target fill={fmt_num(util)}%). "
            "Latency rows use each mix's active allocation/free class, with "
            "p50 / p99 / p999 columns. Gray cells have no comparison-grade "
            "candidate; split cells are exact ties; floor = latency at or "
            "below 2x the measured timer floor."),
        fig_width=7.2, row_height=2.05,
    )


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
        "performance": outdir / "performance",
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
        for mix, cross, util in mix_performance_points(rows, machine):
            tag = tag_for_performance(rows, machines, machine, mix, cross, util)
            for group in CANDIDATE_GROUPS:
                fig_mix_performance(rows, machine, mix, cross, util,
                                    out["performance"] / f"{tag}_{group}",
                                    group=group)
                fig_mix_performance(
                    rows, machine, mix, cross, util,
                    out["performance"] / f"{tag}_{group}_tail",
                    group=group, stat="tail")
        for pool, cross, util in mix_points(rows, machine):
            tag = tag_for_mix(rows, machines, machine, pool, cross, util)
            fig_winner_map(rows, machine, pool, cross, util,
                           out["winner_map"] / tag)
            fig_workload_health(rows, machine, pool, cross, util,
                                out["workload_health"] / tag)


if __name__ == "__main__":
    main()
