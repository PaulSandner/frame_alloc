#!/usr/bin/env python3
"""Render target-fill sensitivity figures for selection_sweep.

The fill sweep varies target occupancy (`util_peak_pct`) across the full
pool x thread grid. These figures keep fill on the primary axis where that is
the clearest view, and use heatmaps only where the complete pool x fill x
thread plane matters.

    python3 scripts/selection_sweep/plots/fill_plot.py \
        benches/data/selection_fill/ figures/selection_fill/

Figures:
  fill_sensitivity/<mix>[_cX]_<machine>_pX_{depot,native}
      Absolute latency/throughput vs target fill for one pool, with thread
      counts shown side by side and candidates split by wrapper regime.
  winner_map/<mix>[_cX]_<machine>
      Best candidate for each pool x fill x thread cell.
  capacity_cliff/<mix>[_cX]_<machine>
      Operation-success collapse as target fill rises.
  workload_health/<mix>[_cX]_<machine>
      Valid reps, achieved fill, huge success, and achieved cross-CPU.
"""
import sys
from pathlib import Path

from common import (
    CANDIDATE_GROUPS, GROUP_DESC, MAX_TARGET_FILL_ERROR_PP,
    MIN_OPERATION_SUCCESS_PCT, PERF_METRICS, candidates, candidate_color,
    candidate_group, candidate_label, candidate_line, candidate_sort_key,
    cellval, common_pin, distinct, finish, fmt_num, grade_proxies,
    graded_cell, instant_floor_ns, load, plot_graded, plt,
    prepare_output_dir, render_winner_map, safe_num, status_valid_pct,
)

PREFERRED_THREADS = (16.0, 8.0, 4.0)
MIX_ORDER = ("base", "kernel", "huge")


def fill_points(rows, machine):
    points = {
        (r.get("mix"), r.get("cross_cpu"))
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") not in (None, "")
        and r.get("cross_cpu") is not None
    }
    mix_rank = {m: i for i, m in enumerate(MIX_ORDER)}
    return sorted(points, key=lambda p: (mix_rank.get(p[0], 99), float(p[1])))


def axis_rows(rows, machine, mix, cross):
    return [
        r for r in rows
        if r.get("machine") == machine
        and r.get("mix") == mix
        and r.get("cross_cpu") == cross
    ]


def axis_pools(rows, machine, mix, cross):
    return distinct(axis_rows(rows, machine, mix, cross), "pool_frames")


def axis_threads(rows, machine, mix, cross):
    return distinct(axis_rows(rows, machine, mix, cross), "threads")


def axis_pool_threads(rows, machine, mix, cross, pool):
    return distinct(
        [r for r in axis_rows(rows, machine, mix, cross)
         if r.get("pool_frames") == pool],
        "threads",
    )


def axis_fills(rows, machine, mix, cross):
    return distinct(axis_rows(rows, machine, mix, cross), "util_peak_pct")


def axis_pool_fills(rows, machine, mix, cross, pool):
    return distinct(
        [r for r in axis_rows(rows, machine, mix, cross)
         if r.get("pool_frames") == pool],
        "util_peak_pct",
    )


def fill_candidates(rows, machine, mix, cross, pool):
    cs = {
        (r["alloc"], r["wrapper"])
        for r in axis_rows(rows, machine, mix, cross)
        if r.get("pool_frames") == pool
        and r.get("alloc")
        and r.get("wrapper")
    }
    return sorted(cs, key=candidate_sort_key)


def representative_thread(rows, machine, mix, cross):
    threads = axis_threads(rows, machine, mix, cross)
    for preferred in PREFERRED_THREADS:
        if preferred in threads:
            return preferred
    return threads[-1] if threads else None


def tag_for_fill(rows, machines, machine, mix, cross):
    parts = [mix]
    if len(distinct(rows, "cross_cpu")) > 1:
        parts.append(f"c{safe_num(cross)}")
    if len(machines) > 1:
        parts.append(str(machine))
    return "_".join(parts)


def fig_fill_sensitivity(rows, machine, mix, cross, pool, out, *, group=None):
    """Headline: performance over the target-fill axis for one pool."""
    fills = axis_pool_fills(rows, machine, mix, cross, pool)
    threads = axis_pool_threads(rows, machine, mix, cross, pool)
    all_cs = fill_candidates(rows, machine, mix, cross, pool)
    cs = all_cs
    if group is not None:
        cs = [c for c in all_cs if candidate_group(c) == group]
        if group == "depot":
            anchor = ("llfree", "lf")
            if anchor in all_cs and anchor not in cs:
                cs = sorted(cs + [anchor], key=candidate_sort_key)
    if not fills or not threads or not cs:
        print(f"skip {out} - no data")
        return

    x = [float(fill) for fill in fills]
    fig, axes = plt.subplots(len(PERF_METRICS), len(threads),
                             figsize=(2.85 * len(threads) + 1.0,
                                      2.55 * len(PERF_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, cls, metric, unit, _, logy) in enumerate(PERF_METRICS):
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            had_positive = False
            for cand in cs:
                alloc, wrapper = cand
                cells = [
                    graded_cell(rows, metric, alloc=alloc, wrapper=wrapper,
                                pool_frames=pool, threads=thread,
                                machine=machine, mix=mix, cross_cpu=cross,
                                util_peak_pct=fill, **{"class": cls})
                    for fill in fills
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
                ax.set_xlabel("target fill (%)")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=5.5,
                      frameon=False, ncol=2)
    scope = f" - {GROUP_DESC[group]}" if group is not None else ""
    fig.suptitle(
        f"Target-fill sensitivity{scope} ({machine}, mix={mix}, "
        f"cross={fmt_num(cross)}%, pool={int(pool)} frames). Solid = "
        "comparison-grade; dashed/open = low-confidence; x = saturated; "
        "triangle = measured but unavailable metric.",
        fontsize=10,
    )
    finish(fig, out)


def fig_winner_map(rows, machine, mix, cross, out):
    """Complete best-candidate map over pool x fill x thread."""
    pools = axis_pools(rows, machine, mix, cross)
    fills = axis_fills(rows, machine, mix, cross)
    threads = axis_threads(rows, machine, mix, cross)
    cs = candidates(rows, machine, mix, cross)
    if not pools or not fills or not threads or not cs:
        print(f"skip {out} - no data")
        return
    combos = [(pool, fill) for pool in pools for fill in fills]
    ylabels = [f"p{int(pool)} - f{fmt_num(fill)}%" for pool, fill in combos]
    render_winner_map(
        rows, cs, combos, threads, out,
        pin_fn=lambda combo, thread: common_pin(machine, mix, cross, combo[1],
                                                 combo[0], thread),
        y_ticklabels=ylabels, y_axis_note="pool - fill",
        floor_ns=instant_floor_ns(rows, machine),
        suptitle=(
            f"Winner map over target fill ({machine}, mix={mix}, "
            f"cross={fmt_num(cross)}%). Gray cells have no comparison-grade "
            "candidate; split cells are exact ties; floor = latency at or below "
            "2x the measured timer floor."),
        fig_width=7.8, row_height=2.65, cell_fontsize=5.5, legend_fontsize=5.8,
        y_ticklabel_fontsize=6)


def fig_capacity_cliff(rows, machine, mix, cross, out):
    """Operation success vs fill for every pool/thread cell."""
    pools = axis_pools(rows, machine, mix, cross)
    fills = axis_fills(rows, machine, mix, cross)
    threads = axis_threads(rows, machine, mix, cross)
    cs = candidates(rows, machine, mix, cross)
    if not pools or not fills or not threads or not cs:
        print(f"skip {out} - no data")
        return

    x = [float(fill) for fill in fills]
    fig, axes = plt.subplots(len(pools), len(threads),
                             figsize=(2.45 * len(threads) + 1.0,
                                      2.45 * len(pools) + 0.7),
                             squeeze=False, sharex=True, sharey=True)
    for ri, pool in enumerate(pools):
        for ci, thread in enumerate(threads):
            ax = axes[ri][ci]
            for cand in cs:
                alloc, wrapper = cand
                ys = [
                    cellval(rows, "operation_success_pct", quality="all",
                            alloc=alloc, wrapper=wrapper, pool_frames=pool,
                            threads=thread, machine=machine, mix=mix,
                            cross_cpu=cross, util_peak_pct=fill,
                            **{"class": "base alloc"})
                    for fill in fills
                ]
                ax.plot(x, ys, marker="o", ms=2.7,
                        color=candidate_color(cand),
                        ls=candidate_line(cand),
                        label=candidate_label(cand))
            ax.axhline(MIN_OPERATION_SUCCESS_PCT, color="#aa4444", lw=0.8,
                       ls=":")
            ax.set_ylim(-2, 103)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"threads: {int(thread)}", fontsize=8)
            if ri == len(pools) - 1:
                ax.set_xlabel("target fill (%)")
            if ci == 0:
                ax.set_ylabel(f"pool: {int(pool)}\nsuccessful ops (%)",
                              fontsize=8)
    axes[0][0].legend(fontsize=4.8, frameon=False, ncol=2)
    fig.suptitle(
        f"Capacity cliff ({machine}, mix={mix}, cross={fmt_num(cross)}%). "
        "Values include prefill-failed reps, so a line falling to zero is a "
        "real capacity failure; dotted = comparison threshold.",
        fontsize=10,
    )
    finish(fig, out)


def fig_workload_health(rows, machine, mix, cross, out):
    """Harness diagnostics over the swept target-fill axis."""
    pools = axis_pools(rows, machine, mix, cross)
    fills = axis_fills(rows, machine, mix, cross)
    thread = representative_thread(rows, machine, mix, cross)
    cs = candidates(rows, machine, mix, cross)
    if thread is None or not pools or not fills or not cs:
        print(f"skip {out} - no data")
        return

    x = [float(fill) for fill in fills]
    metrics = [
        ("valid reps", None, "status", 100.0),
        ("successful operations", "operation_success_pct", "threshold",
         MIN_OPERATION_SUCCESS_PCT),
        ("achieved mean fill", "mean_fill_pct", "diagonal", None),
        ("huge allocation success", "hp_success_pct", None, None),
        ("achieved cross-CPU", "handoff_actual_pct", "threshold", cross),
    ]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.35 * len(pools) + 1.0,
                                      2.45 * len(metrics) + 0.7),
                             squeeze=False, sharex=True)
    for ri, (label, metric, ref_kind, ref) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            if ref_kind == "diagonal" and x:
                ax.fill_between(
                    x,
                    [v - MAX_TARGET_FILL_ERROR_PP for v in x],
                    [v + MAX_TARGET_FILL_ERROR_PP for v in x],
                    color="#2ca02c", alpha=0.10, lw=0)
                ax.plot([min(x), max(x)], [min(x), max(x)],
                        color="#aa4444", lw=0.8, ls=":")
            elif ref_kind in ("status", "threshold") and ref is not None:
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")

            for cand in cs:
                alloc, wrapper = cand
                ys = []
                for fill in fills:
                    pin = dict(alloc=alloc, wrapper=wrapper, pool_frames=pool,
                               threads=thread, machine=machine, mix=mix,
                               cross_cpu=cross, util_peak_pct=fill,
                               **{"class": "base alloc"})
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
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("target fill (%)")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles, fontsize=5.4, frameon=False, ncol=2)
    fig.suptitle(
        f"Workload health vs target fill ({machine}, mix={mix}, "
        f"cross={fmt_num(cross)}%, threads={int(thread)}). Dotted = target or "
        "threshold; green band = achieved-fill tolerance.",
        fontsize=10,
    )
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/selection_fill"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/selection_fill")
    prepare_output_dir(outdir)
    out = {
        "fill_sensitivity": outdir / "fill_sensitivity",
        "winner_map": outdir / "winner_map",
        "capacity_cliff": outdir / "capacity_cliff",
        "workload_health": outdir / "workload_health",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load(src)
    if not rows:
        sys.exit(f"no rows found in {src}")
    machines = distinct(rows, "machine")
    for machine in machines:
        for mix, cross in fill_points(rows, machine):
            tag = tag_for_fill(rows, machines, machine, mix, cross)
            for pool in axis_pools(rows, machine, mix, cross):
                pool_tag = f"{tag}_p{safe_num(pool)}"
                for group in CANDIDATE_GROUPS:
                    fig_fill_sensitivity(
                        rows, machine, mix, cross, pool,
                        out["fill_sensitivity"] / f"{pool_tag}_{group}",
                        group=group)
            fig_winner_map(rows, machine, mix, cross,
                           out["winner_map"] / tag)
            fig_capacity_cliff(rows, machine, mix, cross,
                               out["capacity_cliff"] / tag)
            fig_workload_health(rows, machine, mix, cross,
                                out["workload_health"] / tag)


if __name__ == "__main__":
    main()
