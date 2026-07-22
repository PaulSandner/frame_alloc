#!/usr/bin/env python3
"""Render cross-CPU hand-off sensitivity with handoff on the primary x-axis.

The compact headline figure replaces one row per handoff value with direct
sensitivity curves.  Per-flow heatmaps retain every pool/thread/handoff cell.
Measured but excluded cells are demoted to markers or hatched, never erased.

    python3 scripts/depot_sweep/plots/crosscpu_plot.py benches/data/depot_crosscpu/ figures/depot_crosscpu/

Figures:
  handoff_sensitivity_<machine>
  workload_health_<machine>
  performance_map_<flow>_<machine>
"""
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (CAP, DCAP, MAX_TARGET_FILL_ERROR_PP,
                    MIN_OPERATION_SUCCESS_PCT,
                    TIER_COLOR, cellval, cycle_styles, distinct, finish,
                    grade_proxies, graded_cell, graded_relative_cell, load,
                    machine_threads, mark_relative_excluded_cell, plot_graded,
                    prepare_output_dir, relative_cell)

MIX = "kernel"
THREAD_REP = 8.0

TIERS = [
    ("bare", "bare", TIER_COLOR["bare"]),
    ("mag", f"mag-c{CAP}", TIER_COLOR["mag"]),
    ("depot", f"depot-c{CAP}-d{DCAP}", TIER_COLOR["depot"]),
]
CACHED_TIERS = TIERS[1:]
METRICS = [
    ("base alloc p99", "base alloc", "p99_ns", False, 100.0, "ns"),
    ("huge alloc p99", "huge alloc", "p99_ns", False, 100.0, "ns"),
    ("base free p99", "base free", "p99_ns", False, 100.0, "ns"),
    ("successful throughput", "multi alloc", "success_mops", True, 150.0,
     "million ops/s"),
]


def flows(rows):
    order = ("directional", "symmetric")
    return distinct(rows, "flow", order=order)


def handoffs(rows, flow):
    return sorted({r["handoff_pct"] for r in rows if r.get("flow") == flow})


def fig_handoff_sensitivity(rows, out, machine):
    """Headline view: absolute performance vs requested cross-CPU handoff.

    One figure per machine.  Latency rows (ns) use a log y-scale; throughput
    keeps a linear scale.
    """
    pools = distinct(rows, "pool_frames")
    flow_values = flows(rows)
    columns = [(flow, pool) for flow in flow_values for pool in pools]
    fig, axes = plt.subplots(len(METRICS), len(columns),
                             figsize=(3.45 * len(columns),
                                     2.7 * len(METRICS)), squeeze=False)
    for ri, (label, cls, metric, _, _, unit) in enumerate(METRICS):
        logy = unit == "ns"
        for ci, (flow, pool) in enumerate(columns):
            ax = axes[ri][ci]
            hs = handoffs(rows, flow)
            for tier, wrapper, color in TIERS:
                cells = [
                    graded_cell(
                        rows, metric, alloc="summary", wrapper=wrapper,
                        pool_frames=pool, threads=THREAD_REP, flow=flow,
                        mix=MIX, handoff_pct=h, machine=machine,
                        **{"class": cls},
                    )
                    for h in hs
                ]
                plot_graded(ax, hs, cells, color, label=tier, show_spread=True)
            if logy:
                ax.set_yscale("log")
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"{flow}\npool {int(pool)}", fontsize=9)
            if ri == len(METRICS) - 1:
                ax.set_xlabel("requested handoff (%)")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles=handles + grade_proxies(), fontsize=6,
                      frameon=False)
    fig.suptitle(f"Cross-CPU handoff sensitivity ({machine}) at "
                 f"{int(THREAD_REP)} threads (cap={CAP}, dcap={DCAP}, {MIX})",
                 fontsize=11)
    finish(fig, out)


def fig_workload_health(rows, out, machine):
    """Validate achieved handoff, fill, and progress over the handoff axis."""
    pools = distinct(rows, "pool_frames")
    flow_values = flows(rows)
    threads = machine_threads(rows, machine)
    tstyle = cycle_styles(threads)
    columns = [(flow, pool) for flow in flow_values for pool in pools]
    util_target = next(
        (float(t) for t in
         distinct([r for r in rows if r.get("machine") == machine],
                  "util_peak_pct")), None)
    metrics = [
        ("achieved handoff", "handoff_actual_pct", "diagonal"),
        ("achieved mean fill", "mean_fill_pct", "fill"),
        ("successful operations", "operation_success_pct", "threshold"),
    ]
    fig, axes = plt.subplots(len(metrics), len(columns),
                             figsize=(3.55 * len(columns), 2.8 * len(metrics)),
                             squeeze=False)
    for ri, (label, metric, kind) in enumerate(metrics):
        for ci, (flow, pool) in enumerate(columns):
            ax = axes[ri][ci]
            hs = handoffs(rows, flow)
            # Shade the +/- tolerance acceptance band the performance gate
            # enforces, so a line leaving it visibly explains the drop.
            if kind == "fill" and util_target is not None:
                ax.axhspan(util_target - MAX_TARGET_FILL_ERROR_PP,
                           util_target + MAX_TARGET_FILL_ERROR_PP,
                           color="#2ca02c", alpha=0.10, lw=0)
            for tier, wrapper, color in TIERS:
                for thread in threads:
                    ys = [
                        cellval(
                            rows, metric, quality="status", alloc="summary",
                            wrapper=wrapper, pool_frames=pool, threads=thread,
                            flow=flow, mix=MIX, handoff_pct=h, machine=machine,
                            **{"class": "base alloc"},
                        )
                        for h in hs
                    ]
                    ax.plot(hs, ys, marker="o", ms=3, color=color,
                            ls=tstyle[thread], label=f"{tier} · t{int(thread)}")
            if kind == "diagonal":
                ax.plot([0, 100], [0, 100], ls=":", color="#aa4444", lw=1)
            elif kind == "fill":
                if util_target is not None:
                    ax.axhline(util_target, color="#aa4444", lw=0.8, ls=":")
            else:
                ax.axhline(MIN_OPERATION_SUCCESS_PCT, color="#aa4444",
                           lw=0.8, ls=":")
            ax.set_ylim(-2, 103)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"{flow}, pool {int(pool)}", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("requested handoff (%)")
            if ci == 0:
                ax.set_ylabel(f"{label} (%)", fontsize=9)
    axes[0][0].legend(fontsize=5.5, frameon=False, ncol=2)
    fig.suptitle(f"Cross-CPU workload health ({machine}); dotted = y=x "
                 "handoff target / fill target / operation-success threshold; "
                 "green band = fill acceptance window "
                 f"(+/-{MAX_TARGET_FILL_ERROR_PP:g} pp)", fontsize=10)
    finish(fig, out)


def fig_performance_map(rows, out, flow, machine):
    """All pool x handoff x thread cells, including free and throughput."""
    pools = distinct(rows, "pool_frames")
    hs = handoffs(rows, flow)
    threads = machine_threads(rows, machine)
    combos = [(pool, h) for pool in pools for h in hs]
    ylabels = [f"p{int(pool)} · h{h:g}%" for pool, h in combos]
    fig, axes = plt.subplots(len(METRICS), len(CACHED_TIERS),
                             figsize=(4.15 * len(CACHED_TIERS),
                                     3.8 * len(METRICS)), squeeze=False)
    for ri, (mlabel, cls, metric, higher, clamp, _) in enumerate(METRICS):
        for ci, (tier, wrapper, _) in enumerate(CACHED_TIERS):
            ax = axes[ri][ci]
            grid = np.full((len(combos), len(threads)), nan)
            for yi, (pool, handoff) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    common = dict(alloc="summary", pool_frames=pool,
                                  threads=thread, flow=flow, mix=MIX,
                                  handoff_pct=handoff, machine=machine,
                                  **{"class": cls})
                    grid[yi][xi] = relative_cell(
                        rows, metric, dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common), higher)
            im = ax.imshow(grid, cmap="RdYlGn", vmin=-clamp, vmax=clamp,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(combos)))
            ax.set_yticklabels(ylabels, fontsize=7)
            if ri == 0:
                ax.set_title(tier, fontsize=9)
            if ri == len(METRICS) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{mlabel}\npool · handoff", fontsize=8)
            for yi, (pool, handoff) in enumerate(combos):
                for xi, thread in enumerate(threads):
                    value = grid[yi][xi]
                    if value == value:
                        ax.text(xi, yi, f"{value:+.0f}", ha="center",
                                va="center", fontsize=6,
                                color="white" if abs(value) > 0.55 * clamp
                                else "black")
                    else:
                        common = dict(alloc="summary", pool_frames=pool,
                                      threads=thread, flow=flow, mix=MIX,
                                      handoff_pct=handoff, machine=machine,
                                      **{"class": cls})
                        mark_relative_excluded_cell(
                            ax, xi, yi, rows, metric,
                            dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common), higher)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Complete cross-CPU performance map ({flow}, {machine}); "
                 "hatched cells were measured but are not comparable",
                 fontsize=11)
    finish(fig, out)


# Front-cap families to contrast: the same per-CPU magazine cap knob, once with a
# depot behind it and once without. Sequential ramp per family (light->dark = a
# bigger cap), keyed to the family's tier hue.
CAP_FAMILIES = [
    ("depot", {"tier_label": "depot", "dcap": DCAP}, "Greens"),
    ("mag", {"tier_label": "mag"}, "Blues"),
]


def caps_for(rows, sel):
    """Front-cap values present for a family selector, ascending."""
    caps = {r.get("cap") for r in rows
            if r.get("cap") and all(r.get(k) == v for k, v in sel.items())}
    return sorted(caps, key=int)


def fig_cap_stranding(rows, out, machine):
    """Front-cap sensitivity vs cross-CPU handoff — does a bigger per-CPU magazine
    help or hurt as more frees cross CPUs?

    Same knob (`cap`), two backends: `mag` (magazine straight over the buddy) and
    `depot` (a shared depot behind the magazine). The depot recycles frames
    between CPUs, so a large per-CPU cap strands frames privately and should hurt
    *as handoff rises*; the depot-less magazine only amortises the buddy, so a
    bigger cap should help regardless of handoff. Top row is absolute throughput;
    bottom row restates it relative to the shipping cap (c{CAP}) so the divergence
    is the whole signal. Pinned at the machine's max thread count and directional
    flow, where cross-CPU stranding bites hardest."""
    pools = distinct(rows, "pool_frames")
    thr = machine_threads(rows, machine)
    tmax = thr[-1] if thr else THREAD_REP
    flow = "directional"
    hs = handoffs([r for r in rows if r.get("machine") == machine], flow)
    columns = [(tier, sel, ramp, pool)
               for (tier, sel, ramp) in CAP_FAMILIES for pool in pools]
    rows_spec = [("throughput", "million ops/s", False),
                 (f"throughput vs c{CAP}", "%", True)]
    fig, axes = plt.subplots(len(rows_spec), len(columns),
                             figsize=(3.3 * len(columns), 2.8 * len(rows_spec)),
                             squeeze=False, sharex=True)
    for ri, (rlabel, unit, relative) in enumerate(rows_spec):
        for ci, (tier, sel, ramp_name, pool) in enumerate(columns):
            ax = axes[ri][ci]
            caps = caps_for(rows, sel)
            ramp = plt.get_cmap(ramp_name)
            span = max(1, len(caps) - 1)
            if relative:
                ax.axhline(0, ls="--", lw=0.8, color="#888", alpha=0.6, zorder=1)
            for i, cap in enumerate(caps):
                color = ramp(0.35 + 0.55 * i / span)
                base = dict(alloc="summary", pool_frames=pool, threads=tmax,
                            flow=flow, mix=MIX, machine=machine,
                            **sel, **{"class": "multi alloc"})
                if relative:
                    cells = [graded_relative_cell(
                        rows, "success_mops",
                        {**base, "handoff_pct": h, "cap": CAP},
                        {**base, "handoff_pct": h, "cap": cap},
                        True) for h in hs]
                else:
                    cells = [graded_cell(rows, "success_mops", handoff_pct=h,
                                         cap=cap, **base) for h in hs]
                plot_graded(ax, hs, cells, color, label=f"c{cap}",
                            show_spread=True)
            ax.set_xticks(hs)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"{tier}\npool {int(pool)}", fontsize=9)
                if ci % len(pools) == 0:  # first column of each tier group
                    handles, _ = ax.get_legend_handles_labels()
                    extra = grade_proxies() if ci == 0 else []
                    ax.legend(handles=handles + extra, fontsize=6, frameon=False)
            if ri == len(rows_spec) - 1:
                ax.set_xlabel("requested handoff (%)")
            if ci == 0:
                ax.set_ylabel(f"{rlabel}\n{unit}", fontsize=8)
    fig.suptitle(f"Front-cap x cross-CPU handoff ({machine}) at {int(tmax)} "
                 f"threads, {flow}, dcap={DCAP} ({MIX}); "
                 "green=depot, blue=mag, light->dark = bigger cap",
                 fontsize=10)
    finish(fig, out)


def main():
    src = (sys.argv[1] if len(sys.argv) > 1
           else "benches/data/depot_crosscpu")
    outdir = Path(sys.argv[2] if len(sys.argv) > 2
                  else "figures/depot_crosscpu")
    prepare_output_dir(outdir)
    out = {
        "performance_map": outdir / "performance_map",
        "cap_stranding": outdir / "cap_stranding",
        "workload_health": outdir / "workload_health",
        "handoff_sensitivity": outdir / "handoff_sensitivity",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")

    for machine in machines:
        fig_handoff_sensitivity(rows, out["handoff_sensitivity"] / f"{machine}", machine)
        fig_cap_stranding(rows, out["cap_stranding"] / f"{machine}", machine)
        fig_workload_health(rows, out["workload_health"] / f"{machine}", machine)
        for flow in flows(rows):
            fig_performance_map(rows, out["performance_map"] / f"{flow}_{machine}", flow, machine)


if __name__ == "__main__":
    main()
