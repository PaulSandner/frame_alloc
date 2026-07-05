#!/usr/bin/env python3
"""Render the depot_mix figures (workload-mix sensitivity).

depot_mix sweeps `mix` (kernel/huge) x `cap` (64/128/512) x pool_frames x
threads, at a fixed dcap/flow/handoff/fill. Reusing `plot.py` directly on
this data is unsafe: it pins `MIX = "kernel"` as a module constant, so every
one of its figures silently drops all `mix=huge` rows rather than blending
or erroring. Here `mix` is an explicit row facet (doubling every class/metric
row plot.py would otherwise draw once) and `cap` gets the tuning-sensitivity
treatment `plot.py`'s own `fig_tuning` already applies to depot_sweep,
faceted the same way.

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column, derived from the file stem). Reuses the depot_sweep
loader/helpers. Pure matplotlib + numpy + stdlib csv (no pandas):
`pip install matplotlib`.

    python3 scripts/depot_sweep/mix_plot.py benches/data/depot_mix/ figures/depot_mix/

Figures: alloc_comparison, throughput_comparison,
        scaling/speedup_heatmap_<machine>, tuning/cap_sweep,
        tuning/flush_comparison
"""
import sys
from math import ceil, nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Shared loader/helpers from the depot_sweep plotter.
from plot import (STYLES, TIER_COLOR, cat_axis, cellrange, cellval, distinct,
                  finish, grade_proxies, graded_cell, load, mark_excluded_cell,
                  plot_graded, relative_cell, shades)

# Shipping cap/dcap and the swept cap values (this sweep's DEP_CAPS).
CAP = "128"
DCAP = "512"
CAP_VALS = ["64", "128", "512"]
MIXES = ("kernel", "huge")
ALLOC_CLASSES = ["base alloc", "multi alloc", "huge alloc"]
TUNING_CLASSES = ["base alloc", "multi alloc", "huge alloc"]


def fig_class_comparison(rows, machines, style, out, classes, op,
                         metric="p99_ns", metric_label="p99"):
    """`metric` vs threads, one line per tier, rows = mix x size class, cols =
    pool. Pinned at the shipping cap/dcap (cap itself is handled separately
    by `fig_cap_sweep`, which is where the swept knob belongs)."""
    mixes = distinct(rows, "mix", order=MIXES)
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    is_tail = metric == "max_ns"
    nrows = len(mixes) * len(classes)
    fig, axes = plt.subplots(nrows, len(pools),
                             figsize=(3.4 * len(pools), 2.5 * nrows),
                             squeeze=False, sharex=True)
    ri = 0
    for mix in mixes:
        for cls in classes:
            for ci, pool in enumerate(pools):
                ax = axes[ri][ci]
                had_data = False
                for m in machines:
                    base = {"class": cls, "flow": "directional", "mix": mix,
                            "handoff_pct": 50.0, "pool_frames": pool,
                            "machine": m}
                    for label, wrapper in tiers:
                        cells = [graded_cell(rows, metric, wrapper=wrapper,
                                             threads=t, **base)
                                for t in threads]
                        had_data |= any(c[1] == c[1] for c in cells)
                        lbl = label + (f" · {m}" if len(machines) > 1 else "")
                        plot_graded(ax, range(len(threads)), cells,
                                    TIER_COLOR[label], ls=style[m], label=lbl,
                                    show_spread=True)
                if is_tail and had_data:
                    ax.set_yscale("log")
                cat_axis(ax, [int(t) for t in threads])
                if ri == 0:
                    ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
                if ri == nrows - 1:
                    ax.set_xlabel("threads")
                if ci == 0:
                    ax.set_ylabel(f"{mix} · {cls}\n{metric_label} (ns)",
                                  fontsize=8)
            ri += 1
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Workload-mix sensitivity ({op}): {metric_label} vs "
                 f"threads by mix, pool and size class (directional, "
                 f"cap={CAP}, dcap={DCAP}, handoff=50%)", fontsize=11)
    finish(fig, out)


def fig_throughput_comparison(rows, machines, style, out):
    """Successful allocator calls/s vs threads, one line per tier, rows =
    mix, cols = pool."""
    mixes = distinct(rows, "mix", order=MIXES)
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    fig, axes = plt.subplots(len(mixes), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(mixes)),
                             squeeze=False, sharex=True)
    for ri, mix in enumerate(mixes):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for m in machines:
                base = {"class": "multi alloc", "flow": "directional",
                        "mix": mix, "handoff_pct": 50.0, "pool_frames": pool,
                        "machine": m}
                for label, wrapper in tiers:
                    cells = [graded_cell(rows, "success_mops", wrapper=wrapper,
                                         threads=t, **base) for t in threads]
                    lbl = label + (f" · {m}" if len(machines) > 1 else "")
                    plot_graded(ax, range(len(threads)), cells,
                                TIER_COLOR[label], ls=style[m], label=lbl,
                                show_spread=True)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(mixes) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"mix: {mix}\nsuccessful Mops")
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Workload-mix sensitivity: successful-op throughput vs "
                 f"threads by mix and pool (directional, cap={CAP}, "
                 f"dcap={DCAP}, handoff=50%)", fontsize=11)
    finish(fig, out)


def fig_speedup_heatmap(rows, out, classes, op, machine):
    """% speed-up vs bare on the pool x threads plane, rows = mix x size
    class, cols = cached tier. Pinned at the shipping cap/dcap."""
    mixes = distinct(rows, "mix", order=MIXES)
    pools = distinct(rows, "pool_frames")
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    tiers = [("mag", f"mag-c{CAP}"), ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    nrows = len(mixes) * len(classes)
    fig, axes = plt.subplots(nrows, len(tiers),
                             figsize=(4.2 * len(tiers), 3.4 * nrows),
                             squeeze=False)
    ri = 0
    for mix in mixes:
        for cls in classes:
            for ci, (label, wrapper) in enumerate(tiers):
                ax = axes[ri][ci]
                g = np.full((len(pools), len(threads)), nan)
                for pi, pool in enumerate(pools):
                    for ti, t in enumerate(threads):
                        common = dict(pool_frames=pool, threads=t,
                                      flow="directional", mix=mix,
                                      handoff_pct=50.0, machine=machine,
                                      **{"class": cls})
                        g[pi][ti] = relative_cell(
                            rows, "p99_ns", dict(wrapper="bare", **common),
                            dict(wrapper=wrapper, **common),
                            higher_better=False)
                im = ax.imshow(g, cmap="RdYlGn", vmin=-100, vmax=100,
                               aspect="auto", interpolation="nearest")
                ax.set_xticks(range(len(threads)))
                ax.set_xticklabels([int(t) for t in threads])
                ax.set_yticks(range(len(pools)))
                ax.set_yticklabels([int(p) for p in pools])
                if ri == 0:
                    ax.set_title(label, fontsize=9)
                if ri == nrows - 1:
                    ax.set_xlabel("threads")
                if ci == 0:
                    ax.set_ylabel(f"{mix} · {cls}\npool (frames)", fontsize=8)
                for pi, pool in enumerate(pools):
                    for ti, t in enumerate(threads):
                        val = g[pi][ti]
                        if val == val:
                            ax.text(ti, pi, f"{val:+.0f}", ha="center",
                                    va="center", fontsize=7,
                                    color="white" if abs(val) > 55 else "black")
                        else:
                            common = dict(pool_frames=pool, threads=t,
                                          flow="directional", mix=mix,
                                          handoff_pct=50.0, machine=machine,
                                          **{"class": cls})
                            grade = graded_cell(rows, "p99_ns", wrapper=wrapper,
                                                **common)[0]
                            mark_excluded_cell(ax, ti, pi, grade)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                             label="speed-up vs bare (%)")
            ri += 1
    fig.suptitle(f"Speed-up vs bare on the pool x threads plane by mix "
                 f"({op} p99, directional, cap={CAP}, dcap={DCAP}, "
                 f"handoff=50%, {machine}); healthy cells only, excluded "
                 "hatched", fontsize=11)
    finish(fig, out)


def fig_cap_sweep(rows, machines, style, out):
    """Cap sensitivity (64/128/512) relative to the shipping cap=128, rows =
    mix x size class, cols = pool, lines = cap value. Depot-lazy tier only
    (mirrors `plot.py`'s primary `cap_sweep`, not the `_mag` variant)."""
    mixes = distinct(rows, "mix", order=MIXES)
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    colour = shades(CAP_VALS, "viridis")
    nrows = len(mixes) * len(TUNING_CLASSES)
    fig, axes = plt.subplots(nrows, len(pools),
                             figsize=(3.4 * len(pools), 2.7 * nrows),
                             squeeze=False, sharex=True)
    ri = 0
    for mix in mixes:
        for cls in TUNING_CLASSES:
            for ci, pool in enumerate(pools):
                ax = axes[ri][ci]
                for mach in machines:

                    def col(v, field, cls=cls, pool=pool, mach=mach, mix=mix):
                        pin = dict(mix=mix, flow="directional",
                                   handoff_pct=50.0, pool_frames=pool,
                                   machine=mach, tier="depot", flush="lazy",
                                   cap=v, dcap=DCAP)
                        pin["class"] = cls
                        return [cellval(rows, field, threads=t, **pin)
                                for t in threads]

                    def col_range(v, field, cls=cls, pool=pool, mach=mach,
                                 mix=mix):
                        pin = dict(mix=mix, flow="directional",
                                   handoff_pct=50.0, pool_frames=pool,
                                   machine=mach, tier="depot", flush="lazy",
                                   cap=v, dcap=DCAP)
                        pin["class"] = cls
                        return [cellrange(rows, field, threads=t, **pin)
                                for t in threads]

                    base = col(CAP, "p99_ns")
                    base_fill = col(CAP, "mean_fill_pct")
                    for v in CAP_VALS:
                        med = col(v, "p99_ns")
                        med_fill = col(v, "mean_fill_pct")
                        ranges = col_range(v, "p99_ns")
                        lo = [x[0] for x in ranges]
                        hi = [x[1] for x in ranges]
                        xs, ys, elo, ehi = [], [], [], []
                        for i, (b, mv, l, h, bf, vf) in enumerate(
                                zip(base, med, lo, hi, base_fill, med_fill)):
                            if not (b and mv == mv and b == b):
                                continue
                            if bf == bf and vf == vf and abs(bf - vf) > 3.0:
                                continue
                            rr = 100.0 * (mv / b - 1.0)
                            xs.append(i)
                            ys.append(rr)
                            if l == l and h == h:
                                elo.append(rr - 100.0 * (l / b - 1.0))
                                ehi.append(100.0 * (h / b - 1.0) - rr)
                            else:
                                elo.append(0.0)
                                ehi.append(0.0)
                        lbl = f"cap={v}" + (f" · {mach}" if len(machines) > 1
                                            else "")
                        if any(e > 0 for e in elo + ehi):
                            ax.errorbar(xs, ys, yerr=[elo, ehi], marker="o",
                                        ms=4, color=colour[v], ls=style[mach],
                                        capsize=2, elinewidth=0.8, label=lbl)
                        else:
                            ax.plot(xs, ys, marker="o", ms=4, color=colour[v],
                                    ls=style[mach], label=lbl)
                ax.axhline(0, color="#888", lw=1, ls="--")
                ax.set_yscale("symlog", linthresh=1)
                cat_axis(ax, [int(t) for t in threads])
                if ri == 0:
                    ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
                if ri == nrows - 1:
                    ax.set_xlabel("threads")
                if ci == 0:
                    ax.set_ylabel(f"{mix} · {cls}\np99 vs cap={CAP} (%)",
                                  fontsize=8)
            ri += 1
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Healthy tuning sweep — cap, by mix (depot-lazy, "
                 f"directional, dcap={DCAP}, handoff=50%); p99 relative to "
                 f"shipping cap={CAP}", fontsize=10)
    finish(fig, out)


def fig_flush_comparison(rows, machines, style, out):
    """Depot flush policy at the shipping cap/dcap: LazyFlush vs FullFlush,
    rows = mix x metric, cols = pool. Mirrors depot_sweep's own
    `fig_flush_comparison` (throughput / huge worst-case tail /
    flush_per_huge), with mix as an added row facet."""
    mixes = distinct(rows, "mix", order=MIXES)
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    policies = [("depot-lazy", "lazy", "#2ca02c"), ("depot-full", "full", "#ff7f0e")]
    metrics = [("throughput", "success_mops", "base alloc", "million ops/s", False),
               ("huge worst-case", "max_ns", "huge alloc", "max (ns)", True),
               ("flush per huge", "flush_per_huge", "base alloc", "frames", False)]
    nrows = len(mixes) * len(metrics)
    fig, axes = plt.subplots(nrows, len(pools),
                             figsize=(3.4 * len(pools), 2.7 * nrows),
                             squeeze=False, sharex=True)
    ri = 0
    for mix in mixes:
        for label, metric, cls, unit, is_log in metrics:
            for ci, pool in enumerate(pools):
                ax = axes[ri][ci]
                had_data = False
                for m in machines:
                    for plabel, flush, color in policies:
                        wrapper = f"depot-{flush}-c{CAP}-d{DCAP}"
                        cells = [graded_cell(rows, metric, wrapper=wrapper,
                                             threads=t, **{"class": cls},
                                             flow="directional", mix=mix,
                                             handoff_pct=50.0,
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
                if ri == nrows - 1:
                    ax.set_xlabel("threads")
                if ci == 0:
                    ax.set_ylabel(f"{mix} · {label}\n{unit}", fontsize=8)
            ri += 1
    axes[0][0].legend(handles=axes[0][0].get_legend_handles_labels()[0]
                      + grade_proxies(), fontsize=7, frameon=False)
    fig.suptitle(f"Depot flush policy — lazy vs full, by mix (c{CAP}-d{DCAP}, "
                 "directional, handoff=50%): higher throughput and lower "
                 "huge worst-case tail are better", fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_mix"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_mix")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "tuning").mkdir(exist_ok=True)
    (outdir / "scaling").mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}

    fig_class_comparison(rows, machines, style, outdir / "alloc_comparison",
                         ALLOC_CLASSES, "alloc")
    fig_throughput_comparison(rows, machines, style,
                              outdir / "throughput_comparison")
    for m in machines:
        sfx = "" if len(machines) == 1 else f"_{m}"
        fig_speedup_heatmap(rows, outdir / "scaling" / f"speedup_heatmap{sfx}",
                            ALLOC_CLASSES, "alloc", m)
    fig_cap_sweep(rows, machines, style, outdir / "tuning" / "cap_sweep")
    fig_flush_comparison(rows, machines, style,
                         outdir / "tuning" / "flush_comparison")


if __name__ == "__main__":
    main()
