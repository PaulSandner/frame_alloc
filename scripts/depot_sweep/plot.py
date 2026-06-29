#!/usr/bin/env python3
"""Render the depot_sweep front-end-tier figures from the tidy CSV(s).

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column, derived from the file stem), so a second machine's run drops
straight in. Pure matplotlib + numpy + stdlib csv (no pandas):
`pip install matplotlib`.

    python3 scripts/depot_sweep/plot.py benches/data/depot_sweep/ figures/depot_sweep/

Design rules shared by every figure:
  * the x-axis is always a *scaling* axis (threads or pool) — never a discrete
    tuning knob;
  * colour encodes one discrete knob (tier / cap / dcap);
  * `lazy` is the shipping flush policy, so it is the only one shown;
  * cell-level scalars (peak_fill, alloc_fail, flush_per_huge) are read from a
    single pinned size class so they are not counted six times;
  * multiple machines share a line figure (one line style each, machine named in
    the legend); heatmaps can't overlay, so they emit one figure per machine,
    file-suffixed with the machine name when there is more than one.

Figures:

  1. alloc_comparison        — alloc p99 vs threads, one line per tier
     free_comparison           (bare / mag / depot-lazy), faceted by pool, one
                               row per size class (base / multi / huge); the free
                               twin plots the matching free classes.
     throughput_comparison     — throughput vs threads, one line per tier, faceted
                               by pool (cols) and flow variant (rows): directional
                               & symmetric at the shipping handoff plus symmetric
                               0%; cell-level, so no class split.
     metric_stability          — p99 vs p99.9 (rows) per tier vs threads, faceted
                               by pool, each line carrying its rep min/max band:
                               p99.9 bands overlap across tiers (verdict rides on
                               noise) while p99 bands stay tight — why the figures
                               report p99.
  2. scaling/speedup_heatmap — % speed-up vs bare on the pool x threads plane,
     scaling/speedup_free_heatmap  base/multi/huge rows x cached-tier cols: the
                               cache's win lives in the order-0 class. The free
                               twin uses the matching free classes. Single flow
                               (directional), named in the subheader.
     scaling/throughput_heatmap — throughput speed-up vs bare on the same plane,
                               rows = flow variant (directional & symmetric at the
                               shipping handoff plus symmetric 0%), cols = tier;
                               cell-level, so no class split.
  3. tuning/cap_sweep        — p99 latency *relative to the shipping value* (%)
     tuning/dcap_sweep         vs threads, one colour per cap / dcap, rows = size
                               class (base / multi / huge), cols = pool. The ratio
                               cancels the thread/pool magnitude so the knob's
                               effect is legible; showing all three classes makes
                               its reach explicit (cap moves base, leaves
                               multi/huge flat). Error bars = p99 rep spread when
                               the CSV carries p99_min/max_ns.
"""
import csv
import statistics
import sys
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NUM = (
    "pool_frames", "threads", "handoff_pct", "p50_ns", "p99_ns",
    "p99_min_ns", "p99_max_ns", "p999_ns", "p999_min_ns", "p999_max_ns",
    "max_ns", "thrpt_mops", "hp_success_pct", "alloc_fail", "peak_fill_pct",
    "int_frag_bytes", "ext_frag_ratio", "flush_per_huge", "depot_occ_pct",
)

TIER_COLOR = {"bare": "#7f7f7f", "mag": "#1f77b4", "depot-lazy": "#2ca02c"}
STYLES = ["-", "--", ":", "-."]  # one per machine

# Representative operating point (everything not on an axis is pinned here).
# A single fixed *shipping* depot config — not a per-cell best — so the tier
# comparison is honest.
CAP = "128"      # shipping magazine depth (cap=128 wins base-alloc tail at ~0 cost)
DCAP = "2048"
MIX = "kernel"
FLOW = "directional"     # depot's home turf; symmetric gives the same verdict
HANDOFF = 50.0
POOL_MID = 65536.0
CAP_VALS = ["32", "64", "128"]
DCAP_VALS = ["512", "2048", "8192"]

# (flow, handoff_pct) scenarios shown side by side in the throughput figures.
# directional is undefined at 0% handoff (no cross-thread transfer), so the
# 0% baseline is the symmetric run; symmetric@HANDOFF isolates flow direction.
FLOW_VARIANTS = [("directional", HANDOFF), ("symmetric", HANDOFF),
                 ("symmetric", 0.0)]


def parse_wrapper(w):
    """(tier_label, tier, flush, cap, dcap) from a wrapper string."""
    if w == "bare":
        return "bare", "bare", None, None, None
    if w.startswith("mag-c"):
        return "mag", "mag", None, w[len("mag-c"):], None
    if w.startswith("depot-"):
        rest = w[len("depot-"):]            # "<flush>-c<CAP>-d<DCAP>"
        flush, _, tail = rest.partition("-")
        cap = tail[1:].split("-", 1)[0] if tail.startswith("c") else None
        dcap = tail.split("-d", 1)[1] if "-d" in tail else None
        return f"depot-{flush}", "depot", flush, cap, dcap
    return w, w, None, None, None


def load(path):
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        sys.exit(f"no CSV found at {path}")
    rows = []
    for fp in files:
        with open(fp, newline="") as f:
            for r in csv.DictReader(f):
                for k in NUM:
                    v = r.get(k)
                    r[k] = float(v) if v not in (None, "") else None
                r.setdefault("machine", fp.stem)
                tl, tier, flush, cap, dcap = parse_wrapper(r["wrapper"])
                r["tier_label"], r["tier"], r["flush"] = tl, tier, flush
                r["cap"], r["dcap"] = cap, dcap
                rows.append(r)
    return rows


def distinct(rows, key, order=None):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        return [v for v in order if v in vals]
    try:
        return sorted(vals, key=float)
    except (TypeError, ValueError):
        return sorted(vals)


def cellval(rows, yfield, **eq):
    """Median of `yfield` over rows matching all equality constraints (one cell
    + one class is normally a single row per machine; median folds machines and
    guards stray duplicates)."""
    vs = [r[yfield] for r in rows
          if r.get(yfield) is not None
          and all(r.get(k) == v for k, v in eq.items())]
    return statistics.median(vs) if vs else nan


def flow_variants(rows):
    """The FLOW_VARIANTS actually present in the data (handoff 0% only exists as
    symmetric, so a sweep that lacks it drops gracefully)."""
    present = {(r.get("flow"), r.get("handoff_pct")) for r in rows}
    return [(f, h) for f, h in FLOW_VARIANTS if (f, h) in present]


def shades(values, cmap):
    """One ordered colour per value, sampled from `cmap` (so the knob reads as a
    spectrum)."""
    cm = plt.get_cmap(cmap)
    n = len(values)
    return {v: cm(0.15 + 0.7 * i / max(1, n - 1)) for i, v in enumerate(values)}


def tier_match(r, label):
    if label == "bare":
        return r["tier"] == "bare"
    if label == "mag":
        return r["tier"] == "mag"
    if label == "depot-lazy":
        return r["tier"] == "depot" and r["flush"] == "lazy"
    return False


def cat_axis(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.25, len(labels) - 0.75)
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)


def finish(fig, out):
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")

def fig_class_comparison(rows, machines, style, out, classes, op):
    """`op`-side p99 vs threads, one line per tier (bare / mag / depot-lazy),
    faceted by pool, one row per size class (base / multi / huge) — the
    side-by-side tier read at every scale and class."""
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    fig, axes = plt.subplots(len(classes), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(classes)),
                             squeeze=False, sharex=True)
    for ri, cls in enumerate(classes):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for m in machines:
                base = {"class": cls, "flow": FLOW, "mix": MIX,
                        "handoff_pct": HANDOFF, "pool_frames": pool, "machine": m}
                for label, wrapper in tiers:
                    ys = [cellval(rows, "p99_ns", wrapper=wrapper, threads=t,
                                  **base) for t in threads]
                    lbl = label + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(range(len(threads)), ys, marker="o", ms=4,
                            color=TIER_COLOR[label], ls=style[m], label=lbl)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(classes) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{cls}\np99 (ns)")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Tier comparison ({op}): {op} p99 per tier across threads, "
                 f"pool and size class ({FLOW}, cap={CAP}, dcap={DCAP}, {MIX}, "
                 f"handoff={HANDOFF:g}%)", fontsize=11)
    finish(fig, out)


def fig_throughput_comparison(rows, machines, style, out):
    """Throughput (Mops/s) vs threads, one line per tier (bare / mag /
    depot-lazy), faceted by pool (cols) and flow variant (rows): directional and
    symmetric at the shipping handoff, plus the symmetric 0%-handoff baseline
    (directional is undefined with no cross-thread transfer). Throughput is a
    cell-level scalar (identical across size classes), so — unlike the latency
    twins — there is no class split; the flow sweep takes its place, showing how
    flow direction and the handoff rate move the tier ordering."""
    pools = distinct(rows, "pool_frames")
    variants = flow_variants(rows)
    threads = distinct(rows, "threads")
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    fig, axes = plt.subplots(len(variants), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(variants)),
                             squeeze=False, sharex=True)
    for ri, (flow, handoff) in enumerate(variants):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for m in machines:
                base = {"class": "multi alloc", "flow": flow, "mix": MIX,
                        "handoff_pct": handoff, "pool_frames": pool,
                        "machine": m}
                for label, wrapper in tiers:
                    ys = [cellval(rows, "thrpt_mops", wrapper=wrapper, threads=t,
                                  **base) for t in threads]
                    lbl = label + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(range(len(threads)), ys, marker="o", ms=4,
                            color=TIER_COLOR[label], ls=style[m], label=lbl)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(variants) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{flow} {handoff:g}%\nthroughput (Mops/s)")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Tier comparison (throughput): Mops/s per tier across threads, "
                 f"pool and flow variant (cap={CAP}, dcap={DCAP}, {MIX})",
                 fontsize=11)
    finish(fig, out)


def fig_metric_stability(rows, machines, style, out):
    """Why the figures report p99, not p99.9: p99 (top row) vs p99.9 (bottom row)
    per tier vs threads, faceted by pool, each line carrying its rep min/max band
    (the spread of the percentile across reps). At p99.9 the bands are wide and
    overlap across tiers — the ordering is unreadable, so any verdict rides on
    rep noise; at p99 they are tight and the tiers separate. One representative
    class (multi alloc, lazy depot), log y. If the CSV predates the p99 rep-spread
    columns the top row shows median lines only — already visibly tighter than the
    p99.9 bands below."""
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    metrics = [("p99", "p99_ns", "p99_min_ns", "p99_max_ns"),
               ("p99.9", "p999_ns", "p999_min_ns", "p999_max_ns")]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.4 * len(pools), 2.9 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (mlabel, fmed, flo, fhi) in enumerate(metrics):
        has_band = any(r.get(flo) is not None for r in rows)
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for m in machines:
                base = {"class": "multi alloc", "flow": FLOW, "mix": MIX,
                        "handoff_pct": HANDOFF, "pool_frames": pool, "machine": m}
                for label, wrapper in tiers:
                    xs = range(len(threads))
                    med = [cellval(rows, fmed, wrapper=wrapper, threads=t, **base)
                           for t in threads]
                    lbl = label + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(xs, med, marker="o", ms=4, color=TIER_COLOR[label],
                            ls=style[m], label=lbl)
                    if has_band:
                        lo = [cellval(rows, flo, wrapper=wrapper, threads=t,
                                      **base) for t in threads]
                        hi = [cellval(rows, fhi, wrapper=wrapper, threads=t,
                                      **base) for t in threads]
                        bx = [i for i in xs if lo[i] == lo[i] and hi[i] == hi[i]]
                        if bx:
                            ax.fill_between(bx, [lo[i] for i in bx],
                                            [hi[i] for i in bx],
                                            color=TIER_COLOR[label], alpha=0.18,
                                            lw=0)
            ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                band = "rep min/max band" if has_band else "median only"
                ax.set_ylabel(f"{mlabel} (ns)\n[{band}]")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Metric stability: p99.9 rep bands overlap across tiers — the "
                 f"verdict rides on noise; p99 bands stay tight and separate "
                 f"(multi alloc, flow={FLOW}, cap={CAP}, dcap={DCAP}, {MIX}, "
                 f"handoff={HANDOFF:g}%)", fontsize=10)
    finish(fig, out)


def fig_speedup_heatmap(rows, out, classes, op, machine):
    """% speed-up vs bare on the pool x threads plane. Rows = size class (base,
    where the cache earns its keep; multi, its weakest class; huge), cols =
    cached tier. Colour clamped to +/-100% (the upper bound is +100; mag's
    order-0 losses run far past -100 and are clamped, with the true value
    annotated). One figure per machine (a heatmap can't overlay them)."""
    pools = distinct(rows, "pool_frames")
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    tiers = [("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    base = {"flow": FLOW, "mix": MIX, "handoff_pct": HANDOFF, "machine": machine}
    fig, axes = plt.subplots(len(classes), len(tiers),
                             figsize=(4.2 * len(tiers), 3.4 * len(classes)),
                             squeeze=False)
    for ri, cls in enumerate(classes):
        for ci, (label, wrapper) in enumerate(tiers):
            ax = axes[ri][ci]
            g = np.full((len(pools), len(threads)), nan)
            for pi, pool in enumerate(pools):
                for ti, t in enumerate(threads):
                    b = cellval(rows, "p99_ns", wrapper="bare",
                                pool_frames=pool, threads=t, **{"class": cls},
                                **base)
                    v = cellval(rows, "p99_ns", wrapper=wrapper,
                                pool_frames=pool, threads=t, **{"class": cls},
                                **base)
                    if b and v == v and b == b:
                        g[pi][ti] = 100.0 * (b - v) / b
            im = ax.imshow(g, cmap="RdYlGn", vmin=-100, vmax=100, aspect="auto")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(pools)))
            ax.set_yticklabels([int(p) for p in pools])
            if ri == len(classes) - 1:
                ax.set_xlabel("threads")
            ax.set_ylabel(f"{cls}\npool (frames)")
            ax.set_title(label, fontsize=9)
            for pi in range(len(pools)):
                for ti in range(len(threads)):
                    val = g[pi][ti]
                    if val == val:
                        ax.text(ti, pi, f"{val:+.0f}", ha="center", va="center",
                                fontsize=7,
                                color="white" if abs(val) > 55 else "black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         label="speed-up vs bare (%)")
    fig.suptitle(f"Speed-up vs bare on the pool x threads plane "
                 f"({op} p99, cap={CAP}, dcap={DCAP}, flow={FLOW}, "
                 f"handoff={HANDOFF:g}%, {MIX}, {machine}); "
                 f"colour clamped to +/-100%", fontsize=11)
    finish(fig, out)


def fig_throughput_heatmap(rows, out, machine):
    """Throughput (Mops/s) speed-up vs bare on the pool x threads plane, rows =
    flow variant (directional / symmetric at the shipping handoff, plus the
    symmetric 0%-handoff baseline — directional is undefined with no cross-thread
    transfer), cols = cached tier. Throughput is a cell-level scalar (identical
    across size classes), so there is no class split. Higher is better; diverging
    scale (green = beats bare), clamped to +/-150% (depot's high-thread gains run
    past +100; the true value is annotated). One figure per machine (a heatmap
    can't overlay them)."""
    pools = distinct(rows, "pool_frames")
    variants = flow_variants(rows)
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    tiers = [("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    clamp = 150.0
    fig, axes = plt.subplots(len(variants), len(tiers),
                             figsize=(4.2 * len(tiers), 3.4 * len(variants)),
                             squeeze=False)
    for ri, (flow, handoff) in enumerate(variants):
        base = {"class": "multi alloc", "flow": flow, "mix": MIX,
                "handoff_pct": handoff, "machine": machine}
        for ci, (label, wrapper) in enumerate(tiers):
            ax = axes[ri][ci]
            g = np.full((len(pools), len(threads)), nan)
            for pi, pool in enumerate(pools):
                for ti, t in enumerate(threads):
                    b = cellval(rows, "thrpt_mops", wrapper="bare",
                                pool_frames=pool, threads=t, **base)
                    v = cellval(rows, "thrpt_mops", wrapper=wrapper,
                                pool_frames=pool, threads=t, **base)
                    if b and v == v and b == b:
                        g[pi][ti] = 100.0 * (v - b) / b
            im = ax.imshow(g, cmap="RdYlGn", vmin=-clamp, vmax=clamp,
                           aspect="auto")
            ax.set_xticks(range(len(threads)))
            ax.set_xticklabels([int(t) for t in threads])
            ax.set_yticks(range(len(pools)))
            ax.set_yticklabels([int(p) for p in pools])
            if ri == len(variants) - 1:
                ax.set_xlabel("threads")
            ax.set_ylabel(f"{flow} {handoff:g}%\npool (frames)")
            if ri == 0:
                ax.set_title(label, fontsize=9)
            for pi in range(len(pools)):
                for ti in range(len(threads)):
                    val = g[pi][ti]
                    if val == val:
                        ax.text(ti, pi, f"{val:+.0f}", ha="center", va="center",
                                fontsize=7,
                                color="white" if abs(val) > 80 else "black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         label="throughput vs bare (%)")
    fig.suptitle(f"Throughput speed-up vs bare on the pool x threads plane "
                 f"(cap={CAP}, dcap={DCAP}, {MIX}, {machine}); "
                 f"rows = flow variant; colour clamped to +/-{clamp:.0f}%",
                 fontsize=11)
    finish(fig, out)


TUNING_CLASSES = ["base alloc", "multi alloc", "huge alloc"]


def fig_tuning(rows, machines, style, out, vary, values, fixed):
    """Tuning sensitivity: **p99** latency *relative to the shipping `vary` value*
    (%), vs threads, one colour per `vary`, rows = size class, cols = pool.
    Plotting the ratio to the default cancels the thread/pool magnitude (which
    swamps the knob by ~10x) and leaves only the knob's effect. p99 only — p99.9
    is too rep-noisy to read a tuning verdict off. Showing all three classes
    makes the knob's reach explicit: cap moves `base alloc` (the magazine's
    order-0 class) strongly and leaves multi/huge flat; dcap is modest on all.
    Error bars (when the CSV carries `p99_min/max_ns`) are the p99 spread across
    reps, mapped into the same relative frame. lazy only; multiple machines share
    a panel, distinguished by line style (each relative to its own shipping
    value)."""
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    ref = CAP if vary == "cap" else DCAP
    colour = shades(values, "viridis" if vary == "cap" else "plasma")
    has_err = any(r.get("p99_min_ns") is not None for r in rows)
    # No sharey: base-alloc swings far wider than multi/huge, so each facet
    # auto-scales to its own band; the dashed zero line anchors every panel.
    fig, axes = plt.subplots(len(TUNING_CLASSES), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(TUNING_CLASSES)),
                             squeeze=False, sharex=True)
    for ri, cls in enumerate(TUNING_CLASSES):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for mach in machines:

                def col(v, field, cls=cls, pool=pool, mach=mach):
                    pin = dict(tier="depot", flush="lazy", mix=MIX, flow=FLOW,
                               handoff_pct=HANDOFF, pool_frames=pool,
                               machine=mach, **{vary: v}, **fixed)
                    pin["class"] = cls
                    return [cellval(rows, field, threads=t, **pin)
                            for t in threads]

                base = col(ref, "p99_ns")
                for v in values:
                    med = col(v, "p99_ns")
                    lo = col(v, "p99_min_ns") if has_err else [nan] * len(threads)
                    hi = col(v, "p99_max_ns") if has_err else [nan] * len(threads)
                    xs, ys, elo, ehi = [], [], [], []
                    for i, (b, mv, l, h) in enumerate(zip(base, med, lo, hi)):
                        if not (b and mv == mv and b == b):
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
                    lbl = f"{vary}={v}" + (f" · {mach}" if len(machines) > 1
                                           else "")
                    if any(e > 0 for e in elo + ehi):
                        ax.errorbar(xs, ys, yerr=[elo, ehi], marker="o", ms=4,
                                    color=colour[v], ls=style[mach], capsize=2,
                                    elinewidth=0.8, label=lbl)
                    else:
                        ax.plot(xs, ys, marker="o", ms=4, color=colour[v],
                                ls=style[mach], label=lbl)
            ax.axhline(0, color="#888", lw=1, ls="--")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(TUNING_CLASSES) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{cls}\np99 vs {vary}={ref} (%)", fontsize=9)
    axes[0][0].legend(fontsize=7, frameon=False)
    fixed_str = ", ".join(f"{k}={val}" for k, val in fixed.items())
    err = " (bars = p99 rep spread)" if has_err else ""
    fig.suptitle(f"Tuning sweep — {vary} (lazy, {FLOW}, {fixed_str}, {MIX}, "
                 f"handoff={HANDOFF:g}%); p99 relative to shipping {vary}={ref}"
                 f"{err}", fontsize=10)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_sweep"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/depot_sweep")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "tuning").mkdir(exist_ok=True)
    (outdir / "scaling").mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}

    alloc_classes = ["base alloc", "multi alloc", "huge alloc"]
    free_classes = ["base free", "multi free", "huge free"]
    fig_class_comparison(rows, machines, style, outdir / "alloc_comparison",
                         alloc_classes, "alloc")
    fig_class_comparison(rows, machines, style, outdir / "free_comparison",
                         free_classes, "free")
    fig_throughput_comparison(rows, machines, style,
                              outdir / "throughput_comparison")
    fig_metric_stability(rows, machines, style, outdir / "metric_stability")
    # Heatmaps can't overlay machines, so emit one figure per machine (the file
    # carries a machine suffix only when there is more than one to disambiguate).
    for m in machines:
        sfx = "" if len(machines) == 1 else f"_{m}"
        fig_speedup_heatmap(rows, outdir / "scaling" / f"speedup_heatmap{sfx}",
                            alloc_classes, "alloc", m)
        fig_speedup_heatmap(rows,
                            outdir / "scaling" / f"speedup_free_heatmap{sfx}",
                            free_classes, "free", m)
        fig_throughput_heatmap(rows,
                               outdir / "scaling" / f"throughput_heatmap{sfx}", m)
    fig_tuning(rows, machines, style, outdir / "tuning" / "cap_sweep", "cap",
               CAP_VALS, {"dcap": DCAP})
    fig_tuning(rows, machines, style, outdir / "tuning" / "dcap_sweep", "dcap",
               DCAP_VALS, {"cap": CAP})


if __name__ == "__main__":
    main()
