#!/usr/bin/env python3
"""Shared loader, grading, and rendering helpers for selection_sweep plots.

This module is the single import hub for the plot scripts: besides the loading,
grading, and figure helpers, it re-exports the shared plotting stack (`plt`,
`np`, `nan`, and the `matplotlib.colors` helpers) already configured for the
headless `Agg` backend, so every script pulls its shared imports from here.
"""
import csv
import json
import os
import sys
from math import nan
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb, to_rgba

from plot_util import Grader

NUM = (
    "pool_frames", "threads", "cross_cpu", "handoff_actual_pct",
    "free_handoffs", "free_decisions", "rep", "seed", "observed", "samples",
    "p50_ns", "p99_ns", "p999_ns", "max_ns",
    "attempt_mops", "success_mops", "workload_iter_mops",
    "base_alloc_attempts", "base_alloc_successes",
    "multi_alloc_attempts", "multi_alloc_successes",
    "huge_alloc_attempts", "huge_alloc_successes",
    "hp_success_pct", "alloc_fail", "prefill_fill_pct", "mean_fill_pct",
    "p50_fill_pct", "p95_fill_pct", "peak_fill_pct", "final_fill_pct",
    "int_frag_bytes", "ext_frag_ratio", "flush_per_huge", "util_peak_pct",
    "int_frag_ratio", "frag_index", "seq_frames",
)

MIN_OPERATION_SUCCESS_PCT = 95.0
MAX_TARGET_FILL_ERROR_PP = 5.0
MAX_COMPARISON_FILL_DELTA_PP = 3.0
MIN_HEALTHY_REP_FRACTION = 0.80
MIN_METRIC_REPS = 3
PERCENTILE_MIN_SAMPLES = {
    "p50_ns": 100,
    "p99_ns": 1_000,
    "p999_ns": 10_000,
}
LATENCY_FIELDS = ("p50_ns", "p99_ns", "p999_ns", "max_ns")
SATURATION_FILL_PP = 2 * MAX_TARGET_FILL_ERROR_PP

INDEX_FIELDS = (
    "alloc", "wrapper", "pool_frames", "threads", "mix", "cross_cpu",
    "class", "machine", "util_peak_pct", "rep", "seed",
)

GRADER = Grader(
    index_fields=INDEX_FIELDS,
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
        ("fill_error_pp", "abs_above", SATURATION_FILL_PP),
    ),
)

matching_rows = GRADER.matching_rows
cellval = GRADER.cellval
graded_cell = GRADER.graded_cell
relative_cell = GRADER.relative_cell
graded_relative_cell = GRADER.graded_relative_cell
perf_eligible = GRADER.perf_eligible

ALLOC_ORDER = (
    "summary", "bitmap", "llfree", "ext-buddy", "list", "freelist", "tlsf",
)
ALLOC_COLOR = {
    "summary": "#2ca02c",
    "bitmap": "#1f77b4",
    "llfree": "#d62728",
    "ext-buddy": "#9467bd",
    "list": "#ff7f0e",
    "freelist": "#8c564b",
    "tlsf": "#7f7f7f",
}
FALLBACK_COLORS = (
    "#17becf", "#bcbd22", "#e377c2", "#4c78a8", "#f58518", "#54a24b",
)
WRAPPER_LINE = {
    "bare": ":",
    "lf": "-.",
    "lk": "--",
}

PERF_METRICS = [
    ("base alloc p99", "base alloc", "p99_ns", "ns", False, True),
    ("multi alloc p99", "multi alloc", "p99_ns", "ns", False, True),
    ("huge alloc p99", "huge alloc", "p99_ns", "ns", False, True),
    ("base free p99", "base free", "p99_ns", "ns", False, True),
    ("successful throughput", "multi alloc", "success_mops",
     "million ops/s", True, False),
]

HEALTH_METRICS = [
    ("successful operations", "operation_success_pct", "%",
     MIN_OPERATION_SUCCESS_PCT, False),
    ("huge allocation success", "hp_success_pct", "%", None, False),
    ("achieved mean fill", "mean_fill_pct", "%", None, True),
    ("achieved cross-CPU", "handoff_actual_pct", "%", None, False),
]

SIDE_METRICS = [
    ("sequestered frames", "seq_frames_pct", "% of pool", True),
    ("internal fragmentation", "int_frag_pct", "% of occupied", False),
    ("external fragmentation", "ext_frag_pct", "% of free memory", False),
]

EXCLUDED_MARK = {"saturated": "x", "low": "~", "healthy": "!="}


def load_instant_floor_ns(csv_path):
    meta = csv_path.with_suffix(".meta.json")
    if not meta.exists():
        return None
    try:
        with open(meta) as f:
            value = json.load(f).get("measurement", {}).get("instant_floor_ns")
    except (OSError, json.JSONDecodeError):
        return None
    return float(value) if value is not None else None


def load(path):
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        sys.exit(f"no CSV found at {path}")
    rows = []
    for fp in files:
        instant_floor = load_instant_floor_ns(fp)
        with open(fp, newline="") as f:
            for r in csv.DictReader(f):
                for k in NUM:
                    v = r.get(k)
                    r[k] = float(v) if v not in (None, "") else None
                if not r.get("machine"):
                    r["machine"] = fp.stem
                r["_instant_floor_ns"] = instant_floor
                r["_status_ok"] = r.get("status") in (None, "", "ok")
                if r.get("status") == "undersampled" or r.get("samples") == 0:
                    for k in LATENCY_FIELDS:
                        r[k] = None

                attempt = r.get("attempt_mops")
                success = r.get("success_mops")
                r["operation_success_pct"] = (
                    100.0 * success / attempt
                    if attempt and success is not None else None
                )
                for prefix in ("base", "multi", "huge"):
                    attempts = r.get(f"{prefix}_alloc_attempts")
                    successes = r.get(f"{prefix}_alloc_successes")
                    r[f"{prefix}_success_pct"] = (
                        100.0 * successes / attempts
                        if attempts and successes is not None else None
                    )

                pool = r.get("pool_frames")
                seq = r.get("seq_frames")
                r["seq_frames_pct"] = (
                    100.0 * seq / pool if seq is not None and pool else None
                )
                for src, dst in (("int_frag_ratio", "int_frag_pct"),
                                 ("ext_frag_ratio", "ext_frag_pct")):
                    val = r.get(src)
                    r[dst] = 100.0 * val if val is not None else None

                target = r.get("util_peak_pct")
                mean_fill = r.get("mean_fill_pct")
                r["fill_error_pp"] = (
                    mean_fill - target
                    if mean_fill is not None and target is not None else None
                )
                fill_ok = (r["fill_error_pp"] is None or
                           abs(r["fill_error_pp"]) <=
                           MAX_TARGET_FILL_ERROR_PP)
                progress_ok = (
                    r["operation_success_pct"] is None or
                    r["operation_success_pct"] >= MIN_OPERATION_SUCCESS_PCT
                )
                if str(r.get("class", "")).endswith(" fail"):
                    r["_performance_ok"] = r["_status_ok"]
                else:
                    r["_performance_ok"] = (r["_status_ok"] and fill_ok
                                            and progress_ok)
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


def machine_threads(rows, machine):
    return distinct([r for r in rows if r.get("machine") == machine],
                    "threads")


def op_rows(rows, machine, mix, cross, util):
    return [
        r for r in rows
        if r.get("machine") == machine
        and r.get("mix") == mix
        and r.get("cross_cpu") == cross
        and r.get("util_peak_pct") == util
    ]


def op_pools(rows, machine, mix, cross, util):
    return distinct(op_rows(rows, machine, mix, cross, util), "pool_frames")


def op_threads(rows, machine, mix, cross, util):
    return distinct(op_rows(rows, machine, mix, cross, util), "threads")


def fmt_num(v):
    if v is None or v != v:
        return "na"
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:g}"


def safe_num(v):
    s = fmt_num(v)
    return s.replace(".", "p").replace("-", "m")


def candidate_sort_key(candidate):
    alloc, wrapper = candidate
    try:
        alloc_rank = ALLOC_ORDER.index(alloc)
    except ValueError:
        alloc_rank = len(ALLOC_ORDER)
    if wrapper.startswith("depot-"):
        wrapper_rank = 0
    elif wrapper == "bare":
        wrapper_rank = 1
    elif wrapper in ("lf", "lk"):
        wrapper_rank = 0
    else:
        wrapper_rank = 2
    return alloc_rank, wrapper_rank, alloc, wrapper


def candidates(rows, machine, mix, cross, util=None):
    cs = {
        (r["alloc"], r["wrapper"])
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") == mix
        and r.get("cross_cpu") == cross
        and (util is None or r.get("util_peak_pct") == util)
        and r.get("alloc") and r.get("wrapper")
    }
    return sorted(cs, key=candidate_sort_key)


# The primary performance figure is split by wrapper regime: one figure over the
# depot-wrapped backends (same tier, vary the backend; plus the bare llfree lf
# anchor so the depot delta over lock-free llfree is visible) and one over the
# native forms (in-crate backends bare, plus the lf/lk anchors). `winner_map` and
# `workload_health` stay combined so the cross-family comparison is kept intact.
CANDIDATE_GROUPS = ("depot", "native")
GROUP_DESC = {"depot": "depot backends", "native": "bare / native anchors"}

# The latency-tail figure (stat="tail") shades each candidate's p50..p999 spread
# behind its p99 line. It is restricted to the finalist backends so the three
# overlapping bands stay legible; everything else keeps to the p99 grid.
TAIL_ALLOCS = ("bitmap", "summary", "llfree")


def candidate_group(candidate):
    _, wrapper = candidate
    return "depot" if wrapper.startswith("depot-") else "native"


def wrapper_desc(wrapper):
    if wrapper == "bare":
        return "bare"
    if wrapper.startswith("depot-"):
        return "depot"
    if wrapper == "lf":
        return "lf"
    if wrapper == "lk":
        return "locked"
    return wrapper


def candidate_label(candidate):
    alloc, wrapper = candidate
    if alloc in ("llfree", "ext-buddy", "tlsf") and wrapper in ("lf", "lk"):
        return alloc
    return f"{alloc}+{wrapper_desc(wrapper)}"


def candidate_short(candidate):
    alloc, wrapper = candidate
    base = {
        "summary": "sum",
        "bitmap": "bit",
        "llfree": "llf",
        "ext-buddy": "xbud",
        "list": "list",
        "freelist": "free",
        "tlsf": "tlsf",
    }.get(alloc, alloc[:5])
    if wrapper.startswith("depot-"):
        return f"{base}+d"
    if wrapper == "bare":
        return f"{base}+b"
    return base


def lighten(color, amount=0.45):
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount,
            b + (1 - b) * amount)


def candidate_color(candidate):
    alloc, wrapper = candidate
    color = ALLOC_COLOR.get(alloc)
    if color is None:
        color = FALLBACK_COLORS[sum(ord(ch) for ch in alloc)
                                % len(FALLBACK_COLORS)]
    if wrapper == "bare":
        return lighten(color)
    return color


def candidate_line(candidate):
    _, wrapper = candidate
    if wrapper.startswith("depot-"):
        return "-"
    return WRAPPER_LINE.get(wrapper, "-")


def cat_axis(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.25, len(labels) - 0.75)
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)


def plot_graded(ax, xs, cells, color, ls="-", label=None, show_spread=False):
    grades = [c[0] for c in cells]
    vals = [c[1] for c in cells]
    soft = [v if g in ("healthy", "low") else nan
            for g, v in zip(grades, vals)]
    hard = [v if g == "healthy" else nan for g, v in zip(grades, vals)]
    ax.plot(xs, soft, ls="--", color=color, lw=1.1, alpha=0.45, zorder=2)
    ax.plot(xs, hard, ls=ls, marker="o", ms=4, color=color, zorder=3,
            label=label)
    low = [(x, c) for x, c in zip(xs, cells) if c[0] == "low"]
    if low:
        lx = [x for x, _ in low]
        ly = [c[1] for _, c in low]
        ax.scatter(lx, ly, facecolors="white", edgecolors=color, marker="o",
                   s=30, linewidths=1.1, zorder=3)
        if show_spread:
            elo = [max(0.0, c[1] - c[2]) if c[2] == c[2] else 0.0
                   for _, c in low]
            ehi = [max(0.0, c[3] - c[1]) if c[3] == c[3] else 0.0
                   for _, c in low]
            if any(e > 0 for e in elo + ehi):
                ax.errorbar(lx, ly, yerr=[elo, ehi], fmt="none",
                            ecolor=color, alpha=0.4, elinewidth=0.8,
                            capsize=2, zorder=2)
    saturated = [(x, v) for x, v, g in zip(xs, vals, grades)
                 if g == "saturated" and v == v]
    if saturated:
        ax.scatter([x for x, _ in saturated], [v for _, v in saturated],
                   marker="x", color=color, s=42, linewidths=1.4,
                   alpha=0.75, zorder=3)
    unavailable = [x for x, v, g in zip(xs, vals, grades)
                   if g != "missing" and v != v]
    if unavailable:
        ax.scatter(unavailable, [0.025] * len(unavailable), marker="v", s=34,
                   facecolors="none", edgecolors=color, linewidths=1.1,
                   transform=ax.get_xaxis_transform(), clip_on=False,
                   zorder=4)


def grade_proxies():
    return [
        plt.Line2D([], [], color="#555", ls="-", marker="o", ms=4,
                   label="healthy"),
        plt.Line2D([], [], color="#555", ls="--", marker="o", ms=5,
                   mfc="white", alpha=0.8, label="low-confidence"),
        plt.Line2D([], [], color="#555", ls="none", marker="x",
                   label="saturated"),
        plt.Line2D([], [], color="#555", ls="none", marker="v", mfc="white",
                   label="measured, unavailable metric"),
    ]


def mark_excluded_cell(ax, ti, pi, grade, value_label=None):
    sym = EXCLUDED_MARK.get(grade)
    if sym is None:
        return
    ax.add_patch(plt.Rectangle((ti - 0.5, pi - 0.5), 1, 1, facecolor="none",
                               edgecolor="#b0b0b0", hatch="///", lw=0,
                               zorder=2))
    if value_label is None:
        ax.text(ti, pi, sym, ha="center", va="center", fontsize=9,
                color="#333", zorder=3)
    else:
        ax.text(ti, pi, value_label, ha="center", va="center", fontsize=7,
                color="#333", zorder=3)
        ax.text(ti - 0.34, pi - 0.30, sym, ha="left", va="top", fontsize=6,
                color="#333", zorder=4)


def mark_relative_excluded_cell(ax, ti, pi, rows, metric, baseline, candidate,
                                higher_better):
    grade, value, _, _ = graded_relative_cell(
        rows, metric, baseline, candidate, higher_better)
    label = f"{value:+.0f}" if value == value else None
    mark_excluded_cell(ax, ti, pi, grade, label)


def finish(fig, out):
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def prepare_output_dir(outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.svg", "*.pdf"):
        for path in outdir.rglob(pattern):
            path.unlink()
    for path in sorted((p for p in outdir.rglob("*") if p.is_dir()),
                       key=lambda p: len(p.parts), reverse=True):
        try:
            path.rmdir()
        except OSError:
            pass
    return outdir


def metric_value_label(metric, value):
    if value != value:
        return ""
    if metric == "success_mops":
        return f"{value:.1f}"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 10_000:
        return f"{value / 1_000:.0f}k"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}k"
    return f"{value:.0f}"


def instant_floor_ns(rows, machine):
    values = [
        r.get("_instant_floor_ns") for r in rows
        if r.get("machine") == machine and r.get("_instant_floor_ns") is not None
    ]
    return values[0] if values else None


def winner_value_label(metric, value, floor_ns):
    if (floor_ns is not None and metric in LATENCY_FIELDS and
            value == value and value <= 2 * floor_ns):
        return "floor"
    return metric_value_label(metric, value)


def common_pin(machine, mix, cross, util, pool=None, thread=None, cls=None):
    pin = dict(machine=machine, mix=mix, cross_cpu=cross, util_peak_pct=util)
    if pool is not None:
        pin["pool_frames"] = pool
    if thread is not None:
        pin["threads"] = thread
    if cls is not None:
        pin["class"] = cls
    return pin


def best_candidate(rows, cs, metric, cls, higher_better, pin):
    best = None
    best_val = nan
    for cand in cs:
        alloc, wrapper = cand
        value = cellval(rows, metric, alloc=alloc, wrapper=wrapper,
                        **pin, **{"class": cls})
        if value != value:
            continue
        if best is None:
            best, best_val = cand, value
        elif higher_better and value > best_val:
            best, best_val = cand, value
        elif not higher_better and value < best_val:
            best, best_val = cand, value
    return best, best_val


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


def draw_candidate_split_cell(ax, x, y, winners):
    if len(winners) <= 1:
        return
    width = 1.0 / len(winners)
    for i, cand in enumerate(winners):
        ax.add_patch(plt.Rectangle(
            (x - 0.5 + i * width, y - 0.5), width, 1.0,
            facecolor=candidate_color(cand), edgecolor="none", zorder=2))
    ax.add_patch(plt.Rectangle(
        (x - 0.5, y - 0.5), 1.0, 1.0, facecolor="none",
        edgecolor="#ffffff", lw=0.35, alpha=0.8, zorder=3))


def text_color_for(color):
    r, g, b = to_rgb(color)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.47 else "black"


def metric_has_data(rows, metric, cand, machine, mix, cross, util=None):
    alloc, wrapper = cand
    return any(
        r.get(metric) is not None
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") == mix
        and r.get("cross_cpu") == cross
        and (util is None or r.get("util_peak_pct") == util)
        and r.get("alloc") == alloc
        and r.get("wrapper") == wrapper
    )


def operating_points(rows, machine):
    points = {
        (r.get("mix"), r.get("cross_cpu"), r.get("util_peak_pct"))
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") not in (None, "")
        and r.get("cross_cpu") is not None
        and r.get("util_peak_pct") is not None
    }
    mix_order = {m: i for i, m in enumerate(("base", "kernel", "huge"))}
    return sorted(points, key=lambda p: (mix_order.get(p[0], 99),
                                         float(p[1]), float(p[2])))


def tag_for(rows, machines, machine, mix, cross, util):
    all_cross = distinct(rows, "cross_cpu")
    all_util = distinct(rows, "util_peak_pct")
    parts = [mix]
    if len(all_cross) > 1:
        parts.append(f"c{safe_num(cross)}")
    if len(all_util) > 1:
        parts.append(f"u{safe_num(util)}")
    if len(machines) > 1:
        parts.append(str(machine))
    return "_".join(parts)


def status_valid_pct(rows, **pin):
    """Share of matched rows that are structurally valid, for the health views."""
    matched, _ = matching_rows(rows, quality="all", **pin)
    if not matched:
        return nan
    return 100.0 * sum(bool(r.get("_status_ok")) for r in matched) / len(matched)


# --- Shared figures ---------------------------------------------------------
# The candidate-vs-thread performance, winner-map, and workload-health renders
# are identical across the fixed-thread sweeps; the sweep-specific scripts vary
# only the swept axis, so they live here and are parameterised by the caller.


def render_winner_map(rows, cs, ys, threads, out, *, pin_fn, y_ticklabels,
                      y_axis_note, suptitle, floor_ns,
                      winner_fn=winner_candidates, fig_width=6.9,
                      row_height=2.15, cell_fontsize=6, legend_fontsize=6,
                      y_ticklabel_fontsize=None, percentiles=None,
                      metrics=None):
    """Categorical best-candidate heatmap over a swept `ys` axis x threads.

    `pin_fn(y, thread)` builds the cell pin; `winner_fn` scores the candidates
    (defaulting to the shared grader). One panel row per headline metric.

    `percentiles` is an optional list of `(metric, header)` tuples: when given,
    each latency panel is repeated once per entry as a column (e.g. p50, p99,
    p999 side by side), overriding the metric baked into `PERF_METRICS`.
    Defaults to a single column that uses each metric's own field.

    `metrics` optionally overrides the default PERF_METRICS row set while
    keeping the same tuple shape.
    """
    metric_specs = metrics or PERF_METRICS
    cols = percentiles or [(None, None)]
    ncols = len(cols)
    cmap = ListedColormap([candidate_color(c) for c in cs])
    cmap.set_bad("#e6e6e6")
    norm = BoundaryNorm(np.arange(-0.5, len(cs) + 0.5, 1), cmap.N)
    panel_w = fig_width if ncols == 1 else 3.6
    fig = plt.figure(
        figsize=(panel_w * ncols + (1.4 if ncols > 1 else 0),
                 row_height * len(metric_specs) + 1.0))
    gs = fig.add_gridspec(len(metric_specs), ncols)
    last_ri = len(metric_specs) - 1

    def draw_panel(ax, metric, cls, higher, *, show_yticklabels, ylabel,
                   title, xlabel):
        grid = np.full((len(ys), len(threads)), nan)
        winners = [[[] for _ in threads] for _ in ys]
        values = [[nan for _ in threads] for _ in ys]
        for yi, y in enumerate(ys):
            for xi, thread in enumerate(threads):
                cell_winners, value = winner_fn(
                    rows, cs, metric, cls, higher, pin_fn(y, thread))
                if not cell_winners:
                    continue
                winners[yi][xi] = cell_winners
                grid[yi][xi] = cs.index(cell_winners[0])
                values[yi][xi] = value
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto",
                  interpolation="nearest")
        ax.set_xticks(range(len(threads)))
        ax.set_xticklabels([int(t) for t in threads])
        ax.set_yticks(range(len(ys)))
        if show_yticklabels:
            if y_ticklabel_fontsize is None:
                ax.set_yticklabels(y_ticklabels)
            else:
                ax.set_yticklabels(y_ticklabels, fontsize=y_ticklabel_fontsize)
        else:
            ax.set_yticklabels([])
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=8)
        if xlabel:
            ax.set_xlabel("threads")
        for yi in range(len(ys)):
            for xi in range(len(threads)):
                if grid[yi][xi] != grid[yi][xi]:
                    continue
                cell_winners = winners[yi][xi]
                cand = cell_winners[0]
                draw_candidate_split_cell(ax, xi, yi, cell_winners)
                text = winner_value_label(metric, values[yi][xi], floor_ns)
                bbox = (dict(facecolor="white", alpha=0.55, edgecolor="none",
                             pad=0.25)
                        if len(cell_winners) > 1 else None)
                ax.text(xi, yi, text, ha="center", va="center",
                        fontsize=cell_fontsize,
                        color=("#111" if len(cell_winners) > 1
                               else text_color_for(candidate_color(cand))),
                        bbox=bbox, zorder=4)
        if title is not None:
            ax.set_title(title, fontsize=9)

    legend_ax = None
    for ri, (label, cls, base_metric, unit, higher, _) in enumerate(metric_specs):
        direction = "higher" if higher else "lower"
        is_latency = base_metric in LATENCY_FIELDS
        if is_latency and ncols > 1:
            # One winner map per percentile, side by side.
            for ci, (col_metric, header) in enumerate(cols):
                ax = fig.add_subplot(gs[ri, ci])
                draw_panel(
                    ax, col_metric or base_metric, cls, higher,
                    show_yticklabels=(ci == 0),
                    ylabel=(f"{cls}\n{y_axis_note}" if ci == 0 else None),
                    title=(f"{header}\nbest {unit}; {direction} is better"
                           if ri == 0 else None),
                    xlabel=(ri == last_ri))
                if ri == 0 and ci == ncols - 1:
                    legend_ax = ax
        else:
            # Non-latency metrics (throughput) and single-column mode span the
            # full width; percentiles do not apply to them.
            ax = fig.add_subplot(gs[ri, :])
            row_label = label if (ncols == 1 or not is_latency) else cls
            draw_panel(
                ax, base_metric, cls, higher,
                show_yticklabels=True,
                ylabel=f"{row_label}\n{y_axis_note}",
                title=f"best {unit}; {direction} is better",
                xlabel=(ri == last_ri))
            if ri == 0:
                legend_ax = ax
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=candidate_color(c),
                      label=candidate_label(c))
        for c in cs
    ]
    legend_ax.legend(handles=handles, fontsize=legend_fontsize, frameon=False,
                     bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.suptitle(suptitle, fontsize=10)
    finish(fig, out)


def fig_candidate_comparison(rows, machine, mix, cross, util, out, *,
                             group=None, stat="p99"):
    """Absolute performance curves over the primary pool x thread grid.

    When `group` is set ("depot" or "native"), only that wrapper regime's
    candidates are drawn, so the figure declutters into a same-tier backend
    comparison (depot) or the native landscape (bare + lf/lk anchors).

    With `stat="tail"` each latency panel additionally shades the p50..p999
    spread behind the p99 line, exposing the depot bimodality (p50 floor) and
    the deep refill/scan tail (p999) that p99 alone hides. It is restricted to
    the `TAIL_ALLOCS` finalists so the overlapping bands stay readable.
    """
    tail = stat == "tail"
    pools = op_pools(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    all_cs = candidates(rows, machine, mix, cross, util)
    cs = all_cs
    if group is not None:
        cs = [c for c in all_cs if candidate_group(c) == group]
        if group == "depot":
            # Draw the bare lock-free llfree anchor alongside its depot form so
            # the depot figure exposes what the depot wrapper adds over llfree
            # lf directly (same colour, dash-dot line via candidate_line).
            anchor = ("llfree", "lf")
            if anchor in all_cs and anchor not in cs:
                cs = sorted(cs + [anchor], key=candidate_sort_key)
    if tail:
        cs = [c for c in cs if c[0] in TAIL_ALLOCS]
    if not cs:
        return
    fig, axes = plt.subplots(len(PERF_METRICS), len(pools),
                             figsize=(3.25 * len(pools) + 1.0,
                                      2.45 * len(PERF_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    xs = range(len(threads))
    for ri, (label, cls, metric, unit, _, logy) in enumerate(PERF_METRICS):
        band = tail and unit == "ns"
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
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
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
                            label=candidate_label(cand), show_spread=not band)
            if logy and had_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(PERF_METRICS) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    extra = grade_proxies()
    if tail:
        extra = [plt.Rectangle((0, 0), 1, 1, facecolor="#888", alpha=0.3,
                               edgecolor="none", label="p50–p999 spread")]
    axes[0][0].legend(handles=handles + extra, fontsize=5.7,
                      frameon=False, ncol=2)
    scope = f" — {GROUP_DESC[group]}" if group is not None else ""
    legend_note = (
        "Line = p99; shaded band = p50 (typical) to p999 (deep tail)."
        if tail else
        "Solid = comparison-grade; dashed/open = low-confidence; "
        "x = saturated; triangle = measured but unavailable metric."
    )
    fig.suptitle(
        f"Allocator selection performance{scope} ({machine}, mix={mix}, "
        f"cross={fmt_num(cross)}%, target fill={fmt_num(util)}%). "
        + legend_note,
        fontsize=10,
    )
    finish(fig, out)


def fig_winner_map(rows, machine, mix, cross, util, out):
    """Categorical best-candidate map for the headline metrics."""
    pools = op_pools(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs = candidates(rows, machine, mix, cross, util)
    render_winner_map(
        rows, cs, pools, threads, out,
        pin_fn=lambda pool, thread: common_pin(machine, mix, cross, util, pool,
                                                thread),
        y_ticklabels=[int(p) for p in pools], y_axis_note="pool frames",
        floor_ns=instant_floor_ns(rows, machine),
        percentiles=[("p50_ns", "p50"), ("p99_ns", "p99"),
                     ("p999_ns", "p999")],
        suptitle=(
            f"Winner map ({machine}, mix={mix}, cross={fmt_num(cross)}%, "
            f"target fill={fmt_num(util)}%). Columns are p50 / p99 / p999. "
            "Gray cells have no comparison-grade candidate; split cells are "
            "exact ties; floor = latency at or below 2x the measured timer "
            "floor."),
    )


def fig_workload_health(rows, machine, mix, cross, util, out):
    """Show why cells are excluded from performance comparisons."""
    pools = op_pools(rows, machine, mix, cross, util)
    threads = op_threads(rows, machine, mix, cross, util)
    cs = candidates(rows, machine, mix, cross, util)
    fig, axes = plt.subplots(len(HEALTH_METRICS), len(pools),
                             figsize=(3.25 * len(pools) + 1.0,
                                      2.35 * len(HEALTH_METRICS) + 0.7),
                             squeeze=False, sharex=True)
    xs = range(len(threads))
    for ri, (label, metric, unit, ref, fill_band) in enumerate(HEALTH_METRICS):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            if fill_band:
                ax.axhspan(util - MAX_TARGET_FILL_ERROR_PP,
                           util + MAX_TARGET_FILL_ERROR_PP,
                           color="#2ca02c", alpha=0.10, lw=0)
                ref = util
            if metric == "handoff_actual_pct":
                ref = cross
            if ref is not None:
                ax.axhline(ref, color="#aa4444", lw=0.8, ls=":")
            for cand in cs:
                alloc, wrapper = cand
                ys, ex_x, ex_y = [], [], []
                for ti, thread in enumerate(threads):
                    pin = dict(alloc=alloc, wrapper=wrapper,
                               pool_frames=pool, threads=thread,
                               machine=machine, mix=mix, cross_cpu=cross,
                               util_peak_pct=util, **{"class": "base alloc"})
                    y = cellval(rows, metric, quality="status", **pin)
                    ys.append(y)
                    if not perf_eligible(rows, **pin):
                        ex_x.append(ti)
                        ex_y.append(y)
                ax.plot(xs, ys, marker="o", ms=3.4,
                        color=candidate_color(cand),
                        ls=candidate_line(cand),
                        label=candidate_label(cand))
                good_ex = [(x, y) for x, y in zip(ex_x, ex_y) if y == y]
                if good_ex:
                    ax.scatter([x for x, _ in good_ex], [y for _, y in good_ex],
                               facecolors="none",
                               edgecolors=candidate_color(cand), marker="o",
                               s=50, linewidths=1.1, zorder=4)
            ax.set_ylim(-2, 103)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(HEALTH_METRICS) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label}\n({unit})", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    ring = plt.Line2D([], [], color="#555", marker="o", ls="none",
                      mfc="white", label="excluded from performance")
    axes[0][0].legend(handles=handles + [ring], fontsize=5.8,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Workload health ({machine}, mix={mix}, cross={fmt_num(cross)}%, "
        f"target fill={fmt_num(util)}%). Dotted = target/threshold; green band "
        f"= fill tolerance (+/-{MAX_TARGET_FILL_ERROR_PP:g} pp); hollow rings "
        "mark cells dropped from performance figures.",
        fontsize=10,
    )
    finish(fig, out)
