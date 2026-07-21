#!/usr/bin/env python3
"""Shared loader, grading, and rendering helpers for regioned_sweep plots.

The regioned workload CSVs use the same workload metrics as selection_sweep,
but the candidate identity is the wrapper string: plain summary, summary under
the lazy depot, regioned summary at a region count/layout, and regioned summary
with the depot behind each region. This module keeps those semantics in one
place so every regioned plotter grades and labels cells the same way.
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
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb

from plot_util import Grader

NUM = (
    "regions", "pool_frames", "threads", "cross_cpu",
    "handoff_actual_pct", "free_handoffs", "free_decisions",
    "rep", "seed", "observed", "samples",
    "p50_ns", "p99_ns", "p999_ns", "max_ns",
    "attempt_mops", "success_mops", "workload_iter_mops",
    "base_alloc_attempts", "base_alloc_successes",
    "multi_alloc_attempts", "multi_alloc_successes",
    "huge_alloc_attempts", "huge_alloc_successes",
    "hp_success_pct", "alloc_fail", "prefill_fill_pct", "mean_fill_pct",
    "p50_fill_pct", "p95_fill_pct", "peak_fill_pct", "final_fill_pct",
    "int_frag_bytes", "ext_frag_ratio", "int_frag_ratio",
    "util_peak_pct", "death_pct", "multi_min_order", "multi_max_order",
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
    "alloc", "wrapper", "regions", "layout", "pool_frames", "threads",
    "mix", "cross_cpu", "flow", "class", "machine", "util_peak_pct",
    "rep", "seed",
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

PERF_METRICS = [
    ("base alloc p99", "base alloc", "p99_ns", "ns", False, True),
    ("multi alloc p99", "multi alloc", "p99_ns", "ns", False, True),
    ("huge alloc p99", "huge alloc", "p99_ns", "ns", False, True),
    ("base free p99", "base free", "p99_ns", "ns", False, True),
    ("successful throughput", "multi alloc", "success_mops",
     "million ops/s", True, False),
]

# Pure mixes exercise a single size class, so every cross-class panel in the
# standard comparison is empty. Keep only the mix's own alloc/free latency plus
# the workload throughput (identical across classes, read off the alloc row).
PURE_MIXES = ("base", "multi", "huge")


def pure_mix_metrics(mix):
    return [
        (f"{mix} alloc p99", f"{mix} alloc", "p99_ns", "ns", False, True),
        (f"{mix} free p99", f"{mix} free", "p99_ns", "ns", False, True),
        ("successful throughput", f"{mix} alloc", "success_mops",
         "million ops/s", True, False),
    ]


FLOW_METRICS = [
    ("base free p99", "base free", "p99_ns", "ns", False, True),
    ("base free p99.9", "base free", "p999_ns", "ns", False, True),
    ("base alloc p99", "base alloc", "p99_ns", "ns", False, True),
    ("successful throughput", "multi alloc", "success_mops",
     "million ops/s", True, False),
]

HEALTH_METRICS = [
    ("successful operations", "operation_success_pct", "%",
     MIN_OPERATION_SUCCESS_PCT, False),
    ("huge allocation success", "hp_success_pct", "%", None, False),
    ("achieved mean fill", "mean_fill_pct", "%", None, True),
    ("achieved cross-region", "handoff_actual_pct", "%", None, False),
]

EXCLUDED_MARK = {"saturated": "x", "low": "~", "healthy": "!="}

REGIONED_COLOR = {
    1: "#9ecae1",
    2: "#3182bd",
    4: "#08519c",
    8: "#08306b",
    16: "#041b3d",
}
REGIONED_DEPOT_COLOR = {
    1: "#fdd0a2",
    2: "#fdae6b",
    4: "#f16913",
    8: "#a63603",
    16: "#5f2100",
}
BASELINE_COLOR = {
    "bare": "#7f7f7f",
    "depot": "#2ca02c",
}
FALLBACK_COLORS = (
    "#17becf", "#bcbd22", "#e377c2", "#4c78a8", "#f58518", "#54a24b",
)

# Match selection_sweep's primary performance split: keep same-wrapper-regime
# comparisons readable while winner maps and relative-region maps stay combined.
CANDIDATE_GROUPS = ("depot", "native")
GROUP_DESC = {
    "depot": "depot-backed wrappers",
    "native": "native wrappers",
}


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


def parse_wrapper(wrapper):
    """Return (family, regions, layout, has_depot) for a wrapper label."""
    if wrapper == "bare":
        return "bare", 1.0, "none", False
    if wrapper.startswith("depot-"):
        return "depot", 1.0, "none", True
    if wrapper.startswith("regioned-r"):
        rest = wrapper[len("regioned-r"):]
        region_s, _, tail = rest.partition("-")
        has_depot = tail.endswith("+depot")
        layout = tail[:-len("+depot")] if has_depot else tail
        family = "regioned+depot" if has_depot else "regioned"
        return family, float(region_s), layout, has_depot
    return wrapper, nan, "", False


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

                family, cand_regions, cand_layout, has_depot = parse_wrapper(
                    r.get("wrapper", "")
                )
                r["_family"] = family
                r["_candidate_regions"] = cand_regions
                r["_candidate_layout"] = cand_layout
                r["_has_depot"] = has_depot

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


def fmt_num(v):
    if v is None or v != v:
        return "na"
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:g}"


def safe_num(v):
    s = fmt_num(v)
    return s.replace(".", "p").replace("-", "m")


def wrapper_sort_key(wrapper):
    family, regions, layout, has_depot = parse_wrapper(wrapper)
    family_rank = {
        "bare": 0,
        "depot": 1,
        "regioned": 2,
        "regioned+depot": 3,
    }.get(family, 9)
    layout_rank = {"none": 0, "equal": 1, "asym": 2}.get(layout, 9)
    return family_rank, regions if regions == regions else 999, layout_rank, wrapper


def candidate_wrappers(rows, **pin):
    wrappers = {
        r["wrapper"] for r in rows
        if r.get("wrapper") not in (None, "")
        and all(r.get(k) == v for k, v in pin.items())
    }
    return sorted(wrappers, key=wrapper_sort_key)


def regioned_wrappers(rows, **pin):
    return [
        w for w in candidate_wrappers(rows, **pin)
        if parse_wrapper(w)[0].startswith("regioned")
    ]


def candidate_group(wrapper):
    return "depot" if parse_wrapper(wrapper)[3] else "native"


def baseline_wrapper(rows, wants_depot, **pin):
    cs = candidate_wrappers(rows, **pin)
    if wants_depot:
        for w in cs:
            if parse_wrapper(w)[0] == "depot":
                return w
    return "bare" if "bare" in cs else None


def candidate_label(wrapper):
    family, regions, layout, has_depot = parse_wrapper(wrapper)
    if family == "bare":
        return "bare"
    if family == "depot":
        return "depot"
    if family.startswith("regioned"):
        layout_note = "" if layout == "equal" else f" {layout}"
        depot_note = " + depot" if has_depot else ""
        return f"r{int(regions)}{layout_note}{depot_note}"
    return wrapper


def candidate_short(wrapper):
    family, regions, layout, has_depot = parse_wrapper(wrapper)
    if family == "bare":
        return "bare"
    if family == "depot":
        return "depot"
    if family.startswith("regioned"):
        base = f"r{int(regions)}"
        if layout == "asym":
            base += "a"
        if has_depot:
            base += "+d"
        return base
    return wrapper[:8]


def lighten(color, amount=0.45):
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount,
            b + (1 - b) * amount)


def candidate_color(wrapper):
    family, regions, layout, _ = parse_wrapper(wrapper)
    if family in BASELINE_COLOR:
        return BASELINE_COLOR[family]
    if family == "regioned":
        color = REGIONED_COLOR.get(int(regions))
    elif family == "regioned+depot":
        color = REGIONED_DEPOT_COLOR.get(int(regions))
    else:
        color = None
    if color is None:
        color = FALLBACK_COLORS[sum(ord(ch) for ch in wrapper)
                                % len(FALLBACK_COLORS)]
    return lighten(color, 0.25) if layout == "asym" else color


def candidate_line(wrapper):
    family, _, layout, _ = parse_wrapper(wrapper)
    if family == "bare":
        return ":"
    if family == "depot":
        return "-."
    if layout == "asym":
        return (0, (4, 2, 1, 2))
    if family == "regioned+depot":
        return "--"
    return "-"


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


def mark_excluded_cell(ax, xi, yi, grade, value_label=None):
    sym = EXCLUDED_MARK.get(grade)
    if sym is None:
        return
    ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1,
                               facecolor="none", edgecolor="#b0b0b0",
                               hatch="///", lw=0, zorder=2))
    if value_label is None:
        ax.text(xi, yi, sym, ha="center", va="center", fontsize=9,
                color="#333", zorder=3)
    else:
        ax.text(xi, yi, value_label, ha="center", va="center", fontsize=7,
                color="#333", zorder=3)
        ax.text(xi - 0.34, yi - 0.30, sym, ha="left", va="top", fontsize=6,
                color="#333", zorder=4)


def mark_relative_excluded_cell(ax, xi, yi, rows, metric, baseline,
                                candidate, higher_better):
    grade, value, _, _ = graded_relative_cell(
        rows, metric, baseline, candidate, higher_better)
    label = f"{value:+.0f}" if value == value else None
    mark_excluded_cell(ax, xi, yi, grade, label)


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


def text_color_for(color):
    r, g, b = to_rgb(color)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.47 else "black"


def draw_candidate_split_cell(ax, x, y, winners):
    if len(winners) <= 1:
        return
    width = 1.0 / len(winners)
    for i, wrapper in enumerate(winners):
        ax.add_patch(plt.Rectangle(
            (x - 0.5 + i * width, y - 0.5), width, 1.0,
            facecolor=candidate_color(wrapper), edgecolor="none", zorder=2))
    ax.add_patch(plt.Rectangle(
        (x - 0.5, y - 0.5), 1.0, 1.0, facecolor="none",
        edgecolor="#ffffff", lw=0.35, alpha=0.8, zorder=3))


def winner_candidates(rows, wrappers, metric, cls, higher_better, pin):
    scored = []
    for wrapper in wrappers:
        value = cellval(rows, metric, wrapper=wrapper,
                        **pin, **{"class": cls})
        if value == value:
            scored.append((value, wrapper))
    if not scored:
        return [], nan
    best_val = (max(v for v, _ in scored) if higher_better
                else min(v for v, _ in scored))
    return [w for value, w in scored if value == best_val], best_val


def render_winner_map(rows, wrappers, ys, threads, out, *, pin_fn,
                      y_ticklabels, y_axis_note, suptitle, floor_ns,
                      metrics=PERF_METRICS, fig_width=7.4, row_height=2.15,
                      cell_fontsize=6, legend_fontsize=6,
                      y_ticklabel_fontsize=None):
    cmap = ListedColormap([candidate_color(w) for w in wrappers])
    cmap.set_bad("#e6e6e6")
    norm = BoundaryNorm(np.arange(-0.5, len(wrappers) + 0.5, 1), cmap.N)
    fig, axes = plt.subplots(len(metrics), 1,
                             figsize=(fig_width,
                                      row_height * len(metrics) + 1.0),
                             squeeze=False)
    for ri, (label, cls, metric, unit, higher, _) in enumerate(metrics):
        ax = axes[ri][0]
        grid = np.full((len(ys), len(threads)), nan)
        winners = [[[] for _ in threads] for _ in ys]
        values = [[nan for _ in threads] for _ in ys]
        for yi, y in enumerate(ys):
            for xi, thread in enumerate(threads):
                cell_winners, value = winner_candidates(
                    rows, wrappers, metric, cls, higher, pin_fn(y, thread))
                if not cell_winners:
                    continue
                winners[yi][xi] = cell_winners
                grid[yi][xi] = wrappers.index(cell_winners[0])
                values[yi][xi] = value
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto",
                  interpolation="nearest")
        ax.set_xticks(range(len(threads)))
        ax.set_xticklabels([int(t) for t in threads])
        ax.set_yticks(range(len(ys)))
        if y_ticklabel_fontsize is None:
            ax.set_yticklabels(y_ticklabels)
        else:
            ax.set_yticklabels(y_ticklabels, fontsize=y_ticklabel_fontsize)
        ax.set_ylabel(f"{label}\n{y_axis_note}", fontsize=8)
        if ri == len(metrics) - 1:
            ax.set_xlabel("threads")
        for yi in range(len(ys)):
            for xi in range(len(threads)):
                if grid[yi][xi] != grid[yi][xi]:
                    continue
                cell_winners = winners[yi][xi]
                wrapper = cell_winners[0]
                draw_candidate_split_cell(ax, xi, yi, cell_winners)
                text = winner_value_label(metric, values[yi][xi], floor_ns)
                bbox = (dict(facecolor="white", alpha=0.55, edgecolor="none",
                             pad=0.25)
                        if len(cell_winners) > 1 else None)
                ax.text(xi, yi, text, ha="center", va="center",
                        fontsize=cell_fontsize,
                        color=("#111" if len(cell_winners) > 1
                               else text_color_for(candidate_color(wrapper))),
                        bbox=bbox, zorder=4)
        ax.set_title(f"best {unit}; {'higher' if higher else 'lower'} is better",
                     fontsize=9)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=candidate_color(w),
                      label=candidate_label(w))
        for w in wrappers
    ]
    axes[0][0].legend(handles=handles, fontsize=legend_fontsize,
                      frameon=False, bbox_to_anchor=(1.02, 1.0),
                      loc="upper left")
    fig.suptitle(suptitle, fontsize=10)
    finish(fig, out)


def context_rows(rows, machine, mix=None, cross=None, flow=None, util=None,
                 pool=None):
    out = [r for r in rows if r.get("machine") == machine]
    if mix is not None:
        out = [r for r in out if r.get("mix") == mix]
    if cross is not None:
        out = [r for r in out if r.get("cross_cpu") == cross]
    if flow is not None:
        out = [r for r in out if r.get("flow") == flow]
    if util is not None:
        out = [r for r in out if r.get("util_peak_pct") == util]
    if pool is not None:
        out = [r for r in out if r.get("pool_frames") == pool]
    return out


def operating_points(rows, machine):
    points = {
        (r.get("mix"), r.get("cross_cpu"), r.get("flow"),
         r.get("util_peak_pct"))
        for r in rows
        if r.get("machine") == machine
        and r.get("mix") not in (None, "")
        and r.get("cross_cpu") is not None
        and r.get("flow") not in (None, "")
        and r.get("util_peak_pct") is not None
    }
    mix_order = {
        m: i for i, m in enumerate(
            ("base", "multi", "kernel", "huge", "huge-heavy")
        )
    }
    flow_order = {"symmetric": 0, "directional": 1}
    return sorted(points, key=lambda p: (mix_order.get(p[0], 99),
                                         float(p[1]),
                                         flow_order.get(p[2], 99),
                                         float(p[3])))


def context_pools(rows, machine, mix, cross, flow, util):
    return distinct(context_rows(rows, machine, mix, cross, flow, util),
                    "pool_frames")


def context_threads(rows, machine, mix, cross, flow, util, pool=None):
    return distinct(context_rows(rows, machine, mix, cross, flow, util, pool),
                    "threads")


def context_crosses(rows, machine, mix, flow, util, pool=None):
    return distinct(context_rows(rows, machine, mix=mix, flow=flow, util=util,
                                 pool=pool), "cross_cpu")


def tag_for(rows, machines, machine, mix, cross, flow, util):
    parts = [mix]
    if len(distinct(rows, "cross_cpu")) > 1:
        parts.append(f"c{safe_num(cross)}")
    if len(distinct(rows, "flow")) > 1:
        parts.append(flow)
    if len(distinct(rows, "util_peak_pct")) > 1:
        parts.append(f"u{safe_num(util)}")
    if len(machines) > 1:
        parts.append(str(machine))
    return "_".join(parts)


def context_tag(rows, machines, machine, cross, flow, util, prefix):
    """Same distinguishing suffixes as tag_for, but mix-agnostic.

    Used for figures that span several mixes at one operating point.
    """
    parts = [prefix]
    if len(distinct(rows, "cross_cpu")) > 1:
        parts.append(f"c{safe_num(cross)}")
    if len(distinct(rows, "flow")) > 1:
        parts.append(flow)
    if len(distinct(rows, "util_peak_pct")) > 1:
        parts.append(f"u{safe_num(util)}")
    if len(machines) > 1:
        parts.append(str(machine))
    return "_".join(parts)


def pin(machine, mix, cross, flow, util, pool=None, thread=None, cls=None):
    out = dict(machine=machine, mix=mix, cross_cpu=cross, flow=flow,
               util_peak_pct=util)
    if pool is not None:
        out["pool_frames"] = pool
    if thread is not None:
        out["threads"] = thread
    if cls is not None:
        out["class"] = cls
    return out


def status_valid_pct(rows, **cell_pin):
    matched, _ = matching_rows(rows, quality="all", **cell_pin)
    if not matched:
        return nan
    return 100.0 * sum(bool(r.get("_status_ok")) for r in matched) / len(matched)


def fig_candidate_comparison(rows, machine, mix, cross, flow, util, out,
                             metrics=PERF_METRICS, *, group=None,
                             stat="p99"):
    """Absolute performance curves over the primary pool x thread grid.

    With `group` set ("depot" or "native"), only that wrapper regime's
    candidates are drawn. With `stat="tail"`, latency panels keep the p99 line
    and shade each candidate's p50..p999 spread behind it.
    """
    tail = stat == "tail"
    pools = context_pools(rows, machine, mix, cross, flow, util)
    threads = context_threads(rows, machine, mix, cross, flow, util)
    all_wrappers = candidate_wrappers(rows, machine=machine, mix=mix,
                                      cross_cpu=cross, flow=flow,
                                      util_peak_pct=util)
    wrappers = all_wrappers
    if group is not None:
        wrappers = [w for w in all_wrappers if candidate_group(w) == group]
    if not pools or not threads or not wrappers:
        print(f"skip {out} - no data")
        return
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.55 * len(pools) + 1.0,
                                      2.45 * len(metrics) + 0.7),
                             squeeze=False, sharex=True)
    xs = range(len(threads))
    for ri, (label, cls, metric, unit, _, logy) in enumerate(metrics):
        band = tail and unit == "ns"
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            had_positive = False
            for wrapper in wrappers:
                cell_pin = dict(
                    alloc="summary", wrapper=wrapper,
                    **pin(machine, mix, cross, flow, util, pool, cls=cls))
                cells = [
                    graded_cell(rows, metric, threads=thread, **cell_pin)
                    for thread in threads
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                if band:
                    lo = [
                        graded_cell(rows, "p50_ns", threads=thread,
                                    **cell_pin)[1]
                        for thread in threads
                    ]
                    hi = [
                        graded_cell(rows, "p999_ns", threads=thread,
                                    **cell_pin)[1]
                        for thread in threads
                    ]
                    ax.fill_between(list(xs), lo, hi,
                                    color=candidate_color(wrapper), alpha=0.13,
                                    lw=0, zorder=1)
                plot_graded(ax, xs, cells, candidate_color(wrapper),
                            ls=candidate_line(wrapper),
                            label=candidate_label(wrapper),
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
    if tail:
        extra = [plt.Rectangle((0, 0), 1, 1, facecolor="#888", alpha=0.3,
                               edgecolor="none", label="p50-p999 spread")]
    axes[0][0].legend(handles=handles + extra, fontsize=5.6,
                      frameon=False, ncol=2)
    scope = f" - {GROUP_DESC[group]}" if group is not None else ""
    legend_note = (
        "Line = p99; shaded band = p50 (typical) to p999 (deep tail)."
        if tail else
        "Solid = comparison-grade; dashed/open = low-confidence; x = "
        "saturated; triangle = measured but unavailable metric."
    )
    fig.suptitle(
        f"Regioned-wrapper performance{scope} ({machine}, mix={mix}, "
        f"cross={fmt_num(cross)}%, flow={flow}, target fill={fmt_num(util)}%). "
        + legend_note,
        fontsize=10,
    )
    finish(fig, out)


def fig_pure_mix_comparison(rows, machine, cross, flow, util, out, *,
                            mixes=PURE_MIXES, stat="p99"):
    """One combined performance figure for the pure, single-class mixes.

    Each pure mix touches only its own size class, so the cross-class panels in
    the standard comparison are blank. With a single pool size the pool axis
    collapses, freeing the column axis to carry the pure mixes side by side:
    rows are alloc p99, free p99, and successful throughput; each column is a
    mix and draws only that mix's own class. `stat="tail"` shades the
    p50..p999 spread behind each latency line.
    """
    tail = stat == "tail"
    categories = [
        ("alloc p99", "alloc", "p99_ns", "ns", True),
        ("free p99", "free", "p99_ns", "ns", True),
        ("successful throughput", "alloc", "success_mops",
         "million ops/s", False),
    ]
    cols = []
    for mix in mixes:
        pools = context_pools(rows, machine, mix, cross, flow, util)
        threads = context_threads(rows, machine, mix, cross, flow, util)
        wrappers = candidate_wrappers(rows, machine=machine, mix=mix,
                                      cross_cpu=cross, flow=flow,
                                      util_peak_pct=util)
        if pools and threads and wrappers:
            cols.append((mix, pools[0], threads, wrappers))
    if not cols:
        print(f"skip {out} - no data")
        return
    fig, axes = plt.subplots(len(categories), len(cols),
                             figsize=(3.55 * len(cols) + 1.0,
                                      2.45 * len(categories) + 0.7),
                             squeeze=False, sharex="col")
    for ri, (label, suffix, metric, unit, logy) in enumerate(categories):
        band = tail and unit == "ns"
        for ci, (mix, pool, threads, wrappers) in enumerate(cols):
            ax = axes[ri][ci]
            xs = range(len(threads))
            cls = f"{mix} {suffix}"
            had_positive = False
            for wrapper in wrappers:
                cell_pin = dict(
                    alloc="summary", wrapper=wrapper,
                    **pin(machine, mix, cross, flow, util, pool, cls=cls))
                cells = [
                    graded_cell(rows, metric, threads=thread, **cell_pin)
                    for thread in threads
                ]
                had_positive |= any(c[1] == c[1] and c[1] > 0 for c in cells)
                if band:
                    lo = [
                        graded_cell(rows, "p50_ns", threads=thread,
                                    **cell_pin)[1]
                        for thread in threads
                    ]
                    hi = [
                        graded_cell(rows, "p999_ns", threads=thread,
                                    **cell_pin)[1]
                        for thread in threads
                    ]
                    ax.fill_between(list(xs), lo, hi,
                                    color=candidate_color(wrapper), alpha=0.13,
                                    lw=0, zorder=1)
                plot_graded(ax, xs, cells, candidate_color(wrapper),
                            ls=candidate_line(wrapper),
                            label=candidate_label(wrapper),
                            show_spread=not band)
            if logy and had_positive:
                ax.set_yscale("log")
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"mix: {mix}", fontsize=9)
            if ri == len(categories) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                unit_note = f"{unit}, log" if logy else unit
                ax.set_ylabel(f"{label}\n{unit_note}", fontsize=8)
    handles, _ = axes[0][0].get_legend_handles_labels()
    extra = grade_proxies()
    if tail:
        extra = [plt.Rectangle((0, 0), 1, 1, facecolor="#888", alpha=0.3,
                               edgecolor="none", label="p50-p999 spread")]
    axes[0][0].legend(handles=handles + extra, fontsize=5.6,
                      frameon=False, ncol=2)
    legend_note = (
        "Line = p99; shaded band = p50 (typical) to p999 (deep tail)."
        if tail else
        "Solid = comparison-grade; dashed/open = low-confidence; x = "
        "saturated; triangle = measured but unavailable metric."
    )
    fig.suptitle(
        f"Regioned-wrapper performance, pure mixes ({machine}, "
        f"cross={fmt_num(cross)}%, flow={flow}, target fill={fmt_num(util)}%, "
        f"pool={int(cols[0][1])} frames). Each column shows only its own size "
        f"class. " + legend_note,
        fontsize=10,
    )
    finish(fig, out)


def fig_winner_map(rows, machine, mix, cross, flow, util, out,
                   metrics=PERF_METRICS):
    pools = context_pools(rows, machine, mix, cross, flow, util)
    threads = context_threads(rows, machine, mix, cross, flow, util)
    wrappers = candidate_wrappers(rows, machine=machine, mix=mix,
                                  cross_cpu=cross, flow=flow,
                                  util_peak_pct=util)
    if not pools or not threads or not wrappers:
        print(f"skip {out} - no data")
        return
    render_winner_map(
        rows, wrappers, pools, threads, out,
        pin_fn=lambda pool, thread: pin(machine, mix, cross, flow, util, pool,
                                        thread),
        y_ticklabels=[int(p) for p in pools], y_axis_note="pool frames",
        floor_ns=instant_floor_ns(rows, machine), metrics=metrics,
        suptitle=(
            f"Winner map ({machine}, mix={mix}, cross={fmt_num(cross)}%, "
            f"flow={flow}, target fill={fmt_num(util)}%). Gray cells have no "
            "comparison-grade candidate; split cells are exact ties; floor = "
            "latency at or below 2x the measured timer floor."),
    )


def fig_workload_health(rows, machine, mix, cross, flow, util, out):
    pools = context_pools(rows, machine, mix, cross, flow, util)
    threads = context_threads(rows, machine, mix, cross, flow, util)
    wrappers = candidate_wrappers(rows, machine=machine, mix=mix,
                                  cross_cpu=cross, flow=flow,
                                  util_peak_pct=util)
    if not pools or not threads or not wrappers:
        print(f"skip {out} - no data")
        return
    fig, axes = plt.subplots(len(HEALTH_METRICS), len(pools),
                             figsize=(3.55 * len(pools) + 1.0,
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
            for wrapper in wrappers:
                ys, ex_x, ex_y = [], [], []
                for ti, thread in enumerate(threads):
                    cell_pin = dict(alloc="summary", wrapper=wrapper,
                                    **pin(machine, mix, cross, flow, util,
                                          pool, thread, "base alloc"))
                    y = cellval(rows, metric, quality="status", **cell_pin)
                    ys.append(y)
                    if not perf_eligible(rows, **cell_pin):
                        ex_x.append(ti)
                        ex_y.append(y)
                ax.plot(xs, ys, marker="o", ms=3.4,
                        color=candidate_color(wrapper),
                        ls=candidate_line(wrapper),
                        label=candidate_label(wrapper))
                good_ex = [(x, y) for x, y in zip(ex_x, ex_y) if y == y]
                if good_ex:
                    ax.scatter([x for x, _ in good_ex], [y for _, y in good_ex],
                               facecolors="none",
                               edgecolors=candidate_color(wrapper), marker="o",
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
    axes[0][0].legend(handles=handles + [ring], fontsize=5.7,
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Workload health ({machine}, mix={mix}, cross={fmt_num(cross)}%, "
        f"flow={flow}, target fill={fmt_num(util)}%). Dotted = target or "
        f"threshold; green band = fill tolerance "
        f"(+/-{MAX_TARGET_FILL_ERROR_PP:g} pp); hollow rings mark cells "
        "dropped from performance figures.",
        fontsize=10,
    )
    finish(fig, out)


def fig_relative_region_map(rows, machine, mix, cross, flow, util, pool, out,
                            metrics=PERF_METRICS, clamp=150.0):
    """Speed-up maps for regioned candidates vs matching non-regioned baseline."""
    threads = context_threads(rows, machine, mix, cross, flow, util, pool)
    wrappers = regioned_wrappers(rows, machine=machine, mix=mix,
                                 cross_cpu=cross, flow=flow,
                                 util_peak_pct=util, pool_frames=pool)
    if not threads or not wrappers:
        print(f"skip {out} - no regioned data")
        return
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#e6e6e6")
    fig, axes = plt.subplots(len(metrics), 1,
                             figsize=(7.5, 2.2 * len(metrics) + 1.0),
                             squeeze=False)
    for ri, (label, cls, metric, _, higher, _) in enumerate(metrics):
        ax = axes[ri][0]
        grid = np.full((len(wrappers), len(threads)), nan)
        for yi, wrapper in enumerate(wrappers):
            _, _, _, has_depot = parse_wrapper(wrapper)
            base = baseline_wrapper(
                rows, has_depot, machine=machine, mix=mix, cross_cpu=cross,
                flow=flow, util_peak_pct=util, pool_frames=pool)
            if base is None:
                continue
            for xi, thread in enumerate(threads):
                common = dict(alloc="summary",
                              **pin(machine, mix, cross, flow, util, pool,
                                    thread, cls))
                grid[yi][xi] = relative_cell(
                    rows, metric, dict(wrapper=base, **common),
                    dict(wrapper=wrapper, **common), higher)
        im = ax.imshow(grid, cmap=cmap, vmin=-clamp, vmax=clamp,
                       aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(threads)))
        ax.set_xticklabels([int(t) for t in threads])
        ax.set_yticks(range(len(wrappers)))
        ax.set_yticklabels([candidate_label(w) for w in wrappers], fontsize=7)
        if ri == len(metrics) - 1:
            ax.set_xlabel("threads")
        ax.set_ylabel(label, fontsize=8)
        ax.set_title("speed-up vs bare/depot baseline (%)", fontsize=9)
        for yi, wrapper in enumerate(wrappers):
            _, _, _, has_depot = parse_wrapper(wrapper)
            base = baseline_wrapper(
                rows, has_depot, machine=machine, mix=mix, cross_cpu=cross,
                flow=flow, util_peak_pct=util, pool_frames=pool)
            for xi, thread in enumerate(threads):
                value = grid[yi][xi]
                common = dict(alloc="summary",
                              **pin(machine, mix, cross, flow, util, pool,
                                    thread, cls))
                if value == value:
                    ax.text(xi, yi, f"{value:+.0f}", ha="center", va="center",
                            fontsize=6,
                            color="white" if abs(value) > 0.55 * clamp
                            else "black")
                elif base is not None:
                    mark_relative_excluded_cell(
                        ax, xi, yi, rows, metric,
                        dict(wrapper=base, **common),
                        dict(wrapper=wrapper, **common), higher)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02,
                     label="speed-up (%)")
    fig.suptitle(
        f"Regioning effect ({machine}, mix={mix}, cross={fmt_num(cross)}%, "
        f"flow={flow}, pool={int(pool)} frames). Plain regioned compares to "
        "bare; regioned+depot compares to the depot baseline. Hatched cells "
        "were measured but are not comparison-grade.",
        fontsize=10,
    )
    finish(fig, out)
