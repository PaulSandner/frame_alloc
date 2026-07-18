#!/usr/bin/env python3
"""Shared infrastructure for the depot_sweep plot scripts.

Every depot_sweep plotter (the headline `plot.py` and the per-axis
`*_plot.py`) imports its data loading, cell grading/value functions, and graded
rendering from here — never from `plot.py`, which holds only the headline
figures. The one schema-specific piece is the `Grader` instance (`GRADER`),
configured once with the depot_sweep CSV columns and thresholds and re-exported
as bare functions, so every script drops and grades cells identically.

The generic, schema-neutral grading engine itself lives in `plot_util`.
"""
import csv
import sys
from math import exp, fsum, log, nan
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_util import Grader

NUM = (
    "pool_frames", "threads", "handoff_pct", "handoff_actual_pct",
    "free_handoffs", "free_decisions", "rep", "seed", "observed", "samples",
    "p50_ns", "p99_ns", "p999_ns", "max_ns",
    "attempt_mops", "success_mops", "workload_iter_mops",
    "base_alloc_attempts", "base_alloc_successes",
    "multi_alloc_attempts", "multi_alloc_successes",
    "huge_alloc_attempts", "huge_alloc_successes",
    "hp_success_pct", "alloc_fail", "prefill_fill_pct", "mean_fill_pct",
    "p50_fill_pct", "p95_fill_pct", "peak_fill_pct", "final_fill_pct",
    "int_frag_bytes", "ext_frag_ratio", "flush_per_huge", "depot_occ_pct",
    "int_frag_ratio", "seq_frames",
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
# Latency columns suppressed when a run lacks the samples to trust its tails.
LATENCY_FIELDS = ("p50_ns", "p99_ns", "p999_ns", "max_ns")

SATURATION_FILL_PP = 2 * MAX_TARGET_FILL_ERROR_PP

INDEX_FIELDS = (
    "alloc", "wrapper", "pool_frames", "threads", "mix", "flow",
    "handoff_pct", "class", "machine", "util_peak_pct", "tier", "flush",
    "cap", "dcap", "rep", "seed",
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

TIER_COLOR = {"bare": "#7f7f7f", "mag": "#1f77b4", "depot": "#2ca02c"}
DCAP_COLOR = "#ff7f0e"
STYLES = ["-", "--", ":", "-."]

# The shipping cap/dcap every depot_sweep experiment pins by default.
CAP = "128"
DCAP = "512"


def cycle_styles(keys):
    """One line style per key (machines, or threads), cycling STYLES so a second
    machine's curve is distinguishable from the first at the same colour."""
    return {k: STYLES[i % len(STYLES)] for i, k in enumerate(keys)}


def parse_wrapper(w):
    """(tier_label, tier, flush, cap, dcap) from a wrapper string."""
    if w == "bare":
        return "bare", "bare", None, None, None
    if w.startswith("mag-c"):
        return "mag", "mag", None, w[len("mag-c"):], None
    if w.startswith("depot-"):
        rest = w[len("depot-"):]
        if rest.startswith("c"):
            cap = rest[1:].split("-", 1)[0]
            dcap = rest.split("-d", 1)[1] if "-d" in rest else None
            return "depot", "depot", None, cap, dcap
        # Retain parsing support for other archived policy-labelled rows. Lazy
        # rows are canonicalized and full rows are discarded by load().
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
                if r.get("wrapper", "").startswith("depot-full-c"):
                    continue
                for k in NUM:
                    v = r.get(k)
                    r[k] = float(v) if v not in (None, "") else None
                r["_status_ok"] = r.get("status") in (None, "", "ok")
                if r.get("status") == "undersampled" or r.get("samples") == 0:
                    for k in LATENCY_FIELDS:
                        r[k] = None
                r.setdefault("machine", fp.stem)
                if r.get("wrapper", "").startswith("depot-lazy-c"):
                    r["wrapper"] = "depot-" + r["wrapper"][len("depot-lazy-"):]
                tl, tier, flush, cap, dcap = parse_wrapper(r["wrapper"])
                r["tier_label"], r["tier"], r["flush"] = tl, tier, flush
                r["cap"], r["dcap"] = cap, dcap

                attempt = r.get("attempt_mops")
                success = r.get("success_mops")
                r["operation_success_pct"] = (
                    100.0 * success / attempt if attempt and success is not None else None
                )
                for prefix in ("base", "multi", "huge"):
                    attempts = r.get(f"{prefix}_alloc_attempts")
                    successes = r.get(f"{prefix}_alloc_successes")
                    r[f"{prefix}_success_pct"] = (
                        100.0 * successes / attempts
                        if attempts and successes is not None else None
                    )

                # Cache footprint as a fraction of the pool, so a fixed magazine
                # depth reads as a heavy cost on a small pool and a light one on a
                # large pool.
                seq = r.get("seq_frames")
                pool = r.get("pool_frames")
                r["seq_frames_pct"] = (
                    100.0 * seq / pool if seq is not None and pool else None
                )

                target = r.get("util_peak_pct")
                try:
                    target = float(target) if target not in (None, "") else None
                except ValueError:
                    target = None
                mean_fill = r.get("mean_fill_pct")
                r["fill_error_pp"] = (
                    mean_fill - target
                    if mean_fill is not None and target is not None else None
                )
                fill_ok = (r["fill_error_pp"] is None or
                           abs(r["fill_error_pp"]) <= MAX_TARGET_FILL_ERROR_PP)
                progress_ok = (r["operation_success_pct"] is None or
                               r["operation_success_pct"] >= MIN_OPERATION_SUCCESS_PCT)
                # A "* fail" class deliberately drives allocation failure, so its
                # fill/progress gates never apply: any valid run is performance-
                # eligible. Folded in here (not in the shared grader) because it
                # is a property of this experiment's class naming.
                if str(r.get("class", "")).endswith(" fail"):
                    r["_performance_ok"] = r["_status_ok"]
                else:
                    r["_performance_ok"] = (r["_status_ok"] and fill_ok
                                            and progress_ok)
                rows.append(r)
    return rows


def geomean(values):
    """Geometric mean of the positive, present values (None/nan/<=0 dropped);
    nan if none survive.

    The tuning knees aggregate a throughput ratio across pools (and, for the
    depot-cap row, across magazine caps); a geometric mean keeps that aggregate
    from being dominated by the largest pool the way an arithmetic mean would."""
    vals = [v for v in values if v is not None and v == v and v > 0]
    if not vals:
        return nan
    return exp(fsum(log(v) for v in vals) / len(vals))


def distinct(rows, key, order=None):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        return [v for v in order if v in vals]
    try:
        return sorted(vals, key=float)
    except (TypeError, ValueError):
        return sorted(vals)


def machine_threads(rows, machine):
    """Thread counts actually run on `machine` (laptop stops earlier than zen4)."""
    return distinct([r for r in rows if r.get("machine") == machine], "threads")


def cat_axis(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.25, len(labels) - 0.75)
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)


def plot_graded(ax, xs, cells, color, ls="-", label=None, show_spread=False):
    """Draw one graded series (list of `graded_cell` tuples aligned to `xs`).

    Healthy points form the solid marked line; low-confidence points continue it
    dashed + faded with open markers (and optional rep-spread bars); saturated
    points are lone x-marks with no line — visible, but disqualified from the
    comparison. Measured cells whose metric is unavailable sit as open
    triangles on the axis floor. Only genuinely absent cells leave a gap."""
    grades = [c[0] for c in cells]
    vals = [c[1] for c in cells]
    soft = [v if g in ("healthy", "low") else nan for g, v in zip(grades, vals)]
    hard = [v if g == "healthy" else nan for g, v in zip(grades, vals)]
    # Dashed backbone (healthy + low) drawn under the solid healthy layer, so the
    # line visibly extends into the low-confidence region.
    ax.plot(xs, soft, ls="--", color=color, lw=1.1, alpha=0.45, zorder=2)
    ax.plot(xs, hard, ls=ls, marker="o", ms=4, color=color, zorder=3, label=label)
    low = [(x, c) for x, c in zip(xs, cells) if c[0] == "low"]
    if low:
        lx = [x for x, _ in low]
        ly = [c[1] for _, c in low]
        ax.scatter(lx, ly, facecolors="white", edgecolors=color, marker="o",
                   s=30, linewidths=1.1, zorder=3)
        if show_spread:
            elo = [max(0.0, c[1] - c[2]) if c[2] == c[2] else 0.0 for _, c in low]
            ehi = [max(0.0, c[3] - c[1]) if c[3] == c[3] else 0.0 for _, c in low]
            if any(e > 0 for e in elo + ehi):
                ax.errorbar(lx, ly, yerr=[elo, ehi], fmt="none", ecolor=color,
                            alpha=0.4, elinewidth=0.8, capsize=2, zorder=2)
    saturated = [(x, v) for x, v, g in zip(xs, vals, grades)
                 if g == "saturated" and v == v]
    sx = [x for x, _ in saturated]
    sy = [v for _, v in saturated]
    if sx:
        ax.scatter(sx, sy, marker="x", color=color, s=42, linewidths=1.4,
                   alpha=0.75, zorder=3)
    unavailable = [x for x, v, g in zip(xs, vals, grades)
                   if g != "missing" and v != v]
    if unavailable:
        ax.scatter(unavailable, [0.025] * len(unavailable), marker="v", s=34,
                   facecolors="none", edgecolors=color, linewidths=1.1,
                   transform=ax.get_xaxis_transform(), clip_on=False,
                   zorder=4)

EXCLUDED_MARK = {"saturated": "×", "low": "~", "healthy": "≠"}


def heat_cmap():
    """Diverging map for the speed-up heatmaps with an explicit light-grey for
    NaN cells, so a missing/incomparable cell reads as neutral rather than
    rendering the transparent bad-colour as solid black through PDF export."""
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#e6e6e6")
    return cmap


def mark_excluded_cell(ax, ti, pi, grade, value_label=None):
    """Hatch a measured but incomparable heatmap cell.

    With no value, the grade symbol occupies the cell centre. If an empirical
    value is available, it remains visible in the centre and the grade symbol
    moves to the upper-left corner. Blank cells therefore mean "never run".
    """
    sym = EXCLUDED_MARK.get(grade)
    if sym is None:
        return
    ax.add_patch(plt.Rectangle((ti - 0.5, pi - 0.5), 1, 1, facecolor="none",
                               edgecolor="#b0b0b0", hatch="///", lw=0, zorder=2))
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
    """Show a strict-comparison exclusion and its empirical relative value."""
    grade, value, _, _ = graded_relative_cell(
        rows, metric, baseline, candidate, higher_better)
    label = f"{value:+.0f}" if value == value else None
    mark_excluded_cell(ax, ti, pi, grade, label)


def grade_proxies():
    """Legend handles explaining the three graded renderings (tier-neutral grey)."""
    return [
        plt.Line2D([], [], color="#555", ls="-", marker="o", ms=4,
                   label="healthy (comparable)"),
        plt.Line2D([], [], color="#555", ls="--", marker="o", ms=5, mfc="white",
                   alpha=0.8, label="low-confidence (samples or reps)"),
        plt.Line2D([], [], color="#555", ls="none", marker="x",
                   label="saturated (not comparable)"),
        plt.Line2D([], [], color="#555", ls="none", marker="v", mfc="white",
                   label="measured, metric unavailable"),
    ]


def finish(fig, out):
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def prepare_output_dir(outdir):
    """Create a figure directory and remove stale generated SVG/PDF files."""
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
