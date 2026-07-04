#!/usr/bin/env python3
"""Render the depot_sweep figures from.

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column, derived from the file stem), so a second machine's run drops
straight in. Pure matplotlib + numpy + stdlib csv (no pandas):
`pip install matplotlib`.

    python3 scripts/depot_sweep/plot.py benches/data/depot_sweep/ figures/depot_sweep/

Figures: alloc_comparison, free_comparison, alloc_fail_comparison,
        throughput_comparison, scaling/speedup_heatmap,
        scaling/speedup_free_heatmap, scaling/throughput_heatmap, tuning/cap_sweep,
        tuning/cap_sweep_mag, tuning/dcap_sweep,
        tuning/cap_sweep_throughput, tuning/dcap_sweep_throughput
"""
import csv
import statistics
import sys
from math import ceil, nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NUM = (
    "pool_frames", "threads", "handoff_pct", "rep", "seed", "observed", "samples",
    "p50_ns", "p99_ns",
    "p99_min_ns", "p99_max_ns", "p999_ns", "p999_min_ns", "p999_max_ns",
    "max_ns", "attempt_mops", "attempt_min_mops", "attempt_max_mops",
    "success_mops", "success_min_mops", "success_max_mops",
    "workload_iter_mops", "workload_iter_min_mops", "workload_iter_max_mops",
    "base_alloc_attempts", "base_alloc_successes",
    "multi_alloc_attempts", "multi_alloc_successes",
    "huge_alloc_attempts", "huge_alloc_successes",
    # Legacy schema: workload-loop iterations/s, not allocator operations/s.
    "thrpt_mops", "thrpt_min_mops", "thrpt_max_mops",
    "hp_success_pct", "alloc_fail", "prefill_fill_pct", "mean_fill_pct",
    "p50_fill_pct", "p95_fill_pct", "peak_fill_pct", "final_fill_pct",
    "int_frag_bytes", "ext_frag_ratio", "flush_per_huge", "depot_occ_pct",
    "int_frag_ratio", "frag_index", "seq_frames",
)

# A performance comparison is only meaningful while the workload is making
# progress at the requested operating point.  Saturated cells remain in `rows`
# for the dedicated health/capacity plots, but are excluded from latency,
# throughput, speed-up, and tuning figures.
MIN_OPERATION_SUCCESS_PCT = 95.0
MAX_TARGET_FILL_ERROR_PP = 5.0
MAX_COMPARISON_FILL_DELTA_PP = 3.0
MIN_HEALTHY_REP_FRACTION = 0.80
MIN_METRIC_REPS = 3

INDEX_FIELDS = (
    "alloc", "wrapper", "pool_frames", "threads", "mix", "flow",
    "handoff_pct", "class", "machine", "util_peak_pct", "tier", "flush",
    "cap", "dcap", "rep", "seed",
)
_ROW_INDEX = {}
_MATCH_CACHE = {}

TIER_COLOR = {"bare": "#7f7f7f", "mag": "#1f77b4", "depot-lazy": "#2ca02c"}
STYLES = ["-", "--", ":", "-."]  # one per machine

# Representative operating point (everything not on an axis is pinned here).
CAP = "128"
DCAP = "2048"
MIX = "kernel"
FLOW = "directional"
HANDOFF = 50.0
POOL_MID = 65536.0
CAP_VALS = ["64", "128", "256"]
DCAP_VALS = ["512", "2048", "8192"]

FLOW_VARIANTS = [("directional", HANDOFF), ("symmetric", 20.0),
                 ("directional", 100.0), ("symmetric", HANDOFF),
                 ("symmetric", 0.0)]


def parse_wrapper(w):
    """(tier_label, tier, flush, cap, dcap) from a wrapper string."""
    if w == "bare":
        return "bare", "bare", None, None, None
    if w.startswith("mag-c"):
        return "mag", "mag", None, w[len("mag-c"):], None
    if w.startswith("depot-"):
        rest = w[len("depot-"):]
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
    legacy_throughput = False
    invalid_fill = undersampled = 0
    for fp in files:
        with open(fp, newline="") as f:
            for r in csv.DictReader(f):
                for k in NUM:
                    v = r.get(k)
                    r[k] = float(v) if v not in (None, "") else None
                r["_throughput_kind"] = "successful allocator ops"
                if r["success_mops"] is None and r["thrpt_mops"] is not None:
                    r["success_mops"] = r["thrpt_mops"]
                    r["success_min_mops"] = r["thrpt_min_mops"]
                    r["success_max_mops"] = r["thrpt_max_mops"]
                    r["_throughput_kind"] = "legacy workload iterations"
                    legacy_throughput = True
                r["_status_ok"] = r.get("status") in (None, "", "ok")
                if not r["_status_ok"]:
                    invalid_fill += 1
                if r.get("status") == "undersampled":
                    undersampled += 1
                    for k in ("p50_ns", "p99_ns", "p99_min_ns", "p99_max_ns",
                              "p999_ns", "p999_min_ns", "p999_max_ns", "max_ns"):
                        r[k] = None
                if r.get("samples") == 0:
                    for k in ("p50_ns", "p99_ns", "p99_min_ns", "p99_max_ns",
                              "p999_ns", "p999_min_ns", "p999_max_ns", "max_ns"):
                        r[k] = None
                r.setdefault("machine", fp.stem)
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

                # Legacy rows have neither achieved-mean fill nor attempt/success
                # counters. Keep them plottable, but never mix their throughput
                # units with the new schema (the warning below makes that explicit).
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
                r["_performance_ok"] = r["_status_ok"] and fill_ok and progress_ok
                rows.append(r)
    if legacy_throughput:
        print("warning: legacy CSV: throughput panels show workload iterations/s, "
              "not successful allocator operations/s", file=sys.stderr)
    if invalid_fill:
        print(f"warning: retained {invalid_fill} non-ok rows for health plots; "
              "performance plots exclude them",
              file=sys.stderr)
    if undersampled:
        print(f"warning: suppressed latency for {undersampled} undersampled rows",
              file=sys.stderr)
    candidates = [r for r in rows
                  if r.get("class") == "base alloc" and r.get("rep") is not None]
    if candidates:
        eligible = sum(r["_performance_ok"] for r in candidates)
        status_bad = sum(not r["_status_ok"] for r in candidates)
        fill_bad = sum(r["_status_ok"] and r["fill_error_pp"] is not None and
                       abs(r["fill_error_pp"]) > MAX_TARGET_FILL_ERROR_PP
                       for r in candidates)
        progress_bad = sum(r["_status_ok"] and
                           r["operation_success_pct"] is not None and
                           r["operation_success_pct"] < MIN_OPERATION_SUCCESS_PCT
                           for r in candidates)
        print(f"quality: {eligible}/{len(candidates)} candidate repetitions "
              f"performance-eligible; non-ok={status_bad}, "
              f"fill-outside-tolerance={fill_bad}, "
              f"success-below-{MIN_OPERATION_SUCCESS_PCT:.0f}%={progress_bad}",
              file=sys.stderr)
    index = {field: {} for field in INDEX_FIELDS}
    for row in rows:
        for field in INDEX_FIELDS:
            value = row.get(field)
            index[field].setdefault(value, []).append(row)
    row_id = id(rows)
    _ROW_INDEX[row_id] = index
    for key in [key for key in _MATCH_CACHE if key[0] == row_id]:
        del _MATCH_CACHE[key]
    return rows


def distinct(rows, key, order=None):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        return [v for v in order if v in vals]
    try:
        return sorted(vals, key=float)
    except (TypeError, ValueError):
        return sorted(vals)


def throughput_name(rows):
    kinds = {r["_throughput_kind"] for r in rows}
    if kinds == {"legacy workload iterations"}:
        return "workload iterations (legacy)"
    if len(kinds) > 1:
        return "throughput (mixed schemas)"
    return "successful allocator operations"


def _quality_ok(row, quality):
    if quality == "all":
        return True
    if quality == "status":
        return row.get("_status_ok", True)
    if quality == "performance":
        # Failure latency is a saturation diagnostic rather than a healthy-path
        # performance metric. It remains visible whenever the run itself is valid.
        if str(row.get("class", "")).endswith(" fail"):
            return row.get("_status_ok", True)
        return row.get("_performance_ok", True)
    raise ValueError(f"unknown quality policy: {quality}")


def matching_rows(rows, quality="performance", **eq):
    """Rows matching a cell, optionally filtered by a quality policy.

    `performance` requires valid prefill, achieved fill near the target, and at
    least 95% successful operations. `status` only requires a valid run; `all`
    also includes prefill failures for capacity diagnostics.
    """
    cache_key = (id(rows), tuple(sorted(eq.items())))
    matched = _MATCH_CACHE.get(cache_key)
    if matched is None:
        index = _ROW_INDEX.get(id(rows), {})
        buckets = [index[k].get(v, []) for k, v in eq.items() if k in index]
        candidates = min(buckets, key=len) if buckets else rows
        matched = [r for r in candidates
                   if all(r.get(k) == v for k, v in eq.items())]
        _MATCH_CACHE[cache_key] = matched
    return matched, [r for r in matched if _quality_ok(r, quality)]


def cellval(rows, yfield, quality="performance", **eq):
    """Median of `yfield` over rows matching all equality constraints (one cell
    + one class is normally a single row per machine; median folds machines and
    guards stray duplicates)."""
    matched, usable = matching_rows(rows, quality=quality, **eq)
    if quality == "performance" and matched and any(r.get("rep") is not None
                                                     for r in matched):
        required = max(MIN_METRIC_REPS,
                       ceil(MIN_HEALTHY_REP_FRACTION * len(matched)))
        if len(usable) < required:
            return nan
    vs = [r[yfield] for r in usable if r.get(yfield) is not None]
    if quality == "performance" and matched and any(r.get("rep") is not None
                                                     for r in matched):
        if len(vs) < min(MIN_METRIC_REPS, len(usable)):
            return nan
    return statistics.median(vs) if vs else nan


def cellrange(rows, yfield, quality="performance", **eq):
    matched, usable = matching_rows(rows, quality=quality, **eq)
    if quality == "performance" and matched and any(r.get("rep") is not None
                                                     for r in matched):
        required = max(MIN_METRIC_REPS,
                       ceil(MIN_HEALTHY_REP_FRACTION * len(matched)))
        if len(usable) < required:
            return (nan, nan)
    vs = [r[yfield] for r in usable if r.get(yfield) is not None]
    return (min(vs), max(vs)) if vs else (nan, nan)


def relative_cell(rows, metric, baseline, candidate, higher_better):
    """Quality-gated relative change between two cells.

    Both candidates must be healthy and operate at comparable achieved mean
    fill. This prevents near-zero failure loops and different pressure regimes
    from appearing as allocator speed-ups.
    """
    b = cellval(rows, metric, **baseline)
    v = cellval(rows, metric, **candidate)
    bf = cellval(rows, "mean_fill_pct", **baseline)
    vf = cellval(rows, "mean_fill_pct", **candidate)
    if not (b and b == b and v == v):
        return nan
    if bf == bf and vf == vf and abs(bf - vf) > MAX_COMPARISON_FILL_DELTA_PP:
        return nan
    return 100.0 * (v - b) / b if higher_better else 100.0 * (b - v) / b


def cell_fraction(rows, predicate, **eq):
    matched, _ = matching_rows(rows, quality="all", **eq)
    return 100.0 * sum(bool(predicate(r)) for r in matched) / len(matched) if matched else nan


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
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")

def fig_class_comparison(rows, machines, style, out, classes, op):
    """Healthy successful-call p99 vs threads, one line per tier,
    faceted by pool, one row per size class (base / multi / huge)."""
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
    failure_diagnostic = all(cls.endswith(" fail") for cls in classes)
    if failure_diagnostic:
        title = (f"Failure-path latency diagnostic ({op}): failed-call p99; "
                 "valid-status repetitions, including saturated cells")
    else:
        title = (f"Healthy tier comparison ({op}): successful-call p99 "
                 f"(>= {MIN_OPERATION_SUCCESS_PCT:.0f}% operations succeed)")
    fig.suptitle(f"{title}, pool and size class ({FLOW}, cap={CAP}, "
                 f"dcap={DCAP}, {MIX}, handoff={HANDOFF:g}%)", fontsize=11)
    finish(fig, out)


def fig_throughput_comparison(rows, machines, style, out):
    """Successful allocator calls/s vs threads, one line per tier (bare / mag /
    depot-lazy), faceted by pool (cols) and flow variant (rows)."""
    pools = distinct(rows, "pool_frames")
    variants = flow_variants(rows)
    threads = distinct(rows, "threads")
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    tp_name = throughput_name(rows)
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
                    ys = [cellval(rows, "success_mops", wrapper=wrapper, threads=t,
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
                ax.set_ylabel(f"{flow} {handoff:g}%\n{tp_name} (million/s)")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Healthy tier comparison: {tp_name} "
                 f"(>= {MIN_OPERATION_SUCCESS_PCT:.0f}% operations succeed), "
                 f"pool and flow variant (cap={CAP}, dcap={DCAP}, {MIX})",
                 fontsize=11)
    finish(fig, out)

def fig_speedup_heatmap(rows, out, classes, op, machine):
    """% speed-up vs bare on the pool x threads plane. Rows = size class (base,
    where the cache earns its keep; multi, its weakest class; huge), cols =
    cached tier. One figure per machine."""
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
                    common = dict(pool_frames=pool, threads=t,
                                  **{"class": cls}, **base)
                    g[pi][ti] = relative_cell(
                        rows, "p99_ns",
                        dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common),
                        higher_better=False,
                    )
            im = ax.imshow(g, cmap="RdYlGn", vmin=-100, vmax=100,
                           aspect="auto", interpolation="nearest")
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
    fig.suptitle(f"Healthy speed-up vs bare on the pool x threads plane "
                 f"({op} p99, cap={CAP}, dcap={DCAP}, flow={FLOW}, "
                 f"handoff={HANDOFF:g}%, {MIX}, {machine}); "
                 f">={MIN_OPERATION_SUCCESS_PCT:.0f}% success, matched fill; "
                 f"colour clamped to +/-100%", fontsize=11)
    finish(fig, out)


def fig_throughput_heatmap(rows, out, machine):
    """Successful-call throughput speed-up vs bare on the pool x threads plane, rows =
    flow variant (directional / symmetric at the shipping handoff, plus the
    symmetric 0%-handoff baseline), cols = cached tier. One figure per machine."""
    pools = distinct(rows, "pool_frames")
    variants = flow_variants(rows)
    threads = distinct([r for r in rows if r.get("machine") == machine],
                       "threads")
    tiers = [("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    clamp = 150.0
    tp_name = throughput_name(rows)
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
                    common = dict(pool_frames=pool, threads=t, **base)
                    g[pi][ti] = relative_cell(
                        rows, "success_mops",
                        dict(wrapper="bare", **common),
                        dict(wrapper=wrapper, **common),
                        higher_better=True,
                    )
            im = ax.imshow(g, cmap="RdYlGn", vmin=-clamp, vmax=clamp,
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
            for pi in range(len(pools)):
                for ti in range(len(threads)):
                    val = g[pi][ti]
                    if val == val:
                        ax.text(ti, pi, f"{val:+.0f}", ha="center", va="center",
                                fontsize=7,
                                color="white" if abs(val) > 80 else "black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         label=f"{tp_name} vs bare (%)")
    fig.suptitle(f"Healthy {tp_name} vs bare on the pool x threads plane "
                 f"(cap={CAP}, dcap={DCAP}, {MIX}, {machine}); "
                 f">={MIN_OPERATION_SUCCESS_PCT:.0f}% success, matched fill; "
                 f"colour clamped to +/-{clamp:.0f}%",
                 fontsize=11)
    finish(fig, out)


def fig_quality_comparison(rows, machines, style, out):
    """Show why cells are excluded from performance figures."""
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    tiers = [("bare", "bare"), ("mag", f"mag-c{CAP}"),
             ("depot-lazy", f"depot-lazy-c{CAP}-d{DCAP}")]
    metrics = [
        ("valid repetitions", None, "%"),
        ("successful operations", "operation_success_pct", "%"),
        ("successful huge allocs", "huge_success_pct", "%"),
        ("achieved mean fill", "mean_fill_pct", "%"),
    ]
    fig, axes = plt.subplots(len(metrics), len(pools),
                             figsize=(3.4 * len(pools), 2.5 * len(metrics)),
                             squeeze=False, sharex=True)
    for ri, (label, metric, unit) in enumerate(metrics):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for machine in machines:
                common = {"class": "base alloc", "flow": FLOW, "mix": MIX,
                          "handoff_pct": HANDOFF, "pool_frames": pool,
                          "machine": machine}
                for tier, wrapper in tiers:
                    ys = []
                    for t in threads:
                        pin = dict(wrapper=wrapper, threads=t, **common)
                        if metric is None:
                            y = cell_fraction(rows, lambda r: r.get("_status_ok", True),
                                              **pin)
                        else:
                            y = cellval(rows, metric, quality="status", **pin)
                        ys.append(y)
                    lbl = tier + (f" · {machine}" if len(machines) > 1 else "")
                    ax.plot(range(len(threads)), ys, marker="o", ms=4,
                            color=TIER_COLOR[tier], ls=style[machine], label=lbl)
            ax.axhline(95, color="#aa4444", lw=0.8, ls=":")
            ax.set_ylim(-2, 103)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(metrics) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                ax.set_ylabel(f"{label} ({unit})")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("Workload health at the plotted operating point; performance "
                 "figures require valid prefill, target fill +/-"
                 f"{MAX_TARGET_FILL_ERROR_PP:g} pp and >="
                 f"{MIN_OPERATION_SUCCESS_PCT:.0f}% successful operations",
                 fontsize=11)
    finish(fig, out)


TUNING_CLASSES = ["base alloc", "multi alloc", "huge alloc"]


def fig_tuning(rows, machines, style, out, vary, values, fixed,
               metric="p99_ns", metric_label="p99",
               err_fields=("p99_min_ns", "p99_max_ns"),
               classes=None, tier_pin=None, tier_desc="lazy"):
    """Tuning sensitivity: `metric` *relative to the shipping `vary` value*
    (%), vs threads, one colour per `vary`, rows = size class, cols = pool.
    Plotting the ratio to the default cancels the thread/pool magnitude (which
    swamps the knob by ~10x) and leaves only the knob's effect. p99 only — p99.9
    is too rep-noisy to read a tuning verdict off. `tier_pin` selects the tier
    (default: depot lazy); multiple machines share a panel."""
    classes = classes if classes is not None else TUNING_CLASSES
    tier_pin = tier_pin if tier_pin is not None else {"tier": "depot",
                                                       "flush": "lazy"}
    pools = distinct(rows, "pool_frames")
    threads = distinct(rows, "threads")
    ref = CAP if vary == "cap" else DCAP
    colour = shades(values, "viridis" if vary == "cap" else "plasma")
    has_err = bool(err_fields) and any(
        r.get(err_fields[0]) is not None for r in rows)
    # No sharey: base-alloc swings far wider than multi/huge, so each facet
    # auto-scales to its own band; the dashed zero line anchors every panel.
    fig, axes = plt.subplots(len(classes), len(pools),
                             figsize=(3.4 * len(pools), 2.7 * len(classes)),
                             squeeze=False, sharex=True)
    for ri, cls in enumerate(classes):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for mach in machines:

                def col(v, field, cls=cls, pool=pool, mach=mach):
                    pin = dict(mix=MIX, flow=FLOW,
                               handoff_pct=HANDOFF, pool_frames=pool,
                               machine=mach, **tier_pin, **{vary: v}, **fixed)
                    pin["class"] = cls
                    return [cellval(rows, field, threads=t, **pin)
                            for t in threads]

                def col_range(v, field, cls=cls, pool=pool, mach=mach):
                    pin = dict(mix=MIX, flow=FLOW,
                               handoff_pct=HANDOFF, pool_frames=pool,
                               machine=mach, **tier_pin, **{vary: v}, **fixed)
                    pin["class"] = cls
                    return [cellrange(rows, field, threads=t, **pin)
                            for t in threads]

                base = col(ref, metric)
                base_fill = col(ref, "mean_fill_pct")
                for v in values:
                    med = col(v, metric)
                    med_fill = col(v, "mean_fill_pct")
                    if has_err and any(r.get("rep") is not None for r in rows):
                        ranges = col_range(v, metric)
                        lo = [x[0] for x in ranges]
                        hi = [x[1] for x in ranges]
                    else:
                        lo = col(v, err_fields[0]) if has_err else [nan] * len(threads)
                        hi = col(v, err_fields[1]) if has_err else [nan] * len(threads)
                    xs, ys, elo, ehi = [], [], [], []
                    for i, (b, mv, l, h, bf, vf) in enumerate(
                            zip(base, med, lo, hi, base_fill, med_fill)):
                        if not (b and mv == mv and b == b):
                            continue
                        if (bf == bf and vf == vf and
                                abs(bf - vf) > MAX_COMPARISON_FILL_DELTA_PP):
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
            ax.set_yscale("symlog", linthresh=1)
            cat_axis(ax, [int(t) for t in threads])
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
            if ri == len(classes) - 1:
                ax.set_xlabel("threads")
            if ci == 0:
                prefix = "" if metric == "success_mops" else f"{cls}\n"
                ax.set_ylabel(f"{prefix}{metric_label} vs {vary}={ref} (%)",
                              fontsize=9)
    axes[0][0].legend(fontsize=7, frameon=False)
    parts = [tier_desc, FLOW]
    parts += [f"{k}={val}" for k, val in fixed.items()]
    parts += [MIX, f"handoff={HANDOFF:g}%"]
    err = f" (bars = {metric_label} rep spread)" if has_err else ""
    fig.suptitle(f"Healthy tuning sweep — {vary} ({', '.join(parts)}); "
                 f"{metric_label} relative to shipping {vary}={ref}{err}",
                 fontsize=10)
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
    fail_classes = ["base alloc fail", "multi alloc fail", "huge alloc fail"]
    fig_class_comparison(rows, machines, style, outdir / "alloc_comparison",
                         alloc_classes, "alloc")
    fig_class_comparison(rows, machines, style, outdir / "free_comparison",
                         free_classes, "free")
    fig_class_comparison(rows, machines, style, outdir / "alloc_fail_comparison",
                         fail_classes, "failed alloc")
    fig_throughput_comparison(rows, machines, style,
                              outdir / "throughput_comparison")
    fig_quality_comparison(rows, machines, style,
                           outdir / "workload_health")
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
    fig_tuning(rows, machines, style, outdir / "tuning" / "cap_sweep_mag", "cap",
               CAP_VALS, {}, tier_pin={"tier": "mag"}, tier_desc="mag")
    fig_tuning(rows, machines, style, outdir / "tuning" / "dcap_sweep", "dcap",
               DCAP_VALS, {"cap": CAP})
    # success_mops is a whole-run metric (same for every class), so
    # the `classes` pin only picks one row to plot.
    fig_tuning(rows, machines, style,
               outdir / "tuning" / "cap_sweep_throughput", "cap", CAP_VALS,
               {"dcap": DCAP}, metric="success_mops",
               metric_label=throughput_name(rows),
               err_fields=None, classes=["multi alloc"])
    fig_tuning(rows, machines, style,
               outdir / "tuning" / "dcap_sweep_throughput", "dcap", DCAP_VALS,
               {"cap": CAP}, metric="success_mops",
               metric_label=throughput_name(rows),
               err_fields=None, classes=["multi alloc"])


if __name__ == "__main__":
    main()
