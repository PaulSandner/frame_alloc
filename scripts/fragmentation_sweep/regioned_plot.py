#!/usr/bin/env python3
"""Readable regioned-wrapper plots for fragmentation_sweep output.

The generic fragmentation plotter treats every wrapper as a separate facet. That
works mechanically, but regioned runs have many wrapper labels. This plotter
instead parses `regioned-r<R>-<layout>[+depot]` and draws region-count curves
against the matching `bare` / `depot-*` baselines.
"""
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NUM = (
    "pool_frames", "threads", "util_peak_pct", "request_frames", "rep", "seed",
    "prefill_fill_pct", "mean_fill_pct", "p50_fill_pct", "p95_fill_pct",
    "peak_fill_pct", "final_fill_pct", "free_frames", "live_frames",
    "int_frag_bytes", "int_frag_ratio", "probe_successes", "usable_frames",
    "usable_pct_free", "usable_pct_pool", "base_alloc_attempts",
    "base_alloc_successes", "multi_alloc_attempts", "multi_alloc_successes",
    "huge_alloc_attempts", "huge_alloc_successes", "hp_success_pct",
    "alloc_fail", "operation_success_pct", "fill_error_pp",
)

MIX_ORDER = ["base", "multi", "kernel", "huge", "huge-heavy"]
LAYOUT_ORDER = ["equal", "asym"]
REQUEST_ORDER = {"base": 0, "huge": 1}

BASELINE_STYLE = {
    "bare": ("bare", "#555555", "-"),
    "depot": ("depot", "#2ca02c", "--"),
}
REGIONED_STYLE = {
    (False, "equal"): ("regioned equal", "#1f77b4", "-"),
    (False, "asym"): ("regioned asym", "#1f77b4", ":"),
    (True, "equal"): ("regioned+depot equal", "#ff7f0e", "-"),
    (True, "asym"): ("regioned+depot asym", "#ff7f0e", ":"),
}
STATUS_ORDER = {
    "ok": 0,
    "fill-drift": 1,
    "saturated": 2,
    "prefill-failed": 3,
    "fragmentation-timeout": 4,
}
STATUS_MARKER = {
    "ok": "o",
    "fill-drift": "^",
    "saturated": "X",
    "prefill-failed": "v",
    "fragmentation-timeout": "P",
    "unknown": "?",
}
MAX_FINAL_FILL_ERROR_PP = 3.0
MIN_OPERATION_SUCCESS_PCT = 95.0


def load(path):
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        sys.exit(f"no CSV found at {path}")
    rows = []
    for fp in files:
        with open(fp, newline="") as f:
            for row in csv.DictReader(f):
                for key in NUM:
                    value = row.get(key)
                    row[key] = float(value) if value not in (None, "") else None
                row.setdefault("machine", fp.stem)
                derive_diagnostics(row)
                row["_plot_status"] = effective_status(row)
                row.update(parse_wrapper(row.get("wrapper", "")))
                rows.append(row)
    return rows


def derive_diagnostics(row):
    class_pcts = []
    for attempt_key, success_key in (
        ("base_alloc_attempts", "base_alloc_successes"),
        ("multi_alloc_attempts", "multi_alloc_successes"),
        ("huge_alloc_attempts", "huge_alloc_successes"),
    ):
        attempts = row.get(attempt_key) or 0
        successes = row.get(success_key) or 0
        if attempts:
            class_pcts.append(100.0 * successes / attempts)
    row["_min_alloc_success_pct"] = min(class_pcts) if class_pcts else None
    if row.get("fill_error_pp") is None:
        final_fill = row.get("final_fill_pct")
        target = row.get("util_peak_pct")
        row["fill_error_pp"] = (
            final_fill - target
            if final_fill is not None and target is not None else None
        )
    if row.get("operation_success_pct") is None:
        attempts = sum(row.get(k) or 0 for k in (
            "base_alloc_attempts",
            "multi_alloc_attempts",
            "huge_alloc_attempts",
        ))
        successes = sum(row.get(k) or 0 for k in (
            "base_alloc_successes",
            "multi_alloc_successes",
            "huge_alloc_successes",
        ))
        row["operation_success_pct"] = (
            100.0 * successes / attempts if attempts else None
        )


def effective_status(row):
    status = row.get("status") or "unknown"
    if status == "fragmentation-timeout":
        return status
    prefill = row.get("prefill_fill_pct")
    target = row.get("util_peak_pct")
    if prefill is not None and target is not None and prefill + 1.0 < target:
        return "prefill-failed"
    op_success = row.get("operation_success_pct")
    if op_success is not None and op_success < MIN_OPERATION_SUCCESS_PCT:
        return "saturated"
    min_alloc_success = row.get("_min_alloc_success_pct")
    if (
        min_alloc_success is not None
        and min_alloc_success < MIN_OPERATION_SUCCESS_PCT
    ):
        return "saturated"
    fill_error = row.get("fill_error_pp")
    if fill_error is not None and abs(fill_error) > MAX_FINAL_FILL_ERROR_PP:
        return "fill-drift"
    return status


def parse_wrapper(wrapper):
    if wrapper == "bare":
        return {
            "_family": "bare",
            "_regions": 1.0,
            "_layout": "none",
            "_has_depot": False,
        }
    if wrapper.startswith("depot-"):
        return {
            "_family": "depot",
            "_regions": 1.0,
            "_layout": "none",
            "_has_depot": True,
        }
    if wrapper.startswith("regioned-r"):
        rest = wrapper[len("regioned-r"):]
        region_s, sep, tail = rest.partition("-")
        if not sep:
            return unknown_wrapper(wrapper)
        has_depot = tail.endswith("+depot")
        layout = tail[:-len("+depot")] if has_depot else tail
        return {
            "_family": "regioned",
            "_regions": float(region_s),
            "_layout": layout,
            "_has_depot": has_depot,
        }
    return unknown_wrapper(wrapper)


def unknown_wrapper(wrapper):
    return {
        "_family": wrapper or "unknown",
        "_regions": None,
        "_layout": "",
        "_has_depot": False,
    }


def distinct(rows, key, order=None):
    values = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        ordered = [v for v in order if v in values]
        return ordered + sorted(v for v in values if v not in set(order))
    try:
        return sorted(values, key=float)
    except (TypeError, ValueError):
        return sorted(values)


def request_keys(rows):
    keys = {
        (r["request_kind"], int(r["request_frames"]))
        for r in rows
        if r.get("request_kind") and r.get("request_frames") is not None
    }
    return sorted(keys, key=lambda k: (REQUEST_ORDER.get(k[0], 99), k[1]))


def request_label(request):
    kind, frames = request
    if kind == "huge":
        return "huge"
    return f"{frames}f"


def request_title(request):
    kind, frames = request
    if kind == "huge":
        return "huge request (512 frames / 2 MiB)"
    return f"{frames}-frame base request"


def slug(value):
    return "".join(c if c.isalnum() else "_" for c in str(value)).strip("_")


def quantile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    if lo == hi:
        return values[lo]
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def distribution(rows, field, **eq):
    vals = []
    statuses = []
    for row in rows:
        if row.get(field) is None:
            continue
        if all(row.get(k) == v for k, v in eq.items()):
            vals.append(row[field])
            statuses.append(row.get("_plot_status") or "unknown")
    q25 = quantile(vals, 0.25)
    q50 = quantile(vals, 0.50)
    q75 = quantile(vals, 0.75)
    return vals, q25, q50, q75, worst_status(statuses)


def worst_status(statuses):
    if not statuses:
        return None
    return max(statuses, key=lambda s: STATUS_ORDER.get(s, 99))


def status_marker(status):
    return STATUS_MARKER.get(status or "unknown", STATUS_MARKER["unknown"])


def status_legend_handles(statuses):
    statuses = {s for s in statuses if s}
    ordered = [
        s for s in STATUS_ORDER
        if s in statuses
    ]
    ordered.extend(sorted(s for s in statuses if s not in set(ordered)))
    return [
        Line2D(
            [0],
            [0],
            marker=status_marker(status),
            color="black",
            linestyle="none",
            markerfacecolor="white",
            markersize=6,
            label=status,
        )
        for status in ordered
    ]


def set_capacity_ylim(axes, metric, values):
    values = [v for v in values if v is not None]
    if not values:
        return
    ymax = max(values)
    if metric == "usable_pct_free":
        top = max(105.0, ymax + max(2.0, ymax * 0.05))
    else:
        top = ymax + max(1.0, ymax * 0.08)
    for ax in axes.flat:
        ax.set_ylim(0, top)


def finish(fig, out):
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def capacity_by_regions(rows, request, metric, util, out):
    kind, frames = request
    subset = [
        r for r in rows
        if r.get("alloc") == "summary"
        and r.get("request_kind") == kind
        and r.get("request_frames") == float(frames)
        and r.get("util_peak_pct") == util
        and r.get(metric) is not None
    ]
    if not subset:
        print(f"skip {out} - no rows")
        return

    mixes = distinct(subset, "mix", MIX_ORDER)
    pools = distinct(subset, "pool_frames")
    region_values = sorted({
        int(r["_regions"]) for r in subset
        if r.get("_family") == "regioned" and r.get("_regions") is not None
    })
    if not region_values:
        print(f"skip {out} - no regioned rows")
        return

    fig, axes = plt.subplots(
        len(mixes),
        len(pools),
        figsize=(4.8 * len(pools) + 1.0, 3.2 * len(mixes) + 0.8),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    handles = []
    labels = []
    seen_statuses = set()
    y_values = []
    for ri, mix in enumerate(mixes):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            for family in ("bare", "depot"):
                vals, q25, q50, q75, status = distribution(
                    subset,
                    metric,
                    _family=family,
                    mix=mix,
                    pool_frames=pool,
                )
                if q50 is None:
                    continue
                y_values.extend([q25, q50, q75])
                label, color, ls = BASELINE_STYLE[family]
                if q25 is not None and q75 is not None and q75 > q25:
                    ax.axhspan(q25, q75, color=color, alpha=0.08, lw=0)
                line = ax.axhline(
                    q50,
                    color=color,
                    ls=ls,
                    lw=1.4,
                    alpha=0.85,
                    label=label,
                )
                seen_statuses.add(status)
                ax.scatter(
                    region_values,
                    [q50] * len(region_values),
                    marker=status_marker(status),
                    s=24,
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.0,
                    zorder=4,
                )
                if ri == 0 and ci == 0:
                    handles.append(line)
                    labels.append(label)

            for has_depot in (False, True):
                for layout in LAYOUT_ORDER:
                    xs = []
                    ys = []
                    yerr_low = []
                    yerr_high = []
                    statuses = []
                    for regions in region_values:
                        vals, q25, q50, q75, status = distribution(
                            subset,
                            metric,
                            _family="regioned",
                            _has_depot=has_depot,
                            _layout=layout,
                            _regions=float(regions),
                            mix=mix,
                            pool_frames=pool,
                        )
                        if q50 is None:
                            continue
                        y_values.extend([q25, q50, q75])
                        xs.append(regions)
                        ys.append(q50)
                        yerr_low.append(0.0 if q25 is None else q50 - q25)
                        yerr_high.append(0.0 if q75 is None else q75 - q50)
                        statuses.append(status)
                        seen_statuses.add(status)
                    if not xs:
                        continue
                    label, color, ls = REGIONED_STYLE[(has_depot, layout)]
                    line = ax.errorbar(
                        xs,
                        ys,
                        yerr=[yerr_low, yerr_high],
                        marker=None,
                        lw=1.3,
                        capsize=2,
                        color=color,
                        ls=ls,
                        markerfacecolor="white",
                        label=label,
                    )
                    if ri == 0 and ci == 0:
                        handles.append(line)
                        labels.append(label)
                    for x, y, status in zip(xs, ys, statuses):
                        ax.scatter(
                            [x],
                            [y],
                            marker=status_marker(status),
                            s=28,
                            facecolors="white",
                            edgecolors=color,
                            linewidths=1.1,
                            zorder=5,
                        )

            ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
            ax.set_xticks(region_values)
            ax.set_xlabel("regions")
            if ci == 0:
                ax.set_ylabel(f"{mix} mix\n{metric_label(metric)}")
            if ri == 0:
                ax.set_title(f"pool {int(pool)} frames", fontsize=9)

    set_capacity_ylim(axes, metric, y_values)

    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=min(3, len(labels)),
            fontsize=8,
            frameon=False,
            bbox_to_anchor=(0.5, 1.02),
        )
    status_handles = status_legend_handles(s for s in seen_statuses if s)
    if status_handles:
        fig.legend(
            status_handles,
            [h.get_label() for h in status_handles],
            loc="upper right",
            fontsize=7,
            frameon=False,
            bbox_to_anchor=(1.0, 1.02),
        )
    fig.suptitle(
        f"{request_title(request)}, target fill {util:g}% - median with p25-p75 bars",
        fontsize=11,
        y=1.08 if handles else 0.98,
    )
    finish(fig, out)


def metric_label(metric):
    if metric == "usable_pct_free":
        return "usable/free (%)"
    if metric == "usable_pct_pool":
        return "usable/pool (%)"
    return metric


def health_overview(rows, request, util, out):
    kind, frames = request
    subset = [
        r for r in rows
        if r.get("alloc") == "summary"
        and r.get("request_kind") == kind
        and r.get("request_frames") == float(frames)
        and r.get("util_peak_pct") == util
    ]
    if not subset:
        print(f"skip {out} - no rows")
        return

    metrics = [
        ("final_fill_pct", "final fill (%)"),
        ("hp_success_pct", "huge success (%)"),
        ("int_frag_ratio", "internal frag (%)"),
    ]
    mixes = distinct(subset, "mix", MIX_ORDER)
    pools = distinct(subset, "pool_frames")
    fig, axes = plt.subplots(
        len(metrics),
        len(mixes) * len(pools),
        figsize=(3.2 * len(mixes) * len(pools) + 1.0, 2.4 * len(metrics) + 0.8),
        squeeze=False,
        sharex=True,
    )
    columns = [(mix, pool) for mix in mixes for pool in pools]
    wrappers = wrapper_order(subset)
    xs = list(range(len(wrappers)))
    labels = [short_wrapper(w) for w in wrappers]
    seen_statuses = set()
    for mi, (metric, ylabel) in enumerate(metrics):
        for ci, (mix, pool) in enumerate(columns):
            ax = axes[mi][ci]
            ys = []
            statuses = []
            for wrapper in wrappers:
                vals, _q25, q50, _q75, status = distribution(
                    subset,
                    metric,
                    wrapper=wrapper,
                    mix=mix,
                    pool_frames=pool,
                )
                if metric == "int_frag_ratio" and q50 is not None:
                    q50 *= 100.0
                ys.append(q50)
                statuses.append(status)
                if status:
                    seen_statuses.add(status)
            valid = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if valid:
                vx, vy = zip(*valid)
                ax.plot(vx, vy, lw=1.0, color="#4c78a8", alpha=0.7)
                for x, y, status in zip(xs, ys, statuses):
                    if y is None:
                        continue
                    ax.scatter(
                        [x],
                        [y],
                        marker=status_marker(status),
                        s=24,
                        facecolors="white",
                        edgecolors="#4c78a8",
                        linewidths=1.0,
                        zorder=4,
                    )
            else:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes)
            ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=6)
            if ci == 0:
                ax.set_ylabel(ylabel)
            if mi == 0:
                ax.set_title(f"{mix}, pool {int(pool)}", fontsize=8)
            ax.set_ylim(bottom=0)
    fig.suptitle(
        f"Run health, {request_title(request)}, target fill {util:g}%",
        fontsize=11,
    )
    status_handles = status_legend_handles(seen_statuses)
    if status_handles:
        fig.legend(
            status_handles,
            [h.get_label() for h in status_handles],
            loc="upper right",
            fontsize=7,
            frameon=False,
        )
    finish(fig, out)


def wrapper_order(rows):
    wrappers = {r["wrapper"] for r in rows if r.get("wrapper")}
    ordered = []
    for base in ("bare",):
        if base in wrappers:
            ordered.append(base)
    ordered.extend(sorted(w for w in wrappers if w.startswith("depot-")))
    regioned = [w for w in wrappers if w.startswith("regioned-r")]
    ordered.extend(sorted(regioned, key=regioned_sort_key))
    ordered.extend(sorted(w for w in wrappers if w not in set(ordered)))
    return ordered


def regioned_sort_key(wrapper):
    parsed = parse_wrapper(wrapper)
    return (
        parsed["_has_depot"],
        parsed["_regions"] if parsed["_regions"] is not None else 999,
        LAYOUT_ORDER.index(parsed["_layout"])
        if parsed["_layout"] in LAYOUT_ORDER else 99,
        wrapper,
    )


def short_wrapper(wrapper):
    parsed = parse_wrapper(wrapper)
    if parsed["_family"] == "bare":
        return "bare"
    if parsed["_family"] == "depot":
        return "depot"
    if parsed["_family"] == "regioned":
        suffix = "+d" if parsed["_has_depot"] else ""
        layout = parsed["_layout"][0] if parsed["_layout"] else "?"
        return f"r{int(parsed['_regions'])}{layout}{suffix}"
    return wrapper


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/fragmentation_sweep_regioned"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/fragmentation_sweep_regioned")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load(src)
    for request in request_keys(rows):
        for util in distinct(rows, "util_peak_pct"):
            req = request_label(request)
            tag = f"{req}_u{slug(util)}"
            capacity_by_regions(
                rows,
                request,
                "usable_pct_free",
                util,
                outdir / f"capacity_free_{tag}",
            )
            capacity_by_regions(
                rows,
                request,
                "usable_pct_pool",
                util,
                outdir / f"capacity_pool_{tag}",
            )
            health_overview(rows, request, util, outdir / f"health_{tag}")


if __name__ == "__main__":
    main()
