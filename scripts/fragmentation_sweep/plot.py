#!/usr/bin/env python3
"""Render figures for the stochastic fragmentation capacity sweep.

Reads a single CSV or a directory of per-machine CSVs from
`benches/data/fragmentation_sweep/`. Figures are written as SVG and PDF:

* `usable_free_<wrapper>_<request>.{svg,pdf}`:
  usable_pct_free vs final_fill_pct, lines by allocator, faceted by mix and pool.
* `huge_pct_pool_<wrapper>.{svg,pdf}`:
  huge request usable_pct_pool vs final_fill_pct.
* `summary_request_capacity.{svg,pdf}`:
  median usable_pct_free by request size, with p25-p75 bars and buddy rounding
  ceilings for non-power-of-two requests.
* `large_request_lower_tail.{svg,pdf}`:
  p10-p25 lower-tail bars plus median dots for 256-frame and huge requests.

The plots intentionally use only the new capacity-probe columns, not the legacy
selection-frag backend-specific metrics.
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

ALLOC_ORDER = ["bitmap", "summary", "list", "freelist", "llfree", "ext-buddy"]
ALLOC_COLOR = {
    "bitmap": "#1f77b4",
    "summary": "#2ca02c",
    "list": "#ff7f0e",
    "freelist": "#d62728",
    "llfree": "#9467bd",
    "ext-buddy": "#8c564b",
}
MIX_ORDER = ["base", "multi", "kernel", "huge", "huge-heavy"]
MIX_COLOR = {
    "base": "#4c78a8",
    "multi": "#72b7b2",
    "kernel": "#f58518",
    "huge": "#54a24b",
    "huge-heavy": "#b279a2",
}
WRAPPER_ORDER = ["bare", "depot-c128-d512"]
STYLES = ["-", "--", ":", "-."]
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
BUDDY_CEILING = {
    ("base", 5): 62.5,
    ("base", 24): 75.0,
    ("base", 96): 75.0,
}


def slug(value):
    return "".join(c if c.isalnum() else "_" for c in str(value)).strip("_")


def load(path):
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        sys.exit(f"no CSV found at {path}")
    rows = []
    for fp in files:
        with open(fp, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("wrapper", "").startswith("depot-lazy-c"):
                    row["wrapper"] = "depot-" + row["wrapper"][len("depot-lazy-"):]
                for key in NUM:
                    value = row.get(key)
                    row[key] = float(value) if value not in (None, "") else None
                row.setdefault("machine", fp.stem)
                derive_diagnostics(row)
                row["_plot_status"] = effective_status(row)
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


def distinct(rows, key, order=None):
    values = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        ordered = [v for v in order if v in values]
        extras = sorted(v for v in values if v not in set(order))
        return ordered + extras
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
    return sorted(keys, key=lambda k: (k[0] == "huge", k[1], k[0]))


def request_label(request):
    kind, frames = request
    return f"{kind}{frames}"


def request_title(request):
    kind, frames = request
    if kind == "huge":
        return "huge request (2 MiB, 512 base frames)"
    return f"{frames}-frame base request"


def machine_styles(rows):
    machines = distinct(rows, "machine")
    return machines, {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}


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


def capacity_rows(rows, yfield="usable_pct_free"):
    return [
        r for r in rows
        if r.get(yfield) is not None
    ]


def worst_status(statuses):
    statuses = [s or "unknown" for s in statuses]
    if not statuses:
        return None
    return max(statuses, key=lambda s: STATUS_ORDER.get(s, 99))


def status_marker(status):
    return STATUS_MARKER.get(status or "unknown", STATUS_MARKER["unknown"])


def status_legend_handles(statuses):
    statuses = {s for s in statuses if s}
    ordered = [s for s in STATUS_ORDER if s in statuses]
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


def common_pool_frames(rows):
    """Pools where every allocator present in this dataset has rows."""
    allocs = set(distinct(rows, "alloc", ALLOC_ORDER))
    pools = distinct(rows, "pool_frames")
    common = []
    for pool in pools:
        have = {
            r["alloc"] for r in rows
            if r.get("pool_frames") == pool
        }
        if allocs and allocs.issubset(have):
            common.append(pool)
    return common


def metric_values(rows, yfield, **eq):
    return [
        r[yfield]
        for r in rows
        if r.get(yfield) is not None
        and all(r.get(k) == v for k, v in eq.items())
    ]


def metric_status(rows, yfield, **eq):
    return worst_status(
        r.get("_plot_status")
        for r in rows
        if r.get(yfield) is not None
        and all(r.get(k) == v for k, v in eq.items())
    )


def request_capacity_summary(rows, out):
    """Median usable/free by request, with p25-p75 bars."""
    clean = capacity_rows(rows, "usable_pct_free")
    pools = common_pool_frames(clean)
    clean = [r for r in clean if r.get("pool_frames") in pools]
    if not clean:
        print(f"skip {out} - no comparable rows")
        return

    allocs = distinct(clean, "alloc", ALLOC_ORDER)
    wrappers = distinct(clean, "wrapper", WRAPPER_ORDER)
    mixes = distinct(clean, "mix", MIX_ORDER)
    requests = request_keys(clean)
    xs = list(range(len(requests)))
    labels = [request_label(r) for r in requests]
    seen_statuses = set()

    fig, axes = plt.subplots(
        len(mixes),
        len(wrappers),
        figsize=(5.2 * len(wrappers) + 0.8, 2.9 * len(mixes) + 0.6),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for ri, mix in enumerate(mixes):
        for ci, wrapper in enumerate(wrappers):
            ax = axes[ri][ci]
            any_line = False
            for alloc in allocs:
                medians = []
                low = []
                high = []
                statuses = []
                for request in requests:
                    kind, frames = request
                    vals = metric_values(
                        clean,
                        "usable_pct_free",
                        alloc=alloc,
                        wrapper=wrapper,
                        mix=mix,
                        request_kind=kind,
                        request_frames=float(frames),
                    )
                    status = metric_status(
                        clean,
                        "usable_pct_free",
                        alloc=alloc,
                        wrapper=wrapper,
                        mix=mix,
                        request_kind=kind,
                        request_frames=float(frames),
                    )
                    q25 = quantile(vals, 0.25)
                    q50 = quantile(vals, 0.50)
                    q75 = quantile(vals, 0.75)
                    medians.append(q50)
                    low.append(None if q25 is None or q50 is None else q50 - q25)
                    high.append(None if q75 is None or q50 is None else q75 - q50)
                    statuses.append(status)
                    if status:
                        seen_statuses.add(status)
                valid = [
                    (x, y, lo, hi, status)
                    for x, y, lo, hi, status
                    in zip(xs, medians, low, high, statuses)
                    if y is not None
                ]
                if not valid:
                    continue
                any_line = True
                vx, vy, vlo, vhi, vstatus = zip(*valid)
                ax.errorbar(
                    vx,
                    vy,
                    yerr=[vlo, vhi],
                    marker=None,
                    ms=4,
                    lw=1.2,
                    capsize=2.5,
                    color=ALLOC_COLOR.get(alloc),
                    label=alloc if ri == 0 and ci == 0 else None,
                )
                for x, y, status in zip(vx, vy, vstatus):
                    ax.scatter(
                        [x],
                        [y],
                        marker=status_marker(status),
                        s=28,
                        facecolors="white",
                        edgecolors=ALLOC_COLOR.get(alloc),
                        linewidths=1.0,
                        zorder=4,
                    )

            ceiling_labeled = False
            for request, x in zip(requests, xs):
                ceiling = BUDDY_CEILING.get(request)
                if ceiling is None:
                    continue
                ax.hlines(
                    ceiling,
                    x - 0.35,
                    x + 0.35,
                    colors="#555555",
                    linestyles="--",
                    linewidth=1.0,
                    alpha=0.7,
                    label="buddy rounding ceiling"
                    if ri == 0 and ci == 0 and not ceiling_labeled
                    else None,
                )
                ceiling_labeled = True

            if not any_line:
                ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
            ax.set_ylim(-2, 103)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=35, ha="right")
            if ri == len(mixes) - 1:
                ax.set_xlabel("request")
            if ci == 0:
                ax.set_ylabel(f"{mix} mix\nusable/free (%)")
            if ri == 0:
                ax.set_title(wrapper, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        axes[0][0].legend(handles, labels, fontsize=8, frameon=False)
    status_handles = status_legend_handles(seen_statuses)
    if status_handles:
        fig.legend(
            status_handles,
            [h.get_label() for h in status_handles],
            loc="upper right",
            fontsize=7,
            frameon=False,
        )
    pool_txt = ", ".join(str(int(p)) for p in pools)
    fig.suptitle(
        f"Request-size capacity summary (all statuses, common pools: {pool_txt})",
        fontsize=11,
    )
    finish(fig, out)


def large_request_lower_tail(rows, out):
    """p10-p25 lower-tail range and median for 256-frame and huge requests."""
    clean = capacity_rows(rows, "usable_pct_free")
    pools = common_pool_frames(clean)
    clean = [r for r in clean if r.get("pool_frames") in pools]
    if not clean:
        print(f"skip {out} - no comparable rows")
        return

    allocs = distinct(clean, "alloc", ALLOC_ORDER)
    wrappers = distinct(clean, "wrapper", WRAPPER_ORDER)
    mixes = distinct(clean, "mix", MIX_ORDER)
    requests = [("base", 256), ("huge", 512)]
    offsets = {
        mix: (i - (len(mixes) - 1) / 2.0) * 0.18
        for i, mix in enumerate(mixes)
    }
    seen_statuses = set()

    fig, axes = plt.subplots(
        len(wrappers),
        len(requests),
        figsize=(4.2 * len(requests) + 0.8, 2.8 * len(wrappers) + 0.6),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for ri, wrapper in enumerate(wrappers):
        for ci, request in enumerate(requests):
            ax = axes[ri][ci]
            kind, frames = request
            for mix in mixes:
                first = True
                for xi, alloc in enumerate(allocs):
                    vals = metric_values(
                        clean,
                        "usable_pct_free",
                        alloc=alloc,
                        wrapper=wrapper,
                        mix=mix,
                        request_kind=kind,
                        request_frames=float(frames),
                    )
                    status = metric_status(
                        clean,
                        "usable_pct_free",
                        alloc=alloc,
                        wrapper=wrapper,
                        mix=mix,
                        request_kind=kind,
                        request_frames=float(frames),
                    )
                    p10 = quantile(vals, 0.10)
                    p25 = quantile(vals, 0.25)
                    med = quantile(vals, 0.50)
                    if p10 is None or p25 is None or med is None:
                        continue
                    if status:
                        seen_statuses.add(status)
                    x = xi + offsets[mix]
                    color = MIX_COLOR.get(mix)
                    ax.vlines(x, p10, p25, color=color, lw=3.0, alpha=0.75)
                    ax.scatter(
                        [x],
                        [med],
                        marker="o",
                        s=22,
                        facecolors="white",
                        edgecolors=color,
                        linewidths=1.0,
                        label=mix if ri == 0 and ci == 0 and first else None,
                    )
                    ax.scatter(
                        [x],
                        [med],
                        marker=status_marker(status),
                        s=26,
                        facecolors="none",
                        edgecolors=color,
                        linewidths=1.0,
                    )
                    first = False
            ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
            ax.set_ylim(-2, 103)
            ax.set_xticks(range(len(allocs)))
            ax.set_xticklabels(allocs, rotation=25, ha="right")
            if ri == len(wrappers) - 1:
                ax.set_xlabel("allocator")
            if ci == 0:
                ax.set_ylabel(f"{wrapper}\nusable/free (%)")
            if ri == 0:
                ax.set_title(request_title(request), fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        axes[0][0].legend(handles, labels, title="mix", fontsize=8, title_fontsize=8, frameon=False)
    status_handles = status_legend_handles(seen_statuses)
    if status_handles:
        fig.legend(
            status_handles,
            [h.get_label() for h in status_handles],
            loc="upper right",
            fontsize=7,
            frameon=False,
        )
    pool_txt = ", ".join(str(int(p)) for p in pools)
    fig.suptitle(
        f"Large-request lower tail: p10-p25 bar, median marker (all statuses, common pools: {pool_txt})",
        fontsize=11,
    )
    finish(fig, out)


def cell_pair(rows, xfield, yfield, **eq):
    matched = [
        r for r in rows
        if r.get(xfield) is not None
        and r.get(yfield) is not None
        and all(r.get(k) == v for k, v in eq.items())
    ]
    pairs = [(r[xfield], r[yfield], r.get("_plot_status") or "unknown") for r in matched]
    if not pairs:
        return None
    pairs.sort(key=lambda p: p[1])
    return pairs[len(pairs) // 2]


def series(rows, alloc, wrapper, mix, pool, request, machine, yfield):
    kind, frames = request
    points = []
    for util in distinct(rows, "util_peak_pct"):
        pair = cell_pair(
            rows,
            "final_fill_pct",
            yfield,
            alloc=alloc,
            wrapper=wrapper,
            mix=mix,
            pool_frames=pool,
            request_kind=kind,
            request_frames=float(frames),
            machine=machine,
            util_peak_pct=util,
        )
        if pair is not None:
            points.append(pair)
    points.sort()
    return [p[0] for p in points], [p[1] for p in points], [p[2] for p in points]


def finish(fig, out):
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def figure(rows, out, wrapper, request, yfield, ylabel, title):
    kind, frames = request
    subset = [
        r for r in rows
        if r.get("wrapper") == wrapper
        and r.get("request_kind") == kind
        and r.get("request_frames") == float(frames)
        and r.get(yfield) is not None
    ]
    if not subset:
        print(f"skip {out} - no rows")
        return

    allocs = distinct(subset, "alloc", ALLOC_ORDER)
    mixes = distinct(subset, "mix", MIX_ORDER)
    pools = distinct(subset, "pool_frames")
    machines, style = machine_styles(subset)
    seen_statuses = set()

    fig, axes = plt.subplots(
        len(mixes),
        len(pools),
        figsize=(3.2 * len(pools) + 1.0, 2.75 * len(mixes) + 0.7),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for ri, mix in enumerate(mixes):
        for ci, pool in enumerate(pools):
            ax = axes[ri][ci]
            any_line = False
            for machine in machines:
                for alloc in allocs:
                    xs, ys, statuses = series(rows, alloc, wrapper, mix, pool, request, machine, yfield)
                    if not xs:
                        continue
                    any_line = True
                    label = alloc + (f" {machine}" if len(machines) > 1 else "")
                    ax.plot(
                        xs,
                        ys,
                        marker=None,
                        color=ALLOC_COLOR.get(alloc),
                        ls=style[machine],
                        label=label if (ri == 0 and ci == 0) else None,
                    )
                    for x, y, status in zip(xs, ys, statuses):
                        seen_statuses.add(status)
                        ax.scatter(
                            [x],
                            [y],
                            marker=status_marker(status),
                            s=28,
                            facecolors="white",
                            edgecolors=ALLOC_COLOR.get(alloc),
                            linewidths=1.0,
                            zorder=4,
                        )
            if not any_line:
                ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if ri == len(mixes) - 1:
                ax.set_xlabel("final fill (%)")
            if ci == 0:
                prefix = f"{mix} mix\n" if len(mixes) > 1 else ""
                ax.set_ylabel(prefix + ylabel)
            if ri == 0:
                ax.set_title(f"pool: {int(pool)} frames", fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        axes[0][0].legend(handles, labels, fontsize=8, frameon=False)
    status_handles = status_legend_handles(seen_statuses)
    if status_handles:
        fig.legend(
            status_handles,
            [h.get_label() for h in status_handles],
            loc="upper right",
            fontsize=7,
            frameon=False,
        )
    fig.suptitle(title, fontsize=11)
    finish(fig, out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/fragmentation_sweep"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/fragmentation_sweep")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load(src)
    wrappers = distinct(rows, "wrapper", WRAPPER_ORDER)

    request_capacity_summary(rows, outdir / "summary_request_capacity")
    large_request_lower_tail(rows, outdir / "large_request_lower_tail")

    for wrapper in wrappers:
        for request in request_keys(rows):
            out = outdir / f"usable_free_{slug(wrapper)}_{request_label(request)}"
            figure(
                rows,
                out,
                wrapper,
                request,
                "usable_pct_free",
                "usable capacity\n(% of free frames)",
                f"Uniform allocatable capacity, {wrapper}, {request_title(request)}",
            )

        huge = ("huge", 512)
        out = outdir / f"huge_pct_pool_{slug(wrapper)}"
        figure(
            rows,
            out,
            wrapper,
            huge,
            "usable_pct_pool",
            "huge allocatable capacity\n(% of pool)",
            f"Retained 2 MiB allocatable capacity, {wrapper}",
        )


if __name__ == "__main__":
    main()
