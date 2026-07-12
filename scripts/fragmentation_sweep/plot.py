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

NUM = (
    "pool_frames", "threads", "util_peak_pct", "request_frames", "rep", "seed",
    "prefill_fill_pct", "mean_fill_pct", "p50_fill_pct", "p95_fill_pct",
    "peak_fill_pct", "final_fill_pct", "free_frames", "live_frames",
    "int_frag_bytes", "int_frag_ratio", "probe_successes", "usable_frames",
    "usable_pct_free", "usable_pct_pool", "base_alloc_attempts",
    "base_alloc_successes", "multi_alloc_attempts", "multi_alloc_successes",
    "huge_alloc_attempts", "huge_alloc_successes", "hp_success_pct",
    "alloc_fail",
)

ALLOC_ORDER = ["bitmap", "summary", "list", "freelist"]
ALLOC_COLOR = {
    "bitmap": "#1f77b4",
    "summary": "#2ca02c",
    "list": "#ff7f0e",
    "freelist": "#d62728",
}
ALLOC_MARKER = {
    "bitmap": "o",
    "summary": "s",
    "list": "^",
    "freelist": "D",
}
MIX_ORDER = ["base", "kernel", "huge"]
MIX_COLOR = {
    "base": "#4c78a8",
    "kernel": "#f58518",
    "huge": "#54a24b",
}
WRAPPER_ORDER = ["bare", "depot-lazy-c128-d512"]
STYLES = ["-", "--", ":", "-."]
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
                for key in NUM:
                    value = row.get(key)
                    row[key] = float(value) if value not in (None, "") else None
                row.setdefault("machine", fp.stem)
                rows.append(row)
    return rows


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


def ok_capacity_rows(rows, yfield="usable_pct_free"):
    return [
        r for r in rows
        if r.get("status") == "ok"
        and r.get(yfield) is not None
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


def request_capacity_summary(rows, out):
    """Median usable/free by request, with p25-p75 bars."""
    clean = ok_capacity_rows(rows, "usable_pct_free")
    pools = common_pool_frames(clean)
    clean = [r for r in clean if r.get("pool_frames") in pools]
    if not clean:
        print(f"skip {out} - no comparable ok rows")
        return

    allocs = distinct(clean, "alloc", ALLOC_ORDER)
    wrappers = distinct(clean, "wrapper", WRAPPER_ORDER)
    mixes = distinct(clean, "mix", MIX_ORDER)
    requests = request_keys(clean)
    xs = list(range(len(requests)))
    labels = [request_label(r) for r in requests]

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
                    q25 = quantile(vals, 0.25)
                    q50 = quantile(vals, 0.50)
                    q75 = quantile(vals, 0.75)
                    medians.append(q50)
                    low.append(None if q25 is None or q50 is None else q50 - q25)
                    high.append(None if q75 is None or q50 is None else q75 - q50)
                valid = [(x, y, lo, hi) for x, y, lo, hi in zip(xs, medians, low, high) if y is not None]
                if not valid:
                    continue
                any_line = True
                vx, vy, vlo, vhi = zip(*valid)
                ax.errorbar(
                    vx,
                    vy,
                    yerr=[vlo, vhi],
                    marker=ALLOC_MARKER.get(alloc, "o"),
                    markerfacecolor="white",
                    ms=4,
                    lw=1.2,
                    capsize=2.5,
                    color=ALLOC_COLOR.get(alloc),
                    label=alloc if ri == 0 and ci == 0 else None,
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
    pool_txt = ", ".join(str(int(p)) for p in pools)
    fig.suptitle(
        f"Request-size capacity summary (status=ok, common pools: {pool_txt})",
        fontsize=11,
    )
    finish(fig, out)


def large_request_lower_tail(rows, out):
    """p10-p25 lower-tail range and median for 256-frame and huge requests."""
    clean = ok_capacity_rows(rows, "usable_pct_free")
    pools = common_pool_frames(clean)
    clean = [r for r in clean if r.get("pool_frames") in pools]
    if not clean:
        print(f"skip {out} - no comparable ok rows")
        return

    allocs = distinct(clean, "alloc", ALLOC_ORDER)
    wrappers = distinct(clean, "wrapper", WRAPPER_ORDER)
    mixes = distinct(clean, "mix", MIX_ORDER)
    requests = [("base", 256), ("huge", 512)]
    offsets = {
        mix: (i - (len(mixes) - 1) / 2.0) * 0.18
        for i, mix in enumerate(mixes)
    }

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
                    p10 = quantile(vals, 0.10)
                    p25 = quantile(vals, 0.25)
                    med = quantile(vals, 0.50)
                    if p10 is None or p25 is None or med is None:
                        continue
                    x = xi + offsets[mix]
                    color = MIX_COLOR.get(mix)
                    ax.vlines(x, p10, p25, color=color, lw=3.0, alpha=0.75)
                    ax.plot(
                        x,
                        med,
                        marker="o",
                        ms=4,
                        color=color,
                        label=mix if ri == 0 and ci == 0 and first else None,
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
    pool_txt = ", ".join(str(int(p)) for p in pools)
    fig.suptitle(
        f"Large-request lower tail: p10-p25 bar, median dot (status=ok, common pools: {pool_txt})",
        fontsize=11,
    )
    finish(fig, out)


def cell_pair(rows, xfield, yfield, **eq):
    pairs = [
        (r[xfield], r[yfield])
        for r in rows
        if r.get(xfield) is not None
        and r.get(yfield) is not None
        and r.get("status") != "fragmentation-timeout"
        and all(r.get(k) == v for k, v in eq.items())
    ]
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
    return [p[0] for p in points], [p[1] for p in points]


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
                    xs, ys = series(rows, alloc, wrapper, mix, pool, request, machine, yfield)
                    if not xs:
                        continue
                    any_line = True
                    label = alloc + (f" {machine}" if len(machines) > 1 else "")
                    ax.plot(
                        xs,
                        ys,
                        marker=ALLOC_MARKER.get(alloc, "o"),
                        ms=4,
                        markerfacecolor="none",
                        color=ALLOC_COLOR.get(alloc),
                        ls=style[machine],
                        label=label if (ri == 0 and ci == 0) else None,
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
