#!/usr/bin/env python3
"""Render figures for the stochastic fragmentation capacity sweep.

Reads a single CSV or a directory of per-machine CSVs from
`benches/data/fragmentation_sweep/`. Figures are written as SVG and PDF:

* `usable_free_<wrapper>_<request>.{svg,pdf}`:
  usable_pct_free vs final_fill_pct, lines by allocator, faceted by mix and pool.
* `huge_pct_pool_<wrapper>.{svg,pdf}`:
  huge request usable_pct_pool vs final_fill_pct.

The plots intentionally use only the new capacity-probe columns, not the legacy
selection-frag backend-specific metrics.
"""
import csv
import os
import statistics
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
WRAPPER_ORDER = ["bare", "depot-lazy-c128-d512"]
STYLES = ["-", "--", ":", "-."]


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
