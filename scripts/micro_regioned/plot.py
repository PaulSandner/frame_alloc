#!/usr/bin/env python3
"""Render the regioned-wrapper micro-latency figures from the tidy CSV(s).

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column), so a second machine's run drops straight in. Colour encodes
the per-figure series (region-count, request size, or owner placement — a fixed
assignment with per-series markers as a secondary encoding); line style encodes
the machine. The per-op groups (`free_route`, `add_usable_route`) carry a
median→p99 tail band and the dashed Instant floor; the batched groups sample
batch means, so they show only the median-CI error bars.

Pure matplotlib + stdlib csv/json (no pandas/seaborn): `pip install matplotlib`.

    python3 scripts/micro_regioned/plot.py benches/data/micro_regioned/ figures/micro_regioned/

Figures (each written as .svg + .pdf): micro_regioned_local_hit,
micro_regioned_fallback_depth, micro_regioned_fallback_fail,
micro_regioned_free_route, micro_regioned_add_usable_route,
micro_regioned_chain_depth, micro_regioned_pinned_region,
micro_regioned_largest_boundary.
"""
import csv, json, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

STYLES = ["-", "--", ":", "-."]  # one per machine
PALETTE = ["#1f77b4", "#e07b00", "#177245", "#9467bd", "#d62728"]
NUM = ("x", "regions", "depth", "median_ns", "mean_ns", "ci_lo_ns", "ci_hi_ns",
       "p50_ns", "p95_ns", "p99_ns", "max_ns")

# Fixed colours/markers for the recurring series keys, so the same concept keeps
# its hue across figures. Owner/hit/target placement shares the start/mid/end
# ramp; everything else gets a role-specific hue.
PLACE_COLOR = {"start": "#1f77b4", "mid": "#e07b00", "end": "#177245"}
PLACE_MARK = {"start": "o", "mid": "s", "end": "^"}
FIXED_COLOR = {
    "bare": "#9467bd", "regioned": "#1f77b4",
    "base": "#1f77b4", "huge": "#e07b00",
    "fits_one": "#177245", "spans_regions": "#d62728",
    "f1": "#1f77b4", "m2": "#e07b00",
    "fail": "#d62728",
    **PLACE_COLOR,
}
FIXED_MARK = {
    "bare": "D", "regioned": "o", "base": "o", "huge": "s",
    "fits_one": "o", "spans_regions": "X", "f1": "o", "m2": "s", "fail": "X",
    **PLACE_MARK,
}

FLOOR_STYLE = dict(color="#888", ls=(0, (4, 3)), lw=0.9, zorder=0)

# Human labels for the recurring series keys (legend text).
SERIES_LABEL = {
    "bare": "bare backend", "regioned": "regioned wrapper",
    "base": "base frame", "huge": "2 MiB huge",
    "fits_one": "fits one region", "spans_regions": "spans regions (must fail)",
    "f1": "donate 1 frame", "m2": "donate 2 MiB", "fail": "all-fail",
    "start": "start", "mid": "mid", "end": "end",
}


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
                    r[k] = float(r[k]) if r.get(k) not in (None, "") else None
                rows.append(r)
    return rows


def load_floors(path):
    """machine -> instant_floor_ns from the sibling `*.meta.json`(s)."""
    path = Path(path)
    metas = sorted(path.glob("*.meta.json")) if path.is_dir() \
        else [path.with_suffix(".meta.json")]
    floors = {}
    for mp in metas:
        if not mp.exists():
            continue
        d = json.loads(mp.read_text())
        f = d.get("measurement", {}).get("instant_floor_ns")
        m = d.get("machine")
        if f and m:
            floors[m] = float(f)
    return floors


def sel(rows, **kv):
    return [r for r in rows if all(r.get(k) == v for k, v in kv.items())]


def distinct(rows, key, order=None):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        return [v for v in order if v in vals] + [v for v in vals if v not in order]
    try:
        return sorted(vals, key=float)
    except (TypeError, ValueError):
        return sorted(vals)


def color_of(v, cmap):
    return cmap.get(v, "#444")


def curve(rows):
    """Sorted arrays (x, median, p99, ci_lo, ci_hi) for the points with a median."""
    rr = sorted((r for r in rows if r["median_ns"] is not None), key=lambda r: r["x"])
    return ([r["x"] for r in rr], [r["median_ns"] for r in rr], [r["p99_ns"] for r in rr],
            [r["ci_lo_ns"] for r in rr], [r["ci_hi_ns"] for r in rr])


def style_axes(ax):
    ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def draw_floor(ax, floors):
    """Dashed Instant-floor reference line(s), one per distinct machine floor."""
    by_val = {}
    for m, f in floors.items():
        by_val.setdefault(f, []).append(m)
    multi = len(floors) > 1
    for f in sorted(by_val):
        ax.axhline(f, **FLOOR_STYLE)
        if multi:
            ax.text(0.995, f, ", ".join(sorted(by_val[f])),
                    transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    fontsize=6.5, color="#888", clip_on=True)
    return bool(floors)


def finish(fig, out, title, fontsize=10.5):
    fig.suptitle(title, fontsize=fontsize)
    top = 0.90 if "\n" in title else 0.95
    fig.tight_layout(rect=(0, 0, 1, top))
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}.svg / .pdf")


def line(ax, rows, color, marker, ls, label, band=False):
    """Median line, CI error bars, and (per-op only) a median->p99 tail band."""
    xs, med, p99, lo, hi = curve(rows)
    if not xs:
        return False
    if band:
        top = [p if p is not None else m for m, p in zip(med, p99)]
        ax.fill_between(xs, med, top, color=color, alpha=0.15, lw=0, zorder=1)
    yerr = [[m - l if l is not None else 0.0 for m, l in zip(med, lo)],
            [h - m if h is not None else 0.0 for m, h in zip(med, hi)]]
    ax.errorbar(xs, med, yerr=yerr, fmt="none", ecolor=color, elinewidth=0.8,
                capsize=2, alpha=0.6, zorder=2)
    ax.plot(xs, med, color=color, marker=marker, linestyle=ls, markersize=4,
            linewidth=1.6, label=label, zorder=3)
    return True


def region_xaxis(ax, cell):
    """Log2 x-axis ticked at the swept region counts."""
    xs = sorted({r["x"] for r in cell if r["x"] is not None})
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(x)}" for x in xs])


def draw_panel(ax, cell, line_key, line_order, machines, floors, band,
               logx_regions, cmap, mmap):
    """One panel: a coloured line per `line_key` value; machine -> line style."""
    line_vals = distinct(cell, line_key, line_order)
    for lv in line_vals:
        for mi, m in enumerate(machines):
            pts = sel(cell, machine=m, **{line_key: lv})
            lbl = SERIES_LABEL.get(lv, lv) if mi == 0 else None
            line(ax, pts, color_of(lv, cmap), mmap.get(lv, "o"),
                 STYLES[mi % len(STYLES)], lbl, band=band)
    floored = draw_floor(ax, floors) if band else False
    if logx_regions:
        region_xaxis(ax, cell)
    ax.set_yscale("log")
    style_axes(ax)
    return floored


def figure(rows, machines, floors, *, group, line_key, line_order, xlabel,
           out, title, ylabel="ns / op (median)", col_key=None, col_order=None,
           col_title="{}", logx_regions=True):
    cell0 = sel(rows, group=group)
    if not cell0:
        return
    band = cell0[0]["mode"] == "per_op"
    cmap = {v: FIXED_COLOR.get(v, PALETTE[i % len(PALETTE)])
            for i, v in enumerate(distinct(cell0, line_key, line_order))}
    mmap = {v: FIXED_MARK.get(v, "o") for v in cmap}
    cols = distinct(cell0, col_key, col_order) if col_key else [None]
    fig, axes = plt.subplots(1, len(cols), squeeze=False,
                             figsize=(4.2 * len(cols), 3.4), sharey=True)
    floored = False
    for ci, cv in enumerate(cols):
        ax = axes[0][ci]
        cell = sel(cell0, **({col_key: cv} if col_key else {}))
        floored |= draw_panel(ax, cell, line_key, line_order, machines, floors,
                              band, logx_regions, cmap, mmap)
        if col_key:
            ax.set_title(col_title.format(SERIES_LABEL.get(cv, cv)), fontsize=8.5)
        ax.set_xlabel(xlabel)
        if ci == 0:
            ax.set_ylabel(ylabel)
    handles = axes[0][0].get_legend_handles_labels()[0]
    if floored:
        handles.append(Line2D([], [], label="Instant floor (per-op)", **FLOOR_STYLE))
    if handles:
        axes[0][0].legend(handles=handles, fontsize=8, frameon=False)
    if len(machines) > 1:
        for mi, m in enumerate(machines):
            axes[0][-1].plot([], [], color="#666", linestyle=STYLES[mi % len(STYLES)], label=m)
        axes[0][-1].legend(fontsize=8, frameon=False)
    finish(fig, out, title)


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <csv-or-dir> <outdir>")
    rows = load(sys.argv[1])
    floors = load_floors(sys.argv[1])
    outdir = Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    machines = sorted({r["machine"] for r in rows})
    floors = {m: f for m, f in floors.items() if m in machines}

    PLACES = ["start", "mid", "end"]

    # local_hit: the wrapper floor. `bare` is a lone backend; `regioned` adds the
    # round-robin start + address-routed free. Flat in R (home always hits first).
    figure(rows, machines, floors, group="local_hit",
           line_key="series", line_order=["bare", "regioned"],
           xlabel="regions R", ylabel="ns / round trip (median)",
           out=outdir / "micro_regioned_local_hit",
           title="Local hit — first-choice region succeeds (no fallback)\n"
                 "(bare backend vs regioned wrapper; the gap is the wrapper floor; "
                 "flat in R, log2 x / log y)")

    # fallback_depth: probe cost vs how many exhausted regions precede the hit.
    # One line per region count; x is the depth, so linear x.
    figure(rows, machines, floors, group="fallback_depth",
           line_key="series", line_order=None,
           xlabel="fallback depth d (empty regions probed)",
           ylabel="ns / round trip (median)", logx_regions=False,
           out=outdir / "micro_regioned_fallback_depth",
           title="Fallback depth — round-robin probing of exhausted regions\n"
                 "(home + d-1 fallbacks empty, region d holds one free frame; "
                 "one line per region count, linear x / log y)")

    # fallback_fail: total-miss path. One backend OOM becomes R backend OOM
    # probes, so both request sizes grow linearly in R.
    figure(rows, machines, floors, group="fallback_fail",
           line_key="series", line_order=["base", "huge"],
           xlabel="regions R", ylabel="ns / failed alloc (median)",
           out=outdir / "micro_regioned_fallback_fail",
           title="Fallback fail — every region exhausted (worst-case miss)\n"
                 "(R backend OOM probes per request; base and 2 MiB requests; log2 x / log y)")

    # free_route: the linear region_of() address scan on free, owner at
    # start/mid/end. Per-op: tail band + Instant floor.
    figure(rows, machines, floors, group="free_route",
           line_key="placement", line_order=PLACES,
           xlabel="regions R", ylabel="ns / free (median)",
           out=outdir / "micro_regioned_free_route",
           title="Free route — linear region_of() scan on deallocation\n"
                 "(owner region at start/mid/end; band = median→p99, log2 x / log y)")

    # add_usable_route: late-donation routing, faceted by donated size, lines by
    # owner placement. Per-op with a fresh-allocator rebuild.
    figure(rows, machines, floors, group="add_usable_route",
           line_key="placement", line_order=PLACES,
           col_key="series", col_order=["f1", "m2"], col_title="{}",
           xlabel="regions R", ylabel="ns / add_usable (median)",
           out=outdir / "micro_regioned_add_usable_route",
           title="Add-usable route — post-init donation routing\n"
                 "(reserved hole donated at owner start/mid/end; columns = donated size; "
                 "band = median→p99, log2 x / log y)")

    # chain_depth: alloc_in_chain probe cost, hit at start/mid/end plus all-fail.
    figure(rows, machines, floors, group="chain_depth",
           line_key="series", line_order=[*PLACES, "fail"],
           xlabel="chain length / regions R", ylabel="ns / alloc_in_chain (median)",
           out=outdir / "micro_regioned_chain_depth",
           title="Chain depth — explicit alloc_in_chain policy probing\n"
                 "(d exhausted regions before the hit at start/mid/end, plus all-fail; "
                 "log2 x / log y)")

    # pinned_region: alloc_in_region baseline — policy already names the target.
    figure(rows, machines, floors, group="pinned_region",
           line_key="placement", line_order=PLACES,
           xlabel="regions R", ylabel="ns / round trip (median)",
           out=outdir / "micro_regioned_pinned_region",
           title="Pinned region — explicit alloc_in_region selection\n"
                 "(target at start/mid/end; index + assert + one backend op; log2 x / log y)")

    # largest_request_boundary: the structural rule. fits_one is flat; spans
    # walks all R backends and fails, so it climbs with R.
    figure(rows, machines, floors, group="largest_request_boundary",
           line_key="series", line_order=["fits_one", "spans_regions"],
           xlabel="regions R", ylabel="ns / request (median)",
           out=outdir / "micro_regioned_largest_boundary",
           title="Largest-request boundary — one allocation cannot span regions\n"
                 "(2 MiB request: satisfiable in one region vs. only if regions combined; "
                 "log2 x / log y)")


if __name__ == "__main__":
    main()
