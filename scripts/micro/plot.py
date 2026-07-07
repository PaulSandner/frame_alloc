#!/usr/bin/env python3
"""Render the micro-latency figures from the tidy CSV(s).

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column). Colour encodes the allocator base (fixed assignment, CVD-
checked palette with per-base markers as secondary encoding); line style
encodes the machine; metadata temperature is a facet, never a colour.

Pure matplotlib + stdlib csv/json (no pandas/seaborn): `pip install matplotlib`.

    python3 scripts/micro/plot.py benches/data/micro/ figures/micro/

Figures (each written as .svg + .pdf): micro_scan_cost, micro_split_depth,
micro_merge_scan, micro_ff_walk, micro_insert_pos, micro_coalesce,
micro_tier_hit_period, micro_depot_flush.
"""
import csv, json, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COLOR = {"bitmap": "#1f77b4", "summary": "#e07b00", "list": "#177245", "freelist": "#9467bd"}
MARKER = {"bitmap": "o", "summary": "s", "list": "^", "freelist": "D"}
BASES = ["bitmap", "summary", "list", "freelist"]
PLACES = ["start", "mid", "end"]
TEMPS = ["warm", "cold"]
STYLES = ["-", "--", ":", "-."]  # one per machine
NUM = ("x", "median_ns", "mean_ns", "ci_lo_ns", "ci_hi_ns", "p95_ns", "p99_ns", "max_ns")

BATCH = 64  # micro_tiers CAP/2; one tier_period = 6*BATCH ops

FLOOR_STYLE = dict(color="#888", ls=(0, (4, 3)), lw=0.9, zorder=0)

# Studies whose *warm* points are batched (state-restoring) round trips: they
# sample batch means, so their p99/max are not single-op tails and the Instant
# floor does not apply. Everything else - and every cold point - is per-op.
BATCHED_WARM = {"scan_cost", "split_depth", "ff_walk", "tier_hit", "tier_period"}

# Placement column headers: the abstract start/mid/end tag means a different
# concrete thing in each study, so spell it out per figure.
PLACE_TITLES = {
    "scan_cost": {
        "start": "start · free frame first (shallow scan)",
        "mid": "mid · free frame mid-pool (half scan)",
        "end": "end · free frame last (full scan, worst case)",
    },
    "merge_scan": {
        "start": "start · buddy at list head (short scan)",
        "mid": "mid · buddy mid-list",
        "end": "end · buddy at list tail (full scan, worst case)",
    },
}


def per_op(study, temp):
    """True where a point times single ops (tail band + Instant floor apply)."""
    return temp == "cold" or study not in BATCHED_WARM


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


def curve(rows):
    """Sorted arrays (x, median, p99, ci_lo, ci_hi) for the points with a median."""
    rr = sorted((r for r in rows if r["median_ns"] is not None), key=lambda r: r["x"])
    return ([r["x"] for r in rr], [r["median_ns"] for r in rr], [r["p99_ns"] for r in rr],
            [r["ci_lo_ns"] for r in rr], [r["ci_hi_ns"] for r in rr])


def style_axes(ax):
    ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def draw_floor(ax, floors):
    """Dashed Instant-floor reference line(s), one per distinct machine floor.
    With >1 machine, tag each line with the machine(s) it belongs to at the
    right edge, since a floor otherwise carries no machine encoding."""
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
    """Set the one-line suptitle, then write `out.svg` + `out.pdf` (vector,
    thesis-ready; `out` has no extension). Matches scripts/depot_sweep style."""
    fig.suptitle(title, fontsize=fontsize)
    top = 0.90 if "\n" in title else 0.95  # reserve more for a two-line headline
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


def facet_grid(rows, machines, floors, study, series_key, series_vals, xlabel, out,
               title, xscale="log", facets_places=True):
    """temp-rows × placement-cols grid of median-latency lines."""
    temps = [t for t in TEMPS if sel(rows, study=study, temp=t)]
    cols = PLACES if facets_places else [""]
    fig, axes = plt.subplots(len(temps), len(cols), squeeze=False,
                             figsize=(3.6 * len(cols), 3.0 * len(temps)),
                             sharex=True, sharey="row")
    col_titles = PLACE_TITLES.get(study, {})
    floored = False
    for ti, temp in enumerate(temps):
        band = per_op(study, temp)
        for ci, place in enumerate(cols):
            ax = axes[ti][ci]
            for mi, m in enumerate(machines):
                for s in series_vals:
                    kv = dict(study=study, temp=temp, machine=m)
                    kv[series_key] = s
                    if facets_places:
                        kv["placement"] = place
                    label = s if mi == 0 else None
                    line(ax, sel(rows, **kv), COLOR.get(s, "#444"),
                         MARKER.get(s, "o"), STYLES[mi % len(STYLES)], label, band=band)
            if band:
                floored |= draw_floor(ax, floors)
            ax.set_xscale(xscale)
            ax.set_yscale("log")
            style_axes(ax)
            if ti == 0 and facets_places:
                ax.set_title(col_titles.get(place, place), fontsize=8.5)
            if ci == 0:
                ax.set_ylabel(f"{temp} - ns/op (median)")
            if ti == len(temps) - 1:
                ax.set_xlabel(xlabel)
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


def bars(ax, labels, meds, los, his, color="#1f77b4", p99=None):
    """Bars with asymmetric CI error bars; optional p99 tail tick per bar."""
    x = range(len(labels))
    yerr = [[m - l if l is not None else 0.0 for m, l in zip(meds, los)],
            [h - m if h is not None else 0.0 for m, h in zip(meds, his)]]
    ax.bar(x, meds, color=color, width=0.6, yerr=yerr,
           error_kw=dict(ecolor="#333", elinewidth=1.0, capsize=3))
    if p99:
        ax.scatter(list(x), p99, marker="_", color="#333", s=140, linewidths=1.2,
                   zorder=5, label="p99")
    ax.set_xticks(list(x), labels)
    for i, v in enumerate(meds):
        ax.annotate(f"{v:,.0f}", (i, v), ha="center", va="bottom", fontsize=8)
    style_axes(ax)


def cand_map(rows):
    """candidate -> (median, ci_lo, ci_hi, p99)."""
    return {r["candidate"]: (r["median_ns"], r["ci_lo_ns"], r["ci_hi_ns"], r["p99_ns"])
            for r in rows}


def tier_figures(rows, machines, outdir):
    # tier_hit / tier_period are batched round trips: batch-mean points, so no
    # tail band and no Instant floor - only the median-CI error bars apply.
    for m in machines:  # small per-machine figures; unions add nothing here
        hit = cand_map(sel(rows, study="tier_hit", machine=m))
        per = cand_map(sel(rows, study="tier_period", machine=m))
        if hit or per:
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
            cands = [c for c in ["bare", "mag", "depot"] if c in hit]
            bars(a1, cands, *([hit[c][i] for c in cands] for i in range(3)))
            a1.set_ylabel("ns / round trip (median)")
            a1.set_title("tier_hit · fast-path round trip (stays in top tier)", fontsize=8.5)
            cands = [c for c in ["bare", "mag", "depot"] if c in per]
            div = 6 * BATCH  # per-op over one period
            bars(a2, cands, *([per[c][i] / div if per[c][i] is not None else None
                               for c in cands] for i in range(3)))
            a2.set_ylabel("ns / op over one period")
            a2.set_title(f"tier_period · amortised op (one refill+drain / {div} ops)",
                         fontsize=8.5)
            # Derived refill+drain excess: period − 3·BATCH · hit round trips.
            for c in ("mag", "depot"):
                if c in per and c in hit:
                    excess = per[c][0] - 3 * BATCH * hit[c][0]
                    a2.annotate(f"{c}: refill+drain ≈ {excess:,.0f} ns",
                                (0.98, 0.92 - 0.09 * (c == "depot")), ha="right",
                                xycoords="axes fraction", fontsize=8, color="#444")
            finish(fig, outdir / f"micro_tier_hit_period_{m}",
                   f"Wrapper tier costs over a summary-buddy backend - {m}\n"
                   "(left: fast-path layer tax vs the bare backend; right: op cost "
                   "amortised over one refill+drain cycle; error bars = median CI)")

    fl = sel(rows, study="depot_flush")
    if fl:
        floors = {m: f for m, f in FLOORS.items() if m in machines}
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        for mi, m in enumerate(machines):
            line(ax, sel(fl, machine=m), COLOR["summary"], "s",
                 STYLES[mi % len(STYLES)], m if len(machines) > 1 else "flush", band=True)
        floored = draw_floor(ax, floors)
        ax.set_xlabel("depot occupancy d (frames)")
        ax.set_ylabel("ns / flush() (median)")
        ax.set_yscale("log")
        style_axes(ax)
        handles = ax.get_legend_handles_labels()[0]
        if floored:
            handles.append(Line2D([], [], label="Instant floor", **FLOOR_STYLE))
        ax.legend(handles=handles, fontsize=8, frameon=False)
        finish(fig, outdir / "micro_depot_flush",
               "Depot flush cost vs occupancy (band = median->p99)\n"
               "(drains the d buffered frames to the backend; d = 0 is the empty-flush baseline)")


FLOORS = {}  # machine -> instant_floor_ns, populated in main()


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <csv-or-dir> <outdir>")
    global FLOORS
    rows = load(sys.argv[1])
    FLOORS = load_floors(sys.argv[1])
    outdir = Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    machines = sorted({r["machine"] for r in rows})
    floors = {m: f for m, f in FLOORS.items() if m in machines}

    facet_grid(rows, machines, floors, "scan_cost", "base", BASES,
               "order-0 L1 words W", outdir / "micro_scan_cost",
               "Scan cost - finding the single free frame in a W-word pool "
               "(bitmap/summary scan O(W), list/freelist O(1); columns = scan depth, "
               "rows = cache temperature; band = median->p99, log–log)")
    facet_grid(rows, machines, floors, "split_depth", "base", ["bitmap", "summary", "list"],
               "split / merge depth (levels)", outdir / "micro_split_depth",
               "Split/merge depth - buddy split+merge machinery vs cascade depth\n"
               "(one alloc splits d levels, the free merges them back; rows = cache "
               "temperature; band = median->p99, log y)",
               xscale="linear", facets_places=False)
    facet_grid(rows, machines, floors, "merge_scan", "base", ["list", "bitmap"],
               "order-0 list length L", outdir / "micro_merge_scan",
               "Merge scan - the list buddy's O(n) buddy search on free "
               "(bitmap = O(1)-merge baseline; columns = buddy list position, "
               "rows = cache temperature; band = median->p99, log–log)")

    # ff_walk: single base, temps as columns, symlog x (R starts at 0).
    ff = sel(rows, study="ff_walk")
    if ff:
        temps = [t for t in TEMPS if sel(ff, temp=t)]
        fig, axes = plt.subplots(1, len(temps), squeeze=False,
                                 figsize=(3.6 * len(temps), 3.2), sharey=True)
        floored = False
        for ci, temp in enumerate(temps):
            ax = axes[0][ci]
            band = per_op("ff_walk", temp)
            for mi, m in enumerate(machines):
                line(ax, sel(ff, temp=temp, machine=m), COLOR["freelist"], "D",
                     STYLES[mi % len(STYLES)], m if len(machines) > 1 else "freelist",
                     band=band)
            if band:
                floored |= draw_floor(ax, floors)
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(left=-0.4)
            ax.set_yscale("log")
            style_axes(ax)
            ax.set_title(f"{temp} metadata", fontsize=8.5)
            ax.set_xlabel("too-short runs walked R")
        axes[0][0].set_ylabel("ns / round trip (median)")
        handles = axes[0][0].get_legend_handles_labels()[0]
        if floored:
            handles.append(Line2D([], [], label="Instant floor (cold)", **FLOOR_STYLE))
        if handles:
            axes[0][0].legend(handles=handles, fontsize=8, frameon=False)
        finish(fig, outdir / "micro_ff_walk",
               "First-fit walk - freelist alloc cost vs too-short runs skipped "
               "(cold ≈ one cache miss per node visited; columns = cache temperature; "
               "cold band = median->p99, log y)")

    # insert_pos: placement is the series (fixed palette order + markers).
    ip = sel(rows, study="insert_pos")
    if ip:
        pal = dict(zip(PLACES, ["#1f77b4", "#e07b00", "#177245"]))
        mk = dict(zip(PLACES, ["o", "s", "^"]))
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        for mi, m in enumerate(machines):
            for p in PLACES:
                line(ax, sel(ip, machine=m, placement=p), pal[p], mk[p],
                     STYLES[mi % len(STYLES)], p if mi == 0 else None, band=True)
        floored = draw_floor(ax, floors)
        ax.set_xscale("log")
        ax.set_yscale("log")
        style_axes(ax)
        ax.set_xlabel("free runs R")
        ax.set_ylabel("ns / insert (median)")
        handles, labels = ax.get_legend_handles_labels()
        if floored:
            handles.append(Line2D([], [], label="Instant floor", **FLOOR_STYLE))
            labels.append("Instant floor")
        ax.legend(handles=handles, fontsize=8, frameon=False, title="insert depth")
        finish(fig, outdir / "micro_insert_pos",
               "Insert position - freelist address-ordered insert walk (band = median->p99)\n"
               "(free depth start/mid/end in an R-run list; neighbours held so nothing "
               "coalesces; log–log)")

    # coalesce: four cases, one series -> single hue, per-op (CI + p99 + floor).
    co = sel(rows, study="coalesce")
    if co:
        for m in machines:
            by_case = {r["case"]: (r["median_ns"], r["ci_lo_ns"], r["ci_hi_ns"], r["p99_ns"])
                       for r in sel(co, machine=m)}
            cases = [c for c in ["none", "left", "right", "both"] if c in by_case]
            if not cases:
                continue
            fig, ax = plt.subplots(figsize=(4.8, 3.2))
            meds = [by_case[c][0] for c in cases]
            los = [by_case[c][1] for c in cases]
            his = [by_case[c][2] for c in cases]
            p99 = [by_case[c][3] for c in cases]
            bars(ax, cases, meds, los, his, COLOR["freelist"], p99=p99)
            draw_floor(ax, {m: floors[m]} if m in floors else {})
            ax.set_xlabel("adjacent free neighbours")
            ax.set_ylabel("ns / free (median)")
            handles = [Line2D([], [], color="#333", marker="_", ls="none", label="p99"),
                       Line2D([], [], label="Instant floor", **FLOOR_STYLE)]
            ax.legend(handles=handles, fontsize=8, frameon=False)
            finish(fig, outdir / f"micro_coalesce_{m}",
                   f"Coalesce cases - freelist free() merge arithmetic - {m}\n"
                   "(warm cache; walk ≈ 0, so only the merge bookkeeping differs; "
                   "error bars = median CI)")

    tier_figures(rows, machines, outdir)


if __name__ == "__main__":
    main()
