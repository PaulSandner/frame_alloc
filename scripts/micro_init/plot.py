#!/usr/bin/env python3
"""Render the init / cold-start micro-latency figures from the tidy CSV(s).

Reads either a single CSV or a directory of per-machine CSVs (unioned by the
`machine` column), so a second machine's run drops straight in. Colour encodes
the per-figure series (allocator base, or sparse/dense backing); an optional
`variant` (host placement, request size, alloc kind) is a secondary marker/style
encoding; line style also encodes the machine when several are present.

Every group is per-op, so each point carries a median→p99 tail band and the
dashed Instant floor (read from the sibling <machine>.meta.json). The first_alloc
`*_warm` rows are batch means (no single-op tail): they show median-CI bars only.

Pure matplotlib + stdlib csv/json (no pandas/seaborn): `pip install matplotlib`.

    python3 scripts/micro_init/plot.py benches/data/micro_init/ figures/micro_init/

Figures (each .svg + .pdf): micro_init_<group> for each of init_span,
init_span_cold, init_ranges, init_host, first_alloc, add_usable_boot,
add_usable_live, regioned_init.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

STYLES = ["-", "--", ":", "-."]  # one per machine
NUM = ("x", "median_ns", "mean_ns", "ci_lo_ns", "ci_hi_ns",
       "p50_ns", "p95_ns", "p99_ns", "max_ns")

# Fixed colours/markers so a concept keeps its hue across figures.
BASE_COLOR = {"bitmap": "#1f77b4", "summary": "#e07b00",
              "list": "#177245", "freelist": "#9467bd",
              "sparse": "#1f77b4", "dense": "#d62728"}
BASE_MARK = {"bitmap": "o", "summary": "s", "list": "^", "freelist": "D",
             "sparse": "o", "dense": "X"}
# Secondary `variant` -> marker (placement / request size / alloc kind).
VAR_MARK = {"start": "o", "mid": "s", "end": "^",
            "base": "o", "huge": "s", "warm": ".",
            "f1": "o", "m2": "s", "big": "^"}

FLOOR_STYLE = dict(color="#888", ls=(0, (4, 3)), lw=0.9, zorder=0)

# Per-group titles / axis labels.
GROUPS = {
    "init_span":       ("Init time vs span", "span (base frames)", "log"),
    "init_span_cold":  ("Init time vs span (cold metadata)", "span (base frames)", "log"),
    "init_ranges":     ("Init time vs usable-range count", "usable ranges", "log"),
    "init_host":       ("Init time vs bitmap-host placement", "usable ranges", "log"),
    "first_alloc":     ("First allocation after init", "span (base frames)", "log"),
    "add_usable_boot": ("add_usable donation cost at boot", "donated frames", "log"),
    "add_usable_live": ("add_usable donation cost under occupancy", "occupancy (%)", "linear"),
    "regioned_init":   ("Regioned init vs region count", "regions", "linear"),
}

LABEL = {"bitmap": "bitmap buddy", "summary": "summary buddy",
         "list": "list buddy", "freelist": "freelist",
         "sparse": "sparse spans", "dense": "committed spans"}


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


def floor_ns(path):
    """Median Instant floor from any sibling <machine>.meta.json."""
    path = Path(path)
    metas = list(path.glob("*.meta.json")) if path.is_dir() else \
        list(path.parent.glob("*.meta.json"))
    for m in metas:
        try:
            v = json.load(open(m)).get("instant_floor_ns")
            if v:
                return float(v)
        except (OSError, ValueError):
            pass
    return None


def series_key(r):
    """(colour key, variant) for a row."""
    return r["series"], r["variant"]


def plot_group(rows, group, machines, floor, outdir):
    title, xlabel, xscale = GROUPS[group]
    grp = [r for r in rows if r["group"] == group]
    if not grp:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    buckets = defaultdict(list)
    for r in grp:
        buckets[(r["machine"], r["series"], r["variant"])].append(r)

    seen_series, seen_var = {}, {}
    for (machine, series, variant), pts in sorted(buckets.items()):
        pts = [p for p in pts if p["x"] is not None and p["median_ns"] is not None]
        if not pts:
            continue
        pts.sort(key=lambda p: p["x"])
        xs = [p["x"] for p in pts]
        med = [p["median_ns"] for p in pts]
        color = BASE_COLOR.get(series, "#555")
        mark = VAR_MARK.get(variant, BASE_MARK.get(series, "o"))
        style = STYLES[machines.index(machine) % len(STYLES)] if len(machines) > 1 else "-"
        seen_series[series] = color
        if variant:
            seen_var[variant] = mark

        # median→p99 tail band for per-op points.
        per_op = [p for p in pts if p["mode"] == "per_op" and p["p99_ns"]]
        if per_op:
            bx = [p["x"] for p in per_op]
            lo = [p["p50_ns"] for p in per_op]
            hi = [p["p99_ns"] for p in per_op]
            ax.fill_between(bx, lo, hi, color=color, alpha=0.12, lw=0, zorder=1)
        else:
            # batched: median-CI error bars.
            err_lo = [m - p["ci_lo_ns"] for m, p in zip(med, pts)]
            err_hi = [p["ci_hi_ns"] - m for m, p in zip(med, pts)]
            ax.errorbar(xs, med, yerr=[err_lo, err_hi], fmt="none",
                        ecolor=color, elinewidth=0.8, capsize=2, alpha=0.7, zorder=2)

        ax.plot(xs, med, style, color=color, marker=mark, ms=5, lw=1.4, zorder=3)

    if floor:
        ax.axhline(floor, **FLOOR_STYLE)
        ax.text(0.99, floor, f" floor {floor:.0f} ns", va="bottom", ha="right",
                transform=ax.get_yaxis_transform(), color="#888", fontsize=7)

    ax.set_xscale(xscale)
    # log-y when the medians span more than ~30x.
    vals = [r["median_ns"] for r in grp if r["median_ns"]]
    if vals and max(vals) / max(min(vals), 1e-9) > 30:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("time per op (ns)")
    ax.set_title(title)
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.5)

    handles = [Line2D([], [], color=c, marker=BASE_MARK.get(s, "o"), lw=1.4,
                      label=LABEL.get(s, s)) for s, c in sorted(seen_series.items())]
    if seen_var:
        handles.append(Line2D([], [], color="none", label=""))
        handles += [Line2D([], [], color="#555", marker=m, lw=0, label=v)
                    for v, m in sorted(seen_var.items())]
    if len(machines) > 1:
        handles.append(Line2D([], [], color="none", label=""))
        handles += [Line2D([], [], color="#555", ls=STYLES[i % len(STYLES)], label=mc)
                    for i, mc in enumerate(machines)]
    ax.legend(handles=handles, fontsize=8, framealpha=0.9)

    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(Path(outdir) / f"micro_init_{group}.{ext}")
    plt.close(fig)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/micro_init"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "figures/micro_init"
    Path(outdir).mkdir(parents=True, exist_ok=True)
    rows = load(src)
    machines = sorted({r["machine"] for r in rows})
    floor = floor_ns(src)
    for group in GROUPS:
        plot_group(rows, group, machines, floor, outdir)
    print(f"wrote {len(GROUPS)} figures to {outdir} (machines: {', '.join(machines)})")


if __name__ == "__main__":
    main()
