#!/usr/bin/env python3
"""Render the deterministic footprint figures.

Reads the CSV emitted by:

    FOOT_FORMAT=csv cargo bench --features stats --bench footprint

No per-machine unioning is needed: the footprint report is deterministic and
contains no timing data. Pure matplotlib + stdlib csv (no pandas):
`pip install matplotlib`.

    python3 scripts/footprint/plot.py /tmp/footprint.csv figures/footprint/

Figures: metadata_overhead, in_pool_meta_bytes,
        wrapper/metadata_overhead, wrapper/in_pool_meta_bytes.
Tables (markdown): control_struct.md, wrapper/control_struct.md.
"""
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/frame_alloc_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_BYTES = 4096

NUM = (
    "pool_frames",
    "managed_bytes",
    "control_struct_bytes",
    "in_pool_meta_bytes",
    "total_meta_bytes",
    "overhead_pct",
    "meta_bytes_per_frame",
    "seq_capacity_frames",
)

SLOTS_SWEEP = [4, 16, 64]
SLOTS_STYLE = {4: ":", 16: "--", 64: "-"}

MAG_CAP_COLOR = {64: "#9467bd", 128: "#8c564b"}
DEPOT_CAP_COLOR = {(128, 512): "#e377c2", (128, 2048): "#17becf"}


def mag_config(slots, cap):
    return f"s{slots}-c{cap}"


def depot_config(slots, cap, dcap):
    return f"s{slots}-c{cap}-d{dcap}"


MAG_WRAPPER_ROWS = [
    ("magazine", mag_config(slots, cap), MAG_CAP_COLOR[cap], SLOTS_STYLE[slots])
    for cap in (64, 128)
    for slots in SLOTS_SWEEP
]
DEPOT_WRAPPER_ROWS = [
    ("depot", depot_config(slots, cap, dcap), DEPOT_CAP_COLOR[(cap, dcap)], SLOTS_STYLE[slots])
    for cap, dcap in ((128, 512), (128, 2048))
    for slots in SLOTS_SWEEP
]
WRAPPER_ROWS = MAG_WRAPPER_ROWS + DEPOT_WRAPPER_ROWS

MAIN_DEPOT_CANDIDATE = f"depot-{depot_config(64, 128, 512)}"

CANDIDATE_ORDER = (
    [
        ("bitmap", "bare"),
        ("summary", "bare"),
        ("list", "bare"),
        ("freelist", "bare"),
    ]
    + [(alloc, config) for alloc, config, _color, _style in WRAPPER_ROWS]
    + [
        ("regioned-bitmap", "r4"),
        ("regioned-bitmap", "r16"),
        ("llfree", "lf"),
        ("ext-buddy", "lk"),
        ("ext-tlsf", "lk"),
    ]
)

COLOR = {
    "bitmap": "#1f77b4",
    "summary": "#2ca02c",
    "list": "#ff7f0e",
    "freelist": "#d62728",
    "regioned-bitmap-r4": "#7f7f7f",
    "regioned-bitmap-r16": "#bcbd22",
    "llfree": "#b15928",
    "ext-buddy": "#393b79",
    "ext-tlsf": "#637939",
}
STYLE = {}
for _alloc, _config, _color, _style in WRAPPER_ROWS:
    _key = f"{_alloc}-{_config}"
    COLOR[_key] = _color
    STYLE[_key] = _style

MARKER = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]

MAIN_CANDIDATES = [
    "bitmap",
    "summary",
    "list",
    "freelist",
    MAIN_DEPOT_CANDIDATE,
    "llfree",
    "ext-buddy",
    "ext-tlsf",
]

WRAPPER_CANDIDATES = [f"{alloc}-{config}" for alloc, config, _color, _style in WRAPPER_ROWS] + [
    "regioned-bitmap-r4",
    "regioned-bitmap-r16",
]


def candidate_key(row):
    alloc = row["alloc"]
    config = row["config"]
    if config in ("bare", "lk", "lf"):
        return alloc
    return f"{alloc}-{config}"


def candidate_label(key):
    return key.replace("regioned-bitmap", "regioned").replace("-", " ")


def load(path):
    if str(path) == "-":
        source = sys.stdin
        close = False
    else:
        source = open(path, newline="")
        close = True

    rows = []
    try:
        for r in csv.DictReader(source):
            for k in NUM:
                v = r.get(k)
                r[k] = float(v) if v not in (None, "") else None
            if r["managed_bytes"] and r["total_meta_bytes"] is not None:
                r["overhead_pct"] = (
                    100.0 * r["total_meta_bytes"] / r["managed_bytes"]
                )
            r["candidate"] = candidate_key(r)
            rows.append(r)
    finally:
        if close:
            source.close()

    if not rows:
        sys.exit(f"no CSV rows found at {path}")
    return rows


def distinct(rows, key, order=None):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        return [v for v in order if v in vals]
    try:
        return sorted(vals, key=float)
    except (TypeError, ValueError):
        return sorted(vals)


def candidate_order(rows, candidates=None):
    ordered = [candidate_key({"alloc": a, "config": c}) for a, c in CANDIDATE_ORDER]
    all_present = distinct(rows, "candidate")
    present = set(all_present)
    if candidates is not None:
        present &= set(candidates)
    return [c for c in ordered if c in present] + [
        c for c in all_present if c in present and c not in ordered
    ]


def pool_label(frames):
    b = frames * BASE_BYTES
    units = [("TiB", 1 << 40), ("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)]
    for suffix, scale in units:
        if b >= scale:
            val = b / scale
            return f"{val:g} {suffix}"
    return f"{int(b)} B"


def setup_pool_axis(ax, pools):
    ax.set_xscale("log", base=2)
    ax.set_xticks(pools)
    ax.set_xticklabels([pool_label(p) for p in pools], rotation=25, ha="right")
    ax.set_xlabel("pool size")
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)


def finish(fig, out):
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def series_segments(rows, cand, metric):
    pts = sorted((r for r in rows if r["candidate"] == cand),
                 key=lambda r: r["pool_frames"])
    segments = []
    xs, ys = [], []
    for r in pts:
        y = r[metric]
        # The footprint CSV rounds very small values to 0.0000. On a log axis
        # those are below the reported precision, so stop the line instead of
        # drawing a misleading vertical plunge at larger pool sizes.
        if y is None or y <= 0:
            if xs:
                segments.append((xs, ys))
                xs, ys = [], []
            continue
        xs.append(r["pool_frames"])
        ys.append(y)
    if xs:
        segments.append((xs, ys))
    return segments


def plot_lines(rows, out, metric, ylabel, title, candidates=None, logy=True):
    pools = distinct(rows, "pool_frames")
    candidates = candidate_order(rows, candidates)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for i, cand in enumerate(candidates):
        segments = series_segments(rows, cand, metric)
        if not segments:
            continue
        for si, (xs, ys) in enumerate(segments):
            ax.plot(xs, ys, marker=MARKER[i % len(MARKER)], ms=4.5,
                    color=COLOR.get(cand), lw=1.5, ls=STYLE.get(cand, "-"),
                    label=candidate_label(cand) if si == 0 else None)
    setup_pool_axis(ax, pools)
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=7, frameon=False, ncols=2)
    finish(fig, out)


def control_struct_table(rows, candidates=None):
    """Markdown table of `control_struct_bytes`/`seq_capacity_frames`, one row per
    candidate. Both are pure functions of the type's const generics (`SLOTS`,
    `CAP`, `DEPOT_CAP`, `REGIONS`, ...) — never of `pool_frames` — so unlike
    `in_pool_meta_bytes` there is nothing to plot against pool size; every pool
    row for a candidate carries the same value.
    """
    candidates = candidate_order(rows, candidates)
    by_cand = {}
    for r in rows:
        cand = r["candidate"]
        vals = (r["control_struct_bytes"], r["seq_capacity_frames"])
        prev = by_cand.setdefault(cand, vals)
        assert prev == vals, (
            f"{cand}: control_struct_bytes/seq_capacity_frames differ across pool "
            f"rows ({prev} vs {vals}) — this table assumes they are pool-independent"
        )
    lines = [
        "| candidate | control struct bytes | seq capacity frames |",
        "| --- | ---: | ---: |",
    ]
    for cand in candidates:
        if cand not in by_cand:
            continue
        ctrl, seq = by_cand[cand]
        lines.append(f"| {candidate_label(cand)} | {int(ctrl):,} | {int(seq):,} |")
    return "\n".join(lines) + "\n"


def write_table(path, text):
    path.write_text(text)
    print(f"wrote {path}")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "-"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/footprint")
    outdir.mkdir(parents=True, exist_ok=True)
    wrapper_dir = outdir / "wrapper"
    wrapper_dir.mkdir(exist_ok=True)
    rows = load(src)

    plot_lines(rows, outdir / "metadata_overhead", "overhead_pct",
               "metadata overhead (% of managed bytes)",
               "Total standing metadata overhead",
               candidates=MAIN_CANDIDATES)
    plot_lines(rows, outdir / "in_pool_meta_bytes", "in_pool_meta_bytes",
               "in-pool metadata bytes",
               "In-pool metadata footprint",
               candidates=MAIN_CANDIDATES)
    write_table(outdir / "control_struct.md",
                control_struct_table(rows, candidates=MAIN_CANDIDATES))

    plot_lines(rows, wrapper_dir / "metadata_overhead", "overhead_pct",
               "metadata overhead (% of managed bytes)",
               "Wrapper metadata overhead",
               candidates=WRAPPER_CANDIDATES)
    plot_lines(rows, wrapper_dir / "in_pool_meta_bytes", "in_pool_meta_bytes",
               "in-pool metadata bytes",
               "Wrapper in-pool metadata footprint",
               candidates=WRAPPER_CANDIDATES)
    write_table(wrapper_dir / "control_struct.md",
                control_struct_table(rows, candidates=WRAPPER_CANDIDATES))


if __name__ == "__main__":
    main()
