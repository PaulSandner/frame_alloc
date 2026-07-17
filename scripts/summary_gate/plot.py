#!/usr/bin/env python3
"""Render the summary_gate calibration figures from the tidy CSV(s).

Reads either a single CSV or a directory of per-machine CSVs (it unions them by
the `machine` column), so a second machine's run drops straight in. Within a
panel, colour encodes the gate variant (off/on) and line style encodes the
machine, so cross-machine drift in the crossover is visible at a glance.

Pure matplotlib + stdlib csv (no pandas/seaborn): `pip install matplotlib`.

    python3 scripts/summary_gate/plot.py benches/data/summary_gate/ figures/summary_gate/

Figures: summary_gate_crossover, summary_gate_breakeven, cursor_scan,
cursor_gate_contention, summary_contention.
"""
import csv, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR = {"off": "#d62728", "on": "#1f77b4"}
MARKER = {"off": "o", "on": "s"}
STYLES = ["-", "--", ":", "-."]  # one per machine
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
NUM = ("x", "median_ns", "mean_ns", "p95_ns", "p99_ns", "max_ns", "fill", "s", "w")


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
                r.setdefault("machine", fp.stem)
                rows.append(r)
    return rows


def distinct(rows, key, order=None):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    if order is not None:
        return [v for v in order if v in vals]
    try:
        return sorted(vals, key=float)
    except (TypeError, ValueError):
        return sorted(vals)


def facet(rows, *, x, y, col, row=None, logx=True, logy=True, col_order=None,
          row_order=None, col_label="{}", row_label="{}", xlabel=None,
          ylabel=None, suptitle=None, out=None, band=None):
    # `band`: optional column name (e.g. "p99_ns") shaded from `y` up to it.
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}
    cols = distinct(rows, col, col_order)
    rl = distinct(rows, row, row_order) if row else [None]
    fig, axes = plt.subplots(len(rl), len(cols), figsize=(3.4 * len(cols), 3.0 * len(rl)),
                             squeeze=False, sharex=True, sharey=True)
    for ri, rv in enumerate(rl):
        for ci, cv in enumerate(cols):
            ax = axes[ri][ci]
            cell = [r for r in rows if r[col] == cv and (row is None or r[row] == rv)]
            for variant in distinct(cell, "variant"):
                for m in machines:
                    pts = sorted((r for r in cell if r["variant"] == variant and r["machine"] == m),
                                 key=lambda r: r[x])
                    if not pts:
                        continue
                    xs = [r[x] for r in pts]
                    label = f"{pts[0]['gate']} {variant}" + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot(xs, [r[y] for r in pts],
                            marker=MARKER.get(variant, "o"), ms=4, color=COLOR.get(variant),
                            ls=style[m], label=label)
                    if band:
                        lo = [r[y] for r in pts]
                        hi = [r[band] if r[band] is not None else r[y] for r in pts]
                        ax.fill_between(xs, lo, hi, color=COLOR.get(variant), alpha=0.15, lw=0)
            if logx:
                ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
            title = col_label.format(cv)
            if row:
                title = f"{row_label.format(rv)}, {title}"
            ax.set_title(title, fontsize=9)
            if ri == len(rl) - 1 and xlabel:
                ax.set_xlabel(xlabel)
            if ci == 0 and ylabel:
                ax.set_ylabel(ylabel)
    axes[0][0].legend(fontsize=8, frameon=False)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def break_even(rows, *, x, col, col_order, lines, line_order, line_label="{}",
               col_label="{}", xlabel=None, ylabel=None, suptitle=None, out=None):
    # One panel per `col`; one coloured line per `lines` value; y = median(off)/
    # median(on) at each x. The y=1 line is the break-even: above it the gate wins.
    machines = distinct(rows, "machine")
    style = {m: STYLES[i % len(STYLES)] for i, m in enumerate(machines)}
    cols = distinct(rows, col, col_order)
    lvals = distinct(rows, lines, line_order)
    cmap = {lv: PALETTE[i % len(PALETTE)] for i, lv in enumerate(lvals)}
    fig, axes = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.0),
                             squeeze=False, sharex=True, sharey=True)
    for ci, cv in enumerate(cols):
        ax = axes[0][ci]
        for lv in lvals:
            for m in machines:
                cell = [r for r in rows
                        if r[col] == cv and r[lines] == lv and r["machine"] == m]
                off = {r[x]: r["median_ns"] for r in cell if r["variant"] == "off"}
                on = {r[x]: r["median_ns"] for r in cell if r["variant"] == "on"}
                xs = sorted(set(off) & set(on))
                if not xs:
                    continue
                label = line_label.format(lv) + (f" · {m}" if len(machines) > 1 else "")
                ax.plot(xs, [off[xv] / on[xv] for xv in xs],
                        marker="o", ms=4, color=cmap[lv], ls=style[m], label=label)
        ax.axhline(1.0, color="0.4", lw=0.9, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
        ax.set_title(col_label.format(cv), fontsize=9)
        if xlabel:
            ax.set_xlabel(xlabel)
        if ci == 0 and ylabel:
            ax.set_ylabel(ylabel)
    axes[0][0].legend(fontsize=8, frameon=False)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def plot_summary_contention(rows, outdir):
    rows = [r for r in rows if r["group"] == "summary_contention"]
    if any(r.get("w") is not None for r in rows):
        facet(rows,
              x="x", y="median_ns", band="p99_ns", col="w", row="fill",
              col_order=[128.0, 2048.0, 32768.0],
              row_order=[50.0, 90.0, 99.0],
              col_label="W={:.0f}", row_label="fill {:.0f}%",
              logx=False, xlabel="threads",
              ylabel="op latency (ns), median→p99",
              suptitle="Summary maintenance by width (shaded band: median→p99)",
              out=outdir / "summary_contention")
    else:
        facet(rows,
              x="x", y="median_ns", band="p99_ns", col="fill",
              col_order=[50.0, 90.0, 99.0],
              col_label="fill {:.0f}%", logx=False, xlabel="threads",
              ylabel="op latency (ns), median→p99",
              suptitle="Summary maintenance (shaded band: median→p99)",
              out=outdir / "summary_contention")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/summary_gate"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/summary_gate")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load(src)

    # Crossover: temp (rows) x placement (cols). .
    facet([r for r in rows if r["group"] in ("summary_scan", "summary_scan_cold")],
          x="x", y="median_ns", col="placement", col_order=["start", "mid", "end"],
          row="temp", row_order=["warm", "cold"],
          col_label="placement: {}", row_label="{}",
          xlabel="order-0 L1 words (W)", ylabel="median op latency (ns)",
          suptitle="Summary gate: scan cost vs width",
          out=outdir / "summary_gate_crossover")

    # Break-even: the crossover made explicit as a ratio. >1 means the gate wins.
    break_even([r for r in rows if r["group"] in ("summary_scan", "summary_scan_cold")],
               x="x", col="temp", col_order=["warm", "cold"], col_label="{}",
               lines="placement", line_order=["start", "mid", "end"],
               line_label="placement: {}",
               xlabel="order-0 L1 words (W)", ylabel="median latency\n summary off ÷ summary on",
               suptitle="Summary gate break-even: above 1 summary on wins; the crossing is "
                        "the break-even width",
               out=outdir / "summary_gate_breakeven")

    # Cursor gate, single-threaded: the start-hint skips the scan, biggest win at End.
    facet([r for r in rows if r["group"] == "cursor_scan"],
          x="x", y="median_ns", col="placement", col_order=["start", "mid", "end"],
          col_label="placement: {}",
          xlabel="frontier words (S)", ylabel="median op latency (ns)",
          suptitle="Cursor gate, single-threaded",
          out=outdir / "cursor_scan")

    facet([r for r in rows if r["group"] == "cursor_contention"],
          x="s", y="median_ns", band="p99_ns", col="x", row="fill", row_order=[90.0, 99.0],
          col_label="{} threads", row_label="fill {:.0f}%",
          xlabel="summary words (S)", ylabel="op latency (ns), median→p99",
          suptitle="Cursor gate under contention (shaded band: median→p99)",
          out=outdir / "cursor_gate_contention")

    plot_summary_contention(rows, outdir)


if __name__ == "__main__":
    main()
