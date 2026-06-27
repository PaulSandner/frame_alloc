#!/usr/bin/env python3
"""Render the depot cap-tuning figures from the tidy CSV(s).

Reads a single CSV or a directory of per-machine CSVs (unioned by the `machine`
column; each file written by `bench` already carries one, else the filename stem
is used). The decision is a knee: pick the smallest `DEPOT_CAP` whose tail/
throughput has plateaued but whose `flush_per_huge` has not yet blown up, and the
flush policy (Lazy vs Full) that wins at it.

Within a panel, **x is the depot cap** (log2), colour encodes the **flush policy**
(Lazy / Full), and line style encodes the machine. Columns facet the cross-CPU %
(the axis the knee moves with) and rows facet the workload mix (kernel / huge),
since a cap curve is per-mix; threads are pinned to the max present (override with
THREADS=N). The cap is an absolute frame count, so a curve is also per pool size:
one figure set per pool (subdir `p{frames}/` when several are present; pin one with
POOL=N). One figure per pool per backend per metric:

    {backend}[/p{frames}]/{base_tail,huge_tail,throughput,flush}.{svg,pdf,png}

`base_tail`/`huge_tail` are the p99.9 alloc latencies (read tails, not p50);
`throughput` is wall Mops/s; `flush` is `flush_per_huge` — the work the cap costs
the contiguous path, and the signal that separates Lazy from Full.

Pure matplotlib + stdlib csv (no pandas): `pip install matplotlib`.

    python3 scripts/depot_cap/plot.py benches/data/depot_cap/ figures/depot_cap/
"""
import csv, os, re, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM = ("pool_frames", "threads", "cross_cpu", "p50_ns", "p99_ns", "p999_ns",
       "p999_min_ns", "p999_max_ns", "max_ns", "thrpt_mops", "hp_success_pct",
       "alloc_fail", "peak_fill_pct", "int_frag_bytes", "ext_frag_ratio",
       "flush_per_huge")

STYLES = ["-", "--", ":", "-."]  # one per machine

# Flush-policy colour/marker, keyed by the family parsed from the `wrapper` column.
POLICY = {"lazy": ("#2ca02c", "^"), "full": ("#d62728", "v")}
POLICY_ORDER = ["lazy", "full"]

_CAP_RE = re.compile(r"-d(\d+)$")


def parse_wrapper(wrapper):
    """`depot-lazy-d2048` -> ('lazy', 2048). Non-depot rows -> (None, None)."""
    m = _CAP_RE.search(wrapper or "")
    if not m or not wrapper.startswith("depot-"):
        return None, None
    policy = "lazy" if "lazy" in wrapper else "full" if "full" in wrapper else None
    return policy, float(m.group(1))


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
                    v = r.get(k)
                    r[k] = float(v) if v not in (None, "") else None
                if not r.get("machine"):
                    r["machine"] = fp.stem
                r["policy"], r["cap"] = parse_wrapper(r.get("wrapper", ""))
                rows.append(r)
    return [r for r in rows if r["cap"] is not None]  # depot rows only


def distinct(rows, key, numeric=False):
    vals = {r[key] for r in rows if r.get(key) not in (None, "")}
    return sorted(vals, key=float) if numeric else sorted(vals)


def machine_styles(rows):
    ms = distinct(rows, "machine")
    return ms, {m: STYLES[i % len(STYLES)] for i, m in enumerate(ms)}


def cap_figure(rows, *, y, ylabel, title, out, logy=False):
    """Rows = mix, cols = cross-CPU %, x = depot cap, one coloured line per policy/machine.

    A cap curve is per workload mix, so each (mix, cross_cpu) pair is its own panel;
    overlaying mixes on one axis joins two separate sweeps into a sawtooth.
    """
    rows = [r for r in rows if r.get(y) is not None and r.get("cap") is not None]
    if not rows or len(distinct(rows, "cap", numeric=True)) < 2:
        print(f"skip {Path(out).name}: <2 distinct caps")
        return
    machines, mstyle = machine_styles(rows)
    crosses = distinct(rows, "cross_cpu", numeric=True)
    mixes = distinct(rows, "mix")
    fig, axes = plt.subplots(len(mixes), len(crosses),
                             figsize=(3.3 * len(crosses), 3.0 * len(mixes)),
                             squeeze=False, sharex=True, sharey=True)
    for ri, mv in enumerate(mixes):
        for ci, cv in enumerate(crosses):
            ax = axes[ri][ci]
            cell = [r for r in rows if r["cross_cpu"] == cv and r["mix"] == mv]
            for pol in POLICY_ORDER:
                color, marker = POLICY[pol]
                for m in machines:
                    pts = sorted((r for r in cell
                                  if r["policy"] == pol and r["machine"] == m),
                                 key=lambda r: r["cap"])
                    if not pts:
                        continue
                    lbl = pol + (f" · {m}" if len(machines) > 1 else "")
                    ax.plot([r["cap"] for r in pts], [r[y] for r in pts],
                            marker=marker, ms=4, color=color, ls=mstyle[m], label=lbl)
            ax.set_xscale("log", base=2)
            if logy:
                ax.set_yscale("log")
            ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
            if ri == 0:
                ax.set_title(f"cross={cv:.0f}%", fontsize=9)
            if ri == len(mixes) - 1:
                ax.set_xlabel("depot cap (frames)")
            if ci == 0:
                ax.set_ylabel(f"{mv}\n{ylabel}" if len(mixes) > 1 else ylabel)
    axes[0][-1].legend(fontsize=7, title="flush policy")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/depot_cap"
    dst = sys.argv[2] if len(sys.argv) > 2 else "figures/depot_cap"
    rows = load(src)
    if not rows:
        sys.exit("no depot rows in input")

    # Pin threads to the max present unless THREADS=N is set.
    threads = distinct(rows, "threads", numeric=True)
    want_t = float(os.environ.get("THREADS", threads[-1]))
    rows = [r for r in rows if r["threads"] == want_t]

    # The cap is an absolute frame count, so each curve is per pool: one figure set
    # per pool size (POOL=N pins one).
    pools = distinct(rows, "pool_frames", numeric=True)
    want_pool = os.environ.get("POOL")
    sel_pools = [float(want_pool)] if want_pool else pools

    for pool in sel_pools:
        prows = [r for r in rows if r["pool_frames"] == pool]
        if not prows:
            print(f"skip pool={pool:.0f}: no rows")
            continue
        sub = f"/p{pool:.0f}" if len(pools) > 1 else ""
        note = f"pool={pool:.0f}, threads={want_t:.0f}"
        for backend in distinct(prows, "alloc"):
            br = [r for r in prows if r["alloc"] == backend]
            base = [r for r in br if r["class"] == "base alloc"]
            huge = [r for r in br if r["class"] == "huge alloc"]
            stem = f"{dst}/{backend}{sub}"
            cap_figure(base, y="p999_ns", ylabel="base alloc p99.9 (ns)",
                       title=f"{backend}: base-alloc tail vs depot cap ({note})",
                       out=f"{stem}/base_tail", logy=True)
            cap_figure(huge, y="p999_ns", ylabel="huge alloc p99.9 (ns)",
                       title=f"{backend}: huge-alloc tail vs depot cap ({note})",
                       out=f"{stem}/huge_tail", logy=True)
            cap_figure(base, y="thrpt_mops", ylabel="throughput (Mops/s)",
                       title=f"{backend}: throughput vs depot cap ({note})",
                       out=f"{stem}/throughput")
            cap_figure(huge, y="flush_per_huge", ylabel="frames flushed / attempt",
                       title=f"{backend}: flush_per_huge vs depot cap ({note})",
                       out=f"{stem}/flush")


if __name__ == "__main__":
    main()
