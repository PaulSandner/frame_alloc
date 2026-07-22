#!/usr/bin/env python3
"""Paired analysis of the stats-feature overhead A/B (stats_ab_sweep.sh).

Reads the interleaved arm CSVs `<machine>.{stats,nostats}.p<N>.csv` and reports,
per candidate × thread count, the paired within-pass cost of `--features stats`:

  * throughput overhead — 100·(1 − stats_mops / nostats_mops), the headline;
  * tail deltas — median Δp99 / Δp999 (stats − nostats) per size class, so a
    "Δp99 ≤ Z ns" bound can be quoted.

Pairing is by construction: both arms replay the same BASE_SEED-derived op
streams, so a stats row and a nostats row with the same
(alloc, wrapper, pool, threads, mix, cross, rep) in the SAME pass measure the
identical workload. Ratios are formed within a pass (bounding thermal drift),
then the median and spread are taken across reps × passes × mix × cross.

Writes one markdown table and grouped bar figure per machine into
figures/stats_overhead/, and prints every table to stdout. Pure matplotlib +
stdlib csv.

    python3 scripts/selection_sweep/plots/stats_overhead.py \
        benches/data/stats_overhead/ figures/stats_overhead/
"""
import csv
import re
import statistics
import sys
from pathlib import Path

from common import plt

# Latency classes worth quoting (allocation paths; frees/fails are noisier and
# the fail classes are usually empty in a hot-path cell).
LAT_CLASSES = ["base alloc", "multi alloc", "huge alloc"]
# Throughput is a per-rep aggregate replicated across every class row; read it
# off one class to get exactly one value per rep.
TP_CLASS = "base alloc"

ARM_RE = re.compile(r"\.(stats|nostats)\.p(\d+)\.csv$")


def candidate(row):
    """Short candidate label, e.g. `bitmap/bare` or `summary/depot`."""
    w = row["wrapper"]
    if w.startswith("depot"):
        w = "depot"
    return f"{row['alloc']}/{w}"


def fnum(v):
    return float(v) if v not in (None, "") else None


def load(path):
    """Return {(machine, arm, pass): [rows]} for every arm CSV under `path`."""
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    files = [f for f in files if ARM_RE.search(f.name)]
    if not files:
        sys.exit(f"no <machine>.{{stats,nostats}}.p<N>.csv found at {path}")
    out = {}
    for fp in files:
        m = ARM_RE.search(fp.name)
        arm, pas = m.group(1), int(m.group(2))
        machine = fp.name[: m.start()]
        with open(fp, newline="") as f:
            rows = list(csv.DictReader(f))
        out[(machine, arm, pas)] = rows
    return out


def cell_key(row):
    """Pairing key that isolates one workload replay (rep) within a pass."""
    return (row["alloc"], row["wrapper"], row["pool_frames"], row["threads"],
            row["mix"], row["cross_cpu"], row["rep"])


def paired_records(data, machine=None):
    """Yield paired (stats, nostats) rows sharing a cell key within one pass.

    Emits one record per (pass, cell, class): the throughput fields are keyed on
    TP_CLASS so throughput is not counted once per class."""
    machines = sorted({m for (m, _, _) in data})
    passes = sorted({p for (_, _, p) in data})
    for current_machine in machines:
        if machine is not None and current_machine != machine:
            continue
        for pas in passes:
            s = data.get((current_machine, "stats", pas))
            n = data.get((current_machine, "nostats", pas))
            if not s or not n:
                continue
            nidx = {(cell_key(r), r["class"]): r for r in n}
            for sr in s:
                nr = nidx.get((cell_key(sr), sr["class"]))
                if nr is None:
                    continue
                yield current_machine, pas, sr, nr


def analyse(data, machine):
    """Aggregate one machine's paired records by candidate and thread count."""
    # throughput[(cand, threads)] -> [overhead_pct ...]
    tp = {}
    # lat[(cand, threads, class)] -> {"p99": [...], "p999": [...]}
    lat = {}
    for _machine, _pas, sr, nr in paired_records(data, machine):
        cand = candidate(sr)
        threads = int(sr["threads"])
        cls = sr["class"]
        if sr.get("status") != "ok" or nr.get("status") != "ok":
            continue
        if cls == TP_CLASS:
            s_mops, n_mops = fnum(sr["success_mops"]), fnum(nr["success_mops"])
            if s_mops and n_mops and n_mops > 0:
                tp.setdefault((cand, threads), []).append(
                    100.0 * (1.0 - s_mops / n_mops))
        if cls in LAT_CLASSES:
            d = lat.setdefault((cand, threads, cls), {"p99": [], "p999": []})
            for field, key in (("p99_ns", "p99"), ("p999_ns", "p999")):
                s_v, n_v = fnum(sr[field]), fnum(nr[field])
                if s_v is not None and n_v is not None:
                    d[key].append(s_v - n_v)
    return tp, lat


def spread(vals):
    """(median, min, max) of a sample, or (None, None, None) when empty."""
    if not vals:
        return None, None, None
    return statistics.median(vals), min(vals), max(vals)


def fmt_pct(v):
    return "" if v is None else f"{v:+.2f}"


def build_table(tp, lat):
    """Markdown table string; one row per (candidate, threads)."""
    keys = sorted(tp.keys() | {(c, t) for (c, t, _) in lat})
    hdr = ("| candidate | threads | n | throughput overhead % "
           "(median [min,max]) | Δp99 base/multi/huge ns (median) "
           "| max median Δp99 ns |")
    sep = "|---|---|---|---|---|---|"
    lines = [hdr, sep]
    for (cand, threads) in keys:
        ovs = tp.get((cand, threads), [])
        med, lo, hi = spread(ovs)
        tp_cell = "" if med is None else f"{med:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        p99s = []
        for cls in LAT_CLASSES:
            d = lat.get((cand, threads, cls))
            m = spread(d["p99"])[0] if d else None
            p99s.append("-" if m is None else f"{m:+.0f}")
        finite = [spread(lat[(cand, threads, cls)]["p99"])[0]
                  for cls in LAT_CLASSES
                  if (cand, threads, cls) in lat
                  and lat[(cand, threads, cls)]["p99"]]
        worst = "" if not finite else f"{max(finite, key=abs):+.0f}"
        lines.append(f"| {cand} | {threads} | {len(ovs)} | {tp_cell} "
                     f"| {'/'.join(p99s)} | {worst} |")
    return "\n".join(lines)


def headline(tp):
    """One-sentence overhead range across all candidate medians."""
    meds = [spread(v)[0] for v in tp.values() if v]
    if not meds:
        return "no paired throughput samples"
    return (f"stats costs {min(meds):+.2f}%–{max(meds):+.2f}% of successful "
            f"throughput (median over reps × passes, across "
            f"{len(tp)} candidate×thread cells)")


def fig_overhead(tp, out):
    """Grouped bar figure: throughput overhead % per candidate, one bar per
    thread count, min–max whiskers across reps × passes."""
    cands = sorted({c for (c, _) in tp})
    threads = sorted({t for (_, t) in tp})
    if not cands:
        print("skip overhead figure — no throughput data")
        return
    fig, ax = plt.subplots(figsize=(1.2 * len(cands) + 2.0, 4.0))
    width = 0.8 / max(len(threads), 1)
    for ti, t in enumerate(threads):
        xs, ys, lo, hi = [], [], [], []
        for ci, c in enumerate(cands):
            med, mn, mx = spread(tp.get((c, t), []))
            if med is None:
                continue
            xs.append(ci + (ti - (len(threads) - 1) / 2) * width)
            ys.append(med)
            lo.append(med - mn)
            hi.append(mx - med)
        ax.bar(xs, ys, width=width, label=f"{t} thr",
               yerr=[lo, hi], capsize=2, error_kw=dict(elinewidth=0.8))
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(range(len(cands)))
    ax.set_xticklabels(cands, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("throughput overhead of --features stats (%)")
    ax.set_title("Stats-feature hot-path overhead (paired, within-pass)")
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/stats_overhead"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/stats_overhead")
    outdir.mkdir(parents=True, exist_ok=True)
    data = load(src)
    machines = sorted({machine for (machine, _, _) in data})
    multiple_machines = len(machines) > 1
    for machine in machines:
        tp, lat = analyse(data, machine)
        table = build_table(tp, lat)
        summary = headline(tp)
        suffix = f"_{machine}" if multiple_machines else ""
        table_path = outdir / f"overhead_table{suffix}.md"

        print(f"# {machine}")
        print(summary)
        print(table)
        table_path.write_text(
            f"# Stats-feature overhead A/B ({machine})\n\n{summary}\n\n{table}\n")
        print(f"wrote {table_path}")
        fig_overhead(tp, outdir / f"overhead{suffix}")


if __name__ == "__main__":
    main()
