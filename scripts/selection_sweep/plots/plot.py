#!/usr/bin/env python3
"""Render the primary selection_sweep figures.

Reads either one CSV or a directory of per-machine CSVs from
benches/data/selection_sweep. The primary sweep fixes cross_cpu and target fill
by default, but the plotter keeps those axes explicit: every figure is rendered
per machine, mix, cross_cpu, and util_peak_pct operating point.

    python3 scripts/selection_sweep/plots/plot.py \
        benches/data/selection_sweep/ figures/selection_sweep/

Figures:
  performance/<mix>[_cX_uY]_<machine>
      Absolute latency/throughput curves by allocator candidate.
  winner_map/<mix>[_cX_uY]_<machine>
      Which candidate wins each pool x thread cell for headline metrics.
  workload_health/<mix>[_cX_uY]_<machine>
      Progress, fill, huge-page success, and achieved cross-CPU diagnostics.
"""
import sys
from pathlib import Path

from common import (
    distinct, fig_candidate_comparison, fig_winner_map, fig_workload_health,
    load, operating_points, prepare_output_dir, tag_for,
)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/selection_sweep"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/selection_sweep")
    prepare_output_dir(outdir)
    out = {
        "performance": outdir / "performance",
        "winner_map": outdir / "winner_map",
        "workload_health": outdir / "workload_health",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)
    rows = load(src)
    machines = distinct(rows, "machine")
    if not rows:
        sys.exit(f"no rows found in {src}")
    for machine in machines:
        for mix, cross, util in operating_points(rows, machine):
            tag = tag_for(rows, machines, machine, mix, cross, util)
            fig_candidate_comparison(rows, machine, mix, cross, util,
                                     out["performance"] / tag)
            fig_winner_map(rows, machine, mix, cross, util,
                           out["winner_map"] / tag)
            fig_workload_health(rows, machine, mix, cross, util,
                                out["workload_health"] / tag)


if __name__ == "__main__":
    main()
