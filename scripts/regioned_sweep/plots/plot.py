#!/usr/bin/env python3
"""Render the primary regioned_sweep figures.

The primary sweep covers the product grid over mix, cross-region-free target,
pool size, thread count, and region-count variants. The absolute figures show
which wrapper wins at each pool/thread point; the relative regioning maps answer
whether the regioned wrappers pay for their routing and smaller per-region
pools compared with the matching non-regioned baseline.

    python3 scripts/regioned_sweep/plots/plot.py \
        benches/data/regioned_sweep/ figures/regioned_sweep/

Figures:
  performance/<mix>[_cX]_<machine>
      Summary latency/throughput curves comparing depot-backed and native
      wrappers together over the thread axis.
  performance/<mix>[_cX]_<machine>_{depot,native}
      Absolute latency/throughput curves by wrapper over the thread axis,
      split by wrapper regime: depot-backed wrappers and native wrappers.
  winner_map/<mix>[_cX]_<machine>
      Best wrapper for each pool x thread cell.
  region_effect/<mix>[_cX]_p<pool>_<machine>
      Regioned speed-up/slowdown vs bare or depot baseline.
  workload_health/<mix>[_cX]_<machine>
      Progress, fill, huge success, and achieved cross-region diagnostics.
"""
import sys
from pathlib import Path

from common import (
    CANDIDATE_GROUPS, context_pools, distinct, fig_candidate_comparison,
    fig_relative_region_map, fig_winner_map, fig_workload_health, load,
    operating_points, prepare_output_dir, safe_num, tag_for,
)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/regioned_sweep"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures/regioned_sweep")
    prepare_output_dir(outdir)
    out = {
        "performance": outdir / "performance",
        "winner_map": outdir / "winner_map",
        "region_effect": outdir / "region_effect",
        "workload_health": outdir / "workload_health",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load(src)
    if not rows:
        sys.exit(f"no rows found in {src}")
    machines = distinct(rows, "machine")
    for machine in machines:
        for mix, cross, flow, util in operating_points(rows, machine):
            tag = tag_for(rows, machines, machine, mix, cross, flow, util)
            fig_candidate_comparison(rows, machine, mix, cross, flow, util,
                                     out["performance"] / tag)
            for group in CANDIDATE_GROUPS:
                fig_candidate_comparison(
                    rows, machine, mix, cross, flow, util,
                    out["performance"] / f"{tag}_{group}",
                    group=group)
            fig_winner_map(rows, machine, mix, cross, flow, util,
                           out["winner_map"] / tag)
            fig_workload_health(rows, machine, mix, cross, flow, util,
                                out["workload_health"] / tag)
            for pool in context_pools(rows, machine, mix, cross, flow, util):
                fig_relative_region_map(
                    rows, machine, mix, cross, flow, util, pool,
                    out["region_effect"] / f"{tag}_p{safe_num(pool)}")


if __name__ == "__main__":
    main()
