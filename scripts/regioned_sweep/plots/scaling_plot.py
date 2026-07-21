#!/usr/bin/env python3
"""Render region-count scaling figures for regioned_sweep.

This profile isolates the region axis at a fixed workload shape. The important
view is not only the absolute wrapper curve, but the per-region-count speed-up
map against the corresponding non-regioned baseline: plain regioned vs bare,
and regioned+depot vs depot.

    python3 scripts/regioned_sweep/plots/scaling_plot.py \
        benches/data/regioned_scaling/ figures/regioned_scaling/

Figures:
  performance/<mix>[_cX]_<machine>
      Absolute latency/throughput curves by wrapper over threads.
  region_scaling/<mix>[_cX]_p<pool>_<machine>
      Region-count speed-up/slowdown maps vs bare/depot baseline.
  winner_map/<mix>[_cX]_<machine>
      Best wrapper for each pool x thread cell.
  workload_health/<mix>[_cX]_<machine>
      Progress, fill, huge success, and achieved cross-region diagnostics.
"""
import sys
from pathlib import Path

from common import (
    PERF_METRICS, PURE_MIXES, context_pools, context_tag, distinct,
    fig_candidate_comparison, fig_pure_mix_comparison, fig_relative_region_map,
    fig_winner_map, fig_workload_health, load, operating_points,
    prepare_output_dir, pure_mix_metrics, safe_num, tag_for,
)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "benches/data/regioned_scaling"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2
                  else "figures/regioned_scaling")
    prepare_output_dir(outdir)
    out = {
        "performance": outdir / "performance",
        "region_scaling": outdir / "region_scaling",
        "winner_map": outdir / "winner_map",
        "workload_health": outdir / "workload_health",
    }
    for path in out.values():
        path.mkdir(exist_ok=True)

    rows = load(src)
    if not rows:
        sys.exit(f"no rows found in {src}")
    machines = distinct(rows, "machine")
    for machine in machines:
        pure_done = set()
        for mix, cross, flow, util in operating_points(rows, machine):
            tag = tag_for(rows, machines, machine, mix, cross, flow, util)
            is_pure = mix in PURE_MIXES
            # Pure mixes have data only in their own size class; restrict every
            # class-keyed figure to that class instead of drawing empty rows.
            metrics = pure_mix_metrics(mix) if is_pure else PERF_METRICS
            if is_pure:
                key = (cross, flow, util)
                if key not in pure_done:
                    pure_done.add(key)
                    ctag = context_tag(rows, machines, machine, cross, flow,
                                       util, "pure_mixes")
                    fig_pure_mix_comparison(rows, machine, cross, flow, util,
                                            out["performance"] / ctag)
            else:
                fig_candidate_comparison(rows, machine, mix, cross, flow, util,
                                         out["performance"] / tag)
            fig_winner_map(rows, machine, mix, cross, flow, util,
                           out["winner_map"] / tag, metrics=metrics)
            fig_workload_health(rows, machine, mix, cross, flow, util,
                                out["workload_health"] / tag)
            for pool in context_pools(rows, machine, mix, cross, flow, util):
                fig_relative_region_map(
                    rows, machine, mix, cross, flow, util, pool,
                    out["region_scaling"] / f"{tag}_p{safe_num(pool)}",
                    metrics=metrics)


if __name__ == "__main__":
    main()
