#!/usr/bin/env python3
"""Validate benchmark host state and print a topology-ordered CPU list."""

import glob
import os
import pathlib
import subprocess
import sys


def read(path):
    try:
        return pathlib.Path(path).read_text().strip()
    except OSError:
        return None


def fail(message, override):
    if os.environ.get(override) == "1":
        print(f"warning: {message} ({override}=1)", file=sys.stderr)
    else:
        raise SystemExit(f"preflight failed: {message}; set {override}=1 to override")


def topology_order(allowed):
    groups = {}
    for cpu in sorted(allowed):
        base = f"/sys/devices/system/cpu/cpu{cpu}/topology"
        package = read(f"{base}/physical_package_id") or "0"
        core = read(f"{base}/core_id") or str(cpu)
        groups.setdefault((int(package), int(core)), []).append(cpu)
    ordered = []
    depth = max(map(len, groups.values()), default=0)
    for sibling in range(depth):
        for key in sorted(groups):
            cpus = groups[key]
            if sibling < len(cpus):
                ordered.append(cpus[sibling])
    return ordered


def main():
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()
    generated = ("benches/data/", "figures/")
    code_changes = [line for line in status if not line[3:].startswith(generated)]
    if code_changes:
        fail("git worktree is dirty", "BENCH_ALLOW_DIRTY")

    governors = {
        read(path)
        for path in glob.glob(
            "/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor"
        )
    }
    governors.discard(None)
    if not governors:
        fail("CPU governor state is unavailable", "BENCH_ALLOW_UNSTABLE_CPU")
    elif governors != {"performance"}:
        fail(f"CPU governors are {sorted(governors)}, expected performance",
             "BENCH_ALLOW_UNSTABLE_CPU")

    no_turbo = read("/sys/devices/system/cpu/intel_pstate/no_turbo")
    boost = read("/sys/devices/system/cpu/cpufreq/boost")
    turbo_off = no_turbo == "1" or boost == "0"
    if no_turbo is None and boost is None:
        fail("CPU turbo/boost state is unavailable", "BENCH_ALLOW_UNSTABLE_CPU")
    elif not turbo_off:
        fail("CPU turbo/boost is enabled", "BENCH_ALLOW_UNSTABLE_CPU")

    allowed = set(os.sched_getaffinity(0))
    requested = os.environ.get("BENCH_CPU_LIST")
    if requested:
        cpus = [int(x) for x in requested.split(",") if x.strip()]
        if not cpus or not set(cpus).issubset(allowed):
            raise SystemExit(
                f"preflight failed: BENCH_CPU_LIST={requested!r} is not within "
                f"allowed CPUs {sorted(allowed)}"
            )
    else:
        cpus = topology_order(allowed)

    print(
        f"preflight: governors={sorted(governors) or ['unavailable']} "
        f"turbo_off={turbo_off} cpu_order={cpus}",
        file=sys.stderr,
    )
    print(",".join(map(str, cpus)))


if __name__ == "__main__":
    main()
