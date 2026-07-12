#!/usr/bin/env python3
"""Capture run provenance as a JSON sidecar.

    python3 scripts/capture_meta.py --name summary_gate --machine laptop \
        > benches/data/summary_gate/laptop.meta.json
"""
import argparse, datetime, glob, hashlib, json, os, re, socket, subprocess, sys


def run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def first_match(path, pattern):
    try:
        with open(path) as f:
            m = re.search(pattern, f.read(), re.M)
            return m.group(1).strip() if m else None
    except OSError:
        return None


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def lscpu():
    fields = {}
    for line in (run("lscpu") or "").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    return fields


def readf(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def khz_to_mhz(s):
    return round(int(s) / 1000) if s and s.isdigit() else None


def cpu_freq():
    """Governor / turbo / clock state - best-effort."""
    base = "/sys/devices/system/cpu/cpu0/cpufreq"
    no_turbo = readf("/sys/devices/system/cpu/intel_pstate/no_turbo")  # 0=on,1=off
    boost = readf("/sys/devices/system/cpu/cpufreq/boost")             # 1=on,0=off
    turbo = None
    if no_turbo in ("0", "1"):
        turbo = no_turbo == "0"
    elif boost in ("0", "1"):
        turbo = boost == "1"
    governors = sorted({readf(p) for p in glob.glob(
        "/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor") if readf(p)})
    return {
        "governor": readf(f"{base}/scaling_governor"),
        "governors_all_cpus": governors,
        "turbo_enabled": turbo,
        "scaling_max_mhz": khz_to_mhz(readf(f"{base}/scaling_max_freq")),
        "scaling_min_mhz": khz_to_mhz(readf(f"{base}/scaling_min_freq")),
        "cpuinfo_max_mhz": khz_to_mhz(readf(f"{base}/cpuinfo_max_freq")),
    }


def meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, value = line.split(":", 1)
                if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
                    out[key] = value.strip()
    except OSError:
        pass
    return out


def cargo_dep_version(name):
    """Resolved version of a crate from Cargo.lock, or None."""
    return first_match("Cargo.lock", rf'name = "{re.escape(name)}"\nversion = "([^"]+)"')


def main():
    ap = argparse.ArgumentParser(description="Capture benchmark run provenance as JSON.")
    ap.add_argument("--name", help="benchmark name this run belongs to (e.g. summary_gate)")
    ap.add_argument("--machine", help="short stable machine nickname (default: hostname slug)")
    ap.add_argument("--harness", nargs="*", default=["criterion", "divan"],
                    help="bench-harness crates to pin from Cargo.lock if present")
    ap.add_argument("--env-prefix", action="append", default=[],
                    help="capture every os.environ key with this prefix into bench_env "
                         "(repeatable, e.g. --env-prefix SEL_)")
    ap.add_argument("--instant-floor-ns", type=int, default=None,
                    help="measured per-sample Instant() floor (ns) this run's bench "
                         "scraped from its `instant_floor_ns=` stderr line")
    ap.add_argument("--profile", default="release (cargo bench)",
                    help="human-readable build/run profile stored in toolchain.bench_profile")
    args = ap.parse_args()

    cpu = lscpu()
    deps = {h: cargo_dep_version(h) for h in args.harness}
    bench_env = {"BENCH_MAX_THREADS": os.environ.get("BENCH_MAX_THREADS")}
    for pref in args.env_prefix:
        bench_env.update({k: v for k, v in os.environ.items() if k.startswith(pref)})
    meta = {
        "benchmark": args.name,
        "machine": args.machine or slug(socket.gethostname()),
        "hostname": socket.gethostname(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "run_window_utc": {
            "started": os.environ.get("BENCH_RUN_STARTED_UTC"),
            "finished": os.environ.get("BENCH_RUN_FINISHED_UTC"),
        },
        "git": {
            "commit": run("git", "rev-parse", "HEAD"),
            "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no")),
            "describe": run("git", "describe", "--always", "--dirty", "--tags"),
            "diff_sha256": hashlib.sha256(
                (run("git", "diff", "--binary", "HEAD") or "").encode()
            ).hexdigest(),
        },
        "toolchain": {
            "rustc": run("rustc", "--version"),
            "cargo": run("cargo", "--version"),
            "bench_profile": args.profile,
        },
        "os": {
            "uname": run("uname", "-srmo"),
            "distro": first_match("/etc/os-release", r'PRETTY_NAME="?([^"\n]+)"?'),
        },
        "cpu": {
            "model": cpu.get("Model name") or first_match("/proc/cpuinfo", r"model name\s*:\s*(.+)"),
            "sockets": cpu.get("Socket(s)"),
            "cores_per_socket": cpu.get("Core(s) per socket"),
            "threads_per_core": cpu.get("Thread(s) per core"),
            "logical_cpus": os.cpu_count(),
            "l1d": cpu.get("L1d cache"),
            "l1i": cpu.get("L1i cache"),
            "l2": cpu.get("L2 cache"),
            "l3": cpu.get("L3 cache"),
            "cache_line_bytes": run("getconf", "LEVEL1_DCACHE_LINESIZE"),
            "process_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "benchmark_cpu_list": os.environ.get("BENCH_CPU_LIST"),
        },
        "cpu_freq": cpu_freq(),
        "memory": meminfo(),
        "kernel_cmdline": readf("/proc/cmdline"),
        "bench_env": bench_env,
        "measurement": {
            # Absolute per-op timing floor (two `Instant::now()` calls) on this
            # machine's bench binary; percentiles should be read against it.
            "instant_floor_ns": args.instant_floor_ns,
        },
        "harness_versions": {k: v for k, v in deps.items() if v},
    }
    json.dump(meta, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
