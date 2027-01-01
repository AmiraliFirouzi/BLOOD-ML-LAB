"""Measure compile time, binary size, and peak RSS for the benchmark implementations.

Run after loading the toolchain environment (scripts/env.ps1 or scripts/env.sh):
    python scripts/system_metrics.py [--runs 3] [--json-out results/tmp/system_metrics.json]

Compile time is wall-clock time of a fresh compiler invocation (one warm-up, then
`--runs` timed runs, median); binary size is the resulting executable's bytes.
Peak RSS is the maximum resident set of the benchmark process (including data
construction and evaluation outside the timed fit region), sampled through the Windows
process API or measured with a fresh RUSAGE_CHILDREN wrapper on POSIX.
"""

import argparse
import ctypes
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
OUT_DIR = ROOT / "results/tmp/system_metrics"
COMPILE_NAMES = ("k_means", "pca", "mlp")
RSS_LANGUAGES = ("blood", "c", "rust", "numpy", "python")
LARGE_WORKLOADS = ("naive_bayes_large", "pca_large")


def compile_spec(name, language, out_path):
    if language == "blood":
        return ["blood", "build", f"bench.{name}.main", "--release", "-o", str(out_path)]
    if language == "c":
        source = ROOT / f"benchmarks/c/{name}.c"
        cmd = ["clang", "-O3", "-o", str(out_path), str(source)]
        if os.name != "nt":
            cmd.append("-lm")
        return cmd
    if language == "rust":
        return [
            "rustc",
            "-C",
            "opt-level=3",
            "-o",
            str(out_path),
            str(ROOT / f"benchmarks/rust/{name}.rs"),
        ]
    raise ValueError(language)


def measure_compile(name, language, runs):
    out_path = OUT_DIR / f"{name}_{language}{EXE}"
    cmd = compile_spec(name, language, out_path)
    # Warm-up (also fills Blood's shared build cache for the incremental samples).
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    times = []
    for _ in range(runs):
        if out_path.exists():
            out_path.unlink()
        t0 = time.perf_counter()
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        times.append((time.perf_counter() - t0) * 1000.0)
    cold_times = []
    if language == "blood":
        # Measure a true clean build cache while keeping the shared package cache:
        # Recent Blood releases (0.0.28+) derive the package cache from BLOOD_CACHE_DIR unless
        # BLOOD_PKG_CACHE is set explicitly, and a fresh package cache would try to
        # re-clone locked Git dependencies (which fails offline).
        pkg_cache = os.environ.get("BLOOD_PKG_CACHE")
        if not pkg_cache:
            if os.name == "nt":
                local = os.environ.get("LOCALAPPDATA")
                if local:
                    pkg_cache = str(Path(local) / "blood/cache/v1/pkgs")
            else:
                pkg_cache = str(Path.home() / ".cache/blood/v1/pkgs")
        for _ in range(runs):
            cache_dir = tempfile.mkdtemp(prefix="blood-cold-cache-")
            env = os.environ.copy()
            env["BLOOD_CACHE_DIR"] = cache_dir
            if pkg_cache:
                env["BLOOD_PKG_CACHE"] = pkg_cache
            if out_path.exists():
                out_path.unlink()
            t0 = time.perf_counter()
            try:
                subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            finally:
                shutil.rmtree(cache_dir, ignore_errors=True)
            cold_times.append((time.perf_counter() - t0) * 1000.0)
        cold_note = "fresh BLOOD_CACHE_DIR per cold sample; shared BLOOD_PKG_CACHE preserved"
    else:
        cold_times = list(times)
        cold_note = "no build cache; each invocation is a fresh compiler process"
    return {
        "median_ms": round(statistics.median(times), 2),
        "samples_ms": [round(t, 2) for t in times],
        "cold_median_ms": round(statistics.median(cold_times), 2),
        "cold_samples_ms": [round(t, 2) for t in cold_times],
        "cache_note": cold_note,
        "binary_bytes": out_path.stat().st_size,
        "command": cmd,
    }


if os.name == "nt":
    import ctypes.wintypes as wt

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("PageFaultCount", wt.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _psapi.GetProcessMemoryInfo.argtypes = [
        wt.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wt.DWORD,
    ]
    _psapi.GetProcessMemoryInfo.restype = wt.BOOL

    def peak_rss_bytes(cmd):
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        handle = wt.HANDLE(int(proc._handle))
        peak = 0
        while proc.poll() is None:
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if _psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                peak = max(peak, counters.PeakWorkingSetSize)
            time.sleep(0.001)
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if _psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            peak = max(peak, counters.PeakWorkingSetSize)
        if proc.returncode != 0:
            raise RuntimeError(f"command failed ({proc.returncode}): {cmd}")
        return peak

else:

    def peak_rss_bytes(cmd):
        wrapper = (
            "import resource, subprocess, sys\n"
            "subprocess.run(sys.argv[1:], check=True, stdout=subprocess.DEVNULL, "
            "stderr=subprocess.DEVNULL)\n"
            "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", wrapper, *cmd],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        value = int(proc.stdout.strip().splitlines()[-1])
        # Linux reports KiB, macOS reports bytes.
        return value if sys.platform == "darwin" else value * 1024


def implementation_commands():
    py = sys.executable
    commands = {}
    for name in COMPILE_NAMES:
        entry = {}
        for language in ("blood", "c", "rust"):
            path = ROOT / f"results/tmp/{name}_{language}{EXE}"
            if path.exists():
                entry[language] = [str(path)]
        entry["numpy"] = [py, str(ROOT / f"benchmarks/python/{name}_numpy.py")]
        entry["python"] = [py, str(ROOT / f"benchmarks/python/{name}.py")]
        commands[name] = entry
    for workload in LARGE_WORKLOADS:
        base = workload.replace("_large", "")
        entry = {}
        for language in ("blood", "c"):
            path = ROOT / f"results/tmp/{base}_{language}{EXE}"
            entry[language] = [str(path), "--large"]
        entry["numpy"] = [
            py,
            str(ROOT / f"benchmarks/python/{base}_numpy.py"),
            "--large",
        ]
        commands[workload] = entry
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json-out", default=str(ROOT / "results/tmp/system_metrics.json"))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    compile_results = {}
    for name in COMPILE_NAMES:
        compile_results[name] = {}
        for language in ("blood", "c", "rust"):
            if language == "rust" and shutil.which("rustc") is None:
                continue
            compile_results[name][language] = measure_compile(name, language, args.runs)

    rss_results = {}
    for workload, langs in implementation_commands().items():
        rss_results[workload] = {}
        for language, cmd in langs.items():
            if language == "rust" and not (ROOT / f"results/tmp/{workload}_rust{EXE}").exists():
                if workload in COMPILE_NAMES and "rust" not in compile_results[workload]:
                    continue
            rss_results[workload][language] = round(peak_rss_bytes(cmd) / 1048576.0, 2)

    payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "runs": args.runs,
        "compile": compile_results,
        "peak_rss_mb": rss_results,
    }
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("Compile time (median ms; warm/incremental and cold-cache), binary size (KB), peak RSS (MB):")
    print("| Workload | Language | Compile warm ms | Compile cold ms | Binary KB | Peak RSS MB |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for name in COMPILE_NAMES:
        for language in ("blood", "c", "rust"):
            info = compile_results[name].get(language)
            if not info:
                continue
            rss = rss_results.get(name, {}).get(language)
            rss_text = f"{rss:.2f}" if rss is not None else "-"
            print(
                f"| {name} | {language} | {info['median_ms']:.1f} | "
                f"{info['cold_median_ms']:.1f} | {info['binary_bytes'] / 1024:.0f} | {rss_text} |"
            )
    for workload in LARGE_WORKLOADS:
        for language, rss in rss_results[workload].items():
            print(f"| {workload} | {language} | - | - | - | {rss:.2f} |")
    for name in COMPILE_NAMES:
        for language in ("numpy", "python"):
            rss = rss_results.get(name, {}).get(language)
            if rss is not None:
                print(f"| {name} | {language} | - | - | - | {rss:.2f} |")
    print(f"\nWrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
