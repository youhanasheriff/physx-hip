#!/usr/bin/env python3
# Copyright (c) 2026 Youhana Sheriff
# SPDX-License-Identifier: Apache-2.0
"""Validate a release HIP SDK and measure synchronous rigid-body step times."""
import argparse
import csv
from datetime import datetime, timezone
from itertools import product
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "physx/bin/linux.x86_64/release"
CASES = list(product(("PGS", "TGS"), ("freefall", "contacts"), (64, 1024, 8192)))


def summarize(lines):
    samples = {}
    for line in lines:
        if not line.startswith("sample,"):
            continue
        _, solver, scene, count, trial, cpu, hip = line.strip().split(",")
        key = (solver, scene, int(count), int(trial))
        pair = float(cpu), float(hip)
        if key in samples or not all(math.isfinite(t) and t > 0 for t in pair):
            raise ValueError(f"invalid or repeated sample {key}")
        samples[key] = pair
    expected = {(*case, trial) for case in CASES for trial in range(5)}
    if samples.keys() != expected:
        raise ValueError(f"unexpected sample set: {samples.keys() ^ expected}")

    for case in CASES:
        cpu, hip = zip(*(samples[(*case, trial)] for trial in range(5)))
        yield (*case, *(f"{v:.6f}" for v in (
            median(cpu), median(hip), median(cpu) / median(hip),
            min(cpu), max(cpu), min(hip), max(hip))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new directory for logs and CSV files")
    args = parser.parse_args()
    out = args.output or BIN / datetime.now(timezone.utc).strftime("benchmark-%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Logs and results in {out}", flush=True)
    env = dict(os.environ, PX_HIP_LOG_CONFIG="1")
    with (out / "environment.log").open("w") as log:
        print(platform.platform(), file=log)
        for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION"):
            print(key, env.get(key, "unset"), file=log)
        log.flush()
        subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, stdout=log, check=True)
        subprocess.run(["rocminfo"], stdout=log, timeout=30, check=True)

    def run(name, *command):
        path = out / f"{name}.log"
        print(f"Running {name}", flush=True)
        with path.open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=600, env=env)

    run("build", ROOT / "hip/tests/build.sh", BIN, "release")
    run("pgs", BIN / "cpu_gpu_compare")
    run("tgs", BIN / "cpu_gpu_compare", "--tgs")
    run("invariants", BIN / "gpu_invariants")
    run("timings", BIN / "rigid_benchmark")
    lines = (out / "timings.log").read_text().splitlines()
    rows = list(summarize(lines))
    with (out / "samples.csv").open("w") as raw:
        print("solver,scene,bodies,trial,cpu_ms,hip_ms", file=raw)
        for line in lines:
            if line.startswith("sample,"):
                print(line[len("sample,"):], file=raw)
    with (out / "summary.csv").open("w", newline="") as summary:
        writer = csv.writer(summary, lineterminator="\n")
        writer.writerow("solver scene bodies cpu_ms hip_ms hip_speedup cpu_min_ms cpu_max_ms hip_min_ms hip_max_ms".split())
        print("solver scene      bodies   CPU ms    HIP ms   HIP speedup")
        for row in rows:
            writer.writerow(row)
            print(f"{row[0]:6} {row[1]:10} {row[2]:5}  {row[3]:>9} {row[4]:>9} {row[5]:>10}x")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Benchmark failed: {exc}")
