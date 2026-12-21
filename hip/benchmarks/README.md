# Synchronous rigid-body benchmarks

Run [the release build commands](../../README.md#benchmarking) from the repository
root. Use an idle machine and leave GPU clocks and power settings consistent across
runs. Pass `--output PATH` to select a new results directory. The runner keeps
diagnostic logs locally, including `rocminfo` device identifiers. Share the CSVs
and relevant hardware settings for comparisons.

## Method

- Run the 11 CPU/HIP comparison scenes with PGS and TGS, then the six GPU-only
  invariant suites. A failed check or timeout stops the run.
- Use four dispatcher workers on both pipelines, 1/60 s per step, four position
  iterations and one velocity iteration. HIP enables GPU dynamics and GPU broad
  phase. The CPU uses its default broad phase.
- Simulate separated 0.8 m cubes falling from 50 m or resting on a static box
  with sleeping disabled. Check every final pose and velocity for validity,
  require active bodies and check height to 1 cm. Reject PhysX reports and
  unexpected dynamics or broad phase settings.
- Create fresh scenes for five paired trials per case. Alternate CPU-first and
  HIP-first. Warm up for 30 steps, then time 120 consecutive calls to
  `simulate` plus blocking `fetchResults` with a monotonic clock. This includes
  host dispatch and synchronization. Setup, warmup, state checks and teardown
  are outside the timer.
- [samples.csv](samples.csv) records each trial's mean milliseconds per step.
  [summary.csv](summary.csv) reports the median and range of those five means.
  HIP speedup is CPU median divided by HIP median. Values below 1 favor CPU.
  Run `python3 hip/tests/test_benchmark.py` to test result handling without a GPU.

## Local release baseline

Measured 2026-12-21 on a Ryzen 9 9950X with integrated Radeon graphics
(`gfx1036`), Ubuntu 26.04.1, kernel 7.0.0-48, ROCm 7.1 and Clang 21.
The port set `AMD_OPT_FLUSH=0` and `GPU_MAX_HW_QUEUES=2`. Both pipelines used
the same PhysX 5.13.0 release build.

The CPU was faster in all 12 cases. At 8,192 bodies the HIP pipeline took
6.35 to 12.92 times as long per step. The smallest gap was TGS box contacts
(1.151 ms CPU, 7.313 ms HIP). Even at 64 bodies HIP took at least 3.72 ms
per step. These timings include synchronization and do not isolate its cost.
They cover neither discrete cards nor GPU-resident batched workloads.

| Solver | Scene | Bodies | CPU ms | HIP ms | HIP time / CPU time |
|---|---|---:|---:|---:|---:|
| PGS | freefall | 64 | 0.032 | 3.724 | 116.57x |
| PGS | freefall | 1,024 | 0.069 | 3.858 | 55.71x |
| PGS | freefall | 8,192 | 0.375 | 4.850 | 12.92x |
| PGS | contacts | 64 | 0.045 | 3.861 | 86.50x |
| PGS | contacts | 1,024 | 0.134 | 4.115 | 30.76x |
| PGS | contacts | 8,192 | 0.919 | 6.523 | 7.10x |
| TGS | freefall | 64 | 0.033 | 3.769 | 114.57x |
| TGS | freefall | 1,024 | 0.081 | 3.945 | 48.45x |
| TGS | freefall | 8,192 | 0.444 | 5.512 | 12.41x |
| TGS | contacts | 64 | 0.054 | 3.922 | 73.15x |
| TGS | contacts | 1,024 | 0.164 | 4.213 | 25.72x |
| TGS | contacts | 8,192 | 1.151 | 7.313 | 6.35x |
