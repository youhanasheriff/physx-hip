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

## Local release measurements

Measured 2026-12-21 on a Ryzen 9 9950X with integrated Radeon graphics
(`gfx1036`, 2 CUs / 1 WGP, 2.2 GHz boost), Ubuntu 26.04.1, kernel 7.0.0-48,
ROCm 7.1 and Clang 21. The port set `AMD_OPT_FLUSH=0` and `GPU_MAX_HW_QUEUES=2`.
Both pipelines used the same PhysX 5.13.0 release build.

### Profiling findings and optimizations (vs commit `727b34394`)

Profiling the `727b34394` baseline with a HIP API/event interposer and AMDGPU
code-object inspection showed that host API dispatch (~0.14 to 0.25 ms) and
`AMD_OPT_FLUSH=0` (~0.03 to 0.07 ms, under 1%) were minor contributors. The main
bottlenecks were GPU kernel execution and oversized grids on the 2-CU iGPU:

1. **Broadphase radix sort (`RadixSort.cuh`, `PxgCudaBroadPhaseSap.cpp`):**
   3.36 to 3.91 ms per step (52% to 90% of step time). Each step launched
   32 x 3 blocks of 1,024 threads across 8 passes x 2 kernels even when 64 and
   1,024 bodies needed 1 block per axis (96.9% empty) and 8,192 bodies needed
   4 to 5 blocks (84% to 87.5% empty). Empty blocks still ran full `ds_bpermute`
   scans and barriers. Guarded HIP changes launch only active blocks (`<= 32`),
   bypass the histogram pass when all keys fit in a single block (`<= 4,096`
   keys), early-exit empty blocks for callers using fixed 32-block grids, and
   use wave32 RDNA DPP (`row_shr` + `readlane`) warp scans/reductions.
2. **LLVM AMDGPU alloca-to-LDS promotion and VGPR spills (`cudaBox.cu`,
   `solverMultiBlock.cu`, `solverMultiBlockTGS.cu`, `constraintBlockPrep.cu`,
   `constraintBlockPrepTGS.cu`):** Kernels without `__launch_bounds__` defaulted
   to a 1,024-thread workgroup bound, causing `AMDGPUPromoteAlloca` to reserve
   52,992 bytes LDS in `boxBoxNphase_Kernel` (launched at 64 threads, capping
   occupancy to 2 blocks / 4 waves on `gfx1036`), 28,672 bytes in
   `propagateSolverBodyVelocity` (256 threads), and 47,168 bytes in
   `writebackBlocksTGS` (256 threads), while `contactConstraintBlockPrepareParallelLaunch`
   and its TGS variant spilled 29 and 59 VGPRs to scratch at a 128-VGPR cap.
   Adding guarded `__launch_bounds__` matching each kernel's fixed launch block
   size cut `boxBoxNphase_Kernel` from 1.85 ms to 0.38 ms at 8,192 contacts and
   eliminated VGPR spills in contact constraint prep.
3. **Solver slab-stride over-launch (`PxgCudaSolverCore.cpp`,
   `PxgTGSCudaSolverCore.cpp`):** Velocity average/propagate, TGS init, and
   substep gravity kernels always launched `32 * bodyCount` threads even though
   the device kernels stride by `min(nextPow2(numSlabs), 32)` using
   `mSolverCoreDesc->numSlabs` (already known on host). Sizing grids to the exact
   slab stride removes 96.9% empty blocks when `numSlabs == 1`.

### Before and after (`727b34394` baseline vs current)

The CPU remains faster on this 16-core host against its 2-CU iGPU, but HIP step
times dropped 6.39x to 8.89x at 64 bodies (3.72 to 3.92 ms down to 0.42 to
0.61 ms), 4.91x to 7.63x at 1,024 bodies, and 1.95x to 3.24x at 8,192 bodies
(HIP/CPU ratio down from 6.35x-12.92x to 3.36x-4.67x). Across three independent
5-trial runs on an idle machine, Run 2 and Run 3 medians agreed within 1% to 6%
on all 12 cases (short 64-body runs can see brief DPM clock variance on a busy
host, as observed in Run 1 on TGS contacts 64 at 0.775 ms vs 0.613/0.614 ms in
Runs 2 and 3). These timings cover synchronous steps on one integrated GPU and
neither discrete cards nor GPU-resident batched workloads.

| Solver | Scene | Bodies | CPU ms | Baseline HIP ms | New HIP ms | HIP speedup vs base | New HIP / CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| PGS | freefall | 64 | 0.031 | 3.724 | 0.419 | 8.89x | 13.34x |
| PGS | freefall | 1,024 | 0.068 | 3.858 | 0.505 | 7.63x | 7.42x |
| PGS | freefall | 8,192 | 0.360 | 4.850 | 1.495 | 3.24x | 4.15x |
| PGS | contacts | 64 | 0.044 | 3.861 | 0.566 | 6.82x | 12.86x |
| PGS | contacts | 1,024 | 0.133 | 4.115 | 0.772 | 5.33x | 5.80x |
| PGS | contacts | 8,192 | 0.879 | 6.523 | 3.137 | 2.08x | 3.57x |
| TGS | freefall | 64 | 0.033 | 3.769 | 0.462 | 8.16x | 13.80x |
| TGS | freefall | 1,024 | 0.083 | 3.945 | 0.584 | 6.76x | 7.07x |
| TGS | freefall | 8,192 | 0.436 | 5.512 | 2.036 | 2.71x | 4.67x |
| TGS | contacts | 64 | 0.051 | 3.922 | 0.614 | 6.39x | 12.01x |
| TGS | contacts | 1,024 | 0.163 | 4.213 | 0.858 | 4.91x | 5.26x |
| TGS | contacts | 8,192 | 1.117 | 7.313 | 3.758 | 1.95x | 3.36x |

### Risks and next steps

- **Risks:** DPP wave32 primitives (`__builtin_amdgcn_update_dpp` `row_shr` +
  `readlane`) assume 32-lane wavefronts and full-warp participation at the
  radix-sort call sites; compiled cleanly for `gfx1036`, `gfx1100`, and
  `gfx1200`, runtime-verified on `gfx1036` only. The `__launch_bounds__`
  attributes assume each annotated kernel is only launched at its matching block
  size (all call sites checked). In `PxgTGSCudaSolverCore.cpp`, the velocity
  iteration `propagateAverageSolverBodyVelocityTGS` launch now covers all
  `mBodyCount + mBodyStartIndex` bodies at the exact slab stride instead of the
  upstream `32 * ((mBodyCount + 9) / 10)` heuristic.
- **Next steps:** Re-measure on a discrete RDNA2/3/4 card (where `AMD_OPT_FLUSH=0`
  and higher CU counts may shift the balance), audit remaining narrowphase/solver
  kernels (`convexMesh`, `artiConstraintPrep2`, `sphereNphase_Kernel`) for
  missing `__launch_bounds__` and VGPR spills, and benchmark GPU-resident
  multi-env `ovphysx` workloads without per-step host readback.
