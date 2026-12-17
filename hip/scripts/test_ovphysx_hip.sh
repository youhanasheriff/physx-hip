#!/usr/bin/env bash
# Copyright (c) 2026 Youhana Sheriff
# SPDX-License-Identifier: Apache-2.0
#
# Run the ovphysx HIP verification suite:
#   - 7 GPU C++ unit test passes (asserting kDLROCM, DirectGPU, async queue, HIP graph capture)
#   - CPU C++ unit test pass (asserting kDLROCM rejection in CPU-only mode)
#   - sidecar_token_scope_unittests and instance_executor_unittests
#   - Python kDLROCM / kDLROCMHost DLPack integration test (hip/tests/test_ovphysx_rocm_dlpack.py)
#
# This file is part of the HIP port and is not part of upstream PhysX.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OVPHYSX_DIR="${REPO_ROOT}/ovphysx"
BUILD_DIR="${OVPHYSX_DIR}/_build/hip-release"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_CPU=1
RUN_GPU=1
RUN_PYTHON=1

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --build-dir <dir>   CMake build directory (default: ovphysx/_build/hip-release)
  --python <bin>      Python interpreter for DLPack test (default: python3)
  --gpu-only          Run only GPU C++ passes and Python ROCm DLPack test
  --cpu-only          Run only CPU C++ passes
  --no-python         Skip Python ROCm DLPack test
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --gpu-only)
            RUN_CPU=0
            shift
            ;;
        --cpu-only)
            RUN_GPU=0
            RUN_PYTHON=0
            shift
            ;;
        --no-python)
            RUN_PYTHON=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

BIN_DIR="${BUILD_DIR}/linux-x86_64/release"
C_UNITTESTS="${BIN_DIR}/c_unittests"
SIDECAR_TESTS="${BIN_DIR}/sidecar_token_scope_unittests"
EXEC_TESTS="${BIN_DIR}/instance_executor_unittests"
OVSTAGE_BIN="${OVPHYSX_DIR}/ovruntime/_build/target-deps/ovstage/bin"
SCHEMAS_ROOT="${PHYSX_USD_SCHEMAS_ROOT:-${OVPHYSX_DIR}/_build/physx-usd-schemas}"

if [[ ! -x "${C_UNITTESTS}" ]]; then
    echo "Missing ${C_UNITTESTS}. Run hip/scripts/build_ovphysx_hip.sh first." >&2
    exit 1
fi

# System libstdc++ must win over the older manylinux libstdc++.so.6 bundled in ovstage/bin.
SYS_LIBSTDCPP="/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
PRELOAD_ENV=()
if [[ -f "${SYS_LIBSTDCPP}" ]]; then
    PRELOAD_ENV+=("LD_PRELOAD=${SYS_LIBSTDCPP}")
fi

PASS_COUNT=0
FAIL_COUNT=0

run_gtest() {
    local label="$1"
    local filter="$2"
    shift 2
    echo "=== C++ pass: ${label} ==="
    if (cd "${OVPHYSX_DIR}" && env "${PRELOAD_ENV[@]}" "PHYSX_USD_SCHEMAS_ROOT=${SCHEMAS_ROOT}" "$@" "${C_UNITTESTS}" "--gtest_filter=${filter}" --gtest_brief=1); then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "FAIL: ${label}" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

if [[ "${RUN_GPU}" -eq 1 ]]; then
    run_gtest "cuda-selection-attach" \
        "ActiveCudaGpusAttachTest.*:-ActiveCudaGpusAttachTest.DirectGpuHostReadOnNonZeroOrdinal" \
        OVPHYSX_TEST_REQUIRE_CUDA=1
    run_gtest "default-gpu" \
        "DefaultGpuDynamicsTest.*" \
        OVPHYSX_TEST_REQUIRE_CUDA=1
    run_gtest "session-gpu-dynamics" \
        "SessionGpuDynamicsTest.*" \
        OVPHYSX_TEST_REQUIRE_CUDA=1
    run_gtest "omnipvd-capture-gpu" \
        "*OmniPvdSelectiveCaptureGpuTest.*" \
        OVPHYSX_TEST_REQUIRE_CUDA=1
    run_gtest "gpu-attach-context" \
        "WorkerLifecycle.NoContextOrdinalAttachRestoresCallerGpuTest" \
        OVPHYSX_TEST_REQUIRE_CUDA=1
    # Exclude the 4 OvStageOutputGpuTest cases that require NVIDIA's prebuilt libfabric.cuda.plugin in libovstage.so.
    run_gtest "gpu" \
        "*GpuTest*:-CpuNoCudaContextGpuTest.*:WorkerLifecycle.NoContextOrdinalAttachRestoresCallerGpuTest:*OmniPvdSelectiveCaptureGpuTest.*:OvStageOutputGpuTest.*" \
        OVPHYSX_TEST_REQUIRE_CUDA=1
    run_gtest "gpu-always-queue" \
        "SessionPhysicsGpuTest.*:ReadCaptureGpuTest.*:WorkerShortCallsGpuTest.*" \
        OVPHYSX_TEST_REQUIRE_CUDA=1 OVPHYSX_TEST_EXECUTION=queue
fi

if [[ "${RUN_CPU}" -eq 1 ]]; then
    run_gtest "cpu" \
        "-*GpuTest*:ActiveCudaGpusAttachTest.*:DefaultGpuDynamicsTest.*:SessionGpuDynamicsTest.*:GlobalLifecycle.*:HostExit.*:WorkerTeardown.ShutdownJoinsWorkersWithLiveInstances:OmniPvdColdCreation.*:OmniPvdGlobalConfig.*:OmniPvdRecording.*:WorkerLifecycle.Recorded*:OmniPvdSelectiveCapture.*:ProfilerTraceBackend.*:ProfilerSideEffects.*:ProfilerBackend.*:WorkerPool*Test.*:SolverThreadCount.*" \
        OVPHYSX_DISABLE_GPU=1

    if [[ -x "${SIDECAR_TESTS}" ]]; then
        echo "=== C++ pass: sidecar-token-scope ==="
        if (cd "${OVPHYSX_DIR}" && env "${PRELOAD_ENV[@]}" "PHYSX_USD_SCHEMAS_ROOT=${SCHEMAS_ROOT}" OVPHYSX_DISABLE_GPU=1 "${SIDECAR_TESTS}" --gtest_brief=1); then
            PASS_COUNT=$((PASS_COUNT + 1))
        else
            echo "FAIL: sidecar-token-scope" >&2
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    fi

    if [[ -x "${EXEC_TESTS}" ]]; then
        echo "=== C++ pass: instance-executor ==="
        if (cd "${OVPHYSX_DIR}" && env "${PRELOAD_ENV[@]}" "${EXEC_TESTS}" --gtest_brief=1); then
            PASS_COUNT=$((PASS_COUNT + 1))
        else
            echo "FAIL: instance-executor" >&2
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    fi
fi

if [[ "${RUN_PYTHON}" -eq 1 ]]; then
    echo "=== Python pass: kDLROCM DLPack integration ==="
    if env "${PRELOAD_ENV[@]}" \
        "LD_LIBRARY_PATH=${OVSTAGE_BIN}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
        "OVPHYSX_LIB=${OVPHYSX_DIR}/_install/lib/libovphysx.so" \
        "OVSTAGE_LIBRARY_PATH_HINT=${OVSTAGE_BIN}" \
        "PHYSX_USD_SCHEMAS_ROOT=${SCHEMAS_ROOT}" \
        "PYTHONPATH=${OVPHYSX_DIR}/python:${OVPHYSX_DIR}/ovruntime/_build/target-deps/ovstage/python:${OVPHYSX_DIR}/tests" \
        "${PYTHON_BIN}" "${REPO_ROOT}/hip/tests/test_ovphysx_rocm_dlpack.py"; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "FAIL: python-rocm-dlpack" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
fi

echo "=== Summary: ${PASS_COUNT} passes succeeded, ${FAIL_COUNT} failed ==="
[[ "${FAIL_COUNT}" -eq 0 ]]
