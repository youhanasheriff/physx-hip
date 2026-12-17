#!/usr/bin/env bash
# Copyright (c) 2026 Youhana Sheriff
# SPDX-License-Identifier: Apache-2.0
#
# Configure, build, and install ovphysx 0.8.0 against the AMD HIP PhysX backend.
# Requires ovphysx Packman dependencies, ovstage, and physx-usd-schemas to be
# present under ovphysx/_build and ovphysx/ovruntime/_build (see PORTING.md).
#
# This file is part of the HIP port and is not part of upstream PhysX.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OVPHYSX_DIR="${REPO_ROOT}/ovphysx"
BUILD_TYPE="Release"
BUILD_DIR="${OVPHYSX_DIR}/_build/hip-release"
HIP_ARCHS=""
JOBS="$(nproc)"
RUN_INSTALL=1

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --arch <list>       HIP target architectures (e.g. "gfx1036;gfx1100;gfx1200").
                      Defaults to local RDNA GPU(s) reported by rocminfo.
  --build-dir <dir>   CMake build directory (default: ovphysx/_build/hip-release)
  --build-type <type> Release or Debug (default: Release)
  --no-install        Skip scripts/install.cmake staging into ovphysx/_install
  -j <n>              Parallel build jobs (default: nproc)
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            HIP_ARCHS="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --build-type)
            BUILD_TYPE="$2"
            shift 2
            ;;
        --no-install)
            RUN_INSTALL=0
            shift
            ;;
        -j)
            JOBS="$2"
            shift 2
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

# Sanity-check fetched ovphysx dependencies before invoking CMake.
MISSING=0
for req in \
    "${OVPHYSX_DIR}/_build/target-deps/carb_sdk_static" \
    "${OVPHYSX_DIR}/ovruntime/_build/target-deps/ovstage/bin/libovstage.so" \
    "${OVPHYSX_DIR}/ovruntime/_build/target-deps/usd" \
    "${OVPHYSX_DIR}/ovruntime/_build/target-deps/ovruntime_deps_release"; do
    if [[ ! -e "${req}" ]]; then
        echo "Missing dependency: ${req}" >&2
        MISSING=1
    fi
done
if [[ "${MISSING}" -ne 0 ]]; then
    echo "Fetch ovphysx Packman dependencies and ovstage first (see ovphysx/deps/ and ovphysx/scripts/fetch_ovstage_release.py)." >&2
    exit 1
fi

CMAKE_ARGS=(
    -G Ninja
    -S "${OVPHYSX_DIR}"
    -B "${BUILD_DIR}"
    "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
    -DOVPHYSX_DEV_PHYSX=ON
    -DPX_GPU_BACKEND=HIP
    -DOVPHYSX_USE_RELEASE_RUNTIME_DEPS=ON
    -DOVPHYSX_WARNINGS_AS_ERRORS=OFF
)
if [[ -n "${HIP_ARCHS}" ]]; then
    CMAKE_ARGS+=("-DPX_HIP_ARCHITECTURES=${HIP_ARCHS}")
fi

echo "==> Configuring ovphysx (HIP) in ${BUILD_DIR}"
cmake "${CMAKE_ARGS[@]}"

echo "==> Building ovphysx, ovphysx_internal, and C++ unit tests (${JOBS} jobs)"
cmake --build "${BUILD_DIR}" \
    --target ovphysx ovphysx_internal c_unittests sidecar_token_scope_unittests instance_executor_unittests \
    -j "${JOBS}"

if [[ "${RUN_INSTALL}" -eq 1 ]]; then
    REL_BUILD_DIR="$(python3 -c 'import os, sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${BUILD_DIR}" "${OVPHYSX_DIR}")"
    echo "==> Installing SDK into ${OVPHYSX_DIR}/_install"
    (cd "${OVPHYSX_DIR}" && cmake "-DBUILD_DIR=${REL_BUILD_DIR}" -DSKIP_GLIBC_CHECK=ON -P scripts/install.cmake)
fi

echo "==> Done: ${BUILD_DIR}"
