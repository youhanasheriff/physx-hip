#!/bin/bash
# Copyright (c) 2026 Youhana Sheriff
# SPDX-License-Identifier: Apache-2.0
#
# Builds and runs the HIP capability probe on one GPU.
#
# usage: run.sh [offload-arch] [device-ordinal]
# offload-arch defaults to the architecture rocminfo reports for the first GPU.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ARCH=${1:-$(rocminfo | awk '/^ *Name: *gfx/ {print $2; exit}')}
ORDINAL=${2:-0}
[ -n "$ARCH" ] || { echo "no AMD GPU found by rocminfo; pass the offload arch explicitly" >&2; exit 2; }
mkdir -p build
HIP_CLANG_DIR=$(hipconfig --hipclangpath)
CLANG="$HIP_CLANG_DIR/clang++"
LLVM_CONFIG="$HIP_CLANG_DIR/llvm-config"
# Build the production PTX shift-semantics pass so the probe exercises the same pipeline as PhysX.
"$CLANG" -shared -fPIC -O2 $("$LLVM_CONFIG" --cxxflags) \
	../ptx-semantics/PxPtxSemantics.cpp -o build/libPxPtxSemantics.so
"$CLANG" -x hip --cuda-device-only --offload-arch="$ARCH" -mno-wavefrontsize64 \
	-std=c++14 -O3 -ffp-contract=fast -fno-strict-aliasing -fno-rtti -fno-exceptions \
	-I../compat/include -fpass-plugin="$PWD/build/libPxPtxSemantics.so" \
	probe_kernels.cu -o "build/probe_kernels.$ARCH.co"
${CXX:-g++} -O2 -std=c++17 -Wall -Wno-deprecated-declarations -D__HIP_PLATFORM_AMD__ \
	probe_host.cpp -o build/probe_host -lamdhip64
exec ./build/probe_host "build/probe_kernels.$ARCH.co" "$ORDINAL"
