#!/bin/bash
# Copyright (c) 2026 Youhana Sheriff
# SPDX-License-Identifier: Apache-2.0
#
# Runs PhysX snippet binaries in a bin directory headlessly and reports pass/fail.
# The snippets must have been built with -DPX_SNIPPETS_HEADLESS=ON, otherwise they open
# a window and never exit.
#
# usage: run_snippets.sh [--cpu-only | --gpu-only] <bin-dir> [log-dir] [per-snippet-timeout-seconds]
# A snippet passes when it exits 0 within the timeout, reports no PhysX error, and
# (unless --cpu-only is passed) does not fall back from GPU to CPU.
# Snippets that cannot run unattended are skipped and listed with the reason.
set -u
shopt -s nullglob

MODE="all"
while [ $# -gt 0 ]; do
	case "$1" in
		--cpu-only) MODE="cpu"; shift ;;
		--gpu-only) MODE="gpu"; shift ;;
		--help|-h)
			echo "usage: $0 [--cpu-only | --gpu-only] <bin-dir> [log-dir] [timeout]"
			exit 0
			;;
		--) shift; break ;;
		-*)
			echo "error: unknown option: $1" >&2
			exit 2
			;;
		*) break ;;
	esac
done

BIN_DIR=${1:?usage: run_snippets.sh [--cpu-only | --gpu-only] <bin-dir> [log-dir] [timeout]}
LOG_DIR=${2:-$BIN_DIR/snippet-logs}
TIMEOUT=${3:-300}

if [ ! -d "$BIN_DIR" ]; then
	echo "error: bin directory does not exist: $BIN_DIR" >&2
	exit 2
fi

PHYSX_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../physx" && pwd)
BIN_BASE=$(basename "$(cd "$BIN_DIR" && pwd)")
case "$LOG_DIR" in
	/*) ;;
	*) LOG_DIR="$(pwd)/$LOG_DIR" ;;
esac

# Expected GPU snippets from physx/snippets/compiler/cmake/CMakeLists.txt (GPU_SNIPPET_LIST).
# SnippetOmniPvdMultiGeom_64 is excluded by upstream CMake in release builds (PX_SUPPORT_OMNI_PVD=0).
GPU_SNIPPETS=(
	SnippetHelloGRB_64
	SnippetDeformableSurface_64
	SnippetDeformableVolume_64
	SnippetDeformableVolumeAttachment_64
	SnippetDeformableVolumeKinematic_64
	SnippetDeformableSurfaceSkinning_64
	SnippetDeformableVolumeSkinning_64
	SnippetSDF_64
	SnippetPBF_64
	SnippetPBFMultiMat_64
	SnippetIsosurface_64
	SnippetRBDirectGPUAPI_64
	SnippetDirectGPUAPIArticulation_64
)
if [ "$BIN_BASE" != "release" ]; then
	GPU_SNIPPETS+=(SnippetOmniPvdMultiGeom_64)
fi

cd "$BIN_DIR" || exit 2

# Validate expected binaries before running so missing builds never silently pass.
missing=()
if [ "$MODE" != "cpu" ]; then
	if [ ! -f "libPhysXGpu_64.so" ]; then
		missing+=("libPhysXGpu_64.so")
	fi
	for exe in "${GPU_SNIPPETS[@]}"; do
		[ -x "$exe" ] || missing+=("$exe")
	done
fi
if [ "$MODE" != "gpu" ]; then
	[ -x "SnippetHelloWorld_64" ] || missing+=("SnippetHelloWorld_64")
fi
if [ "${#missing[@]}" -gt 0 ]; then
	echo "error: missing expected binaries in $BIN_DIR:" >&2
	printf '  %s\n' "${missing[@]}" >&2
	exit 2
fi

if [ "$MODE" = "gpu" ]; then
	RUN_LIST=("${GPU_SNIPPETS[@]}")
else
	RUN_LIST=(Snippet*_64)
fi

if [ "${#RUN_LIST[@]}" -eq 0 ]; then
	echo "error: no Snippet*_64 executables found in $BIN_DIR" >&2
	exit 2
fi

mkdir -p "$LOG_DIR"
LOG_DIR=$(cd "$LOG_DIR" && pwd)

# Arguments some snippets require, and snippets that need something we do not provide.
snippet_args() {
	case "$1" in
		SnippetVehicle*) echo "--vehicleDataPath=$PHYSX_ROOT/snippets/media/vehicledata" ;;
		SnippetOmniPvdMesh_64|SnippetOmniPvdMultiGeom_64) echo "--omnipvdfile=$LOG_DIR/$1.ovd" ;;
	esac
}
skip_reason() {
	case "$1" in
		SnippetOmniPvd_64|SnippetOmniPvdNet_64) echo "needs an OmniPVD reader listening on a socket" ;;
		SnippetLoadCollection_64) echo "needs serialized collection files as input" ;;
		SnippetProfilerConverter_64) echo "needs a profiler capture file as input" ;;
	esac
}

# Known synthetic error messages intentionally emitted by specific upstream snippets.
expected_error_regex() {
	case "$1" in
		# emitScheduledMessage() in SnippetOmniPvdMultiGeom.cpp intentionally emits one synthetic
		# eINVALID_PARAMETER at frame 80 to exercise OmniPVD's Error severity bucket.
		SnippetOmniPvdMultiGeom_64)
			echo 'SnippetOmniPvdMultiGeom\.cpp \([0-9]+\) : invalid parameter : attempted to set negative linear damping on dynamic actor \(clamped to 0\)'
			;;
	esac
}

# Match PxDefaultErrorCallback formatting (ExtDefaultErrorCallback.cpp:66) plus crashes/asserts.
ERR_REGEX=':[[:space:]]*(invalid parameter|invalid operation|out of memory|abort|internal error|unknown error)[[:space:]]*:|PhysX (error|Internal error)|eINTERNAL_ERROR|eINVALID_|eABORT|eOUT_OF_MEMORY|Assertion|assert failed|Segmentation|Memory access fault|HIP error|hipError'

# Match silent GPU-to-CPU fallback and CUDA/HIP context initialization failures.
GPU_FALLBACK_REGEX='switching to software|cuInit failed|Failed to initialize cuda context|Creating a CUDA context manager failed|Failed to create CUDA context manager|CUDA context manager creation failed|Failed to load .*PhysXGpu|GPU .* pipeline failed|only supported on GPU'

pass=0; fail=0; skip=0; failed=()
for exe in "${RUN_LIST[@]}"; do
	[ -x "$exe" ] || continue
	reason=$(skip_reason "$exe")
	if [ -n "$reason" ]; then
		skip=$((skip+1)); printf 'SKIP %-48s %s\n' "$exe" "$reason"; continue
	fi
	log="$LOG_DIR/$exe.log"
	start=$(date +%s.%N)
	# shellcheck disable=SC2046
	timeout "$TIMEOUT" "./$exe" $(snippet_args "$exe") > "$log" 2>&1 < /dev/null
	rc=$?
	end=$(date +%s.%N)
	secs=$(awk -v s="$start" -v e="$end" 'BEGIN { printf "%.1f", e - s }')

	expected_err=$(expected_error_regex "$exe")
	if [ -n "$expected_err" ]; then
		errs=$(grep -viE "$expected_err" "$log" | grep -ciE "$ERR_REGEX")
	else
		errs=$(grep -ciE "$ERR_REGEX" "$log")
	fi
	fallbacks=0
	if [ "$MODE" != "cpu" ]; then
		fallbacks=$(grep -ciE "$GPU_FALLBACK_REGEX" "$log")
	fi

	if [ "$rc" -eq 0 ] && [ "$errs" -eq 0 ] && [ "$fallbacks" -eq 0 ]; then
		pass=$((pass+1)); printf 'PASS %-48s %6ss\n' "$exe" "$secs"
	else
		fail=$((fail+1)); failed+=("$exe")
		printf 'FAIL %-48s %6ss rc=%s errlines=%s fallback=%s\n' "$exe" "$secs" "$rc" "$errs" "$fallbacks"
	fi
done

echo "---"
echo "passed=$pass failed=$fail skipped=$skip"
if [ "$pass" -eq 0 ] && [ "$fail" -eq 0 ]; then
	echo "error: no snippets were executed" >&2
	exit 2
fi
[ "$fail" -eq 0 ] || { printf 'failed: %s\n' "${failed[@]}"; exit 1; }
