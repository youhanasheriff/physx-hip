// Copyright (c) 2026 Youhana Sheriff
// SPDX-License-Identifier: Apache-2.0
//
// Host+device compatibility header for ovphysx .cu files compiled with clang -x hip.
//
// This file is part of the HIP port and is not part of upstream PhysX.

#ifndef PX_HIP_OVPHYSX_H
#define PX_HIP_OVPHYSX_H

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

// Unify HIP's opaque stream/event struct tags with CUDA's CUstream_st / CUevent_st so
// CUstream == cudaStream_t == hipStream_t and <<<..., stream>>> works natively.
#define ihipStream_t CUstream_st
#define ihipEvent_t CUevent_st
#include <hip/hip_runtime.h>
#undef ihipStream_t
#undef ihipEvent_t

// Carbonite's AlignSize.h asserts std::hardware_destructive_interference_size == 64,
// which is true on x86_64 host but 128 on AMDGPU device passes. Keep the host check
// intact and suppress the macro only during HIP device compilation.
#if defined(__HIP_DEVICE_COMPILE__)
#include <new>
#undef __cpp_lib_hardware_interference_size
#endif

#ifndef CUDA_VERSION
#define CUDA_VERSION 12080
#endif

#ifndef CUDAAPI
#define CUDAAPI
#endif

// Driver handle types matching PxCudaTypes.h and PxHipHost.h.
typedef unsigned long long CUdeviceptr;
typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef struct CUgraphicsResource_st* CUgraphicsResource;

typedef hipError_t CUresult;
#define CUDA_SUCCESS                         hipSuccess
#define CUDA_ERROR_INVALID_VALUE             hipErrorInvalidValue
#define CUDA_ERROR_OUT_OF_MEMORY             hipErrorOutOfMemory
#define CUDA_ERROR_NO_BINARY_FOR_GPU         hipErrorNoBinaryForGpu
#define CUDA_ERROR_NOT_READY                 hipErrorNotReady
#define CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES   hipErrorLaunchOutOfResources
#define CUDA_ERROR_UNKNOWN                   hipErrorUnknown

#define CU_MEMHOSTALLOC_PORTABLE             0x01
#define CU_MEMHOSTALLOC_DEVICEMAP            0x02
#define CU_MEMHOSTALLOC_WRITECOMBINED        0x04

#define CU_STREAM_DEFAULT                    0x0
#define CU_STREAM_NON_BLOCKING               0x1

#define CU_EVENT_DEFAULT                     0x0
#define CU_EVENT_BLOCKING_SYNC               0x1
#define CU_EVENT_DISABLE_TIMING              0x2

#include "PxHipRuntimeCompat.h"

#endif // PX_HIP_OVPHYSX_H
