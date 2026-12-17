// Copyright (c) 2026 Youhana Sheriff
// SPDX-License-Identifier: Apache-2.0
//
// CUDA runtime API and extended driver constants mapped onto HIP for host C++
// and ovphysx host+device HIP translation units.
//
// This file is part of the HIP port and is not part of upstream PhysX.

#ifndef PX_HIP_RUNTIME_COMPAT_H
#define PX_HIP_RUNTIME_COMPAT_H

// ---- Extended CUDA driver constants / types used by ovphysx

#ifndef CUDA_ERROR_NOT_INITIALIZED
#define CUDA_ERROR_NOT_INITIALIZED              hipErrorNotInitialized
#endif
#ifndef CUDA_ERROR_NOT_SUPPORTED
#define CUDA_ERROR_NOT_SUPPORTED                hipErrorNotSupported
#endif
#ifndef CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
#define CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED   hipErrorStreamCaptureUnsupported
#endif
#ifndef CUDA_ERROR_STREAM_CAPTURE_IMPLICIT
#define CUDA_ERROR_STREAM_CAPTURE_IMPLICIT      hipErrorStreamCaptureImplicit
#endif
#ifndef CUDA_ERROR_STUB_LIBRARY
#define CUDA_ERROR_STUB_LIBRARY                 hipErrorNotSupported
#endif

#ifndef CU_MEMORYTYPE_DEVICE
#define CU_MEMORYTYPE_DEVICE                    hipMemoryTypeDevice
#endif
#ifndef CU_EVENT_RECORD_EXTERNAL
#define CU_EVENT_RECORD_EXTERNAL                hipEventRecordExternal
#endif
#ifndef CU_EVENT_WAIT_DEFAULT
#define CU_EVENT_WAIT_DEFAULT                   0x0
#endif
#ifndef CU_EVENT_WAIT_EXTERNAL
#define CU_EVENT_WAIT_EXTERNAL                  hipEventWaitExternal
#endif
#ifndef CU_GET_PROC_ADDRESS_DEFAULT
#define CU_GET_PROC_ADDRESS_DEFAULT             0
#endif

typedef hipStreamCaptureMode CUstreamCaptureMode;
#ifndef CU_STREAM_CAPTURE_MODE_GLOBAL
#define CU_STREAM_CAPTURE_MODE_GLOBAL           hipStreamCaptureModeGlobal
#endif
#ifndef CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
#define CU_STREAM_CAPTURE_MODE_THREAD_LOCAL     hipStreamCaptureModeThreadLocal
#endif
#ifndef CU_STREAM_CAPTURE_MODE_RELAXED
#define CU_STREAM_CAPTURE_MODE_RELAXED          hipStreamCaptureModeRelaxed
#endif

typedef hipStreamCaptureStatus CUstreamCaptureStatus;
#ifndef CU_STREAM_CAPTURE_STATUS_NONE
#define CU_STREAM_CAPTURE_STATUS_NONE           hipStreamCaptureStatusNone
#endif
#ifndef CU_STREAM_CAPTURE_STATUS_ACTIVE
#define CU_STREAM_CAPTURE_STATUS_ACTIVE         hipStreamCaptureStatusActive
#endif
#ifndef CU_STREAM_CAPTURE_STATUS_INVALIDATED
#define CU_STREAM_CAPTURE_STATUS_INVALIDATED    hipStreamCaptureStatusInvalidated
#endif

typedef hip_Memcpy2D CUDA_MEMCPY2D;

// ---- CUDA runtime API types, constants and functions mapped onto HIP

typedef hipError_t cudaError_t;
#define cudaSuccess                             hipSuccess
#define cudaErrorIllegalAddress                 hipErrorIllegalAddress
#define cudaErrorInvalidValue                   hipErrorInvalidValue
#define cudaErrorMemoryAllocation               hipErrorMemoryAllocation
#define cudaErrorNotReady                       hipErrorNotReady

typedef hipStream_t cudaStream_t;
typedef hipEvent_t cudaEvent_t;

#define cudaStreamDefault                       hipStreamDefault
#define cudaStreamNonBlocking                   hipStreamNonBlocking

typedef hipMemcpyKind cudaMemcpyKind;
#define cudaMemcpyHostToHost                    hipMemcpyHostToHost
#define cudaMemcpyHostToDevice                  hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost                  hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice                hipMemcpyDeviceToDevice
#define cudaMemcpyDefault                       hipMemcpyDefault

typedef hipStreamCaptureStatus cudaStreamCaptureStatus;
#define cudaStreamCaptureStatusNone             hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive           hipStreamCaptureStatusActive
#define cudaStreamCaptureStatusInvalidated      hipStreamCaptureStatusInvalidated

inline const char* cudaGetErrorString(cudaError_t error) { return hipGetErrorString(error); }
inline cudaError_t cudaGetLastError() { return hipGetLastError(); }
inline cudaError_t cudaPeekAtLastError() { return hipPeekAtLastError(); }

inline cudaError_t cudaSetDevice(int device)
{
    const hipError_t r = hipSetDevice(device);
    if (r != hipSuccess)
        return r;
    // Match CUDA's runtime-driver interop: cudaSetDevice binds the device's primary context
    // onto the calling thread's context stack so cuCtxGetCurrent returns it.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    hipDevice_t dev = 0;
    hipCtx_t prim = nullptr;
    if (hipDeviceGet(&dev, device) == hipSuccess &&
        hipDevicePrimaryCtxRetain(&prim, dev) == hipSuccess && prim)
    {
        (void)hipCtxSetCurrent(prim);
    }
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    return hipSuccess;
}
inline cudaError_t cudaGetDevice(int* device) { return hipGetDevice(device); }
inline cudaError_t cudaGetDeviceCount(int* count) { return hipGetDeviceCount(count); }
inline cudaError_t cudaDeviceSynchronize() { return hipDeviceSynchronize(); }

inline cudaError_t cudaMalloc(void** devPtr, size_t size) { return hipMalloc(devPtr, size); }
template <typename T>
inline cudaError_t cudaMalloc(T** devPtr, size_t size) { return hipMalloc(reinterpret_cast<void**>(devPtr), size); }
inline cudaError_t cudaFree(void* devPtr) { return hipFree(devPtr); }
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) { return hipMemcpy(dst, src, count, kind); }
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = 0) { return hipMemcpyAsync(dst, src, count, kind, stream); }
inline cudaError_t cudaMemset(void* devPtr, int value, size_t count) { return hipMemset(devPtr, value, count); }
inline cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = 0) { return hipMemsetAsync(devPtr, value, count, stream); }

inline cudaError_t cudaStreamCreate(cudaStream_t* pStream) { return hipStreamCreate(pStream); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) { return hipStreamCreateWithFlags(pStream, flags); }
inline cudaError_t cudaStreamDestroy(cudaStream_t stream) { return hipStreamDestroy(stream); }
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) { return hipStreamSynchronize(stream); }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) { return hipStreamWaitEvent(stream, event, flags); }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* pCaptureStatus) { return hipStreamIsCapturing(stream, pCaptureStatus); }

inline cudaError_t cudaEventCreate(cudaEvent_t* event) { return hipEventCreate(event); }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) { return hipEventCreateWithFlags(event, flags); }
inline cudaError_t cudaEventDestroy(cudaEvent_t event) { return hipEventDestroy(event); }
inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = 0) { return hipEventRecord(event, stream); }
inline cudaError_t cudaEventSynchronize(cudaEvent_t event) { return hipEventSynchronize(event); }
inline cudaError_t cudaEventQuery(cudaEvent_t event) { return hipEventQuery(event); }

#endif // PX_HIP_RUNTIME_COMPAT_H
