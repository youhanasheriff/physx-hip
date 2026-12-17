// Copyright (c) 2026 Youhana Sheriff
// SPDX-License-Identifier: Apache-2.0
//
// HIP implementation of omni::physx::cudaShim (IOptionalCuda) for ovphysx.
//
// This file is part of the HIP port and is not part of upstream PhysX.

#include "cuda_shim/CudaShim.h"

#include <carb/logging/Log.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace omni
{
namespace physx
{
namespace cudaShim
{
namespace
{

static std::once_flag g_initOnce;
static std::atomic<int> g_available{-1}; // -1 unknown, 0 no, 1 yes

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

static void initOnce()
{
    // Apply PhysX HIP runtime workarounds (AMD_OPT_FLUSH, GPU_MAX_HW_QUEUES)
    // before the first HIP API call in the process.
    (void)pxhip::configureRuntime();

    hipError_t initRes = hipInit(0);
    if (initRes != hipSuccess)
    {
        CARB_LOG_WARN("IOptionalCuda (HIP): hipInit failed (%d: %s) -- treating as CPU-only.",
                      static_cast<int>(initRes), hipGetErrorString(initRes));
        g_available.store(0, std::memory_order_release);
        return;
    }

    int count = 0;
    hipError_t countRes = hipGetDeviceCount(&count);
    if (countRes != hipSuccess || count <= 0)
    {
        CARB_LOG_INFO("IOptionalCuda (HIP): No AMD HIP devices found (count=%d, hipError=%d).",
                      count, static_cast<int>(countRes));
        g_available.store(0, std::memory_order_release);
        return;
    }

    constexpr size_t kMinRealGpuMemBytes = 256ULL * 1024ULL * 1024ULL;
    size_t totalMem = 0;
    hipDevice_t dev0 = 0;
    bool memConfirmed = false;
    if (hipDeviceGet(&dev0, 0) == hipSuccess)
    {
        hipError_t memRes = hipDeviceTotalMem(&totalMem, dev0);
        memConfirmed = (memRes == hipSuccess && totalMem >= kMinRealGpuMemBytes);
    }
    if (!memConfirmed)
    {
        CARB_LOG_INFO("IOptionalCuda (HIP): hipDeviceTotalMem returned %zu bytes -- treating as CPU-only.", totalMem);
        g_available.store(0, std::memory_order_release);
        return;
    }

    CARB_LOG_INFO("IOptionalCuda (HIP): AMD HIP available (%d device%s, %.0f MiB device memory).",
                  count, count == 1 ? "" : "s", static_cast<double>(totalMem) / (1024.0 * 1024.0));
    g_available.store(1, std::memory_order_release);
}

static bool ensureInit()
{
    int avail = g_available.load(std::memory_order_acquire);
    if (avail >= 0)
        return avail == 1;
    std::call_once(g_initOnce, initOnce);
    return g_available.load(std::memory_order_acquire) == 1;
}

static bool failNotInitialized(int* outStatus)
{
    if (outStatus)
        *outStatus = static_cast<int>(CUDA_ERROR_NOT_INITIALIZED);
    return false;
}

static bool CARB_ABI impl_cudaAvailable()
{
    return ensureInit();
}

// ROCm's hipCtxGetCurrent falls back to the device 0 primary context when the calling thread's
// context stack is empty, whereas CUDA's cuCtxGetCurrent returns NULL. Probing the real TLS stack
// with pop+push matches CUDA's exact stack depth across both libovphysx.so and libPhysXGpu_64.so.
static hipError_t hipCtxGetCurrentStrict(hipCtx_t* outCtx)
{
    if (outCtx)
        *outCtx = nullptr;
    hipCtx_t popped = nullptr;
    hipError_t r = pxhip::driverCall([&]() { return hipCtxPopCurrent(&popped); });
    if (r == hipSuccess)
    {
        (void)pxhip::driverCall([&]() { return hipCtxPushCurrent(popped); });
        if (outCtx)
            *outCtx = popped;
        return hipSuccess;
    }
    if (r == hipErrorInvalidContext)
    {
        if (outCtx)
            *outCtx = nullptr;
        return hipSuccess;
    }
    return r;
}

static bool CARB_ABI impl_ctxGetCurrent(uintptr_t* outCtx, int* outStatus)
{
    if (outCtx)
        *outCtx = 0;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipCtx_t ctx = nullptr;
    hipError_t r = hipCtxGetCurrentStrict(&ctx);
    if (outCtx)
        *outCtx = reinterpret_cast<uintptr_t>(ctx);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_ctxPushCurrent(uintptr_t ctx, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = pxhip::driverCall([&]() { return hipCtxPushCurrent(reinterpret_cast<hipCtx_t>(ctx)); });
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_ctxPopCurrent(uintptr_t* outCtx, int* outStatus)
{
    if (outCtx)
        *outCtx = 0;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipCtx_t popped = nullptr;
    hipError_t r = pxhip::driverCall([&]() { return hipCtxPopCurrent(&popped); });
    if (outCtx)
        *outCtx = reinterpret_cast<uintptr_t>(popped);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_ctxGetDevice(int* outDevice, int* outStatus)
{
    if (outDevice)
        *outDevice = -1;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipDevice_t dev = 0;
    hipError_t r = pxhip::driverCall([&]() { return hipCtxGetDevice(&dev); });
    if (outDevice)
        *outDevice = static_cast<int>(dev);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_ctxSynchronize(int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    // hipCtxSynchronize returns hipErrorNotSupported on ROCm 7.1; synchronize the active device instead.
    hipError_t r = pxhip::driverCall([&]() { return hipDeviceSynchronize(); });
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_deviceGetCount(int* outCount, int* outStatus)
{
    if (outCount)
        *outCount = 0;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    int count = 0;
    hipError_t r = hipGetDeviceCount(&count);
    if (outCount)
        *outCount = count;
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_deviceGet(int* outDevice, int ordinal, int* outStatus)
{
    if (outDevice)
        *outDevice = -1;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipDevice_t dev = 0;
    hipError_t r = hipDeviceGet(&dev, ordinal);
    if (outDevice)
        *outDevice = static_cast<int>(dev);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_memAlloc(uintptr_t* outDevicePtr, size_t bytes, int* outStatus)
{
    if (outDevicePtr)
        *outDevicePtr = 0;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    void* ptr = nullptr;
    hipError_t r = hipMalloc(&ptr, bytes);
    if (outDevicePtr)
        *outDevicePtr = reinterpret_cast<uintptr_t>(ptr);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_memFree(uintptr_t devicePtr, int* outStatus)
{
    if (!devicePtr)
    {
        if (outStatus)
            *outStatus = static_cast<int>(hipSuccess);
        return true;
    }
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipFree(reinterpret_cast<void*>(devicePtr));
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_memcpyHtoD(uintptr_t dstDevice, const void* srcHost, size_t bytes, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipMemcpyHtoD(reinterpret_cast<hipDeviceptr_t>(dstDevice), const_cast<void*>(srcHost), bytes);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_memcpyDtoH(void* dstHost, uintptr_t srcDevice, size_t bytes, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipMemcpyDtoH(dstHost, reinterpret_cast<hipDeviceptr_t>(srcDevice), bytes);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_memcpy2DDeviceToDevice(uintptr_t dstDevice,
                                                 size_t dstPitch,
                                                 uintptr_t srcDevice,
                                                 size_t srcPitch,
                                                 size_t widthInBytes,
                                                 size_t height,
                                                 int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipMemcpy2D(reinterpret_cast<void*>(dstDevice), dstPitch,
                               reinterpret_cast<const void*>(srcDevice), srcPitch,
                               widthInBytes, height, hipMemcpyDeviceToDevice);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_memsetD8(uintptr_t dstDevice, uint8_t value, size_t count, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipMemsetD8(reinterpret_cast<hipDeviceptr_t>(dstDevice), value, count);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_memsetD32(uintptr_t dstDevice, uint32_t value, size_t count, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(dstDevice), static_cast<int>(value), count);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_eventCreate(uintptr_t* outEvent, unsigned int flags, int* outStatus)
{
    if (outEvent)
        *outEvent = 0;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipEvent_t e = nullptr;
    hipError_t r = hipEventCreateWithFlags(&e, flags);
    if (outEvent)
        *outEvent = reinterpret_cast<uintptr_t>(e);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_eventDestroy(uintptr_t event, int* outStatus)
{
    if (!event)
    {
        if (outStatus)
            *outStatus = static_cast<int>(hipSuccess);
        return true;
    }
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipEventDestroy(reinterpret_cast<hipEvent_t>(event));
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_eventRecord(uintptr_t event, uintptr_t stream, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipEventRecord(reinterpret_cast<hipEvent_t>(event), reinterpret_cast<hipStream_t>(stream));
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_eventRecordWithFlags(uintptr_t event, uintptr_t stream, unsigned int flags, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = pxhip::driverCall([&]() {
        return hipEventRecordWithFlags(reinterpret_cast<hipEvent_t>(event),
                                       reinterpret_cast<hipStream_t>(stream), flags);
    });
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_eventSynchronize(uintptr_t event, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipEventSynchronize(reinterpret_cast<hipEvent_t>(event));
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_streamCreate(uintptr_t* outStream, unsigned int flags, int* outStatus)
{
    if (outStream)
        *outStream = 0;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipStream_t s = nullptr;
    hipError_t r = hipStreamCreateWithFlags(&s, flags);
    if (outStream)
        *outStream = reinterpret_cast<uintptr_t>(s);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_streamDestroy(uintptr_t stream, int* outStatus)
{
    if (!stream)
    {
        if (outStatus)
            *outStatus = static_cast<int>(hipSuccess);
        return true;
    }
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipStreamDestroy(reinterpret_cast<hipStream_t>(stream));
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_streamSynchronize(uintptr_t stream, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream));
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_streamWaitEvent(uintptr_t stream, uintptr_t event, unsigned int flags, int* outStatus)
{
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipError_t r = hipStreamWaitEvent(reinterpret_cast<hipStream_t>(stream),
                                      reinterpret_cast<hipEvent_t>(event), flags);
    if (outStatus)
        *outStatus = static_cast<int>(r);
    return r == hipSuccess;
}

static bool CARB_ABI impl_streamIsCapturing(uintptr_t stream, bool* outCapturing, int* outStatus)
{
    if (outCapturing)
        *outCapturing = false;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    hipError_t r = pxhip::driverCall([&]() { return hipStreamIsCapturing(reinterpret_cast<hipStream_t>(stream), &capture); });
    if (outStatus)
        *outStatus = static_cast<int>(r);
    if (outCapturing)
        *outCapturing = (r == hipSuccess && capture != hipStreamCaptureStatusNone);
    return r == hipSuccess;
}

static bool CARB_ABI impl_streamGetCtx(uintptr_t /*stream*/, uintptr_t* outCtx, int* outStatus)
{
    if (outCtx)
        *outCtx = 0;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    hipCtx_t ctx = nullptr;
    // Use raw hipCtxGetCurrent (not strict) because cuStreamGetCtx returns the stream's owning
    // context even when the calling thread has no context pushed.
    hipError_t r = pxhip::driverCall([&]() { return hipCtxGetCurrent(&ctx); });
    if (outStatus)
        *outStatus = static_cast<int>(r);
    if (outCtx)
        *outCtx = reinterpret_cast<uintptr_t>(ctx);
    return r == hipSuccess;
}

static bool CARB_ABI impl_driverGetVersion(int* outVersion, int* outStatus)
{
    if (outVersion)
        *outVersion = 0;
    if (!ensureInit())
        return failNotInitialized(outStatus);
    int hipVer = 0;
    hipError_t r = pxhip::driverCall([&]() { return hipDriverGetVersion(&hipVer); });
    if (outStatus)
        *outStatus = static_cast<int>(r);
    // Report at least 12050 (CallerStream::kCaptureMinimumDriverVersion) when HIP is active,
    // because impl_streamGetCtx does not invalidate an active stream capture.
    if (outVersion && r == hipSuccess)
        *outVersion = hipVer >= 12050 ? hipVer : 12050;
    return r == hipSuccess;
}

} // anonymous namespace

void fill(IOptionalCuda& iface)
{
    iface.cudaAvailable          = impl_cudaAvailable;

    iface.ctxGetCurrent          = impl_ctxGetCurrent;
    iface.ctxPushCurrent         = impl_ctxPushCurrent;
    iface.ctxPopCurrent          = impl_ctxPopCurrent;
    iface.ctxGetDevice           = impl_ctxGetDevice;
    iface.ctxSynchronize         = impl_ctxSynchronize;

    iface.deviceGetCount         = impl_deviceGetCount;
    iface.deviceGet              = impl_deviceGet;

    iface.memAlloc               = impl_memAlloc;
    iface.memFree                = impl_memFree;
    iface.memcpyHtoD             = impl_memcpyHtoD;
    iface.memcpyDtoH             = impl_memcpyDtoH;
    iface.memsetD8               = impl_memsetD8;
    iface.memsetD32              = impl_memsetD32;

    iface.eventCreate            = impl_eventCreate;
    iface.eventDestroy           = impl_eventDestroy;
    iface.eventRecord            = impl_eventRecord;
    iface.eventSynchronize       = impl_eventSynchronize;

    iface.streamCreate           = impl_streamCreate;
    iface.streamDestroy          = impl_streamDestroy;
    iface.streamSynchronize      = impl_streamSynchronize;
    iface.streamWaitEvent        = impl_streamWaitEvent;
    iface.streamIsCapturing      = impl_streamIsCapturing;
    iface.streamGetCtx           = impl_streamGetCtx;
    iface.eventRecordWithFlags   = impl_eventRecordWithFlags;
    iface.driverGetVersion       = impl_driverGetVersion;

    iface.memcpy2DDeviceToDevice = impl_memcpy2DDeviceToDevice;
}

bool isCudaAvailable()
{
    return ensureInit();
}

int selectBestPhysicsDevice()
{
    if (!ensureInit())
        return -1;

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0)
        return -1;

    {
        hipCtx_t ctx = nullptr;
        if (hipCtxGetCurrentStrict(&ctx) == hipSuccess && ctx)
        {
            hipDevice_t dev = 0;
            if (pxhip::driverCall([&]() { return hipCtxGetDevice(&dev); }) == hipSuccess)
            {
                CARB_LOG_INFO("PhysXFoundation (HIP): %d device(s) available, selecting device %d (active context).",
                              count, static_cast<int>(dev));
                return static_cast<int>(dev);
            }
        }
    }

    int bestOrdinal = -1;
    size_t bestMem = 0;
    for (int i = 0; i < count; ++i)
    {
        hipDevice_t dev = 0;
        if (hipDeviceGet(&dev, i) != hipSuccess)
            continue;

        // PhysX kernels require 32-lane wavefronts (RDNA); skip 64-lane devices if any.
        int warpSize = 0;
        if (hipDeviceGetAttribute(&warpSize, hipDeviceAttributeWarpSize, dev) == hipSuccess && warpSize != 32)
            continue;

        int integrated = 0;
        if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess && integrated)
            continue;

        size_t mem = 0;
        if (hipDeviceTotalMem(&mem, dev) == hipSuccess && mem > bestMem)
        {
            bestMem = mem;
            bestOrdinal = i;
        }
    }

    if (bestOrdinal >= 0)
    {
        CARB_LOG_INFO("PhysXFoundation (HIP): %d device(s) available, selecting device %d (%.0f MiB, discrete).",
                      count, bestOrdinal, static_cast<double>(bestMem) / (1024.0 * 1024.0));
        return bestOrdinal;
    }

    // Fall back to the first 32-lane (e.g. integrated RDNA) device.
    for (int i = 0; i < count; ++i)
    {
        hipDevice_t dev = 0;
        int warpSize = 0;
        if (hipDeviceGet(&dev, i) == hipSuccess &&
            hipDeviceGetAttribute(&warpSize, hipDeviceAttributeWarpSize, dev) == hipSuccess &&
            warpSize == 32)
        {
            CARB_LOG_INFO("PhysXFoundation (HIP): %d device(s) available, selecting device %d (integrated RDNA).",
                          count, i);
            return i;
        }
    }

    CARB_LOG_WARN("PhysXFoundation (HIP): no 32-lane RDNA device found among %d HIP device(s).", count);
    return -1;
}

CUresult cuCtxGetCurrent_(CUcontext* ctx)
{
    if (!ensureInit())
        return CUDA_ERROR_NOT_INITIALIZED;
    hipCtx_t cur = nullptr;
    hipError_t r = hipCtxGetCurrentStrict(&cur);
    if (ctx)
        *ctx = reinterpret_cast<CUcontext>(cur);
    return r;
}

CUresult cuCtxSetCurrent_(CUcontext ctx)
{
    if (!ensureInit())
        return CUDA_ERROR_NOT_INITIALIZED;
    return pxhip::driverCall([&]() { return hipCtxSetCurrent(reinterpret_cast<hipCtx_t>(ctx)); });
}

CUresult cuDeviceGetCount_(int* count)
{
    if (!ensureInit())
        return CUDA_ERROR_NOT_INITIALIZED;
    return pxhip::driverCall([&]() { return hipGetDeviceCount(count); });
}

CUresult cuThreadExchangeStreamCaptureMode_(CUstreamCaptureMode* mode)
{
    if (!ensureInit())
        return CUDA_ERROR_NOT_INITIALIZED;
    return pxhip::driverCall([&]() { return hipThreadExchangeStreamCaptureMode(mode); });
}

bool setDevice(int ordinal)
{
    if (!ensureInit())
        return false;

    static std::mutex s_retainMutex;
    static std::unordered_map<int, hipCtx_t> s_retainedCtx;

    hipCtx_t ctx = nullptr;
    hipDevice_t dev = 0;
    bool freshRetain = false;

    {
        std::lock_guard<std::mutex> lock(s_retainMutex);
        auto it = s_retainedCtx.find(ordinal);
        if (it != s_retainedCtx.end())
        {
            ctx = it->second;
        }
        else
        {
            if (hipDeviceGet(&dev, ordinal) != hipSuccess)
                return false;
            if (hipDevicePrimaryCtxRetain(&ctx, dev) == hipSuccess && ctx)
            {
                s_retainedCtx[ordinal] = ctx;
                freshRetain = true;
                CARB_LOG_INFO("PhysXFoundation (HIP): Retained primary HIP context %p for device ordinal %d.",
                              static_cast<void*>(ctx), ordinal);
            }
        }
    }

    if (!ctx)
        return false;

    hipError_t setRes = hipCtxSetCurrent(ctx);
    if (setRes != hipSuccess)
    {
        CARB_LOG_ERROR("PhysXFoundation (HIP): hipCtxSetCurrent(%p) failed for ordinal %d (%d).",
                       static_cast<void*>(ctx), ordinal, static_cast<int>(setRes));
        if (freshRetain)
        {
            std::lock_guard<std::mutex> lock(s_retainMutex);
            s_retainedCtx.erase(ordinal);
            const hipError_t relRes = hipDevicePrimaryCtxRelease(dev);
            (void)relRes;
        }
        return false;
    }

    return true;
}

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

} // namespace cudaShim
} // namespace physx
} // namespace omni
