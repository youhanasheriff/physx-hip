// SPDX-FileCopyrightText: Copyright (c) 2020-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tensors/gpu/CudaCommon.h"

// Modified for the HIP port: host GCC TUs do not invoke Thrust algorithms and cannot
// parse ROCm's rocPRIM headers under GCC 15; provide the ABI-identical SingleAllocPolicy
// layout on host GCC while Clang HIP compiles the full Thrust policy in CudaKernels.cu.
#if defined(PX_GPU_BACKEND_HIP) && !defined(__HIPCC__)
#include <cstddef>
namespace omni
{
namespace physx
{
namespace tensors
{
struct SingleAllocPolicy
{
    std::ptrdiff_t mBufferSize = 0;
    void* mBuffer = nullptr;
};
} // namespace tensors
} // namespace physx
} // namespace omni
#else
#include <thrust/device_free.h>
#include <thrust/device_malloc.h>
#include <thrust/execution_policy.h>

namespace omni
{
namespace physx
{
namespace tensors
{

struct SingleAllocPolicy : thrust::device_execution_policy<SingleAllocPolicy>
{
    std::ptrdiff_t mBufferSize = 0;
    void* mBuffer = nullptr;
};

template <typename T>
thrust::pair<thrust::device_ptr<T>, std::ptrdiff_t> get_temporary_buffer(SingleAllocPolicy& p, std::ptrdiff_t n)
{
    if (n > p.mBufferSize)
    {
        if (p.mBuffer)
        {
            CHECK_CUDA(cudaFree(p.mBuffer));
        }
        if (CHECK_CUDA(cudaMalloc(&p.mBuffer, n * sizeof(T))))
        {
            p.mBufferSize = n;
        }
    }
    else
    {
    }

    return thrust::make_pair(thrust::device_pointer_cast((T*)p.mBuffer), n);

    // ask device_malloc for storage
    // thrust::pointer<T, SingleAllocPolicy> result(thrust::device_malloc<T>(n).get());
    // return thrust::make_pair(result,n);
}

template <typename Pointer>
void return_temporary_buffer(SingleAllocPolicy&, Pointer p)
{
    // thrust::device_free(thrust::device_pointer_cast(p.get()));
}

} // namespace tensors
} // namespace physx
} // namespace omni
#endif // PX_GPU_BACKEND_HIP && !__HIPCC__
