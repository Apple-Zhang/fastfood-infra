#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "common.cuh"

namespace {

__global__ void fwht_local_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n,
    int local_n) {
    extern __shared__ float values[];
    const int row = blockIdx.x;
    const int chunk = blockIdx.y;
    const int64_t offset = static_cast<int64_t>(row) * n + chunk * local_n;
    float4* values4 = reinterpret_cast<float4*>(values);
    const bool aligned_input = (reinterpret_cast<uintptr_t>(input + offset) & 15) == 0;
    if (local_n == 4096 && aligned_input) {
        const float4* input4 = reinterpret_cast<const float4*>(input + offset);
        for (int index = threadIdx.x; index < local_n / 4; index += blockDim.x) {
            values4[index] = fwht_first_two_stages(input4[index]);
        }
        __syncthreads();
        fwht_shared_radix4_n4096(values);
    } else {
        if (aligned_input) {
            const float4* input4 = reinterpret_cast<const float4*>(input + offset);
            for (int index = threadIdx.x; index < local_n / 4; index += blockDim.x) {
                values4[index] = input4[index];
            }
        } else {
            for (int index = threadIdx.x; index < local_n; index += blockDim.x) {
                values[index] = input[offset + index];
            }
        }
        __syncthreads();
        fwht_shared(values, local_n);
    }

    float4* output4 = reinterpret_cast<float4*>(output + offset);
    for (int index = threadIdx.x; index < local_n / 4; index += blockDim.x) {
        output4[index] = values4[index];
    }
}

__global__ void fwht_combine_halves_kernel(float* __restrict__ values, int n) {
    const int half = n / 2;
    float* row = values + static_cast<int64_t>(blockIdx.x) * n;
    for (int index = threadIdx.x; index < half; index += blockDim.x) {
        const float a = row[index];
        const float b = row[index + half];
        row[index] = a + b;
        row[index + half] = a - b;
    }
}

}  // namespace

torch::Tensor fwht_cuda(torch::Tensor X) {
    TORCH_CHECK(X.is_cuda(), "fastfood_fwht requires a CUDA tensor")
    TORCH_CHECK(X.scalar_type() == at::kFloat, "fastfood_fwht requires FP32 input")
    TORCH_CHECK(X.dim() == 2, "fastfood_fwht expects [B, N]")
    const int n = X.size(1);
    TORCH_CHECK(n >= 32 && n <= 32768 && (n & (n - 1)) == 0,
                "N must be a power of two in [32, 32768]")

    const c10::cuda::OptionalCUDAGuard guard(X.device());
    auto input = X.contiguous();
    auto output = at::empty_like(input);
    const int rows = X.size(0);
    if (rows == 0) {
        return output;
    }

    const int local_n = n < 16384 ? n : 16384;
    const int chunks = n / local_n;
    const int threads = fwht_threads(local_n);
    const int shared_bytes = local_n * sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (shared_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fwht_local_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shared_bytes));
    }
    dim3 grid(rows, chunks);
    fwht_local_kernel<<<grid, threads, shared_bytes, stream>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), n, local_n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (chunks == 2) {
        fwht_combine_halves_kernel<<<rows, threads, 0, stream>>>(output.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
