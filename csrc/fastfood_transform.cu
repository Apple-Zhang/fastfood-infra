#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "common.cuh"

namespace {

__global__ void fastfood_transform_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ B_params,
    const int* __restrict__ Pi_params,
    const float* __restrict__ G_params,
    const float* __restrict__ S_params,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int d,
    int n,
    int k,
    float projection_scale,
    float output_scale) {
    extern __shared__ float shared[];
    float* x = shared;
    float* work = shared + n;
    float* permuted = shared + 2 * n;
    const int row = blockIdx.x;
    const float* input_row = X + static_cast<int64_t>(row) * d;

    if ((d & 3) == 0 && (reinterpret_cast<uintptr_t>(input_row) & 15) == 0) {
        const float4* input4 = reinterpret_cast<const float4*>(input_row);
        float4* x4 = reinterpret_cast<float4*>(x);
        const int input_vectors = d / 4;
        for (int index = threadIdx.x; index < n / 4; index += blockDim.x) {
            x4[index] = index < input_vectors ? input4[index] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    } else {
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            x[index] = index < d ? input_row[index] : 0.f;
        }
    }
    __syncthreads();

    const int block_begin = gridDim.y > 1 ? blockIdx.y : 0;
    const int block_end = gridDim.y > 1 ? block_begin + 1 : k;
    for (int block = block_begin; block < block_end; ++block) {
        const int parameter_offset = block * n;
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const float value = x[index];
            work[index] = B_params[parameter_offset + index] ? value : -value;
        }
        __syncthreads();
        fwht_shared(work, n);

        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const int source = Pi_params[parameter_offset + index];
            permuted[index] = work[source] * G_params[parameter_offset + index];
        }
        __syncthreads();
        fwht_shared(permuted, n);

        const int64_t output_offset = static_cast<int64_t>(row) * k * n + parameter_offset;
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const int parameter_index = parameter_offset + index;
            const float projection = projection_scale * S_params[parameter_index] * permuted[index];
            output[output_offset + index] = output_scale * cosf(projection + bias[parameter_index]);
        }
    }
}

__global__ void fastfood_transform_single_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ B_params,
    const int* __restrict__ Pi_params,
    const float* __restrict__ G_params,
    const float* __restrict__ S_params,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int d,
    int n,
    int k,
    float projection_scale,
    float output_scale) {
    extern __shared__ float shared[];
    float* work = shared;
    float* permuted = shared + n;
    const int row = blockIdx.x;
    const int block = blockIdx.y;
    fastfood_single_block(
        X + static_cast<int64_t>(row) * d,
        work, permuted, B_params, Pi_params, G_params, block, d, n);
    const int parameter_offset = block * n;
    const int64_t output_offset = static_cast<int64_t>(row) * k * n + parameter_offset;
    if (gridDim.x >= 192) {
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const int parameter_index = parameter_offset + index;
            const float projection = projection_scale * S_params[parameter_index] * permuted[index];
            output[output_offset + index] = output_scale * cosf(projection + bias[parameter_index]);
        }
    } else {
        for (int index = threadIdx.x; index < n / 4; index += blockDim.x) {
            const int parameter_index = parameter_offset + 4 * index;
            const float4 value = reinterpret_cast<float4*>(permuted)[index];
            const float4 scale = *reinterpret_cast<const float4*>(S_params + parameter_index);
            const float4 offsets = *reinterpret_cast<const float4*>(bias + parameter_index);
            float4 result;
            result.x = output_scale * cosf(projection_scale * scale.x * value.x + offsets.x);
            result.y = output_scale * cosf(projection_scale * scale.y * value.y + offsets.y);
            result.z = output_scale * cosf(projection_scale * scale.z * value.z + offsets.z);
            result.w = output_scale * cosf(projection_scale * scale.w * value.w + offsets.w);
            *reinterpret_cast<float4*>(output + output_offset + 4 * index) = result;
        }
    }
}

__global__ void fastfood_transform_register_x_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ B_params,
    const int* __restrict__ Pi_params,
    const float* __restrict__ G_params,
    const float* __restrict__ S_params,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int d,
    int k,
    float projection_scale,
    float output_scale) {
    constexpr int n = 4096;
    extern __shared__ float shared[];
    float* work = shared;
    float* permuted = shared + n;
    const int row = blockIdx.x;
    const float* input_row = X + static_cast<int64_t>(row) * d;
    float x[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int index = threadIdx.x + q * 512;
        x[q] = index < d ? input_row[index] : 0.f;
    }

    for (int block = 0; block < k; ++block) {
        const int parameter_offset = block * n;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int index = threadIdx.x + q * 512;
            work[index] = B_params[parameter_offset + index] ? x[q] : -x[q];
        }
        __syncthreads();
        fwht_shared(work, n);
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const int source = Pi_params[parameter_offset + index];
            permuted[index] = work[source] * G_params[parameter_offset + index];
        }
        __syncthreads();
        fwht_shared(permuted, n);

        const int64_t output_offset = static_cast<int64_t>(row) * k * n + parameter_offset;
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const int parameter_index = parameter_offset + index;
            const float projection = projection_scale * S_params[parameter_index] * permuted[index];
            output[output_offset + index] = output_scale * cosf(projection + bias[parameter_index]);
        }
    }
}

}  // namespace

torch::Tensor transform_cuda(
    torch::Tensor X,
    torch::Tensor B_params,
    torch::Tensor Pi_params,
    torch::Tensor G_params,
    torch::Tensor S_params,
    torch::Tensor bias,
    int64_t d,
    int64_t D,
    double sigma,
    bool block_major,
    int64_t threads_override) {
    TORCH_CHECK(X.is_cuda(), "fastfood_transform requires CUDA tensors")
    TORCH_CHECK(X.scalar_type() == at::kFloat, "fastfood_transform requires FP32 X")
    TORCH_CHECK(X.dim() == 2 && X.size(1) == d, "X must have shape [B, d]")
    TORCH_CHECK(B_params.is_cuda() && Pi_params.is_cuda() && G_params.is_cuda() && S_params.is_cuda() && bias.is_cuda(),
                "all parameters must be CUDA tensors")
    TORCH_CHECK(B_params.device() == X.device() && Pi_params.device() == X.device() &&
                G_params.device() == X.device() && S_params.device() == X.device() && bias.device() == X.device(),
                "X and parameters must be on the same CUDA device")
    TORCH_CHECK(B_params.scalar_type() == at::kByte, "B_params must be uint8")
    TORCH_CHECK(Pi_params.scalar_type() == at::kInt, "Pi_params must be int32")
    TORCH_CHECK(G_params.scalar_type() == at::kFloat && S_params.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "G_params, S_params, and bias must be FP32")
    TORCH_CHECK(B_params.dim() == 2, "B_params must have shape [K, N]")
    const int n = B_params.size(1);
    const int k = B_params.size(0);
    TORCH_CHECK(n >= 32 && n <= 8192 && (n & (n - 1)) == 0,
                "fastfood_transform requires N to be a power of two in [32, 8192]")
    TORCH_CHECK(D == static_cast<int64_t>(k) * n && bias.numel() == D,
                "D must equal K*N and bias must have shape [D]")
    TORCH_CHECK(Pi_params.sizes() == B_params.sizes() && G_params.sizes() == B_params.sizes() && S_params.sizes() == B_params.sizes(),
                "B, Pi, G, and S parameters must all have shape [K, N]")
    TORCH_CHECK(sigma > 0, "sigma must be positive")

    const c10::cuda::OptionalCUDAGuard guard(X.device());
    auto input = X.contiguous();
    auto b = B_params.contiguous();
    auto pi = Pi_params.contiguous();
    auto g = G_params.contiguous();
    auto s = S_params.contiguous();
    auto feature_bias = bias.contiguous();
    auto output = at::empty({X.size(0), D}, input.options());
    const int rows = X.size(0);
    if (rows == 0) {
        return output;
    }

    TORCH_CHECK(threads_override == 0 ||
                (threads_override >= 32 && threads_override <= 1024 && threads_override % 32 == 0),
                "threads must be zero or a multiple of 32 in [32, 1024]")
    const int default_threads = n >= 4096 ? 512 : fwht_threads(n);
    const int threads = threads_override == 0 ? default_threads : threads_override;
    const bool register_x = !block_major && n == 4096 && threads == 512;
    const int shared_bytes = (block_major || register_x ? 2 : 3) * n * sizeof(float);
    const float projection_scale = static_cast<float>(1.0 / (sigma * sqrt(static_cast<double>(n))));
    const float output_scale = static_cast<float>(sqrt(2.0 / static_cast<double>(D)));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (block_major) {
        if (shared_bytes > 48 * 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fastfood_transform_single_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                shared_bytes));
        }
        dim3 grid(rows, k);
        fastfood_transform_single_kernel<<<grid, threads, shared_bytes, stream>>>(
            input.data_ptr<float>(), b.data_ptr<uint8_t>(), pi.data_ptr<int>(),
            g.data_ptr<float>(), s.data_ptr<float>(), feature_bias.data_ptr<float>(),
            output.data_ptr<float>(), d, n, k, projection_scale, output_scale);
    } else if (register_x) {
        fastfood_transform_register_x_kernel<<<rows, threads, shared_bytes, stream>>>(
            input.data_ptr<float>(), b.data_ptr<uint8_t>(), pi.data_ptr<int>(),
            g.data_ptr<float>(), s.data_ptr<float>(), feature_bias.data_ptr<float>(),
            output.data_ptr<float>(), d, k, projection_scale, output_scale);
    } else {
        if (shared_bytes > 48 * 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fastfood_transform_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                shared_bytes));
        }
        fastfood_transform_kernel<<<rows, threads, shared_bytes, stream>>>(
            input.data_ptr<float>(), b.data_ptr<uint8_t>(), pi.data_ptr<int>(),
            g.data_ptr<float>(), s.data_ptr<float>(), feature_bias.data_ptr<float>(),
            output.data_ptr<float>(), d, n, k, projection_scale, output_scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
