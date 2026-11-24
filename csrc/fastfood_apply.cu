#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "common.cuh"

namespace {

__global__ void fastfood_apply_kernel(
    const float* __restrict__ X,
    const float* __restrict__ g_vector,
    const uint8_t* __restrict__ B_params,
    const int* __restrict__ Pi_params,
    const float* __restrict__ G_params,
    const float* __restrict__ S_params,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int d,
    int n,
    int k,
    int rows,
    float projection_scale,
    float output_scale) {
    extern __shared__ float shared[];
    float* x = shared;
    float* work = shared + n;
    float* permuted = shared + 2 * n;
    const int row = blockIdx.x;
    load_padded_row(X + static_cast<int64_t>(row) * d, x, d, n);
    float sum = 0.f;

    const int block_begin = gridDim.y > 1 ? blockIdx.y : 0;
    const int block_end = gridDim.y > 1 ? block_begin + 1 : k;
    for (int block = block_begin; block < block_end; ++block) {
        fastfood_block(x, work, permuted, B_params, Pi_params, G_params, block, n);
        const int parameter_offset = block * n;
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const int parameter_index = parameter_offset + index;
            const float projection = projection_scale * S_params[parameter_index] * permuted[index];
            const float feature = output_scale * cosf(projection + bias[parameter_index]);
            sum += feature * g_vector[parameter_index];
        }
    }

    const float total = block_reduce_sum(sum, x);
    if (threadIdx.x == 0) {
        output[gridDim.y > 1 ? block_begin * rows + row : row] = total;
    }
}

__global__ void fastfood_apply_single_kernel(
    const float* __restrict__ X,
    const float* __restrict__ g_vector,
    const uint8_t* __restrict__ B_params,
    const int* __restrict__ Pi_params,
    const float* __restrict__ G_params,
    const float* __restrict__ S_params,
    const float* __restrict__ bias,
    float* __restrict__ partial,
    int rows,
    int d,
    int n,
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
    float sum = 0.f;
    const int parameter_offset = block * n;
    for (int index = threadIdx.x; index < n; index += blockDim.x) {
        const int parameter_index = parameter_offset + index;
        const float projection = projection_scale * S_params[parameter_index] * permuted[index];
        const float feature = output_scale * cosf(projection + bias[parameter_index]);
        sum += feature * g_vector[parameter_index];
    }
    const float total = block_reduce_sum(sum, work);
    if (threadIdx.x == 0) {
        partial[block * rows + row] = total;
    }
}

__global__ void fastfood_apply_register_x_kernel(
    const float* __restrict__ X,
    const float* __restrict__ g_vector,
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
    float sum = 0.f;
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
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const int parameter_index = parameter_offset + index;
            const float projection = projection_scale * S_params[parameter_index] * permuted[index];
            const float feature = output_scale * cosf(projection + bias[parameter_index]);
            sum += feature * g_vector[parameter_index];
        }
    }
    const float total = block_reduce_sum(sum, work);
    if (threadIdx.x == 0) {
        output[row] = total;
    }
}

__global__ void fastfood_apply_finish_kernel(
    const float* __restrict__ partial,
    float* __restrict__ output,
    int rows,
    int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    float sum = 0.f;
    for (int block = 0; block < k; ++block) {
        sum += partial[block * rows + row];
    }
    output[row] = sum;
}

}  // namespace

torch::Tensor apply_cuda(
    torch::Tensor X,
    torch::Tensor g_vector,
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
    TORCH_CHECK(X.is_cuda() && g_vector.is_cuda(), "fastfood_apply requires CUDA tensors")
    TORCH_CHECK(X.scalar_type() == at::kFloat && g_vector.scalar_type() == at::kFloat,
                "fastfood_apply requires FP32 X and g")
    TORCH_CHECK(X.dim() == 2 && X.size(1) == d, "X must have shape [B, d]")
    TORCH_CHECK(g_vector.dim() == 1 && g_vector.size(0) == D, "g must have shape [D]")
    TORCH_CHECK(B_params.is_cuda() && Pi_params.is_cuda() && G_params.is_cuda() && S_params.is_cuda() && bias.is_cuda(),
                "all parameters must be CUDA tensors")
    TORCH_CHECK(g_vector.device() == X.device() && B_params.device() == X.device() && Pi_params.device() == X.device() &&
                G_params.device() == X.device() && S_params.device() == X.device() && bias.device() == X.device(),
                "X, g, and parameters must be on the same CUDA device")
    TORCH_CHECK(B_params.scalar_type() == at::kByte && Pi_params.scalar_type() == at::kInt,
                "B_params must be uint8 and Pi_params must be int32")
    TORCH_CHECK(G_params.scalar_type() == at::kFloat && S_params.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "G_params, S_params, and bias must be FP32")
    const int n = B_params.size(1);
    const int k = B_params.size(0);
    TORCH_CHECK(n >= 32 && n <= 8192 && (n & (n - 1)) == 0,
                "fastfood_apply requires N to be a power of two in [32, 8192]")
    TORCH_CHECK(D == static_cast<int64_t>(k) * n && bias.numel() == D, "D must equal K*N")
    TORCH_CHECK(Pi_params.sizes() == B_params.sizes() && G_params.sizes() == B_params.sizes() && S_params.sizes() == B_params.sizes(),
                "B, Pi, G, and S parameters must have matching shapes")

    const c10::cuda::OptionalCUDAGuard guard(X.device());
    auto input = X.contiguous();
    auto vector = g_vector.contiguous();
    auto b = B_params.contiguous();
    auto pi = Pi_params.contiguous();
    auto g = G_params.contiguous();
    auto s = S_params.contiguous();
    auto feature_bias = bias.contiguous();
    const int rows = X.size(0);
    auto output = at::empty({rows}, input.options());
    auto partial = block_major ? at::empty({k, rows}, input.options()) : output;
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
                fastfood_apply_single_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                shared_bytes));
        }
        dim3 grid(rows, k);
        fastfood_apply_single_kernel<<<grid, threads, shared_bytes, stream>>>(
            input.data_ptr<float>(), vector.data_ptr<float>(), b.data_ptr<uint8_t>(),
            pi.data_ptr<int>(), g.data_ptr<float>(), s.data_ptr<float>(),
            feature_bias.data_ptr<float>(), partial.data_ptr<float>(), rows, d, n,
            projection_scale, output_scale);
    } else if (register_x) {
        fastfood_apply_register_x_kernel<<<rows, threads, shared_bytes, stream>>>(
            input.data_ptr<float>(), vector.data_ptr<float>(), b.data_ptr<uint8_t>(),
            pi.data_ptr<int>(), g.data_ptr<float>(), s.data_ptr<float>(),
            feature_bias.data_ptr<float>(), output.data_ptr<float>(), d, k,
            projection_scale, output_scale);
    } else {
        if (shared_bytes > 48 * 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fastfood_apply_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                shared_bytes));
        }
        fastfood_apply_kernel<<<rows, threads, shared_bytes, stream>>>(
            input.data_ptr<float>(), vector.data_ptr<float>(), b.data_ptr<uint8_t>(),
            pi.data_ptr<int>(), g.data_ptr<float>(), s.data_ptr<float>(),
            feature_bias.data_ptr<float>(), partial.data_ptr<float>(), d, n, k, rows,
            projection_scale, output_scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (block_major) {
        const int finish_threads = 256;
        const int finish_blocks = (rows + finish_threads - 1) / finish_threads;
        fastfood_apply_finish_kernel<<<finish_blocks, finish_threads, 0, stream>>>(
            partial.data_ptr<float>(), output.data_ptr<float>(), rows, k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
