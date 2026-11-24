#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "common.cuh"

namespace {

__global__ void fastfood_reduce_kernel(
    const float* __restrict__ X,
    const float* __restrict__ r,
    const uint8_t* __restrict__ B_params,
    const int* __restrict__ Pi_params,
    const float* __restrict__ G_params,
    const float* __restrict__ S_params,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int rows,
    int d,
    int n,
    int rows_per_tile,
    float projection_scale,
    float output_scale) {
    extern __shared__ float shared[];
    float* x = shared;
    float* work = shared + rows_per_tile * n;
    float* permuted = work + n;
    const int block = blockIdx.y;
    const int first_row = blockIdx.x * rows_per_tile;
    const bool tiled = rows_per_tile > 1;

    for (int local_row = 0; local_row < rows_per_tile; ++local_row) {
        const int row = first_row + local_row;
        if (row < rows) {
            load_padded_row(X + static_cast<int64_t>(row) * d, x + local_row * n, d, n);
        }
    }
    if (tiled) {
        __syncthreads();
    }

    for (int local_row = 0; local_row < rows_per_tile; ++local_row) {
        const int row = first_row + local_row;
        if (row >= rows) {
            continue;
        }
        fastfood_block(
            x + local_row * n, work, permuted, B_params, Pi_params, G_params, block, n);
        const float weight = r[row] * output_scale;
        const int parameter_offset = block * n;
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const int parameter_index = parameter_offset + index;
            const float projection = projection_scale * S_params[parameter_index] * permuted[index];
            const float contribution = weight * cosf(projection + bias[parameter_index]);
            if (tiled) {
                if (local_row == 0) {
                    x[index] = contribution;
                } else {
                    x[index] += contribution;
                }
            } else {
                atomicAdd(output + parameter_index, contribution);
            }
        }
    }

    if (tiled) {
        __syncthreads();
        const int parameter_offset = block * n;
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            atomicAdd(output + parameter_offset + index, x[index]);
        }
    }
}

__global__ void fastfood_reduce_single_kernel(
    const float* __restrict__ X,
    const float* __restrict__ r,
    const uint8_t* __restrict__ B_params,
    const int* __restrict__ Pi_params,
    const float* __restrict__ G_params,
    const float* __restrict__ S_params,
    const float* __restrict__ bias,
    float* __restrict__ output,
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
    const float weight = r[row] * output_scale;
    const int parameter_offset = block * n;
    for (int index = threadIdx.x; index < n; index += blockDim.x) {
        const int parameter_index = parameter_offset + index;
        const float projection = projection_scale * S_params[parameter_index] * permuted[index];
        const float contribution = weight * cosf(projection + bias[parameter_index]);
        atomicAdd(output + parameter_index, contribution);
    }
}

}  // namespace

torch::Tensor reduce_cuda(
    torch::Tensor X,
    torch::Tensor r,
    torch::Tensor B_params,
    torch::Tensor Pi_params,
    torch::Tensor G_params,
    torch::Tensor S_params,
    torch::Tensor bias,
    int64_t d,
    int64_t D,
    double sigma,
    int64_t rows_per_tile_override,
    int64_t threads_override) {
    TORCH_CHECK(X.is_cuda() && r.is_cuda(), "fastfood_reduce requires CUDA tensors")
    TORCH_CHECK(X.scalar_type() == at::kFloat && r.scalar_type() == at::kFloat,
                "fastfood_reduce requires FP32 X and r")
    TORCH_CHECK(X.dim() == 2 && X.size(1) == d, "X must have shape [B, d]")
    TORCH_CHECK(r.dim() == 1 && r.size(0) == X.size(0), "r must have shape [B]")
    TORCH_CHECK(B_params.is_cuda() && Pi_params.is_cuda() && G_params.is_cuda() && S_params.is_cuda() && bias.is_cuda(),
                "all parameters must be CUDA tensors")
    TORCH_CHECK(r.device() == X.device() && B_params.device() == X.device() && Pi_params.device() == X.device() &&
                G_params.device() == X.device() && S_params.device() == X.device() && bias.device() == X.device(),
                "X, r, and parameters must be on the same CUDA device")
    TORCH_CHECK(B_params.scalar_type() == at::kByte && Pi_params.scalar_type() == at::kInt,
                "B_params must be uint8 and Pi_params must be int32")
    TORCH_CHECK(G_params.scalar_type() == at::kFloat && S_params.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "G_params, S_params, and bias must be FP32")
    const int n = B_params.size(1);
    const int k = B_params.size(0);
    TORCH_CHECK(n >= 32 && n <= 8192 && (n & (n - 1)) == 0,
                "fastfood_reduce requires N to be a power of two in [32, 8192]")
    TORCH_CHECK(D == static_cast<int64_t>(k) * n && bias.numel() == D, "D must equal K*N")
    TORCH_CHECK(Pi_params.sizes() == B_params.sizes() && G_params.sizes() == B_params.sizes() && S_params.sizes() == B_params.sizes(),
                "B, Pi, G, and S parameters must have matching shapes")

    const c10::cuda::OptionalCUDAGuard guard(X.device());
    auto input = X.contiguous();
    auto weights = r.contiguous();
    auto b = B_params.contiguous();
    auto pi = Pi_params.contiguous();
    auto g = G_params.contiguous();
    auto s = S_params.contiguous();
    auto feature_bias = bias.contiguous();
    auto output = at::zeros({D}, input.options());
    const int rows = X.size(0);
    if (rows == 0) {
        return output;
    }

    TORCH_CHECK(rows_per_tile_override >= 0 && rows_per_tile_override <= 4,
                "rows_per_tile must be 0 (auto), 1, 2, or 4")
    TORCH_CHECK(rows_per_tile_override != 3, "rows_per_tile must be 0 (auto), 1, 2, or 4")
    TORCH_CHECK(threads_override == 0 ||
                (threads_override >= 32 && threads_override <= 1024 && threads_override % 32 == 0),
                "threads must be zero or a multiple of 32 in [32, 1024]")
    const int rows_per_tile = rows_per_tile_override == 0
        ? 1
        : static_cast<int>(rows_per_tile_override);
    const int row_tiles = (rows + rows_per_tile - 1) / rows_per_tile;
    const int default_threads = n >= 4096 ? (rows_per_tile == 1 ? 512 : 1024) : fwht_threads(n);
    const int threads = threads_override == 0 ? default_threads : threads_override;
    const int shared_arrays = rows_per_tile == 1 ? 2 : rows_per_tile + 2;
    const int shared_bytes = shared_arrays * n * sizeof(float);
    TORCH_CHECK(shared_bytes <= 100 * 1024,
                "rows_per_tile exceeds the sm_86/sm_89 shared-memory limit")
    const float projection_scale = static_cast<float>(1.0 / (sigma * sqrt(static_cast<double>(n))));
    const float output_scale = static_cast<float>(sqrt(2.0 / static_cast<double>(D)));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(row_tiles, k);
    if (rows_per_tile == 1) {
        if (shared_bytes > 48 * 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fastfood_reduce_single_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                shared_bytes));
        }
        fastfood_reduce_single_kernel<<<grid, threads, shared_bytes, stream>>>(
            input.data_ptr<float>(), weights.data_ptr<float>(), b.data_ptr<uint8_t>(),
            pi.data_ptr<int>(), g.data_ptr<float>(), s.data_ptr<float>(),
            feature_bias.data_ptr<float>(), output.data_ptr<float>(), d, n,
            projection_scale, output_scale);
    } else {
        if (shared_bytes > 48 * 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fastfood_reduce_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                shared_bytes));
        }
        fastfood_reduce_kernel<<<grid, threads, shared_bytes, stream>>>(
            input.data_ptr<float>(), weights.data_ptr<float>(), b.data_ptr<uint8_t>(),
            pi.data_ptr<int>(), g.data_ptr<float>(), s.data_ptr<float>(),
            feature_bias.data_ptr<float>(), output.data_ptr<float>(), rows, d, n,
            rows_per_tile, projection_scale, output_scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
