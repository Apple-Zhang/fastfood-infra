#pragma once

#include <cuda_runtime.h>

inline __device__ float4 fwht_first_two_stages(float4 value) {
    const float even_sum = value.x + value.z;
    const float even_difference = value.x - value.z;
    const float odd_sum = value.y + value.w;
    const float odd_difference = value.y - value.w;
    return make_float4(
        even_sum + odd_sum,
        even_sum - odd_sum,
        even_difference + odd_difference,
        even_difference - odd_difference);
}

inline __device__ void fwht_shared(float* values, int n) {
    float4* values4 = reinterpret_cast<float4*>(values);
    for (int index = threadIdx.x; index < n / 4; index += blockDim.x) {
        values4[index] = fwht_first_two_stages(values4[index]);
    }
    __syncthreads();

    for (int stride = 4; stride < n; stride <<= 1) {
        const int low_mask = stride / 4 - 1;
        for (int unit = threadIdx.x; unit < n / 8; unit += blockDim.x) {
            const int index = ((unit & ~low_mask) << 3) + ((unit & low_mask) << 2);
            float4 a = *reinterpret_cast<float4*>(values + index);
            float4 b = *reinterpret_cast<float4*>(values + index + stride);
            *reinterpret_cast<float4*>(values + index) = make_float4(
                a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            *reinterpret_cast<float4*>(values + index + stride) = make_float4(
                a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
        }
        __syncthreads();
    }
}

inline __device__ float block_reduce_sum(float value, float* scratch) {
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();
    if (warp == 0) {
        const int warp_count = (blockDim.x + 31) >> 5;
        value = lane < warp_count ? scratch[lane] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }
        if (lane == 0) {
            scratch[0] = value;
        }
    }
    __syncthreads();
    return scratch[0];
}

inline __device__ void load_padded_row(
    const float* __restrict__ input,
    float* __restrict__ output,
    int d,
    int n) {
    if ((d & 3) == 0 && (reinterpret_cast<uintptr_t>(input) & 15) == 0) {
        const float4* input4 = reinterpret_cast<const float4*>(input);
        float4* output4 = reinterpret_cast<float4*>(output);
        const int input_vectors = d / 4;
        for (int index = threadIdx.x; index < n / 4; index += blockDim.x) {
            output4[index] = index < input_vectors ? input4[index] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    } else {
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            output[index] = index < d ? input[index] : 0.f;
        }
    }
    __syncthreads();
}

inline __device__ void fastfood_single_block(
    const float* __restrict__ input,
    float* __restrict__ work,
    float* __restrict__ permuted,
    const uint8_t* __restrict__ B_params,
    const int* __restrict__ Pi_params,
    const float* __restrict__ G_params,
    int block,
    int d,
    int n) {
    const int offset = block * n;
    if ((d & 3) == 0 && (reinterpret_cast<uintptr_t>(input) & 15) == 0) {
        const float4* input4 = reinterpret_cast<const float4*>(input);
        const uchar4* signs4 = reinterpret_cast<const uchar4*>(B_params + offset);
        float4* work4 = reinterpret_cast<float4*>(work);
        const int input_vectors = d / 4;
        for (int index = threadIdx.x; index < n / 4; index += blockDim.x) {
            const float4 value = index < input_vectors
                ? input4[index]
                : make_float4(0.f, 0.f, 0.f, 0.f);
            const uchar4 signs = signs4[index];
            work4[index] = make_float4(
                signs.x ? value.x : -value.x,
                signs.y ? value.y : -value.y,
                signs.z ? value.z : -value.z,
                signs.w ? value.w : -value.w);
        }
    } else {
        for (int index = threadIdx.x; index < n; index += blockDim.x) {
            const float value = index < d ? input[index] : 0.f;
            work[index] = B_params[offset + index] ? value : -value;
        }
    }
    __syncthreads();
    fwht_shared(work, n);
    for (int index = threadIdx.x; index < n; index += blockDim.x) {
        const int source = Pi_params[offset + index];
        permuted[index] = work[source] * G_params[offset + index];
    }
    __syncthreads();
    fwht_shared(permuted, n);
}

inline __device__ void fastfood_block(
    const float* __restrict__ x,
    float* __restrict__ work,
    float* __restrict__ permuted,
    const uint8_t* __restrict__ B_params,
    const int* __restrict__ Pi_params,
    const float* __restrict__ G_params,
    int block,
    int n) {
    const int offset = block * n;
    for (int index = threadIdx.x; index < n; index += blockDim.x) {
        const float value = x[index];
        work[index] = B_params[offset + index] ? value : -value;
    }
    __syncthreads();
    fwht_shared(work, n);
    for (int index = threadIdx.x; index < n; index += blockDim.x) {
        const int source = Pi_params[offset + index];
        permuted[index] = work[source] * G_params[offset + index];
    }
    __syncthreads();
    fwht_shared(permuted, n);
}

inline int fwht_threads(int n) {
    return n < 64 ? 32 : (n >= 4096 ? 512 : 256);
}
