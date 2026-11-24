#include <torch/extension.h>

torch::Tensor fwht_cuda(torch::Tensor X);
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
    int64_t threads_override);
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
    int64_t threads_override);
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
    int64_t threads_override);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwht", &fwht_cuda, "Batched unnormalized FWHT (CUDA, FP32)");
    m.def("transform", &transform_cuda, "Fused Fastfood transform (CUDA, FP32)");
    m.def("reduce", &reduce_cuda, "Fastfood Phi.T @ r without Phi (CUDA, FP32)");
    m.def("apply", &apply_cuda, "Fastfood Phi @ g without Phi (CUDA, FP32)");
}
