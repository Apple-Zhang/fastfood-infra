import pytest
import torch

from fastfood import (
    FastfoodParams,
    exact_rbf_matvec,
    fastfood_transform,
    make_rbf_fastfood_params,
)


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


def test_exact_rbf_matvec_matches_explicit_gram_with_tiling() -> None:
    generator = torch.Generator().manual_seed(41)
    x = torch.randn(7, 5, generator=generator)
    z = torch.randn(11, 5, generator=generator)
    r = torch.randn(11, generator=generator)
    gamma = 0.17
    distances = ((x[:, None, :] - z[None, :, :]) ** 2).sum(dim=-1)
    expected = torch.exp(-gamma * distances) @ r
    actual = exact_rbf_matvec(x, z, r, gamma, block_size=4)
    assert relative_error(actual, expected) < 1e-6


def prefix_params(params: FastfoodParams, k: int) -> FastfoodParams:
    return FastfoodParams(
        d=params.d,
        N=params.N,
        D=k * params.N,
        K=k,
        gamma=params.gamma,
        sigma=params.sigma,
        B_params=params.B_params[:k].contiguous(),
        Pi_params=params.Pi_params[:k].contiguous(),
        G_params=params.G_params[:k].contiguous(),
        S_params=params.S_params[:k].contiguous(),
        bias=params.bias[: k * params.N].contiguous(),
    )


def test_rbf_approximation_error_decreases_with_nested_d() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    gamma = 0.01
    full = make_rbf_fastfood_params(d=100, D=8192, gamma=gamma, seed=59, device="cuda")
    generator = torch.Generator().manual_seed(61)
    x = 0.5 * torch.randn(12, 100, generator=generator)
    z = 0.5 * torch.randn(14, 100, generator=generator)
    r = torch.randn(14, generator=generator)
    exact_gram = torch.exp(-gamma * ((x[:, None, :] - z[None, :, :]) ** 2).sum(dim=-1))
    exact_matvec = exact_gram @ r
    errors = []
    for d_features in (512, 2048, 8192):
        params = prefix_params(full, d_features // full.N)
        phi_x = fastfood_transform(x.cuda(), params)
        phi_z = fastfood_transform(z.cuda(), params)
        approximate_gram = (phi_x @ phi_z.T).cpu()
        approximate_matvec = (phi_x @ (phi_z.T @ r.cuda())).cpu()
        kernel_l1 = (
            (approximate_gram - exact_gram).abs().mean()
            / exact_gram.abs().mean().clamp_min(1e-12)
        ).item()
        gram_frobenius = relative_error(approximate_gram, exact_gram)
        matvec_l2 = relative_error(approximate_matvec, exact_matvec)
        errors.append((kernel_l1, gram_frobenius, matvec_l2))
        print(
            f"RBF D={d_features}: kernel_L1={kernel_l1:.6f}, "
            f"Gram_Fro={gram_frobenius:.6f}, matvec_L2={matvec_l2:.6f}"
        )
    assert errors[-1][0] < errors[0][0]
    assert errors[-1][1] < errors[0][1]
    assert errors[-1][2] < errors[0][2]
