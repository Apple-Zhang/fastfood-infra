import math

import pytest
import torch

from fastfood import fastfood_transform, make_rbf_fastfood_params
from fastfood.reference import dense_fastfood_matrix, reference_fastfood_transform


def relative_frobenius(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


def test_reference_transform_matches_dense_matrix() -> None:
    params = make_rbf_fastfood_params(d=29, D=128, gamma=0.2, seed=23, device="cpu")
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(8, params.d, generator=generator)
    v = dense_fastfood_matrix(params)
    expected = math.sqrt(2.0 / params.D) * torch.cos(x @ v.T + params.bias)
    actual = reference_fastfood_transform(x, params)
    assert relative_frobenius(actual, expected) < 1e-5


@pytest.mark.parametrize("d,D", [(29, 128), (100, 512), (256, 512)])
@pytest.mark.parametrize("block_major", [False, True])
def test_cuda_transform_matches_dense_matrix(d: int, D: int, block_major: bool) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    params = make_rbf_fastfood_params(d=d, D=D, gamma=0.2, seed=23, device="cuda")
    generator = torch.Generator().manual_seed(13)
    x = torch.randn(8, d, generator=generator)
    v = dense_fastfood_matrix(params.to("cpu"))
    expected = math.sqrt(2.0 / D) * torch.cos(x @ v.T + params.bias.cpu())
    actual = fastfood_transform(x.cuda(), params, block_major=block_major)
    assert relative_frobenius(actual.cpu(), expected) < 1e-3


@pytest.mark.parametrize("d", [4000, 4096])
def test_target_block_major_matches_register_x_exactly(d: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    params = make_rbf_fastfood_params(d=d, D=65536, gamma=0.01, seed=29, device="cuda")
    generator = torch.Generator().manual_seed(31)
    x = torch.randn(3, d, generator=generator, dtype=torch.float32).cuda()
    block_major = fastfood_transform(x, params, block_major=True)
    register_x = fastfood_transform(x, params, block_major=False)
    torch.testing.assert_close(block_major, register_x, rtol=0.0, atol=0.0)
