import math

import pytest
import torch

from fastfood import (
    fastfood_apply,
    fastfood_reduce,
    make_rbf_fastfood_params,
)
from fastfood.reference import (
    dense_fastfood_matrix,
    reference_fastfood_apply,
    reference_fastfood_reduce,
)


def dense_phi(x: torch.Tensor, params) -> torch.Tensor:
    return math.sqrt(2.0 / params.D) * torch.cos(
        x @ dense_fastfood_matrix(params).T + params.bias
    )


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


@pytest.mark.parametrize("batch", [1, 7, 64, 256])
def test_reference_reduce_matches_dense(batch: int) -> None:
    params = make_rbf_fastfood_params(d=29, D=128, gamma=0.2, seed=31, device="cpu")
    generator = torch.Generator().manual_seed(batch)
    x = torch.randn(batch, params.d, generator=generator)
    r = torch.randn(batch, generator=generator)
    actual = reference_fastfood_reduce(x, r, params)
    expected = dense_phi(x, params).T @ r
    assert relative_error(actual, expected) < 1e-5


@pytest.mark.parametrize("batch", [1, 7, 64, 256])
def test_reference_apply_matches_dense(batch: int) -> None:
    params = make_rbf_fastfood_params(d=29, D=128, gamma=0.2, seed=37, device="cpu")
    generator = torch.Generator().manual_seed(batch + 1)
    x = torch.randn(batch, params.d, generator=generator)
    g = torch.randn(params.D, generator=generator)
    actual = reference_fastfood_apply(x, g, params)
    expected = dense_phi(x, params) @ g
    assert relative_error(actual, expected) < 1e-5


@pytest.mark.parametrize("batch", [1, 7, 64, 256])
def test_cuda_reduce_matches_dense(batch: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    params = make_rbf_fastfood_params(d=29, D=128, gamma=0.2, seed=31, device="cuda")
    generator = torch.Generator().manual_seed(batch + 2)
    x = torch.randn(batch, params.d, generator=generator)
    r = torch.randn(batch, generator=generator)
    actual = fastfood_reduce(x.cuda(), r.cuda(), params)
    expected = dense_phi(x, params.to("cpu")).T @ r
    assert relative_error(actual.cpu(), expected) < 1e-3


@pytest.mark.parametrize("batch", [1, 7, 64, 256])
def test_cuda_apply_matches_dense(batch: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    params = make_rbf_fastfood_params(d=29, D=128, gamma=0.2, seed=37, device="cuda")
    generator = torch.Generator().manual_seed(batch + 3)
    x = torch.randn(batch, params.d, generator=generator)
    g = torch.randn(params.D, generator=generator)
    actual = fastfood_apply(x.cuda(), g.cuda(), params)
    expected = dense_phi(x, params.to("cpu")) @ g
    assert relative_error(actual.cpu(), expected) < 1e-3


@pytest.mark.parametrize("rows_per_tile", [1, 2, 4])
def test_cuda_reduce_row_tile_configs(rows_per_tile: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    params = make_rbf_fastfood_params(d=29, D=128, gamma=0.2, seed=43, device="cuda")
    generator = torch.Generator().manual_seed(47)
    x = torch.randn(7, params.d, generator=generator)
    r = torch.randn(7, generator=generator)
    actual = fastfood_reduce(x.cuda(), r.cuda(), params, rows_per_tile=rows_per_tile)
    expected = dense_phi(x, params.to("cpu")).T @ r
    assert relative_error(actual.cpu(), expected) < 1e-3


def test_target_reduce_row_tiles_match_single_row() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    params = make_rbf_fastfood_params(d=4000, D=65536, gamma=0.01, seed=45, device="cuda")
    generator = torch.Generator().manual_seed(47)
    x = torch.randn(7, params.d, generator=generator, dtype=torch.float32).cuda()
    r = torch.randn(7, generator=generator, dtype=torch.float32).cuda()
    expected = fastfood_reduce(x, r, params, rows_per_tile=1)
    for rows_per_tile in (2, 4):
        actual = fastfood_reduce(x, r, params, rows_per_tile=rows_per_tile)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_cuda_apply_block_major_matches_dense() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    params = make_rbf_fastfood_params(d=29, D=128, gamma=0.2, seed=47, device="cuda")
    generator = torch.Generator().manual_seed(53)
    x = torch.randn(7, params.d, generator=generator)
    g = torch.randn(params.D, generator=generator)
    actual = fastfood_apply(x.cuda(), g.cuda(), params, block_major=True)
    expected = dense_phi(x, params.to("cpu")) @ g
    assert relative_error(actual.cpu(), expected) < 1e-3
