import pytest
import torch

from fastfood import fastfood_fwht
from fastfood.reference import reference_fwht


def naive_hadamard(n: int) -> torch.Tensor:
    if n < 1 or n & (n - 1):
        raise ValueError("n must be a power of two")
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
    return h


def test_reference_fwht_matches_independent_hadamard_matrix() -> None:
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(3, 32, generator=generator, dtype=torch.float64)
    expected = x @ naive_hadamard(32).T
    torch.testing.assert_close(reference_fwht(x), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", [32, 256, 1024, 4096])
def test_reference_fwht_involution(n: int) -> None:
    generator = torch.Generator().manual_seed(100 + n)
    x = torch.randn(3, n, generator=generator, dtype=torch.float32)
    reconstructed = reference_fwht(reference_fwht(x)) / n
    error = (reconstructed - x).abs().max().item()
    assert error < 1e-4


@pytest.mark.parametrize("n", [32, 256, 1024, 4096, 32768])
def test_cuda_fwht_matches_reference_and_involution(n: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    generator = torch.Generator().manual_seed(200 + n)
    x = torch.randn(3, n, generator=generator, dtype=torch.float32)
    x_cuda = x.cuda()
    actual = fastfood_fwht(x_cuda)
    expected = reference_fwht(x)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-4)
    reconstructed = fastfood_fwht(actual) / n
    error = (reconstructed - x_cuda).abs().max().item()
    assert error < 1e-4
