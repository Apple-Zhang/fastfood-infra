import gc

import pytest
import torch

from fastfood import (
    fastfood_apply,
    fastfood_fwht,
    fastfood_reduce,
    fastfood_transform,
    make_rbf_fastfood_params,
)
from fastfood.reference import reference_fastfood_transform, reference_fwht


def require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


@pytest.mark.parametrize("d", [100, 101])
def test_non_power_of_two_and_unaligned_d(d: int) -> None:
    require_cuda()
    params = make_rbf_fastfood_params(d=d, D=2 * params_N(d), gamma=0.1, seed=5, device="cuda")
    generator = torch.Generator().manual_seed(d)
    x = torch.randn(7, d, generator=generator)
    actual = fastfood_transform(x.cuda(), params)
    expected = reference_fastfood_transform(x, params.to("cpu"))
    assert relative_error(actual.cpu(), expected) < 1e-3


def params_N(d: int) -> int:
    return 1 << (d - 1).bit_length()


def test_misaligned_contiguous_input_uses_safe_loads() -> None:
    require_cuda()
    params = make_rbf_fastfood_params(d=32, D=64, gamma=0.1, seed=7, device="cuda")
    storage = torch.randn(3 * 32 + 1, device="cuda")
    x = storage[1:].view(3, 32)
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    expected = reference_fastfood_transform(x.cpu(), params.to("cpu"))
    assert relative_error(fastfood_transform(x, params).cpu(), expected) < 1e-3
    expected_fwht = reference_fwht(x.cpu())
    assert relative_error(fastfood_fwht(x).cpu(), expected_fwht) < 1e-3


def test_noncontiguous_input_is_made_contiguous() -> None:
    require_cuda()
    params = make_rbf_fastfood_params(d=32, D=64, gamma=0.1, seed=11, device="cuda")
    x = torch.randn(5, 64, device="cuda")[:, ::2]
    r = torch.randn(10, device="cuda")[::2]
    g = torch.randn(128, device="cuda")[::2]
    phi = fastfood_transform(x, params)
    assert relative_error(fastfood_reduce(x, r, params), phi.T @ r) < 1e-3
    assert relative_error(fastfood_apply(x, g, params), phi @ g) < 1e-3


@pytest.mark.parametrize("block_major", [False, True])
def test_apply_small_n_with_large_cta(block_major: bool) -> None:
    require_cuda()
    params = make_rbf_fastfood_params(d=100, D=512, gamma=0.1, seed=9, device="cuda")
    x = torch.randn(3, 100, device="cuda")
    g = torch.randn(params.D, device="cuda")
    actual = fastfood_apply(x, g, params, block_major=block_major, threads=1024)
    expected = fastfood_transform(x, params) @ g
    assert relative_error(actual, expected) < 1e-3


def test_invalid_D_has_clear_error() -> None:
    with pytest.raises(ValueError, match="divisible"):
        make_rbf_fastfood_params(d=100, D=129, gamma=0.1, seed=1, device="cpu")


@pytest.mark.parametrize("operation", ["fwht", "transform", "reduce", "apply"])
def test_cpu_inputs_have_clear_errors(operation: str) -> None:
    params = make_rbf_fastfood_params(d=32, D=64, gamma=0.1, seed=1, device="cpu")
    x = torch.randn(2, 32)
    r = torch.randn(2)
    g = torch.randn(64)
    with pytest.raises(RuntimeError, match="CUDA"):
        if operation == "fwht":
            fastfood_fwht(x)
        elif operation == "transform":
            fastfood_transform(x, params)
        elif operation == "reduce":
            fastfood_reduce(x, r, params)
        else:
            fastfood_apply(x, g, params)


@pytest.mark.parametrize("operation", ["fwht", "transform", "reduce", "apply"])
def test_non_fp32_inputs_have_clear_errors(operation: str) -> None:
    require_cuda()
    params = make_rbf_fastfood_params(d=32, D=64, gamma=0.1, seed=1, device="cuda")
    x = torch.randn(2, 32, device="cuda", dtype=torch.float64)
    r = torch.randn(2, device="cuda", dtype=torch.float64)
    g = torch.randn(64, device="cuda", dtype=torch.float64)
    with pytest.raises(RuntimeError, match="FP32"):
        if operation == "fwht":
            fastfood_fwht(x)
        elif operation == "transform":
            fastfood_transform(x, params)
        elif operation == "reduce":
            fastfood_reduce(x, r, params)
        else:
            fastfood_apply(x, g, params)


@pytest.mark.parametrize("batch", [64, 128, 256])
def test_target_sizes_and_fused_matvec(batch: int) -> None:
    require_cuda()
    params = make_rbf_fastfood_params(d=4096, D=65536, gamma=0.01, seed=17, device="cuda")
    x = torch.randn(batch, 4096, device="cuda")
    r = torch.randn(batch, device="cuda")
    g = torch.randn(params.D, device="cuda")
    phi = fastfood_transform(x, params)
    assert phi.shape == (batch, params.D)
    assert relative_error(fastfood_reduce(x, r, params), phi.T @ r) < 1e-3
    assert relative_error(fastfood_apply(x, g, params), phi @ g) < 1e-3


def test_fused_paths_do_not_allocate_full_phi() -> None:
    require_cuda()
    params = make_rbf_fastfood_params(d=4096, D=65536, gamma=0.01, seed=19, device="cuda")
    x = torch.randn(64, 4096, device="cuda")
    r = torch.randn(64, device="cuda")
    g = torch.randn(params.D, device="cuda")
    fastfood_reduce(x, r, params)
    fastfood_apply(x, g, params)
    gc.collect()
    torch.cuda.synchronize()

    for operation in (fastfood_reduce, fastfood_apply):
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = operation(x, r, params) if operation is fastfood_reduce else operation(x, g, params)
        torch.cuda.synchronize()
        temporary_bytes = torch.cuda.max_memory_allocated() - baseline
        assert temporary_bytes < 1024 * 1024
        del result
        gc.collect()


def test_repeated_fused_calls_do_not_leak_live_allocations() -> None:
    require_cuda()
    params = make_rbf_fastfood_params(d=100, D=512, gamma=0.1, seed=23, device="cuda")
    x = torch.randn(16, 100, device="cuda")
    r = torch.randn(16, device="cuda")
    g = torch.randn(params.D, device="cuda")
    fastfood_reduce(x, r, params)
    fastfood_apply(x, g, params)
    gc.collect()
    baseline = torch.cuda.memory_allocated()
    for _ in range(50):
        fastfood_reduce(x, r, params)
        fastfood_apply(x, g, params)
    gc.collect()
    assert torch.cuda.memory_allocated() == baseline
