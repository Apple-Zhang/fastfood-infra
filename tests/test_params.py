import math

import torch

from fastfood import load_params, make_rbf_fastfood_params


TENSOR_NAMES = ("B_params", "Pi_params", "G_params", "S_params", "bias")


def test_rbf_params_are_reproducible_and_round_trip(tmp_path) -> None:
    first = make_rbf_fastfood_params(d=100, D=512, gamma=0.25, seed=19, device="cpu")
    second = make_rbf_fastfood_params(d=100, D=512, gamma=0.25, seed=19, device="cpu")

    assert (first.d, first.N, first.D, first.K) == (100, 128, 512, 4)
    assert first.sigma == 1.0 / math.sqrt(2.0 * first.gamma)
    assert first.B_params.dtype == torch.uint8
    assert first.Pi_params.dtype == torch.int32
    assert torch.all((first.B_params == 0) | (first.B_params == 1))
    assert torch.all(first.S_params > 0)
    assert torch.all((first.bias >= 0) & (first.bias < 2 * math.pi))
    for permutation in first.Pi_params:
        assert torch.equal(permutation.sort().values, torch.arange(128, dtype=torch.int32))
    for name in TENSOR_NAMES:
        assert torch.equal(getattr(first, name), getattr(second, name))

    path = tmp_path / "params.ff"
    first.save_params(path)
    loaded = load_params(path, device="cpu")
    assert (loaded.d, loaded.N, loaded.D, loaded.K) == (first.d, first.N, first.D, first.K)
    assert (loaded.gamma, loaded.sigma) == (first.gamma, first.sigma)
    for name in TENSOR_NAMES:
        assert torch.equal(getattr(loaded, name), getattr(first, name))


def test_target_parameter_footprint_is_compact() -> None:
    params = make_rbf_fastfood_params(d=4096, D=65536, gamma=0.1, seed=3, device="cpu")
    assert (params.N, params.K) == (4096, 16)
    size = sum(getattr(params, name).element_size() * getattr(params, name).numel() for name in TENSOR_NAMES)
    assert size < 2 * 1024 * 1024
