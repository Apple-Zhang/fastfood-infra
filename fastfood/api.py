from __future__ import annotations

import importlib
from functools import lru_cache

import torch

from .params import FastfoodParams


@lru_cache(maxsize=1)
def _extension():
    try:
        return importlib.import_module("fastfood._C")
    except ImportError as exc:
        raise RuntimeError(
            "fastfood CUDA extension is not built; run "
            "`python -m pip install -e . --no-build-isolation`"
        ) from exc


def fastfood_fwht(X: torch.Tensor) -> torch.Tensor:
    """Apply the unnormalized FWHT along the last dimension of a CUDA FP32 matrix."""
    return _extension().fwht(X)


def fastfood_transform(
    X: torch.Tensor,
    params: FastfoodParams,
    *,
    block_major: bool = True,
    threads: int = 0,
) -> torch.Tensor:
    """Materialize Phi; optional keyword arguments expose benchmark tuning."""
    return _extension().transform(
        X,
        params.B_params,
        params.Pi_params,
        params.G_params,
        params.S_params,
        params.bias,
        params.d,
        params.D,
        params.sigma,
        block_major,
        threads,
    )


def fastfood_reduce(
    X: torch.Tensor,
    r: torch.Tensor,
    params: FastfoodParams,
    *,
    rows_per_tile: int = 0,
    threads: int = 0,
) -> torch.Tensor:
    """Return Phi.T @ r without materializing Phi."""
    return _extension().reduce(
        X,
        r,
        params.B_params,
        params.Pi_params,
        params.G_params,
        params.S_params,
        params.bias,
        params.d,
        params.D,
        params.sigma,
        rows_per_tile,
        threads,
    )


def fastfood_apply(
    X: torch.Tensor,
    g: torch.Tensor,
    params: FastfoodParams,
    *,
    block_major: bool = True,
    threads: int = 0,
) -> torch.Tensor:
    """Return Phi @ g without materializing Phi."""
    return _extension().apply(
        X,
        g,
        params.B_params,
        params.Pi_params,
        params.G_params,
        params.S_params,
        params.bias,
        params.d,
        params.D,
        params.sigma,
        block_major,
        threads,
    )


def fastfood_rbf_features(X: torch.Tensor, params: FastfoodParams) -> torch.Tensor:
    return fastfood_transform(X, params)
