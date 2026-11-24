from __future__ import annotations

import math

import torch

from .params import FastfoodParams


def reference_fwht(X: torch.Tensor) -> torch.Tensor:
    if not isinstance(X, torch.Tensor) or not X.is_floating_point():
        raise TypeError("X must be a floating-point torch.Tensor")
    if X.ndim < 1:
        raise ValueError("X must have a transform dimension")
    n = X.shape[-1]
    if n < 1 or n & (n - 1):
        raise ValueError("the last dimension must be a power of two")
    y = X.contiguous().clone()
    stride = 1
    while stride < n:
        view = y.reshape(*X.shape[:-1], n // (2 * stride), 2, stride)
        lower = view[..., 0, :].clone()
        upper = view[..., 1, :].clone()
        view[..., 0, :] = lower + upper
        view[..., 1, :] = lower - upper
        stride *= 2
    return y


def _dense_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
    return h


def dense_fastfood_matrix(params: FastfoodParams) -> torch.Tensor:
    h = _dense_hadamard(params.N, params.device)
    indices = torch.arange(params.N, device=params.device)
    blocks = []
    for j in range(params.K):
        signs = params.B_params[j].to(torch.float32).mul_(2).sub_(1)
        permutation = torch.zeros(
            params.N, params.N, dtype=torch.float32, device=params.device
        )
        permutation[indices, params.Pi_params[j].long()] = 1.0
        block = (
            torch.diag(params.S_params[j])
            @ h
            @ torch.diag(params.G_params[j])
            @ permutation
            @ h
            @ torch.diag(signs)
        )
        blocks.append(block * params.projection_scale)
    return torch.cat(blocks, dim=0)[:, : params.d]


def _validate_reference_input(X: torch.Tensor, params: FastfoodParams) -> None:
    if not isinstance(X, torch.Tensor) or X.dtype != torch.float32:
        raise TypeError("X must be an FP32 torch.Tensor")
    if X.ndim != 2 or X.shape[1] != params.d:
        raise ValueError(f"X must have shape [B, {params.d}]")
    if X.device != params.device:
        raise ValueError("X and params must be on the same device")


def reference_fastfood_transform(
    X: torch.Tensor,
    params: FastfoodParams,
) -> torch.Tensor:
    _validate_reference_input(X, params)
    x_pad = X.new_zeros(X.shape[0], params.N)
    x_pad[:, : params.d] = X
    blocks = []
    for j in range(params.K):
        signs = params.B_params[j].to(torch.float32).mul_(2).sub_(1)
        u = reference_fwht(x_pad * signs)
        u = u.gather(1, params.Pi_params[j].long().expand(X.shape[0], -1))
        u = u * params.G_params[j]
        u = reference_fwht(u) * params.S_params[j]
        blocks.append(u * params.projection_scale)
    projections = torch.cat(blocks, dim=1)
    return torch.cos(projections + params.bias) * params.output_scale


def reference_fastfood_reduce(
    X: torch.Tensor,
    r: torch.Tensor,
    params: FastfoodParams,
) -> torch.Tensor:
    if not isinstance(r, torch.Tensor) or r.dtype != torch.float32:
        raise TypeError("r must be an FP32 torch.Tensor")
    if r.ndim != 1 or r.shape[0] != X.shape[0] or r.device != X.device:
        raise ValueError("r must have shape [B] and be on the same device as X")
    return reference_fastfood_transform(X, params).T @ r


def reference_fastfood_apply(
    X: torch.Tensor,
    g: torch.Tensor,
    params: FastfoodParams,
) -> torch.Tensor:
    if not isinstance(g, torch.Tensor) or g.dtype != torch.float32:
        raise TypeError("g must be an FP32 torch.Tensor")
    if g.ndim != 1 or g.shape[0] != params.D or g.device != X.device:
        raise ValueError("g must have shape [D] and be on the same device as X")
    return reference_fastfood_transform(X, params) @ g


def exact_rbf_matvec(
    X: torch.Tensor,
    Z: torch.Tensor,
    r: torch.Tensor,
    gamma: float,
    block_size: int = 128,
) -> torch.Tensor:
    """Evaluate exact RBF matvec with at most a [block_size, block_size] Gram tile."""
    for name, tensor in (("X", X), ("Z", Z), ("r", r)):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
            raise TypeError(f"{name} must be an FP32 torch.Tensor")
    if X.ndim != 2 or Z.ndim != 2 or X.shape[1] != Z.shape[1]:
        raise ValueError("X and Z must have shapes [B, d] and [M, d]")
    if r.ndim != 1 or r.shape[0] != Z.shape[0]:
        raise ValueError("r must have shape [M]")
    if X.device != Z.device or X.device != r.device:
        raise ValueError("X, Z, and r must be on the same device")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")

    output = X.new_zeros(X.shape[0])
    for row_start in range(0, X.shape[0], block_size):
        row_end = min(row_start + block_size, X.shape[0])
        x_tile = X[row_start:row_end]
        for col_start in range(0, Z.shape[0], block_size):
            col_end = min(col_start + block_size, Z.shape[0])
            distances = torch.cdist(x_tile, Z[col_start:col_end]).square_()
            weights = distances.mul_(-gamma).exp_()
            output[row_start:row_end] += weights @ r[col_start:col_end]
    return output
