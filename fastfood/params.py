from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import torch


PathLike = Union[str, Path]


@dataclass(frozen=True)
class FastfoodParams:
    d: int
    N: int
    D: int
    K: int
    gamma: float
    sigma: float
    B_params: torch.Tensor
    Pi_params: torch.Tensor
    G_params: torch.Tensor
    S_params: torch.Tensor
    bias: torch.Tensor

    def __post_init__(self) -> None:
        if self.d <= 0 or self.N <= 0 or self.D <= 0 or self.K <= 0:
            raise ValueError("d, N, D, and K must be positive")
        if self.N & (self.N - 1):
            raise ValueError("N must be a power of two")
        if self.N < 32 or self.N > 32768:
            raise ValueError("N must be in [32, 32768]")
        if self.N < self.d or self.N >= 2 * self.d:
            raise ValueError("N must equal next_power_of_2(d)")
        if self.D != self.K * self.N or self.D % self.N:
            raise ValueError("D must equal K*N and be divisible by N")
        if not math.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("gamma must be finite and positive")
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        expected_sigma = 1.0 / math.sqrt(2.0 * self.gamma)
        if not math.isclose(self.sigma, expected_sigma, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError("sigma must equal 1/sqrt(2*gamma)")

        expected_shapes = {
            "B_params": (self.K, self.N),
            "Pi_params": (self.K, self.N),
            "G_params": (self.K, self.N),
            "S_params": (self.K, self.N),
            "bias": (self.D,),
        }
        expected_dtypes = {
            "B_params": torch.uint8,
            "Pi_params": torch.int32,
            "G_params": torch.float32,
            "S_params": torch.float32,
            "bias": torch.float32,
        }
        devices = set()
        for name, shape in expected_shapes.items():
            tensor = getattr(self, name)
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
            if tensor.dtype != expected_dtypes[name]:
                raise TypeError(f"{name} must have dtype {expected_dtypes[name]}")
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
            devices.add(tensor.device)
        if len(devices) != 1:
            raise ValueError("all parameter tensors must be on the same device")

    @property
    def device(self) -> torch.device:
        return self.B_params.device

    @property
    def projection_scale(self) -> float:
        return 1.0 / (self.sigma * math.sqrt(self.N))

    @property
    def output_scale(self) -> float:
        return math.sqrt(2.0 / self.D)

    def to(self, device: Union[str, torch.device]) -> "FastfoodParams":
        target = torch.device(device)
        return FastfoodParams(
            d=self.d,
            N=self.N,
            D=self.D,
            K=self.K,
            gamma=self.gamma,
            sigma=self.sigma,
            B_params=self.B_params.to(target).contiguous(),
            Pi_params=self.Pi_params.to(target).contiguous(),
            G_params=self.G_params.to(target).contiguous(),
            S_params=self.S_params.to(target).contiguous(),
            bias=self.bias.to(target).contiguous(),
        )

    def save_params(self, path: PathLike) -> None:
        save_params(self, path)


def make_rbf_fastfood_params(
    d: int,
    D: int,
    gamma: float,
    seed: int,
    device: str = "cuda",
) -> FastfoodParams:
    if not isinstance(d, int) or d <= 0:
        raise ValueError("d must be a positive integer")
    if not isinstance(D, int) or D <= 0:
        raise ValueError("D must be a positive integer")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    N = 1 << (d - 1).bit_length()
    if N < 32 or N > 32768:
        raise ValueError("next_power_of_2(d) must be in [32, 32768]")
    if D % N:
        raise ValueError(f"D ({D}) must be divisible by N=next_power_of_2(d) ({N})")
    K = D // N
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA parameters were requested but CUDA is unavailable")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        B_params = torch.randint(0, 2, (K, N), dtype=torch.uint8)
        G_params = torch.randn(K, N, dtype=torch.float32)
        Pi_params = torch.stack(
            [torch.randperm(N, dtype=torch.int32) for _ in range(K)]
        ).contiguous()
        chi2 = torch.distributions.Chi2(torch.tensor(float(N))).sample((K, N))
        S_params = (chi2 / N).sqrt().to(torch.float32).contiguous()
        bias = (2.0 * math.pi * torch.rand(D, dtype=torch.float32)).contiguous()

    sigma = 1.0 / math.sqrt(2.0 * gamma)
    return FastfoodParams(
        d=d,
        N=N,
        D=D,
        K=K,
        gamma=float(gamma),
        sigma=sigma,
        B_params=B_params,
        Pi_params=Pi_params,
        G_params=G_params,
        S_params=S_params,
        bias=bias,
    ).to(target)


def save_params(params: FastfoodParams, path: PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "d": params.d,
        "N": params.N,
        "D": params.D,
        "K": params.K,
        "gamma": params.gamma,
        "sigma": params.sigma,
        "B_params": params.B_params.detach().cpu(),
        "Pi_params": params.Pi_params.detach().cpu(),
        "G_params": params.G_params.detach().cpu(),
        "S_params": params.S_params.detach().cpu(),
        "bias": params.bias.detach().cpu(),
    }
    torch.save(payload, path)


def load_params(path: PathLike, device: Union[str, torch.device] = "cuda") -> FastfoodParams:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported FastfoodParams format version")
    params = FastfoodParams(
        d=payload["d"],
        N=payload["N"],
        D=payload["D"],
        K=payload["K"],
        gamma=payload["gamma"],
        sigma=payload["sigma"],
        B_params=payload["B_params"],
        Pi_params=payload["Pi_params"],
        G_params=payload["G_params"],
        S_params=payload["S_params"],
        bias=payload["bias"],
    )
    return params.to(device)
