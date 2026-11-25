from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn

from .api import fastfood_transform
from .params import FastfoodParams, make_rbf_fastfood_params


class FastfoodFeature(nn.Module):
    """PyTorch nn.Module wrapper for fixed Fastfood RBF random features.

    Accepts any image-like tensor ``[B, ...]``, flattens it to ``[B, d]``,
    and returns the Fastfood feature map ``[B, D]`` as a ``torch.Tensor``.
    The Fastfood parameters are generated once and kept fixed (no gradients).
    """

    def __init__(
        self,
        d: int,
        D: int,
        gamma: float,
        seed: int = 0,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        self.d = d
        self.D = D
        self.gamma = float(gamma)
        self.seed = seed
        self.params: FastfoodParams = make_rbf_fastfood_params(
            d=d,
            D=D,
            gamma=gamma,
            seed=seed,
            device=device,
        )

    @property
    def device(self) -> torch.device:
        return self.params.device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            x = x.reshape(x.size(0), -1)
        if x.shape[1] != self.d:
            raise ValueError(
                f"FastfoodFeature expects input dimension {self.d}, got {x.shape[1]}"
            )
        if x.dtype != torch.float32 or x.device != self.device:
            x = x.to(device=self.device, dtype=torch.float32)
        x = x.contiguous()
        return fastfood_transform(x, self.params)


class FastfoodSoftmaxClassifier(nn.Module):
    """Softmax regression on top of fixed Fastfood features.

    The model is ``nn.Sequential(FastfoodFeature, nn.Linear(D, num_classes))``;
    the returned logits can be fed directly to ``CrossEntropyLoss``.
    """

    def __init__(
        self,
        d: int,
        D: int,
        num_classes: int,
        gamma: float,
        seed: int = 0,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        self.feature = FastfoodFeature(d, D, gamma, seed, device)
        self.classifier = nn.Linear(D, num_classes, bias=True).to(self.feature.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi = self.feature(x)
        return self.classifier(phi)
