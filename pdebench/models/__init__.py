"""Neural operator models (written from scratch in PyTorch)."""

from __future__ import annotations

from torch import nn

from .deeponet import DeepONet, DeepONet2d
from .fno import FNO1d, FNO2d
from .unet import UNet1d, UNet2d

MODELS = {"fno": FNO1d, "deeponet": DeepONet, "unet": UNet1d}
MODELS_2D = {"fno": FNO2d, "deeponet": DeepONet2d, "unet": UNet2d}


def build(name: str, in_channels: int, out_channels: int, dim: int = 1, **kwargs) -> nn.Module:
    registry = {1: MODELS, 2: MODELS_2D}[dim]
    return registry[name](in_channels, out_channels, **kwargs)


def count_parameters(model: nn.Module) -> int:
    # complex weights count as two real parameters
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
