"""Neural operator models (written from scratch in PyTorch)."""

from __future__ import annotations

from torch import nn

from .deeponet import DeepONet
from .fno import FNO1d
from .unet import UNet1d

MODELS = {"fno": FNO1d, "deeponet": DeepONet, "unet": UNet1d}


def build(name: str, in_channels: int, out_channels: int, **kwargs) -> nn.Module:
    return MODELS[name](in_channels, out_channels, **kwargs)


def count_parameters(model: nn.Module) -> int:
    # complex weights count as two real parameters
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
