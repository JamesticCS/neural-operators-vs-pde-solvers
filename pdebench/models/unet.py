"""1D U-Net baseline with circular padding (periodic domains).

A standard convolutional encoder-decoder: it is tied to its training grid, so inputs
at other resolutions are Fourier-resampled to `grid` and the output resampled back.
"""

from __future__ import annotations

import torch
from torch import nn

from .resample import fourier_resample


class CircularConv1d(nn.Conv1d):
    """Kernel-3 convolution with periodic boundary conditions.

    Same result as nn.Conv1d(..., padding=1, padding_mode="circular"), but that
    built-in path makes cuDNN pick an algorithm with a ~2 GB workspace for this tiny
    layer (measured on an RTX 3050 Ti: 2071 MiB vs 7 MiB), which overflows a 4 GB
    card. Wrapping one cell on each side, running the cheap zero-padded convolution
    and cropping gives identical outputs at 86 MiB for the whole U-Net.
    """

    def __init__(self, cin: int, cout: int):
        super().__init__(cin, cout, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[..., -1:], x, x[..., :1]], dim=-1)
        return super().forward(x)[..., 1:-1]


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        CircularConv1d(cin, cout), nn.GroupNorm(8, cout), nn.GELU(),
        CircularConv1d(cout, cout), nn.GroupNorm(8, cout), nn.GELU(),
    )


class UNet1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, base: int = 32, levels: int = 4, grid: int = 128):
        super().__init__()
        self.grid = grid
        chans = [base * 2**i for i in range(levels)]
        self.inc = block(in_channels, chans[0])
        self.down = nn.ModuleList(block(chans[i], chans[i + 1]) for i in range(levels - 1))
        self.up = nn.ModuleList(nn.ConvTranspose1d(chans[i + 1], chans[i], 2, stride=2) for i in reversed(range(levels - 1)))
        self.dec = nn.ModuleList(block(2 * chans[i], chans[i]) for i in reversed(range(levels - 1)))
        self.out = nn.Conv1d(chans[0], out_channels, 1)
        self.pool = nn.AvgPool1d(2)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        n = u.shape[-1]
        h = self.inc(fourier_resample(u, self.grid))
        skips = [h]
        for d in self.down:
            h = d(self.pool(h))
            skips.append(h)
        skips.pop()
        for up, dec in zip(self.up, self.dec):
            h = dec(torch.cat([up(h), skips.pop()], dim=1))
        return fourier_resample(self.out(h), n)


def resize2d(u: torch.Tensor, n: int) -> torch.Tensor:
    """Bilinear resampling of cell-centred data on the unit square (antialiased when coarsening)."""
    if u.shape[-1] == n and u.shape[-2] == n:
        return u
    return nn.functional.interpolate(u, size=(n, n), mode="bilinear", align_corners=False,
                                     antialias=n < u.shape[-1])


class PeriodicConv2d(nn.Conv2d):
    """3x3 convolution on a periodic grid: wrap one cell on each side, then a valid convolution."""

    def __init__(self, cin: int, cout: int):
        super().__init__(cin, cout, 3, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(nn.functional.pad(x, [1, 1, 1, 1], mode="circular"))


def block2d(cin: int, cout: int, periodic: bool = False) -> nn.Sequential:
    conv = PeriodicConv2d if periodic else (lambda a, b: nn.Conv2d(a, b, 3, padding=1))
    return nn.Sequential(
        conv(cin, cout), nn.GroupNorm(8, cout), nn.GELU(),
        conv(cout, cout), nn.GroupNorm(8, cout), nn.GELU(),
    )


class UNet2d(nn.Module):
    """2D U-Net, zero padding (walls) or circular padding (periodic=True). Tied to its
    `grid`: other resolutions are resampled bilinearly in and out."""

    def __init__(self, in_channels: int, out_channels: int, base: int = 32, levels: int = 4, grid: int = 64,
                 periodic: bool = False):
        super().__init__()
        self.grid = grid
        chans = [base * 2**i for i in range(levels)]
        self.inc = block2d(in_channels, chans[0], periodic)
        self.down = nn.ModuleList(block2d(chans[i], chans[i + 1], periodic) for i in range(levels - 1))
        self.up = nn.ModuleList(nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2) for i in reversed(range(levels - 1)))
        self.dec = nn.ModuleList(block2d(2 * chans[i], chans[i], periodic) for i in reversed(range(levels - 1)))
        self.out = nn.Conv2d(chans[0], out_channels, 1)
        self.pool = nn.AvgPool2d(2)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        n = u.shape[-1]
        h = self.inc(resize2d(u, self.grid))
        skips = [h]
        for d in self.down:
            h = d(self.pool(h))
            skips.append(h)
        skips.pop()
        for up, dec in zip(self.up, self.dec):
            h = dec(torch.cat([up(h), skips.pop()], dim=1))
        return resize2d(self.out(h), n)
