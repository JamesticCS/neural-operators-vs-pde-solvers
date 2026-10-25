"""1D U-Net baseline with circular padding (periodic domains).

A standard convolutional encoder-decoder: it is tied to its training grid, so inputs
at other resolutions are Fourier-resampled to `grid` and the output resampled back.
"""

from __future__ import annotations

import torch
from torch import nn

from .resample import fourier_resample


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(cin, cout, 3, padding=1, padding_mode="circular"), nn.GroupNorm(8, cout), nn.GELU(),
        nn.Conv1d(cout, cout, 3, padding=1, padding_mode="circular"), nn.GroupNorm(8, cout), nn.GELU(),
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
