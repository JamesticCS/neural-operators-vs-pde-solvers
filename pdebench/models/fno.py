"""Fourier neural operator (Li et al., ICLR 2021), 1D, written from scratch.

Lifting -> L Fourier layers (spectral convolution on the lowest `modes` modes plus a
pointwise linear path) -> projection. All weights act either pointwise or on a
fixed set of Fourier modes, so the same network evaluates at any grid size.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class SpectralConv1d(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (width * width)
        self.weight = nn.Parameter(scale * torch.randn(width, width, modes, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, W, n)
        n = x.shape[-1]
        m = min(self.modes, n // 2 + 1)
        xh = torch.fft.rfft(x, norm="forward")  # coefficients independent of n
        out = torch.zeros(x.shape[0], self.weight.shape[1], n // 2 + 1, dtype=xh.dtype, device=x.device)
        w = self.weight[..., :m].to(xh.dtype)  # Module.double() leaves complex params alone
        out[..., :m] = torch.einsum("bik,iok->bok", xh[..., :m], w)
        return torch.fft.irfft(out, n=n, norm="forward")


class FNO1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, width: int = 64, modes: int = 16,
                 layers: int = 4, periodic: bool = True):
        super().__init__()
        self.periodic = periodic
        self.lift = nn.Conv1d(in_channels + 2, width, 1)
        self.spectral = nn.ModuleList(SpectralConv1d(width, modes) for _ in range(layers))
        self.pointwise = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv1d(width, 128, 1), nn.GELU(), nn.Conv1d(128, out_channels, 1))

    @staticmethod
    def grid_features(n: int, batch: int, device) -> torch.Tensor:
        x = torch.arange(n, device=device, dtype=torch.float32) / n
        g = torch.stack([torch.sin(2 * math.pi * x), torch.cos(2 * math.pi * x)])
        return g.unsqueeze(0).expand(batch, -1, -1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # u: (B, C_in, n)
        B, _, n = u.shape
        h = self.lift(torch.cat([u, self.grid_features(n, B, u.device)], dim=1))
        for i, (sc, pw) in enumerate(zip(self.spectral, self.pointwise)):
            h = sc(h) + pw(h)
            if i < len(self.spectral) - 1:
                h = nn.functional.gelu(h)
        return self.proj(h)
