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
        w = self.weight[..., :m].to(xh.dtype)  # Module.double() leaves complex params alone
        out = torch.einsum("bik,iok->bok", xh[..., :m], w)
        # irfft zero-fills the modes above m; no in-place write, so the layer works under vmap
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


class SpectralConv2d(nn.Module):
    """Weights on the lowest `modes` x `modes` modes: ky >= 0 from rfft2, kx of both signs."""

    def __init__(self, width: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (width * width)
        self.w_pos = nn.Parameter(scale * torch.randn(width, width, modes, modes, dtype=torch.cfloat))
        self.w_neg = nn.Parameter(scale * torch.randn(width, width, modes, modes, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, W, nx, ny)
        nx, ny = x.shape[-2:]
        mx, my = min(self.modes, nx // 2), min(self.modes, ny // 2 + 1)
        xh = torch.fft.rfft2(x, norm="forward")
        out = torch.zeros(*xh.shape[:2], nx, ny // 2 + 1, dtype=xh.dtype, device=x.device)
        mul = lambda a, w: torch.einsum("bixy,ioxy->boxy", a, w[..., :mx, :my].to(xh.dtype))
        out[..., :mx, :my] = mul(xh[..., :mx, :my], self.w_pos)
        out[..., nx - mx :, :my] = mul(xh[..., nx - mx :, :my], self.w_neg)
        return torch.fft.irfft2(out, s=(nx, ny), norm="forward")


class FNO2d(nn.Module):
    """FNO on the unit square.

    periodic=True (Gray-Scott): plain FNO with periodic grid features sin/cos(2 pi x),
    sin/cos(2 pi y), no padding. periodic=False (Darcy): cell-centre coordinates as
    grid features, and the lifted field is zero-padded by n/8 on the high side of each axis before the
    Fourier layers and cropped afterwards (Li et al. pad for the same reason: the
    solution is not periodic). The pad is a fixed fraction of the domain, so the
    padded box, and with it every Fourier mode's wavelength, is the same at every
    resolution.
    """

    def __init__(self, in_channels: int, out_channels: int, width: int = 32, modes: int = 12,
                 layers: int = 4, pad_fraction: float = 0.125, periodic: bool = False):
        super().__init__()
        self.periodic = periodic
        self.pad_fraction = 0.0 if periodic else pad_fraction
        self.lift = nn.Conv2d(in_channels + (4 if periodic else 2), width, 1)
        self.spectral = nn.ModuleList(SpectralConv2d(width, modes) for _ in range(layers))
        self.pointwise = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, out_channels, 1))

    def grid_features(self, nx: int, ny: int, batch: int, device) -> torch.Tensor:
        if self.periodic:  # points x_i = i / n
            x = torch.arange(nx, device=device, dtype=torch.float32) / nx
            y = torch.arange(ny, device=device, dtype=torch.float32) / ny
            X, Y = torch.meshgrid(x, y, indexing="ij")
            g = torch.stack([torch.sin(2 * math.pi * X), torch.cos(2 * math.pi * X),
                             torch.sin(2 * math.pi * Y), torch.cos(2 * math.pi * Y)])
        else:  # cell centres
            x = (torch.arange(nx, device=device, dtype=torch.float32) + 0.5) / nx
            y = (torch.arange(ny, device=device, dtype=torch.float32) + 0.5) / ny
            g = torch.stack(torch.meshgrid(x, y, indexing="ij"))
        return g.unsqueeze(0).expand(batch, -1, -1, -1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # u: (B, C_in, nx, ny)
        B, _, nx, ny = u.shape
        h = self.lift(torch.cat([u, self.grid_features(nx, ny, B, u.device)], dim=1))
        px, py = round(nx * self.pad_fraction), round(ny * self.pad_fraction)
        h = nn.functional.pad(h, [0, py, 0, px])
        for i, (sc, pw) in enumerate(zip(self.spectral, self.pointwise)):
            h = sc(h) + pw(h)
            if i < len(self.spectral) - 1:
                h = nn.functional.gelu(h)
        return self.proj(h[..., :nx, :ny])
