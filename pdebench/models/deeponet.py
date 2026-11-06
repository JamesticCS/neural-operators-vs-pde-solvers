"""DeepONet (Lu et al., Nature Machine Intelligence 2021), unstacked, from scratch.

Branch: MLP on the input function at a fixed set of `sensors` equispaced points.
Trunk:  MLP on periodic features of the query location x.
Output: u(x)_c = sum_i b_{c,i} t_i(x) + bias_c.
Inputs at other resolutions are Fourier-resampled to the sensor grid (the branch is
tied to its sensors); outputs can be queried at any x through the trunk.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .resample import fourier_resample
from .unet import resize2d


def mlp(sizes: list[int], act=nn.GELU) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), act()]
    return nn.Sequential(*layers[:-1])


class DeepONet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, sensors: int = 128, width: int = 256,
                 depth: int = 4, basis: int = 128, trunk_freqs: int = 16):
        super().__init__()
        self.sensors = sensors
        self.out_channels = out_channels
        self.basis = basis
        self.trunk_freqs = trunk_freqs
        self.branch = mlp([in_channels * sensors] + [width] * depth + [out_channels * basis])
        self.trunk = mlp([2 * trunk_freqs] + [width] * depth + [basis])
        self.trunk_act = nn.GELU()
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def trunk_features(self, n: int, device) -> torch.Tensor:
        x = torch.arange(n, device=device, dtype=torch.float32) / n
        k = torch.arange(1, self.trunk_freqs + 1, device=device, dtype=torch.float32)
        ph = 2 * math.pi * x[:, None] * k[None, :]
        return torch.cat([torch.sin(ph), torch.cos(ph)], dim=1)  # (n, 2F)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # (B, C_in, n) -> (B, C_out, n)
        B, _, n = u.shape
        b = self.branch(fourier_resample(u, self.sensors).reshape(B, -1)).reshape(B, self.out_channels, self.basis)
        t = self.trunk_act(self.trunk(self.trunk_features(n, u.device)))  # (n, P)
        return torch.einsum("bcp,np->bcn", b, t) / math.sqrt(self.basis) + self.bias[None, :, None]


class DeepONet2d(nn.Module):
    """DeepONet on the unit square: the branch reads the input on a `sensors` x `sensors`
    grid (bilinear resampling from other grids); the trunk takes (x, y) plus Fourier
    features sin/cos(pi k x), sin/cos(pi k y), k = 1..trunk_freqs at cell centres, or with
    periodic=True sin/cos(2 pi k x), sin/cos(2 pi k y) at x_i = i / n (no raw coordinates)."""

    def __init__(self, in_channels: int, out_channels: int, sensors: int = 64, width: int = 256,
                 depth: int = 4, basis: int = 128, trunk_freqs: int = 8, periodic: bool = False):
        super().__init__()
        self.periodic = periodic
        self.sensors = sensors
        self.out_channels = out_channels
        self.basis = basis
        self.trunk_freqs = trunk_freqs
        self.branch = mlp([in_channels * sensors * sensors] + [width] * depth + [out_channels * basis])
        self.trunk = mlp([(0 if periodic else 2) + 4 * trunk_freqs] + [width] * depth + [basis])
        self.trunk_act = nn.GELU()
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def trunk_features(self, nx: int, ny: int, device) -> torch.Tensor:
        off, w = (0.0, 2 * math.pi) if self.periodic else (0.5, math.pi)
        x = (torch.arange(nx, device=device, dtype=torch.float32) + off) / nx
        y = (torch.arange(ny, device=device, dtype=torch.float32) + off) / ny
        X, Y = (g.reshape(-1, 1) for g in torch.meshgrid(x, y, indexing="ij"))
        k = torch.arange(1, self.trunk_freqs + 1, device=device, dtype=torch.float32)
        feats = [] if self.periodic else [X, Y]
        for c in (X, Y):
            feats += [torch.sin(w * c * k), torch.cos(w * c * k)]
        return torch.cat(feats, dim=1)  # (nx ny, [2 +] 4F)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # (B, C_in, nx, ny) -> (B, C_out, nx, ny)
        B, _, nx, ny = u.shape
        b = self.branch(resize2d(u, self.sensors).reshape(B, -1)).reshape(B, self.out_channels, self.basis)
        t = self.trunk_act(self.trunk(self.trunk_features(nx, ny, u.device)))  # (nx ny, P)
        out = torch.einsum("bcp,np->bcn", b, t) / math.sqrt(self.basis) + self.bias[None, :, None]
        return out.reshape(B, self.out_channels, nx, ny)
