"""Export a trained FNO surrogate to ONNX for the browser demo (ONNX Runtime Web).

FFT operators are not reliably supported in onnxruntime-web, so for a fixed grid
size n the spectral convolutions are rewritten with explicit truncated DFT matrices:
    X_k = (1/n) sum_j u_j e^{-2 pi i jk/n}  (k < modes)  ->  two real MatMuls
    u_j = sum_k a_k Re(Y_k e^{2 pi i jk/n}),  a_0 = 1, a_k = 2   ->  two real MatMuls
Mixing over channels is a batched MatMul per mode. Only MatMul/Add/Mul/Gelu/Concat
ops remain. The result matches the FFT model to float32 round-off.

    python -m pdebench.export_onnx checkpoints/heat/fno_s0.pt docs/models/heat.onnx --n 128
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models.fno import FNO1d
from .train import Surrogate, load_surrogate


class DFTSpectralConv(nn.Module):
    def __init__(self, weight: torch.Tensor, n: int):
        super().__init__()
        m = min(weight.shape[-1], n // 2 + 1)
        j = torch.arange(n, dtype=torch.float64)
        k = torch.arange(m, dtype=torch.float64)
        ph = 2 * math.pi * torch.outer(j, k) / n  # (n, m)
        self.register_buffer("fc", (torch.cos(ph) / n).float())  # forward, real part
        self.register_buffer("fs", (-torch.sin(ph) / n).float())  # forward, imag part
        a = torch.full((m,), 2.0, dtype=torch.float64)
        a[0] = 1.0
        if n % 2 == 0 and m == n // 2 + 1:
            a[-1] = 1.0  # Nyquist appears once
        self.register_buffer("ic", (a[:, None] * torch.cos(ph.T)).float())  # (m, n)
        self.register_buffer("is_", (-a[:, None] * torch.sin(ph.T)).float())
        w = weight[..., :m].detach()
        self.register_buffer("wr", w.real.permute(2, 0, 1).contiguous().float())  # (m, i, o)
        self.register_buffer("wi", w.imag.permute(2, 0, 1).contiguous().float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, W, n)
        xr = torch.matmul(x, self.fc).permute(2, 0, 1)  # (m, B, W)
        xi = torch.matmul(x, self.fs).permute(2, 0, 1)
        yr = torch.matmul(xr, self.wr) - torch.matmul(xi, self.wi)  # (m, B, O)
        yi = torch.matmul(xr, self.wi) + torch.matmul(xi, self.wr)
        yr, yi = yr.permute(1, 2, 0), yi.permute(1, 2, 0)  # (B, O, m)
        return torch.matmul(yr, self.ic) + torch.matmul(yi, self.is_)


class ExportableFNO(nn.Module):
    """Fixed-n copy of a Surrogate wrapping an FNO1d, built only from ONNX-friendly ops."""

    def __init__(self, s: Surrogate, n: int):
        super().__init__()
        fno: FNO1d = s.model
        self.n = n
        self.fno = fno
        self.spectral = nn.ModuleList(DFTSpectralConv(sc.weight, n) for sc in fno.spectral)
        for name in ("in_mean", "in_std", "out_mean", "out_std"):
            self.register_buffer(name, getattr(s, name).clone())
        self.register_buffer("grid", FNO1d.grid_features(n, 1, "cpu").clone())

    def forward(self, u0: torch.Tensor) -> torch.Tensor:  # (B, C, n)
        z = (u0 - self.in_mean) / self.in_std
        g = self.grid.expand(z.shape[0], -1, -1)
        h = self.fno.lift(torch.cat([z, g], dim=1))
        last = len(self.spectral) - 1
        for i, (sc, pw) in enumerate(zip(self.spectral, self.fno.pointwise)):
            h = sc(h) + pw(h)
            if i < last:
                h = nn.functional.gelu(h)
        return self.fno.proj(h) * self.out_std + self.out_mean


def export(ckpt: str | Path, out: str | Path, n: int = 128) -> float:
    """Export and return the max abs difference vs the FFT model on random inputs."""
    s, info = load_surrogate(ckpt, "cpu")
    if info["model"] != "fno":
        raise ValueError("only FNO surrogates are exported")
    s.eval()
    m = ExportableFNO(s, n).eval()
    c_in = s.in_mean.shape[1]
    x = torch.randn(4, c_in, n) * s.in_std + s.in_mean
    with torch.no_grad():
        diff = float((m(x) - s(x)).abs().max())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(m, (x[:1],), str(out), input_names=["u0"], output_names=["uT"],
                      dynamic_axes={"u0": {0: "batch"}, "uT": {0: "batch"}}, opset_version=17, dynamo=False)
    return diff


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args(argv)
    d = export(a.checkpoint, a.out, a.n)
    print(f"exported {a.out}; max |DFT model - FFT model| = {d:.2e}")


if __name__ == "__main__":
    main()
