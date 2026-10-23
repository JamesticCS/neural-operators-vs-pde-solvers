"""Loading generated datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

DATA_ROOT = Path("data")


@dataclass
class Split:
    u0: np.ndarray  # (B, C, n)
    uT: np.ndarray  # (B, C, n)
    meta: dict[str, np.ndarray]
    attrs: dict

    @property
    def n(self) -> int:
        return self.u0.shape[-1]

    @property
    def L(self) -> float:
        return float(self.attrs["L"])

    def subset(self, idx) -> "Split":
        return Split(self.u0[idx], self.uT[idx], {k: v[idx] for k, v in self.meta.items()}, self.attrs)


def load(pde: str, split: str, n: int = 128, root: Path | str = DATA_ROOT) -> Split:
    path = Path(root) / pde / f"n{n}.h5"
    with h5py.File(path, "r") as f:
        g = f[split]
        u0 = g["u0"][:]
        uT = g["uT"][:]
        meta = {k: g[k][:] for k in g.keys() if k not in ("u0", "uT")}
        attrs = {k: (json.loads(v) if k in ("channels", "params") else v) for k, v in g.attrs.items()}
    return Split(u0, uT, meta, attrs)
