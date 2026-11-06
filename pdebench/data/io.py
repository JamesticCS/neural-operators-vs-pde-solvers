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


def load_pairs(name: str, split: str, n: int, root: Path | str = DATA_ROOT) -> Split:
    """One-step pairs (u(t_k), u(t_{k+1})) from a trajectory dataset (see data/rollout.py),
    flattened over trajectories and times."""
    with h5py.File(Path(root) / name / f"n{n}.h5", "r") as f:
        g = f[split]
        u = g["u"][:]
        attrs = {k: (json.loads(v) if k in ("channels", "params") else v) for k, v in g.attrs.items()}
    B, K = u.shape[:2]
    rest = u.shape[2:]
    traj = np.repeat(np.arange(B), K - 1)
    step = np.tile(np.arange(K - 1), B)
    return Split(u[:, :-1].reshape(B * (K - 1), *rest), u[:, 1:].reshape(B * (K - 1), *rest),
                 {"trajectory": traj, "step": step}, attrs)
