"""Trajectory datasets for autoregressive rollouts (E5): Kuramoto-Sivashinsky and Gray-Scott.

Each trajectory starts from a random state, is run for a burn-in time (onto the
attractor / into the pattern-forming regime), and is then recorded every `dt_save`
for `steps` steps. Models learn the one-step map u(t) -> u(t + dt_save) and are
rolled out from the first recorded state.

Layout: data/<name>/n<n_store>.h5, one group per split with
    u (B, K, C, n) for 1D or (B, K, C, n, n) for 2D, float32, K = steps + 1,
plus attrs. The reference is computed on n_truth points (per direction) and
subsampled. Its accuracy is audited on a few trajectories by rerunning with twice
the resolution and half the step from the same (spectrally interpolated) state;
the audit records the relative difference at every saved time, because for a
chaotic system it grows with time.

    python -m pdebench.data.rollout --pde ks --all
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import h5py
import numpy as np

import pdebench
import pdesolvers

SPLIT_IDS = {"train": 0, "val": 1, "test": 2}


@dataclass
class RolloutPDE:
    name: str
    dims: int
    L: float
    channels: tuple[str, ...]
    n_truth: int
    n_store: int
    t_burn: float
    dt_save: float
    steps: int
    solver: Callable[[int], object]  # n -> pdesolvers solver
    sampler: Callable[[np.random.Generator, int, int], np.ndarray]  # (rng, batch, n) -> (B, C, n[, n])
    params: dict
    description: str
    samples: dict = field(default_factory=lambda: {"train": 200, "val": 30, "test": 50})


def refine(u: np.ndarray, n_to: int, dims: int) -> np.ndarray:
    """Spectral (zero-padding) interpolation of periodic data (..., n[, n]) to n_to points per direction."""
    n = u.shape[-1]
    if dims == 1:
        uh = np.fft.rfft(u, axis=-1)
        out = np.zeros(u.shape[:-1] + (n_to // 2 + 1,), complex)
        out[..., : n // 2] = uh[..., : n // 2]  # drop the Nyquist mode (dealiased data has none)
        return np.fft.irfft(out, n_to, axis=-1) * (n_to / n)
    uh = np.fft.rfft2(u, axes=(-2, -1))
    out = np.zeros(u.shape[:-2] + (n_to, n_to // 2 + 1), complex)
    h = n // 2
    out[..., :h, :h] = uh[..., :h, :h]
    out[..., n_to - h + 1 :, :h] = uh[..., n - h + 1 :, :h]
    return np.fft.irfft2(out, (n_to, n_to), axes=(-2, -1)) * (n_to / n) ** 2


def subsample(u: np.ndarray, n: int, dims: int) -> np.ndarray:
    r = u.shape[-1] // n
    return u[..., ::r] if dims == 1 else u[..., ::r, ::r]


def _threads() -> int:
    return int(os.environ.get("PDE_THREADS", "0"))


def _advance(p: RolloutPDE, state: np.ndarray, n: int, t: float) -> np.ndarray:
    """state (B, C, n[, n]) -> state after time t (parallel over the batch)."""
    B = state.shape[0]
    return p.solver(n).trajectories(state.reshape(B, -1), [t], _threads()).reshape(state.shape)


def _record(p: RolloutPDE, start: np.ndarray, n: int) -> np.ndarray:
    """Saved states (B, K, C, n_store[, n_store]); only the subsampled states are kept in
    memory (a full 2D trajectory batch at n = 256 would be ~10 GB)."""
    out = np.empty((start.shape[0], p.steps + 1) + subsample(start, p.n_store, p.dims).shape[1:])
    state = start
    out[:, 0] = subsample(state, p.n_store, p.dims)
    for k in range(1, p.steps + 1):
        state = _advance(p, state, n, p.dt_save)
        out[:, k] = subsample(state, p.n_store, p.dims)
    return out


def generate(p: RolloutPDE, split: str, samples: int, seed: int = 0, out_dir: Path | str = "data",
             audit_k: int = 4) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(np.random.SeedSequence([seed, SPLIT_IDS[split], zlib.crc32(p.name.encode())]))
    u0 = p.sampler(rng, samples, p.n_truth)
    start = _advance(p, u0, p.n_truth, p.t_burn) if p.t_burn > 0 else u0
    stored = _record(p, start, p.n_truth)
    if not np.all(np.isfinite(stored)):
        raise RuntimeError(f"{p.name}/{split}: non-finite trajectory")
    elapsed = time.perf_counter() - t0

    # audit: same starting state at 2 n_truth (and half the step, via the solver factory)
    k = min(audit_k, samples)
    fine = _record(p, refine(start[:k], 2 * p.n_truth, p.dims), 2 * p.n_truth)
    K = p.steps + 1
    a, b = stored[:k].reshape(k, K, -1), fine.reshape(k, K, -1)
    audit_curve = (np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)).max(axis=0)

    attrs = {
        "pde": p.name, "equation": p.description, "L": p.L, "dims": p.dims,
        "channels": json.dumps(list(p.channels)), "params": json.dumps(p.params),
        "t_burn": p.t_burn, "dt_save": p.dt_save, "steps": p.steps, "n_reference": p.n_truth,
        "seed": seed, "split": split, "self_convergence": float(audit_curve.max()),
        "self_convergence_curve": json.dumps([float(x) for x in audit_curve]),
        "solver_version": pdesolvers.version(), "pdebench_version": pdebench.__version__,
        "generation_seconds": elapsed,
    }
    out = Path(out_dir) / p.name
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(out / f"n{p.n_store}.h5", "a") as f:
        if split in f:
            del f[split]
        g = f.create_group(split)
        g.create_dataset("u", data=stored.astype(np.float32), compression="gzip")
        for key, val in attrs.items():
            g.attrs[key] = val
        g.attrs["n"] = p.n_store
    return attrs


def load_rollout(name: str, split: str, n: int, root: Path | str = "data") -> tuple[np.ndarray, dict]:
    with h5py.File(Path(root) / name / f"n{n}.h5", "r") as f:
        g = f[split]
        return g["u"][:], dict(g.attrs)


# --------------------------------------------------------------------------
# the hard tier

def _ks_sampler(rng: np.random.Generator, batch: int, n: int) -> np.ndarray:
    # smooth random start; the burn-in forgets it
    from .fields import gaussian_random_field

    f, _ = gaussian_random_field(rng, batch, 22.0, 3.0, std=1.0, k_max=8)
    return f.points(n)[:, None, :]


def _gs_sampler(rng: np.random.Generator, batch: int, n: int) -> np.ndarray:
    """u = 1, v = 0 perturbed by 3-8 smooth bumps of random position and size (periodised)."""
    x = np.arange(n) / n
    out = np.empty((batch, 2, n, n))
    for b in range(batch):
        bump = np.zeros((n, n))
        for _ in range(rng.integers(3, 9)):
            cx, cy = rng.uniform(0, 1, 2)
            w = rng.uniform(0.03, 0.08)
            dx = (x - cx + 0.5) % 1.0 - 0.5
            dy = (x - cy + 0.5) % 1.0 - 0.5
            bump += np.exp(-(dx[:, None] ** 2 + dy[None, :] ** 2) / (2 * w * w))
        bump = np.tanh(bump)  # smooth saturation at 1 (overlapping bumps)
        out[b, 0] = 1 - 0.5 * bump
        out[b, 1] = 0.25 * bump
    return out


GS_PARAMS = {"Du": 2e-5, "Dv": 1e-5, "F": 0.04, "k": 0.06}

ROLLOUT: dict[str, RolloutPDE] = {
    "ks": RolloutPDE(
        name="ks", dims=1, L=22.0, channels=("u",), n_truth=128, n_store=64,
        t_burn=100.0, dt_save=1.0, steps=200,
        solver=lambda n: pdesolvers.KuramotoSivashinsky(n, 22.0, 0.002 * 128 / n),  # chaos amplifies step error ~e^{0.048 t}
        sampler=_ks_sampler, params={"L": 22.0},
        description="u_t + u u_x + u_xx + u_xxxx = 0 on [0, 22), periodic; chaotic (Lyapunov time ~21)",
        samples={"train": 400, "val": 50, "test": 100},
    ),
    "gray_scott": RolloutPDE(
        name="gray_scott", dims=2, L=1.0, channels=("u", "v"), n_truth=256, n_store=64,
        t_burn=0.0, dt_save=10.0, steps=100,
        solver=lambda n: pdesolvers.GrayScott2D(n, 1.0, GS_PARAMS["Du"], GS_PARAMS["Dv"], GS_PARAMS["F"],
                                                GS_PARAMS["k"], 0.5 * 256 / n),
        sampler=_gs_sampler, params=GS_PARAMS,
        description="Gray-Scott reaction-diffusion on the periodic unit square; spot patterns",
        samples={"train": 100, "val": 15, "test": 30},
    ),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pde", required=True, choices=sorted(ROLLOUT))
    ap.add_argument("--split", choices=sorted(SPLIT_IDS))
    ap.add_argument("--samples", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    a = ap.parse_args(argv)
    p = ROLLOUT[a.pde]
    jobs = list(p.samples.items()) if a.all else [(a.split, a.samples)]
    for split, count in jobs:
        info = generate(p, split, count, a.seed, a.out)
        print(f"{p.name} {split:5s} {count:4d} trajectories  {info['generation_seconds']:7.1f}s  "
              f"self-convergence max {info['self_convergence']:.1e}", flush=True)


if __name__ == "__main__":
    main()
