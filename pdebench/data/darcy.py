"""Darcy flow in 2D: -div(a grad u) = 1 on the unit square, u = 0 on the boundary.

The operator learned is a -> u. Coefficients are thresholded Gaussian random fields
(the standard benchmark setting of Li et al. 2021): a = A_HIGH where psi >= 0 and
A_LOW elsewhere, with psi a GRF with covariance (-Laplacian + tau^2)^(-alpha) in a
cosine basis. psi is stored as its coefficients, so the input can be evaluated exactly
at the cell centres of any grid. Each grid's coefficient is the threshold of psi at its
own cell centres; the solution on a coarse grid is the block average of the reference
solve on the fine grid.

Layout: data/darcy/n<res>.h5, groups train/val/test with u0 = a (B, 1, n, n) and
uT = u (B, 1, n, n) (the same names as the time-dependent problems, so loading and
training code is shared), plus attrs describing the problem.

    python -m pdebench.data.darcy --split train --samples 1000
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

import pdebench
import pdesolvers

NAME = "darcy"
A_LOW, A_HIGH = 3.0, 12.0
TAU, ALPHA = 3.0, 2.0
K_MAX = 32  # cosine modes per direction
N_REF = 512  # reference grid (cells per side)
TRAIN_RES = 64
TEST_RES = (32, 64, 128, 256)
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}
DESCRIPTION = ("-div(a grad u) = 1 on (0,1)^2, u = 0 on the boundary; a in {3, 12} from a thresholded GRF; "
               "cell-centred finite volumes (harmonic face averages), IC-preconditioned CG")


@dataclass
class CosineField:
    """psi(x, y) = sum_{k,l < K} c_kl cos(pi k x) cos(pi l y); coeffs (B, K, K)."""

    coeffs: np.ndarray

    def cell_values(self, n: int) -> np.ndarray:
        x = (np.arange(n) + 0.5) / n
        phi = np.cos(np.pi * np.outer(x, np.arange(self.coeffs.shape[1])))  # (n, K)
        return np.einsum("ik,bkl,jl->bij", phi, self.coeffs, phi, optimize=True)


def grf_2d(rng: np.random.Generator, batch: int, tau: float = TAU, alpha: float = ALPHA,
           k_max: int = K_MAX) -> CosineField:
    k = np.arange(k_max)
    lam = (np.pi**2 * (k[:, None] ** 2 + k[None, :] ** 2) + tau**2) ** (-alpha / 2)
    lam[0, 0] = 0.0  # zero mean, so the threshold splits the domain roughly in half
    return CosineField(rng.standard_normal((batch, k_max, k_max)) * lam)


def coefficient(psi: CosineField, n: int) -> np.ndarray:
    return np.where(psi.cell_values(n) >= 0.0, A_HIGH, A_LOW)


def block_average(u: np.ndarray, n: int) -> np.ndarray:
    """(..., N, N) -> (..., n, n) by averaging r x r blocks (N = r n)."""
    N = u.shape[-1]
    r = N // n
    if r * n != N:
        raise ValueError(f"{N} is not a multiple of {n}")
    return u.reshape(*u.shape[:-2], n, r, n, r).mean(axis=(-3, -1))


def solve(psi: CosineField, n: int) -> np.ndarray:
    threads = int(os.environ.get("PDE_THREADS", "0"))
    return pdesolvers.darcy(coefficient(psi, n), np.ones((n, n)), 1e-10, threads)


def subset(psi: CosineField, k: int) -> CosineField:
    return CosineField(psi.coeffs[:k])


def self_convergence(psi: CosineField, n_ref: int, n_out: int, k: int = 4) -> float:
    """Relative L2 difference (on the n_out grid) between reference solves at n_ref and 2 n_ref."""
    sub = subset(psi, k)
    a = block_average(solve(sub, n_ref), n_out).reshape(k, -1)
    b = block_average(solve(sub, 2 * n_ref), n_out).reshape(k, -1)
    return float(np.max(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)))


def rng_for(seed: int, split: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, SPLIT_IDS[split], zlib.crc32(NAME.encode())]))


def generate(split: str, samples: int, seed: int = 0, out_dir: Path | str = "data", n_ref: int = N_REF,
             audit: bool = True, chunk: int = 32) -> dict:
    t0 = time.perf_counter()
    psi = grf_2d(rng_for(seed, split), samples)
    resolutions = TEST_RES if split == "test" else (TRAIN_RES,)
    # solve in chunks and keep only the restriction to the largest stored grid
    # (1000 fields at 512^2 would be 2 GB)
    keep = max(resolutions)
    u_keep = np.empty((samples, keep, keep))
    for i in range(0, samples, chunk):
        u = solve(CosineField(psi.coeffs[i : i + chunk]), n_ref)
        if not np.all(np.isfinite(u)):
            raise RuntimeError("non-finite reference solution")
        u_keep[i : i + chunk] = block_average(u, keep)
    elapsed = time.perf_counter() - t0
    conv = self_convergence(psi, n_ref, max(resolutions)) if audit else float("nan")
    high = (coefficient(psi, n_ref) == A_HIGH).mean(axis=(1, 2))
    attrs = {
        "pde": NAME, "equation": DESCRIPTION, "L": 1.0, "T": float("nan"),
        "channels": json.dumps(["u"]), "input": "a", "output": "u", "representation": "cell",
        "params": json.dumps({"a_low": A_LOW, "a_high": A_HIGH, "tau": TAU, "alpha": ALPHA, "k_max": K_MAX, "f": 1.0}),
        "seed": seed, "split": split, "n_reference": n_ref, "reference": "solver",
        "self_convergence": conv, "solver_version": pdesolvers.version(),
        "pdebench_version": pdebench.__version__, "generation_seconds": elapsed,
    }
    out = Path(out_dir) / NAME
    out.mkdir(parents=True, exist_ok=True)
    for n in resolutions:
        with h5py.File(out / f"n{n}.h5", "a") as f:
            if split in f:
                del f[split]
            g = f.create_group(split)
            g.create_dataset("u0", data=coefficient(psi, n)[:, None], compression="gzip")
            g.create_dataset("uT", data=block_average(u_keep, n)[:, None], compression="gzip")
            g.create_dataset("high_fraction", data=high)
            for key, val in attrs.items():
                g.attrs[key] = val
            g.attrs["n"] = n
    return attrs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=sorted(SPLIT_IDS))
    ap.add_argument("--samples", type=int)
    ap.add_argument("--all", action="store_true", help="train 1000, val 200, test 200")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    a = ap.parse_args(argv)
    jobs = [("train", 1000), ("val", 200), ("test", 200)] if a.all else [(a.split, a.samples)]
    for split, count in jobs:
        info = generate(split, count, a.seed, a.out)
        print(f"darcy {split:5s} {count:5d} samples  {info['generation_seconds']:7.1f}s  "
              f"self-convergence {info['self_convergence']:.1e}", flush=True)


if __name__ == "__main__":
    main()
