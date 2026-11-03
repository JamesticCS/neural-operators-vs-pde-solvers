"""Generate a dataset split for one PDE and write it to HDF5.

Layout: data/<pde>/n<res>.h5, one group per split, datasets
    u0 (B, C, n), uT (B, C, n), plus per-sample metadata (alpha, family, ...).
Train/val are stored at the training resolution; the test split is stored at
every test resolution, all restricted from the same fine reference solve.

    python -m pdebench.data.generate --pde heat --split train --samples 10000 --seed 0
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import h5py
import numpy as np

import pdebench
import pdesolvers

from .pdes import PDE, SUITE, Sample

SPLIT_IDS = {"train": 0, "val": 1, "test": 2}
TRAIN_RES = 128
TEST_RES = (64, 128, 256, 512, 1024)


def rng_for(seed: int, split: str, pde_name: str) -> np.random.Generator:
    """Independent stream per (seed, split, PDE), so datasets are uncorrelated across PDEs."""
    return np.random.default_rng(np.random.SeedSequence([seed, SPLIT_IDS[split], zlib.crc32(pde_name.encode())]))


def self_convergence(pde: PDE, s: Sample, n_ref: int, n_out: int, k: int = 8) -> float:
    """Relative L2 difference at n_out between the reference grid and twice it (first k samples).

    For solver-based truth this audits both spatial and temporal resolution (the dt
    used scales with 1/n). Returns 0 for exact solutions.
    """
    if pde.exact is not None:
        return 0.0
    sub = _subset(s, k)
    a = pde.restrict(pde.reference(sub, n_ref, [pde.T])[:, 0], n_out).reshape(sub.batch, -1)
    b = pde.restrict(pde.reference(sub, 2 * n_ref, [pde.T])[:, 0], n_out).reshape(sub.batch, -1)
    return float(np.max(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)))


def _subset(s: Sample, k: int) -> Sample:
    from .fields import FourierField, PiecewiseConstant, SolitonField

    def cut(f):
        if isinstance(f, FourierField):
            return FourierField(f.coeffs[:k], f.L)
        if isinstance(f, SolitonField):
            return SolitonField(f.speeds[:k], f.centres[:k], f.L)
        if isinstance(f, PiecewiseConstant):
            return PiecewiseConstant(f.jumps[:k], f.values[:k], f.L)
        raise TypeError(type(f))

    if hasattr(s.fields[0], "parts"):  # mixed Burgers families: take from the first part
        first = cut(s.fields[0].parts[0])
        return Sample([first], {}, _len(first))
    cut_fields = [cut(f) for f in s.fields]
    return Sample(cut_fields, {}, _len(cut_fields[0]))


def _len(f):
    if hasattr(f, "coeffs"):
        return f.coeffs.shape[0]
    if hasattr(f, "speeds"):
        return f.speeds.shape[0]
    return len(f.jumps)


def generate(pde: PDE, split: str, samples: int, seed: int, out_dir: Path,
             audit_tol: float = 1e-6) -> dict:
    t0 = time.perf_counter()
    rng = rng_for(seed, split, pde.name)
    s = pde.sampler(rng, samples)
    n_ref = pde.n_truth_test if split == "test" else pde.n_truth
    resolutions = TEST_RES if split == "test" else (TRAIN_RES,)
    u0_ref = pde.initial_state(s, n_ref)
    uT_ref = pde.reference(s, n_ref, [pde.T])[:, 0]
    if not np.all(np.isfinite(uT_ref)):
        raise RuntimeError(f"{pde.name}/{split}: non-finite reference solution")
    audit = self_convergence(pde, s, n_ref, min(resolutions[-1], n_ref))
    if audit > audit_tol:
        raise RuntimeError(f"{pde.name}/{split}: reference not converged (self-convergence {audit:.2e})")
    elapsed = time.perf_counter() - t0

    attrs = {
        "pde": pde.name,
        "equation": pde.description,
        "L": pde.L,
        "T": pde.T,
        "channels": json.dumps(list(pde.channels)),
        "representation": pde.representation,
        "params": json.dumps(pde.params),
        "seed": seed,
        "split": split,
        "n_reference": n_ref,
        "reference": "exact" if pde.exact is not None else "solver",
        "self_convergence": audit,
        "solver_version": pdesolvers.version(),
        "pdebench_version": pdebench.__version__,
        "generation_seconds": elapsed,
    }
    out_dir = Path(out_dir) / pde.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in resolutions:
        path = out_dir / f"n{n}.h5"
        with h5py.File(path, "a") as f:
            if split in f:
                del f[split]
            g = f.create_group(split)
            g.create_dataset("u0", data=pde.restrict(u0_ref, n), compression="gzip")
            g.create_dataset("uT", data=pde.restrict(uT_ref, n), compression="gzip")
            for key, val in s.meta.items():
                g.create_dataset(key, data=val)
            for key, val in attrs.items():
                g.attrs[key] = val
            g.attrs["n"] = n
    return attrs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pde", required=True, choices=sorted(SUITE))
    ap.add_argument("--split", required=True, choices=sorted(SPLIT_IDS))
    ap.add_argument("--samples", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args(argv)
    info = generate(SUITE[args.pde], args.split, args.samples, args.seed, Path(args.out))
    print(f"{args.pde}/{args.split}: {args.samples} samples in {info['generation_seconds']:.1f}s, "
          f"self-convergence {info['self_convergence']:.1e}")


if __name__ == "__main__":
    main()
