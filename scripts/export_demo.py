"""Write the browser demo's data into docs/: PDE parameters, test initial conditions with their
reference answers, and FNO seed 0 of every demo PDE exported to ONNX.

  docs/data/pdes.json           per PDE: L, T, channels, solver arguments and time step per grid
  docs/data/<pde>.bin           float64: initial states (S, C, N_IC) then truth at 128 (S, C, 128)
  docs/models/<pde>.onnx        FNO (n = 128) rewritten with explicit DFT matrices

The samples are the first test samples of each family, drawn exactly as in the test split
(rng_for(0, "test", name)), so the truth is the stored test reference. Solver time steps
follow pdebench.data.pdes (the same formulas, checked against the native solvers by
web/check_wasm.mjs through scripts/export_demo.py --check).

    python scripts/export_demo.py            # writes docs/data and docs/models
    python scripts/export_demo.py --check    # also writes build/demo_check.json for the WASM test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pdebench.analysis import by_cell, runs
from pdebench.data.generate import rng_for
from pdebench.data.io import load
from pdebench.data.pdes import SUITE
from pdebench.export_onnx import export

OUT = Path("docs")
DEMO = ["heat", "burgers_viscous", "burgers_inviscid", "kdv", "allen_cahn", "nls"]
LABELS = {"heat": "Heat", "burgers_viscous": "Burgers (viscous)", "burgers_inviscid": "Burgers (inviscid, shocks)",
          "kdv": "KdV (solitons)", "allen_cahn": "Allen-Cahn (fronts)", "nls": "Focusing NLS"}
GRIDS = [64, 128, 256, 512, 1024]
N_IC = 1024
SAMPLES = 24


def solver_args(name: str, n: int) -> dict:
    """Constructor arguments of pdebench.data.pdes' solver for grid n (same formulas)."""
    p = SUITE[name]
    if name == "heat":
        return {"nu": p.params["nu"]}
    if name == "burgers_viscous":
        return {"nu": p.params["nu"], "dt": 2e-4 * 1024 / n}
    if name == "burgers_inviscid":
        return {"scheme": 1, "cfl": 0.45}
    if name == "kdv":
        return {"dt": 1e-3 * 512 / n}
    if name == "allen_cahn":
        return {"eps": p.params["eps"], "dt": 1e-3}
    if name == "nls":
        return {"dt": 2e-4 * 1024 / n}
    raise KeyError(name)


def sample_indices(name: str) -> np.ndarray:
    """First SAMPLES test samples, split evenly between families when there are two."""
    te = load(name, "test", 128)
    fam = te.meta.get("family")
    if fam is None:
        return np.arange(SAMPLES)
    labs = np.unique(fam)
    per = SAMPLES // len(labs)
    return np.sort(np.concatenate([np.flatnonzero(fam == lab)[:per] for lab in labs]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="also write native solver outputs for the WASM test")
    args = ap.parse_args(argv)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    cells = {**by_cell(runs("experiments/train_core.yaml")), **by_cell(runs("experiments/train_next.yaml"))}
    meta, check = {"grids": GRIDS, "n_ic": N_IC, "n_model": 128, "samples": SAMPLES, "pdes": {}}, {}
    for name in DEMO:
        p = SUITE[name]
        idx = sample_indices(name)
        s = p.sampler(rng_for(0, "test", name), 1000)
        u0_all = p.initial_state(s, N_IC)
        te = load(name, "test", 128)
        assert np.allclose(p.restrict(u0_all, 128), te.u0, atol=1e-6), name
        u0, truth = u0_all[idx], te.uT[idx]
        np.concatenate([u0.ravel(), truth.ravel()]).astype("<f8").tofile(OUT / "data" / f"{name}.bin")

        ck = sorted(cells[(name, "fno")], key=lambda j: j["seed"])[0]["out"]
        diff = export(ck, OUT / "models" / f"{name}.onnx", 128)
        fam = te.meta.get("family")
        meta["pdes"][name] = {
            "label": LABELS[name], "L": p.L, "T": p.T, "channels": list(p.channels),
            "representation": p.representation, "n_ref": p.n_truth, "description": p.description,
            "solver": {str(n): solver_args(name, n) for n in GRIDS},
            "families": None if fam is None else [int(f) for f in fam[idx]],
            "onnx_vs_torch_max_abs": diff,
        }
        print(f"{name:17s} {len(idx)} samples, FNO exported (DFT vs FFT model max |diff| {diff:.1e})", flush=True)
        if args.check:
            out = {}
            for n in GRIDS:
                x = p.restrict(u0[:3], n).reshape(3, -1)
                out[str(n)] = p.solver(n).trajectories(x, [p.T], 1).reshape(3, -1).tolist()
            check[name] = out
    (OUT / "data" / "pdes.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if args.check:
        Path("build").mkdir(exist_ok=True)
        Path("build/demo_check.json").write_text(json.dumps(check), encoding="utf-8")
    print("wrote", OUT / "data", OUT / "models")


if __name__ == "__main__":
    sys.exit(main())
