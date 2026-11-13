"""E4 physical consistency of the predictions (test set, n=128), per PDE and model.

- Mean drift: |mean(pred) - mean(true)| / rms(true), for PDEs that conserve the mean
  (advection, heat, both Burgers, KdV). The classical solvers keep it to round-off.
- L2-norm drift: | ||pred|| - ||true|| | / ||true||, where the norm is conserved
  (advection, KdV).
- Maximum principle (heat, advection, both Burgers): overshoot of the prediction
  beyond [min u0, max u0], relative to that range; share of samples overshooting by
  more than 1% of the range (spurious oscillations).
- Total variation (both Burgers, heat): TV(pred)/TV(true) - 1, and the share of samples
  where TV(pred) > TV(u0) (the exact solution never increases TV).
Next tier (added with it, before evaluating):
- Allen-Cahn: maximum principle |u| <= max(1, max|u0|), as overshoot relative to that
  bound; free energy E = int eps^2/2 u_x^2 + (u^2 - 1)^2/4 dx, which the exact flow never
  increases: relative error of E(pred) against E(true), and the share of samples with
  E(pred) > E(u0).
- NLS: mass int |psi|^2 and Hamiltonian int |psi_x|^2/2 - |psi|^4/2, both conserved:
  relative drift against the truth (mass relative to the mass, Hamiltonian relative to
  int |psi_x|^2/2 + |psi|^4/2 since H can cross zero).
Writes experiments/results/e4_physics.json (or <name>.json).

    python experiments/e4_physics.py                                        # core tier
    python experiments/e4_physics.py experiments/train_next.yaml e4_physics_next
"""

import sys


import numpy as np

from pdebench.analysis import MODELS, by_cell, predict_cached, runs, save, seed_stats
from pdebench.data.io import load

MEAN_PDES = {"advection", "heat", "burgers_viscous", "burgers_inviscid", "kdv"}
NORM_PDES = {"advection", "kdv"}
MAX_PDES = {"heat", "advection", "burgers_viscous", "burgers_inviscid"}
TV_PDES = {"heat", "burgers_viscous", "burgers_inviscid"}
AC_EPS, AC_L, NLS_L = 0.025, 1.0, 20.0  # pdebench/data/pdes.py


def _dx(a, L):  # spectral derivative along the last axis, periodic domain of length L
    k = 2j * np.pi * np.fft.rfftfreq(a.shape[-1], L / a.shape[-1])
    return np.fft.irfft(k * np.fft.rfft(a, axis=-1), a.shape[-1], axis=-1)


def ac_energy(a):
    u = a[:, 0]
    return (AC_EPS ** 2 / 2 * _dx(u, AC_L) ** 2 + (u ** 2 - 1) ** 2 / 4).mean(-1) * AC_L


def nls_parts(a):
    re, im = a[:, 0], a[:, 1]
    rho = re ** 2 + im ** 2
    kin = (_dx(re, NLS_L) ** 2 + _dx(im, NLS_L) ** 2) / 2
    mean = lambda f: f.mean(-1) * NLS_L
    return mean(rho), mean(kin), mean(rho ** 2 / 2)


def tv(a):  # periodic total variation per sample, channel 0
    return np.abs(np.diff(a[:, 0], axis=-1, append=a[:, 0, :1])).sum(-1)


def metrics(pde, u0, pred, true):
    m = {}
    rms = np.sqrt((true[:, 0] ** 2).mean(-1))
    if pde in MEAN_PDES:
        m["mean_drift"] = np.abs(pred[:, 0].mean(-1) - true[:, 0].mean(-1)) / rms
    if pde in NORM_PDES:
        nt = np.linalg.norm(true[:, 0], axis=-1)
        m["norm_drift"] = np.abs(np.linalg.norm(pred[:, 0], axis=-1) - nt) / nt
    if pde in MAX_PDES:
        lo, hi = u0[:, 0].min(-1), u0[:, 0].max(-1)
        over = np.maximum(pred[:, 0].max(-1) - hi, 0) + np.maximum(lo - pred[:, 0].min(-1), 0)
        m["overshoot"] = over / (hi - lo)
        m["overshoot_share_1pct"] = (over / (hi - lo) > 0.01).astype(float)
    if pde in TV_PDES:
        m["tv_excess"] = tv(pred) / tv(true) - 1
        m["tv_increase_share"] = (tv(pred) > tv(u0) * (1 + 1e-9)).astype(float)
    if pde == "allen_cahn":
        bound = np.maximum(1.0, np.abs(u0[:, 0]).max(-1))
        m["overshoot"] = np.maximum(np.abs(pred[:, 0]).max(-1) - bound, 0) / bound
        et = ac_energy(true)
        m["energy_error"] = np.abs(ac_energy(pred) - et) / et
        m["energy_increase_share"] = (ac_energy(pred) > ac_energy(u0) * (1 + 1e-9)).astype(float)
    if pde == "nls":
        mp, kp, pp = nls_parts(pred)
        mt, kt, pt = nls_parts(true)
        m["mass_drift"] = np.abs(mp - mt) / mt
        m["hamiltonian_drift"] = np.abs((kp - pp) - (kt - pt)) / (kt + pt)
    return m


config, name = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("experiments/train_core.yaml", "e4_physics")
cells = by_cell(runs(config))
out = {}
for pde in dict.fromkeys(p for p, _ in cells):
    te = load(pde, "test", 128)
    ref = metrics(pde, te.u0, te.uT, te.uT)
    out[pde] = {"reference": {k: float(np.mean(v)) for k, v in ref.items()}, "models": {}}
    for model in MODELS:
        per = {}
        for j in cells.get((pde, model), []):
            pred, true = predict_cached(j["out"], pde, 128)
            for k, v in metrics(pde, te.u0, pred, true).items():
                per.setdefault(k, {"mean": [], "median": []})
                per[k]["mean"].append(float(np.mean(v)))
                per[k]["median"].append(float(np.median(v)))
        out[pde]["models"][model] = {k: {s: seed_stats(v[s]) for s in v} for k, v in per.items()}
        if per:
            print(f"{pde:17s} {model:9s} " + "  ".join(f"{k} {np.mean(v['mean']):.2e}" for k, v in per.items()), flush=True)
save(name, out)
