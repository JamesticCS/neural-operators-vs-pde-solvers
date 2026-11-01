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
Writes experiments/results/e4_physics.json.
"""

import numpy as np

from pdebench.analysis import MODELS, by_cell, predict_cached, runs, save, seed_stats
from pdebench.data.io import load

MEAN_PDES = {"advection", "heat", "burgers_viscous", "burgers_inviscid", "kdv"}
NORM_PDES = {"advection", "kdv"}
MAX_PDES = {"heat", "advection", "burgers_viscous", "burgers_inviscid"}
TV_PDES = {"heat", "burgers_viscous", "burgers_inviscid"}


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
    return m


cells = by_cell(runs())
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
save("e4_physics", out)
