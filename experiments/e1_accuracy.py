"""E1 accuracy map: test error of every model on every PDE, and how it depends on the
smoothness of the initial condition.

Smoothness variable: the GRF spectral exponent alpha (larger = smoother), binned in
five equal bins over [1.5, 4]. Inviscid Burgers: GRF half binned by alpha, step-function
half reported as its own column. KdV (soliton ICs): binned by the largest soliton speed.
Per cell: median over test samples in the bin, then mean over seeds.
Writes experiments/results/e1_accuracy.json.
"""

import sys

import numpy as np

from pdebench.analysis import MODELS, by_cell, predict_cached, rel_l2, runs, save, seed_stats
from pdebench.data.io import load

ALPHA_BINS = np.linspace(1.5, 4.0, 6)

config, name = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("experiments/train_core.yaml", "e1_accuracy")
cells = by_cell(runs(config))
pdes = list(dict.fromkeys(p for p, _ in cells))
out = {"alpha_bins": ALPHA_BINS.tolist(), "pdes": {}}
for pde in pdes:
    te = load(pde, "test", 128)
    if "alpha" in te.meta:
        groups = {}
        fam = te.meta.get("family")
        grf = np.ones(len(te.u0), bool) if fam is None else fam == 0
        idx = np.clip(np.digitize(te.meta["alpha"], ALPHA_BINS) - 1, 0, len(ALPHA_BINS) - 2)
        for b in range(len(ALPHA_BINS) - 1):
            groups[f"alpha {ALPHA_BINS[b]:.1f}-{ALPHA_BINS[b + 1]:.1f}"] = grf & (idx == b)
        if fam is not None:
            groups["step functions"] = fam == 1
        kind = "alpha"
    else:  # KdV: largest soliton speed
        vmax = te.meta["speeds"].max(axis=1)
        edges = np.quantile(vmax, np.linspace(0, 1, 6))
        groups = {f"max speed {edges[b]:.2f}-{edges[b + 1]:.2f}": (vmax >= edges[b]) & (vmax <= edges[b + 1])
                  for b in range(5)}
        kind = "speed"
    res = {"kind": kind, "groups": list(groups), "count": {g: int(m.sum()) for g, m in groups.items()}, "models": {}}
    for model in MODELS:
        jobs = cells.get((pde, model), [])
        if not jobs:
            continue
        per_seed = {g: [] for g in groups}
        overall_mean, overall_median = [], []
        for j in jobs:
            pred, true = predict_cached(j["out"], pde, 128)
            e = rel_l2(pred, true)
            overall_mean.append(e.mean())
            overall_median.append(np.median(e))
            for g, m in groups.items():
                per_seed[g].append(float(np.median(e[m])))
        res["models"][model] = {"overall_mean": seed_stats(overall_mean), "overall_median": seed_stats(overall_median),
                                "by_group": {g: seed_stats(v) for g, v in per_seed.items()}}
        print(f"{pde:17s} {model:9s} mean {np.mean(overall_mean):.2e}  " +
              "  ".join(f"{np.mean(v):.1e}" for v in per_seed.values()), flush=True)
    out["pdes"][pde] = res
save(name, out)
