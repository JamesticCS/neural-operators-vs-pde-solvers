"""Checks on the core results that need no retraining.

1. Trivial baselines on the test set: identity (u(T) = u0), the training-mean field,
   and a least-squares linear map fitted on the training set.
2. Each surrogate's error split into Fourier bands: |k| <= 15 (what a 16-mode FNO
   layer acts on) and |k| >= 16, each relative to the norm of the true solution.
3. Correlation between a sample's error and the share of its true solution above mode 15.
4. Per-seed mean and median errors.
Writes experiments/results/diagnose_core.json.
"""

import json
from pathlib import Path

import numpy as np
import yaml

from pdebench.data.io import load
from pdebench.evaluate import predictions, rel_l2_np
from pdebench.queue import expand

K = 16  # FNO keeps k = 0..15


def band(a: np.ndarray, high: bool) -> np.ndarray:
    F = np.fft.rfft(a, axis=-1)
    if high:
        F[..., :K] = 0
    else:
        F[..., K:] = 0
    return np.fft.irfft(F, a.shape[-1], axis=-1)


def norm(a):
    return np.linalg.norm(a.reshape(len(a), -1), axis=1)


cfg = yaml.safe_load(Path("experiments/train_core.yaml").read_text())
jobs = expand(cfg)
out = {}
for pde in dict.fromkeys(j["pde"] for j in jobs):
    tr, te = load(pde, "train", 128), load(pde, "test", 128)
    X, Y = tr.u0.reshape(len(tr.u0), -1), tr.uT.reshape(len(tr.uT), -1)
    Xa = np.hstack([X, np.ones((len(X), 1))])
    W = np.linalg.lstsq(Xa, Y, rcond=None)[0]
    Xt = te.u0.reshape(len(te.u0), -1)
    lin = (np.hstack([Xt, np.ones((len(Xt), 1))]) @ W).reshape(te.uT.shape)
    base = {"identity": rel_l2_np(te.u0, te.uT), "train_mean": rel_l2_np(np.broadcast_to(tr.uT.mean(0), te.uT.shape), te.uT),
            "linear_lstsq": rel_l2_np(lin, te.uT)}
    high_share = norm(band(te.uT, True)) / norm(te.uT)
    res = {"baselines": {k: {"mean": float(v.mean()), "median": float(np.median(v))} for k, v in base.items()},
           "true_above_mode15": {"mean": float(high_share.mean()), "median": float(np.median(high_share))}, "models": {}}
    print(f"\n{pde}: baselines " + "  ".join(f"{k} {v.mean():.2e}" for k, v in base.items())
          + f"   | true above mode 15: mean {high_share.mean():.2e} median {np.median(high_share):.2e}")
    for model in dict.fromkeys(j["model"] for j in jobs):
        per_seed = []
        for j in (j for j in jobs if j["pde"] == pde and j["model"] == model):
            p, t, _ = predictions(j["out"], pde, 128)
            e = rel_l2_np(p, t)
            lo, hi = norm(band(p - t, False)) / norm(t), norm(band(p - t, True)) / norm(t)
            per_ch = [float(rel_l2_np(p[:, c], t[:, c]).mean()) for c in range(t.shape[1])]
            per_seed.append({"seed": j["seed"], "mean": float(e.mean()), "median": float(np.median(e)),
                             "low_band_median": float(np.median(lo)), "high_band_median": float(np.median(hi)),
                             "corr_error_vs_high_share": float(np.corrcoef(e, high_share)[0, 1]),
                             "per_channel_mean": per_ch})
        res["models"][model] = per_seed
        f = lambda key: np.mean([s[key] for s in per_seed])
        print(f"  {model:9s} mean {f('mean'):.2e} median {f('median'):.2e} | band k<=15 {f('low_band_median'):.2e}"
              f" k>=16 {f('high_band_median'):.2e} | corr(err, high share) {f('corr_error_vs_high_share'):+.2f}"
              f" | seeds " + " ".join(f"{s['mean']:.2e}" for s in per_seed))
    out[pde] = res

Path("experiments/results/diagnose_core.json").write_text(json.dumps(out, indent=2))
