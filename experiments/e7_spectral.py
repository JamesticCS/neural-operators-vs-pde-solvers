"""E7 spectral bias: prediction error by Fourier mode (test set, n=128).

With e = pred - true and u = true (rfft, summed over channels, mean over test samples):
- "error": sqrt(mean |e_k|^2) / sqrt(sum_k mean |u_k|^2), the error in mode k as a share
  of the solution's total norm; plotted against the same normalisation of the true
  spectrum ("true"), so error and signal sit on one scale.
- "relative": sqrt(mean |e_k|^2 / mean |u_k|^2), only where the true mode carries more
  than 1e-12 of the energy (NaN elsewhere: e.g. heat has damped its high modes to ~0
  and a per-mode ratio there is meaningless).
Mean (and min/max) over seeds per model.
Writes experiments/results/e7_spectral.json.
"""

import sys

import numpy as np

from pdebench.analysis import MODELS, by_cell, predict_cached, runs, save

config, name = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("experiments/train_core.yaml", "e7_spectral")
cells = by_cell(runs(config))
out = {}
for pde in dict.fromkeys(p for p, _ in cells):
    entry = {"models": {}}
    for model in MODELS:
        err, rel = [], []
        for j in cells.get((pde, model), []):
            pred, true = predict_cached(j["out"], pde, 128)
            E = (np.abs(np.fft.rfft(pred - true, axis=-1)) ** 2).mean(0).sum(0)
            U = (np.abs(np.fft.rfft(true, axis=-1)) ** 2).mean(0).sum(0)
            total = U.sum()
            err.append(np.sqrt(E / total))
            rel.append(np.where(U > 1e-12 * total, np.sqrt(E / np.maximum(U, 1e-300)), np.nan))
            entry["true"] = np.sqrt(U / total).tolist()
        if err:
            e, r = np.array(err), np.array(rel)
            entry["models"][model] = {"error": {"mean": e.mean(0).tolist(), "min": e.min(0).tolist(), "max": e.max(0).tolist()},
                                      "relative": {"mean": r.mean(0).tolist()}}
            print(f"{pde:17s} {model:9s} error/total at k=1,8,16,32,48: " +
                  " ".join(f"{e.mean(0)[k]:.1e}" for k in (1, 8, 16, 32, 48)) +
                  "  | true: " + " ".join(f"{entry['true'][k]:.1e}" for k in (1, 8, 16, 32, 48)), flush=True)
    out[pde] = entry
save(name, out)
