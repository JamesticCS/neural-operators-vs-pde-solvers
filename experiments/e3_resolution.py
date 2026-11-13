"""E3 resolution transfer: models trained at n=128, tested at n = 64 ... 1024.

FNO is evaluated natively at every n. DeepONet and U-Net are tied to their training
grid: their input is Fourier-resampled to 128 and the output resampled back to n
(inside the models), so their curves measure that pipeline, not native transfer.
The reference at each n is the stored solution at that resolution (point values;
cell averages for inviscid Burgers).
Writes experiments/results/e3_resolution.json.
"""

import sys

import numpy as np

from pdebench.analysis import MODELS, by_cell, predict_cached, rel_l2, runs, save, seed_stats
from pdebench.data.generate import TEST_RES

config, name = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("experiments/train_core.yaml", "e3_resolution")
cells = by_cell(runs(config))
out = {"resolutions": list(TEST_RES), "pdes": {}}
for (pde, model), jobs in cells.items():
    res = {}
    for n in TEST_RES:
        means, medians = [], []
        for j in jobs:
            pred, true = predict_cached(j["out"], pde, n)
            e = rel_l2(pred, true)
            means.append(e.mean())
            medians.append(np.median(e))
        res[str(n)] = {"mean": seed_stats(means), "median": seed_stats(medians)}
    out["pdes"].setdefault(pde, {})[model] = res
    print(f"{pde:17s} {model:9s} " + "  ".join(f"n={n}: {res[str(n)]['mean']['mean']:.2e}" for n in TEST_RES), flush=True)
save(name, out)
