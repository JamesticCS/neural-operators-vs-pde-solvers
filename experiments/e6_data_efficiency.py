"""E6 data efficiency: test error against the number of training samples.

n_train = 300, 1000, 3000 from experiments/data_efficiency.yaml; n_train = 10000 is the core
run (seeds 0-2 of train_core.yaml), as declared in that config. Per run: mean relative L2
over the 1000 test samples; per cell: mean +- std over 3 seeds. The scaling exponent is the
least-squares slope of log(error) against log(n_train) over the four sizes, and over the
last two (3000 -> 10000) to show whether it is levelling off. Inviscid Burgers also gets the
error split by initial-condition family (smooth GRF vs step functions).
Writes experiments/results/e6_data_efficiency.json.
"""

import numpy as np

from pdebench.analysis import MODELS, predict_cached, rel_l2, runs, save, seed_stats
from pdebench.data.io import load

SIZES = (300, 1000, 3000, 10000)
PDES = ("heat", "burgers_viscous", "burgers_inviscid", "kdv")

cells: dict[tuple, list[dict]] = {}
for j in runs("experiments/data_efficiency.yaml"):
    cells.setdefault((j["pde"], j["model"], j["n_train"]), []).append(j)
for j in runs("experiments/train_core.yaml"):
    if j["pde"] in PDES and j["seed"] in (0, 1, 2):
        cells.setdefault((j["pde"], j["model"], 10000), []).append(j)

out = {"sizes": list(SIZES), "pdes": {}}
for pde in PDES:
    fam = load(pde, "test", 128).meta.get("family")
    res = {}
    for model in MODELS:
        row, fam_rows = {}, {}
        for n in SIZES:
            errs, by_fam = [], {"grf": [], "steps": []}
            for j in sorted(cells.get((pde, model, n), []), key=lambda j: j["seed"]):
                e = rel_l2(*predict_cached(j["out"], pde, 128))
                errs.append(e.mean())
                if fam is not None:
                    by_fam["grf"].append(e[fam == 0].mean())
                    by_fam["steps"].append(e[fam == 1].mean())
            row[n] = seed_stats(errs)
            if fam is not None:
                fam_rows[n] = {k: seed_stats(v) for k, v in by_fam.items()}
        means = np.array([row[n]["mean"] for n in SIZES])
        slope = float(np.polyfit(np.log(SIZES), np.log(means), 1)[0])
        tail = float(np.log(means[-1] / means[-2]) / np.log(SIZES[-1] / SIZES[-2]))
        res[model] = {"error": {str(n): row[n] for n in SIZES}, "slope": slope, "slope_3k_10k": tail}
        if fam_rows:
            res[model]["by_family"] = {str(n): fam_rows[n] for n in SIZES}
        print(f"{pde:17s} {model:9s} " + "  ".join(f"{m:.2e}" for m in means) +
              f"   slope {slope:+.2f}  (3k->10k {tail:+.2f})", flush=True)
        if fam_rows:
            for k in ("grf", "steps"):
                print(f"{'':17s} {'  ' + k:9s} " + "  ".join(f"{fam_rows[n][k]['mean']:.2e}" for n in SIZES))
    out["pdes"][pde] = res

print("wrote", save("e6_data_efficiency", out))
