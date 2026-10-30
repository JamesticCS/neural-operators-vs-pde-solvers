"""Test-set error of every core run at the training resolution (n=128).

Writes experiments/results/core.json (per-run and per PDE/model summaries) and
prints a table: mean over seeds of the median and mean per-sample relative L2 error,
with the spread over seeds.
"""

import json
from pathlib import Path

import numpy as np
import yaml

from pdebench.evaluate import test_errors
from pdebench.queue import expand

cfg = yaml.safe_load(Path("experiments/train_core.yaml").read_text())
runs, summary = [], {}
for j in expand(cfg):
    e = test_errors(j["out"], j["pde"], 128)
    runs.append({"pde": j["pde"], "model": j["model"], "seed": j["seed"], "mean": float(e.mean()),
                 "median": float(np.median(e)), "p95": float(np.quantile(e, 0.95)), "max": float(e.max())})

pdes = list(dict.fromkeys(r["pde"] for r in runs))
models = list(dict.fromkeys(r["model"] for r in runs))
print(f"{'pde':18s}" + "".join(f"{m:>28s}" for m in models))
for pde in pdes:
    row = f"{pde:18s}"
    for m in models:
        rs = [r for r in runs if r["pde"] == pde and r["model"] == m]
        means = np.array([r["mean"] for r in rs])
        summary[f"{pde}/{m}"] = {"seeds": len(rs), "mean": float(means.mean()), "seed_std": float(means.std(ddof=1)),
                                 "median": float(np.mean([r["median"] for r in rs])),
                                 "p95": float(np.mean([r["p95"] for r in rs]))}
        row += f"   {means.mean():.2e} +- {means.std(ddof=1):.1e} (p95 {summary[f'{pde}/{m}']['p95']:.1e})"
    print(row)

out = Path("experiments/results/core.json")
out.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
