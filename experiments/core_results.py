"""Test-set error of every run of a tier at its training resolution (128 for the 1D tiers, 64 for the hard tier).

Writes experiments/results/core.json (per-run and per PDE/model summaries) and
prints a table: mean over seeds of the median and mean per-sample relative L2 error,
with the spread over seeds.

    python experiments/core_results.py                                  # core tier -> core.json
    python experiments/core_results.py experiments/train_next.yaml next  # next tier -> next.json
    python experiments/core_results.py experiments/train_hard.yaml hard  # hard tier -> hard.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from pdebench.evaluate import test_errors
from pdebench.queue import expand

config, name = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("experiments/train_core.yaml", "core")
cfg = yaml.safe_load(Path(config).read_text())
runs, summary = [], {}
for j in expand(cfg):
    meta = json.loads(Path(j["out"]).with_suffix(".json").read_text())
    e = test_errors(j["out"], j["pde"], meta.get("train_res", 128))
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

out = Path(f"experiments/results/{name}.json")
out.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
