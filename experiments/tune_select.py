"""Pick each model's learning rate from the tuning sweep (validation error only).

Score = geometric mean of best validation error over the tuning PDEs. Writes
experiments/results/tune.json, which experiments/train_core.yaml is built from.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path("checkpoints/tune")
scores: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
for f in sorted(root.glob("*/*.json")):
    info = json.loads(f.read_text())
    scores[info["model"]][info["lr"]].append(info["best_val"])

result = {}
for model, by_lr in sorted(scores.items()):
    table = {lr: float(np.exp(np.mean(np.log(v)))) for lr, v in by_lr.items()}
    best = min(table, key=table.get)
    edge = best in (min(table), max(table))
    result[model] = {"lr": best, "geomean_val": table, "on_grid_edge": edge}
    print(f"{model:9s} " + "  ".join(f"lr={lr:.0e}: {s:.3e}" for lr, s in sorted(table.items())) + f"   -> {best:.0e}"
          + ("   (edge of grid: extend it)" if edge else ""))

out = Path("experiments/results/tune.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
