"""Pick each model's learning rate per new problem (darcy, ks, gray_scott) from the
tune_hard sweep, on validation error only. Writes experiments/results/tune_hard.json."""

import json
from collections import defaultdict
from pathlib import Path

root = Path("checkpoints/tune_hard")
scores: dict = defaultdict(lambda: defaultdict(dict))
for f in sorted(root.glob("*/*.json")):
    info = json.loads(f.read_text())
    scores[info["pde"]][info["model"]][info["lr"]] = info["best_val"]

result = {}
for pde, by_model in sorted(scores.items()):
    result[pde] = {}
    for model, table in sorted(by_model.items()):
        best = min(table, key=table.get)
        edge = best in (min(table), max(table))
        result[pde][model] = {"lr": best, "val": table, "on_grid_edge": edge}
        print(f"{pde:11s} {model:9s} " + "  ".join(f"lr={lr:.1e}: {v:.3e}" for lr, v in sorted(table.items()))
              + f"   -> {best:.1e}" + ("   (edge of grid: extend it)" if edge else ""))

out = Path("experiments/results/tune_hard.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
