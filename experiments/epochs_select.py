"""Is a 100-epoch budget as good as 200? (validation error only)

Rule, fixed before looking at the results: use 100 epochs for the main runs only if,
for every PDE and model in experiments/epochs.yaml, the mean best validation error
over seeds at 100 epochs is within 5% of the mean at 200 epochs. Otherwise keep 200.
Writes experiments/results/epochs.json.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from pdebench.queue import expand

TOLERANCE = 0.05
cfg = yaml.safe_load(Path("experiments/epochs.yaml").read_text())
vals: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
missing = 0
for j in expand(cfg):
    f = Path(j["out"]).with_suffix(".json")
    if not f.exists():
        missing += 1
        continue
    vals[(j["pde"], j["model"])][j["epochs"]].append(json.loads(f.read_text())["best_val"])
if missing:
    raise SystemExit(f"{missing} runs not finished yet")

rows, ok = [], True
print(f"{'pde':18s} {'model':9s} {'100 ep':>10s} {'200 ep':>10s} {'gap':>7s} {'seed spread @200':>17s}")
for (pde, model), by_ep in sorted(vals.items()):
    a, b = np.mean(by_ep[100]), np.mean(by_ep[200])
    gap = a / b - 1
    spread = (max(by_ep[200]) - min(by_ep[200])) / b
    ok &= gap <= TOLERANCE
    rows.append({"pde": pde, "model": model, "val_100": a, "val_200": b, "gap": gap, "seed_spread_200": spread})
    print(f"{pde:18s} {model:9s} {a:10.3e} {b:10.3e} {gap:+7.1%} {spread:17.1%}")

epochs = 100 if ok else 200
print(f"\n-> main runs use {epochs} epochs")
out = Path("experiments/results/epochs.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"epochs": epochs, "tolerance": TOLERANCE, "rows": rows}, indent=2))
