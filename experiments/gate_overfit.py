"""Phase-4 pipeline gate (amended 2026-10-29, see experiments/GATES.md).

Can every model fit 64 training samples of every core PDE almost exactly? A model
that can't has a bug or a capacity problem, which would make its benchmark numbers
meaningless; one that can, but tests badly, has a genuine generalisation result.
Same settings as the core runs (tuned lr, OneCycle, batch 64) for 2000 steps.
Writes experiments/results/gate_overfit.json.
"""

import json
from pathlib import Path

from pdebench.train import train

PDES = ["burgers_viscous", "burgers_inviscid", "kdv", "heat", "advection", "wave"]
LR = {m: v["lr"] for m, v in json.loads(Path("experiments/results/tune.json").read_text()).items()}
PASS = 1e-2  # final training relative L2 on the 64 samples

rows, ok = [], True
for pde in PDES:
    for model in ("fno", "deeponet", "unet"):
        info = train(pde, model, seed=0, n_train=64, epochs=2000, batch_size=64, lr=LR[model], verbose=False)
        final = info["history"][-1]["train"]
        rows.append({"pde": pde, "model": model, "train_rel_l2": final, "pass": final < PASS})
        ok &= final < PASS
        print(f"{pde:18s} {model:9s} train rel L2 on 64 samples {final:.2e}  {'ok' if final < PASS else 'FAIL'}", flush=True)
Path("experiments/results/gate_overfit.json").write_text(json.dumps({"threshold": PASS, "all_pass": bool(ok), "rows": rows}, indent=2))
print("all pass" if ok else "SOME FAIL")
