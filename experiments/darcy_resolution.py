"""Darcy (E3 for the 2D problem): test error of every hard-tier Darcy model on the test
coefficients evaluated at 32^2 ... 256^2 (trained at 64^2; data/darcy, self-convergence of
the references 2.6e-4 on test). Mean per-sample relative L2, then mean +- std over the
5 seeds. Writes experiments/results/darcy_resolution.json.

    python experiments/darcy_resolution.py
"""

from __future__ import annotations

import torch

from pdebench.analysis import MODELS, by_cell, rel_l2, runs, save, seed_stats
from pdebench.data.io import load
from pdebench.train import load_surrogate, predict

RES = (32, 64, 128, 256)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def error(ckpt: str, n: int) -> float:
    te = load("darcy", "test", n)
    net, _ = load_surrogate(ckpt, device)
    batch = max(4, 256 * 64 ** 2 // n ** 2)  # 4 GB GPU: keep activations about constant
    e = float(rel_l2(predict(net, te.u0, device, batch=batch), te.uT).mean())
    del net
    torch.cuda.empty_cache()
    return e


def main():
    cells = by_cell(runs("experiments/train_hard.yaml"))
    out = {"resolutions": list(RES), "models": {}}
    for model in MODELS:
        jobs = sorted(cells[("darcy", model)], key=lambda j: j["seed"])
        res = {str(n): seed_stats([error(j["out"], n) for j in jobs]) for n in RES}
        out["models"][model] = res
        print(f"{model:9s} " + "  ".join(f"n={n}: {res[str(n)]['mean']:.2e} +- {res[str(n)]['std']:.1e}" for n in RES),
              flush=True)
    print("wrote", save("darcy_resolution", out))


if __name__ == "__main__":
    main()
