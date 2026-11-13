"""E5 follow-up (post hoc): the KS long-rollout spectrum mode by mode.

The declared attractor statistic (experiments/e5_rollout.py) is the mean |log10| spectral
ratio over modes 1-20. For every model it came out near 0.9 decades while the value
distribution matched closely. Mode by mode, the models match the reference within a few
percent wherever the energy is (modes 13 and up hold 2e-8 of it). Modes 15-20 sit on a
model noise floor near 1e-6 while the true spectrum falls to ~1e-11, and those few modes
dominate the declared average. This script reports the declared metric split into the
energy-carrying range (1-12) and the dissipative range (13-20), plus the spectra
themselves. Same rollouts as E5: 1000 steps from every test trajectory, statistics over
steps 500-1000, reference from the training trajectories.

    python experiments/e5_ks_spectrum.py
"""

from __future__ import annotations

import numpy as np
import torch

from pdebench.analysis import by_cell, runs, save, seed_stats
from pdebench.data.rollout import ROLLOUT, load_rollout
from pdebench.train import load_surrogate

KS_LONG = 1000
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def rollout(net, u0: np.ndarray, steps: int) -> np.ndarray:
    net.eval()
    x = torch.as_tensor(u0, dtype=torch.float32, device=device)
    out = [x.cpu().numpy()]
    for _ in range(steps):
        x = net(x)
        out.append(x.cpu().numpy())
    return np.stack(out, axis=1).astype(np.float64)


def spectrum(u: np.ndarray) -> np.ndarray:
    """(B, K, n) -> mean energy per mode."""
    return (np.abs(np.fft.rfft(u, axis=-1)) ** 2).mean(axis=(0, 1))


def lsd(spec: np.ndarray, ref: np.ndarray, lo: int, hi: int) -> float:
    return float(np.mean(np.abs(np.log10(spec[lo:hi + 1]) - np.log10(ref[lo:hi + 1]))))


def main():
    p = ROLLOUT["ks"]
    tr, _ = load_rollout("ks", "train", p.n_store)
    te, _ = load_rollout("ks", "test", p.n_store)
    ref = spectrum(tr[:, :, 0].astype(np.float64))
    res = {"reference_spectrum": ref.tolist(),
           "energy_fraction_modes_13_up": float(ref[13:].sum() / ref[1:].sum()), "models": {}}
    print(f"reference: energy fraction in modes >= 13: {res['energy_fraction_modes_13_up']:.1e}")
    cells = by_cell(runs("experiments/train_hard.yaml"))
    for model in ("fno", "deeponet", "unet"):
        per = []
        for j in sorted(cells[("ks", model)], key=lambda j: j["seed"]):
            net, _ = load_surrogate(j["out"], device)
            u = rollout(net, te[:, 0].astype(np.float64), KS_LONG)[:, KS_LONG // 2:, 0]
            s = spectrum(u)
            per.append({"seed": j["seed"], "spectrum": s.tolist(), "lsd_1_20": lsd(s, ref, 1, 20),
                        "lsd_1_12": lsd(s, ref, 1, 12), "lsd_13_20": lsd(s, ref, 13, 20)})
            del net
            torch.cuda.empty_cache()
        res["models"][model] = {"per_seed": per, **{k: seed_stats([q[k] for q in per])
                                                    for k in ("lsd_1_20", "lsd_1_12", "lsd_13_20")}}
        m = res["models"][model]
        print(f"{model:9s} LSD modes 1-20 {m['lsd_1_20']['mean']:.3f}   1-12 {m['lsd_1_12']['mean']:.3f}"
              f"   13-20 {m['lsd_13_20']['mean']:.2f}", flush=True)
    print("wrote", save("e5_ks_spectrum", res))


if __name__ == "__main__":
    main()
