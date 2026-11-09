"""Post hoc ablations on the core PDEs (both declared in experiments/GATES.md before running).

1. FNO Fourier modes {16, 32, 64} on every core PDE, seeds 0-2 (16 = the core runs,
   experiments/fno_modes.yaml for the rest).
2. Wave loss: the core loss (relative L2 over [u, u_t] flattened) vs each channel's
   relative L2 weighted equally (experiments/wave_loss.yaml), every model, seeds 0-2.
   Reported with the flat metric and per channel, because the flat metric is dominated
   by u_t (about 6x larger than u).

Test split at n = 128, mean over samples of the per-sample relative L2, then seed stats.
Writes experiments/results/ablations.json.

    python experiments/ablations.py
"""

from __future__ import annotations

import numpy as np

from pdebench.analysis import MODELS, by_cell, predict_cached, rel_l2, runs, save, seed_stats

SEEDS = (0, 1, 2)


def errors(ckpt: str, pde: str) -> dict:
    pred, true = predict_cached(ckpt, pde)
    out = {"flat": float(rel_l2(pred, true).mean())}
    if true.shape[1] > 1:
        for c in range(true.shape[1]):
            out[f"ch{c}"] = float(rel_l2(pred[:, c], true[:, c]).mean())
    return out


def stats(per_seed: list[dict]) -> dict:
    return {k: seed_stats([s[k] for s in per_seed]) for k in per_seed[0]}


def main():
    core = by_cell(runs("experiments/train_core.yaml"))
    res = {"modes": {}, "wave_loss": {}}

    # 1. FNO modes
    modes = {}
    for j in runs("experiments/fno_modes.yaml"):
        modes.setdefault((j["pde"], int(j["model_kwargs"]["modes"])), []).append(j)
    pdes = list(dict.fromkeys(p for p, _ in core))
    print(f"{'pde':18s}" + "".join(f"{'modes ' + str(m):>24s}" for m in (16, 32, 64)))
    for pde in pdes:
        row, cell = f"{pde:18s}", {}
        for m in (16, 32, 64):
            jobs = [j for j in core.get((pde, "fno"), []) if j["seed"] in SEEDS] if m == 16 else modes.get((pde, m), [])
            if not jobs:
                row += f"{'-':>24s}"
                continue
            s = stats([errors(j["out"], pde) for j in sorted(jobs, key=lambda j: j["seed"])])
            cell[str(m)] = s
            row += f"   {s['flat']['mean']:.2e} +- {s['flat']['std']:.1e}"
        res["modes"][pde] = cell
        print(row, flush=True)

    # 2. wave loss
    pcl = by_cell(runs("experiments/wave_loss.yaml"))
    print(f"\nwave (u, u_t){'':5s}{'flat':>22s}{'u':>22s}{'u_t':>22s}")
    for model in MODELS:
        for label, jobs in (("core", [j for j in core.get(("wave", model), []) if j["seed"] in SEEDS]),
                            ("per-channel", pcl.get(("wave", model), []))):
            if not jobs:
                continue
            s = stats([errors(j["out"], "wave") for j in sorted(jobs, key=lambda j: j["seed"])])
            res["wave_loss"].setdefault(model, {})[label] = s
            print(f"{model:9s}{label:12s}" + "".join(f"   {s[k]['mean']:.2e} +- {s[k]['std']:.1e}"
                                                     for k in ("flat", "ch0", "ch1")), flush=True)
    res["wave_channels"] = ["u", "u_t"]

    # 3. mechanism checks for the modes result (no training)
    res["modes_checks"] = mechanism(core, modes)
    print("wrote", save("ablations", res))


def projection_floor(true: np.ndarray, m: int) -> float:
    """Mean relative L2 of the truth with every mode k >= m removed."""
    th = np.fft.rfft(true, axis=-1)
    th[..., m:] = 0
    return float(rel_l2(np.fft.irfft(th, true.shape[-1], axis=-1), true).mean())


def high_mode_share(pred: np.ndarray, true: np.ndarray, m: int) -> float:
    """Share of the squared error in modes k >= m (all samples and channels)."""
    e = np.abs(np.fft.rfft(pred - true, axis=-1)) ** 2
    e[..., 1:] *= 2  # one-sided spectrum
    return float(e[..., m:].sum() / e.sum())


def mechanism(core: dict, modes: dict) -> dict:
    """Projection floor, where in k the error sits, parameter counts, and FNO-64 across test grids."""
    import torch

    from pdebench.data.generate import TEST_RES
    from pdebench.train import load_surrogate

    out = {}
    for pde in ("advection", "wave", "heat", "kdv"):
        jobs = {16: [j for j in core.get((pde, "fno"), []) if j["seed"] in SEEDS],
                32: modes.get((pde, 32), []), 64: modes.get((pde, 64), [])}
        if not all(jobs.values()):
            continue
        _, true = predict_cached(jobs[16][0]["out"], pde)
        c = {"projection_floor": {str(m): projection_floor(true, m) for m in (16, 32, 64)}, "high_mode_share": {},
             "parameters": {}, "fno64_by_resolution": {}}
        for m, js in jobs.items():
            shares = [high_mode_share(*predict_cached(j["out"], pde), m) for j in js]
            c["high_mode_share"][str(m)] = seed_stats(shares)
            net, _ = load_surrogate(js[0]["out"], torch.device("cpu"))
            c["parameters"][str(m)] = int(sum(p.numel() * (2 if p.is_complex() else 1) for p in net.parameters()))
        for n in TEST_RES:
            c["fno64_by_resolution"][str(n)] = seed_stats(
                [float(rel_l2(*predict_cached(j["out"], pde, n)).mean()) for j in jobs[64]])
        out[pde] = c
        print(f"\n{pde}: projection floor " + "  ".join(f"k<{m}: {v:.2e}" for m, v in c["projection_floor"].items()))
        print("  error share in k >= cutoff " + "  ".join(f"{m}: {s['mean']:.2f}" for m, s in c["high_mode_share"].items()))
        print("  parameters (real) " + "  ".join(f"{m}: {v:,}" for m, v in c["parameters"].items()))
        print("  FNO-64 by test grid " + "  ".join(f"n={n}: {s['mean']:.2e}" for n, s in c["fno64_by_resolution"].items()),
              flush=True)
    return out


if __name__ == "__main__":
    main()
