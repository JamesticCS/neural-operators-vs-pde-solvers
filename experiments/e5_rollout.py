"""E5: autoregressive rollouts on Kuramoto-Sivashinsky (chaotic) and Gray-Scott (patterns).

Every trained one-step model is rolled out from the first saved state of each test
trajectory and compared with the reference at every saved time. Reported per model
(over seeds):
  * error curve: median over trajectories of the relative L2 error at each step;
  * valid prediction time (VPT): first time the relative L2 error exceeds 0.4 (the end of
    the record if never); for KS also in Lyapunov times (lambda = 0.048, C++ test);
  * stability: fraction of rollouts that blow up (non-finite or max |u| > 10x the data range)
    over a long horizon (KS: 1000 steps, 5x the reference record);
  * statistics (KS only, where the trajectory is unpredictable but its statistics are not):
    over steps 500-1000 of the long rollout vs the reference attractor, the log-spectral
    distance (mean |log10 E_pred(k) - log10 E_true(k)| over modes 1-20) and the 1-Wasserstein
    distance between the distributions of u values.

Baselines on the same footing:
  * chaos floor (KS): the reference solver itself started from the true state plus a
    perturbation of the size of each model's median one-step error. Its VPT is what any
    one-step map of that accuracy could hope for; the gap to the model's VPT is error that
    accumulates beyond chaos alone;
  * cheap classical solvers: KS on 32 points, and on 64 points with a 0.25 step; Gray-Scott
    on 64^2 and 128^2 points (the reference uses 256^2);
  * persistence: u(t) = u(0).

    python experiments/e5_rollout.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wasserstein_distance

import pdesolvers
from pdebench.analysis import MODELS, by_cell, runs, save, seed_stats
from pdebench.data.rollout import GS_PARAMS, ROLLOUT, load_rollout, refine
from pdebench.train import load_surrogate

LYAPUNOV = 0.048
VPT_THRESHOLD = 0.4
KS_LONG = 1000
CONFIG = "experiments/train_hard.yaml"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rel_err(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(B, K, ...) -> (B, K) relative L2 per trajectory and step."""
    B, K = true.shape[:2]
    d = np.linalg.norm((pred - true).reshape(B, K, -1), axis=-1)
    return d / np.linalg.norm(true.reshape(B, K, -1), axis=-1)


def vpt(err: np.ndarray, dt: float) -> np.ndarray:
    """(B, K) -> time of the first step whose error exceeds the threshold (record end if none)."""
    over = err > VPT_THRESHOLD
    first = np.where(over.any(axis=1), over.argmax(axis=1), err.shape[1])
    return (first - 1).clip(min=0) * dt


@torch.no_grad()
def model_rollout(net, u0: np.ndarray, steps: int) -> np.ndarray:
    net.eval()
    x = torch.as_tensor(u0, dtype=torch.float32, device=device)
    out = [x.cpu().numpy()]
    for _ in range(steps):
        x = net(x)
        out.append(x.cpu().numpy())
    return np.stack(out, axis=1).astype(np.float64)


def solver_rollout(make, u0: np.ndarray, steps: int, dt: float, n: int, dims: int) -> np.ndarray:
    """Classical solver on n points from stored states u0 (B, C, m[, m]); result back on m points."""
    m = u0.shape[-1]
    x = refine(u0, n, dims) if n > m else _truncate(u0, n, dims)
    B = len(x)
    solver = make(n)

    def back(s):  # to the stored grid
        if n < m:
            return refine(s, m, dims)
        r = n // m
        return s[..., ::r] if dims == 1 else s[..., ::r, ::r]

    out = [back(x)]
    for _ in range(steps):  # step by step: a full 2D trajectory batch would not fit in memory
        x = solver.trajectories(x.reshape(B, -1), [dt], int(os.environ.get("PDE_THREADS", "0"))).reshape(x.shape)
        out.append(back(x))
    return np.stack(out, axis=1)


def _truncate(u: np.ndarray, n: int, dims: int) -> np.ndarray:
    """Spectral truncation to n points per direction (keeps modes below n/2)."""
    m = u.shape[-1]
    if dims == 1:
        uh = np.fft.rfft(u, axis=-1)[..., : n // 2]
        out = np.zeros(u.shape[:-1] + (n // 2 + 1,), complex)
        out[..., : n // 2] = uh
        return np.fft.irfft(out, n, axis=-1) * (n / m)
    uh = np.fft.rfft2(u, axes=(-2, -1))
    h = n // 2
    out = np.zeros(u.shape[:-2] + (n, h + 1), complex)
    out[..., :h, :h] = uh[..., :h, :h]
    out[..., n - h + 1 :, :h] = uh[..., m - h + 1 :, :h]
    return np.fft.irfft2(out, (n, n), axes=(-2, -1)) * (n / m) ** 2


def ks_statistics(u: np.ndarray, ref_spectrum: np.ndarray, ref_values: np.ndarray) -> dict:
    """u (B, K, 1, n) of a long rollout; statistics over its second half."""
    tail = u[:, u.shape[1] // 2 :, 0]
    if not np.all(np.isfinite(tail)):
        return {"log_spectral_distance": float("nan"), "wasserstein": float("nan")}
    spec = (np.abs(np.fft.rfft(tail, axis=-1)) ** 2).mean(axis=(0, 1))[1:21]
    lsd = float(np.mean(np.abs(np.log10(spec) - np.log10(ref_spectrum))))
    w1 = float(wasserstein_distance(tail.ravel()[::7], ref_values))
    return {"log_spectral_distance": lsd, "wasserstein": w1}


def summarise(err: np.ndarray, dt: float, blowup: np.ndarray, extra: dict | None = None) -> dict:
    v = vpt(np.nan_to_num(err, nan=np.inf), dt)
    return {"error_curve_median": np.median(np.nan_to_num(err, nan=np.inf), axis=0).tolist(),
            "vpt": v.tolist(), "vpt_median": float(np.median(v)), "blowup_fraction": float(blowup.mean()),
            **(extra or {})}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdes", nargs="*", default=list(ROLLOUT))
    ap.add_argument("--out", default="e5_rollout")
    args = ap.parse_args(argv)
    results = {}
    cells = by_cell(runs(CONFIG)) if Path(CONFIG).exists() else {}
    for name in args.pdes:
        p = ROLLOUT[name]
        true, _ = load_rollout(name, "test", p.n_store)
        true = true.astype(np.float64)
        u0, K = true[:, 0], true.shape[1] - 1
        scale = np.abs(true).max()
        res = {"dt_save": p.dt_save, "steps": K, "trajectories": len(true)}
        ref_spec = ref_vals = None
        if name == "ks":
            tr, _ = load_rollout(name, "train", p.n_store)
            ref_spec = (np.abs(np.fft.rfft(tr[:, :, 0], axis=-1)) ** 2).mean(axis=(0, 1))[1:21]
            ref_vals = tr[:, :, 0].ravel()[::97].astype(np.float64)

        for model in MODELS:
            per_seed = []
            for j in sorted(cells.get((name, model), []), key=lambda j: j["seed"]):
                net, _ = load_surrogate(j["out"], device)
                horizon = KS_LONG if name == "ks" else K
                pred = model_rollout(net, u0, horizon)
                blow = ~np.isfinite(pred).all(axis=tuple(range(1, pred.ndim))) | (
                    np.nan_to_num(np.abs(pred), nan=np.inf).reshape(len(pred), -1).max(axis=1) > 10 * scale)
                err = rel_err(pred[:, : K + 1], true)
                one_step = float(np.median(err[:, 1]))
                extra = {"seed": j["seed"], "one_step_error_median": one_step}
                if name == "ks":
                    extra.update(ks_statistics(pred, ref_spec, ref_vals))
                    # chaos floor at this model's one-step accuracy
                    rng = np.random.default_rng(j["seed"])
                    noise = rng.standard_normal(u0.shape)
                    noise *= one_step * np.linalg.norm(u0.reshape(len(u0), -1), axis=1)[:, None, None] / \
                        np.linalg.norm(noise.reshape(len(u0), -1), axis=1)[:, None, None]
                    floor = solver_rollout(p.solver, u0 + noise, K, p.dt_save, p.n_truth, 1)
                    extra["chaos_floor_vpt_median"] = float(np.median(vpt(rel_err(floor, true), p.dt_save)))
                per_seed.append(summarise(err, p.dt_save, blow, extra))
                print(f"{name:10s} {model:9s} s{j['seed']}  one-step {one_step:.2e}  VPT {per_seed[-1]['vpt_median']:.0f}"
                      + (f"  chaos floor {extra['chaos_floor_vpt_median']:.0f}" if name == "ks" else "")
                      + f"  blow-up {per_seed[-1]['blowup_fraction']:.2f}", flush=True)
                del net
                torch.cuda.empty_cache()
            if per_seed:
                res[model] = {"per_seed": per_seed,
                              "vpt_median": seed_stats([s["vpt_median"] for s in per_seed]),
                              "one_step": seed_stats([s["one_step_error_median"] for s in per_seed]),
                              "blowup": seed_stats([s["blowup_fraction"] for s in per_seed])}
                if name == "ks":
                    for key in ("log_spectral_distance", "wasserstein", "chaos_floor_vpt_median"):
                        res[model][key] = seed_stats([s[key] for s in per_seed])

        # baselines
        base = {"persistence": summarise(rel_err(np.repeat(u0[:, None], K + 1, axis=1), true), p.dt_save,
                                         np.zeros(len(u0), bool))}
        if name == "ks":
            cheap = {"solver_n32": (lambda n: pdesolvers.KuramotoSivashinsky(n, 22.0, 0.01), 32),
                     "solver_n64_dt0.25": (lambda n: pdesolvers.KuramotoSivashinsky(n, 22.0, 0.25), 64)}
        else:
            g = GS_PARAMS
            cheap = {f"solver_n{n}": (lambda n, dt=dt: pdesolvers.GrayScott2D(n, 1.0, g["Du"], g["Dv"], g["F"], g["k"], dt), n)
                     for n, dt in ((64, 2.0), (128, 1.0))}
        for label, (make, n) in cheap.items():
            traj = solver_rollout(make, u0, K, p.dt_save, n, p.dims)
            blow = ~np.isfinite(traj).all(axis=tuple(range(1, traj.ndim)))
            base[label] = summarise(rel_err(traj, true), p.dt_save, blow)
            print(f"{name:10s} {label:18s} VPT {base[label]['vpt_median']:.0f}", flush=True)
        res["baselines"] = base
        results[name] = res
    results["ks_lyapunov_exponent"] = LYAPUNOV
    results["vpt_threshold"] = VPT_THRESHOLD
    print("wrote", save(args.out, results))


if __name__ == "__main__":
    main()
