"""Contribution 1, conservative FNO: project each prediction onto the set of states with the
conserved quantities of its input, and measure what that does to accuracy and to error growth.

Invariants (periodic domains; each checked on the reference data before use, results/...json
keeps the truth's own drift next to the models'):
  mean              advection, heat, viscous and inviscid Burgers, KdV, KS: mean(u) is conserved
  mean + L2 norm    advection, KdV: also sum(u^2)
  wave means        mean(u_t) is conserved and mean(u) grows by T mean(u_t)
  mass              NLS: sum(re^2 + im^2)
Projection (the nearest state in L2 with the right invariants):
  mean:   u <- u - mean(u) + m0
  + norm: then u <- m0 + a (u - m0), a chosen so sum(u^2) matches (mean kept)
  mass:   u <- u * sqrt(M0 / M(u))

Part A: every trained model (all seeds) on its test set, error and invariant drift before and
after the projection. Applied post hoc to models trained without it.
Part B: error growth when the projection is applied at every step of a rollout:
  KS: the hard-tier one-step models, as in E5 (VPT and error curve);
  KdV and NLS: the T-maps applied 10 times from the first 200 test inputs, against reference
  solves at t = T..10T (n_truth grid, self-convergence checked against 2 n_truth).
Writes experiments/results/c1_conservative.json.
"""

from __future__ import annotations

import numpy as np
import torch

from pdebench.analysis import MODELS, by_cell, predict_cached, runs, save, seed_stats
from pdebench.data.generate import _subset, rng_for
from pdebench.data.io import load
from pdebench.data.pdes import SUITE
from pdebench.data.rollout import ROLLOUT, load_rollout
from pdebench.train import load_surrogate

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INVARIANTS = {"advection": "mean+l2", "heat": "mean", "wave": "wave", "burgers_viscous": "mean",
              "burgers_inviscid": "mean", "kdv": "mean+l2", "nls": "mass"}
K_MAPS = 10
VPT_THRESHOLD = 0.4


def invariants(u: np.ndarray, kind: str) -> np.ndarray:
    """(B, C, n) -> (B, k) values of the conserved quantities (wave: mean u_t only)."""
    n = u.shape[-1]
    if kind == "mean":
        return u[:, 0].mean(-1, keepdims=True)
    if kind == "mean+l2":
        return np.stack([u[:, 0].mean(-1), (u[:, 0] ** 2).mean(-1)], axis=1)
    if kind == "wave":
        return u[:, 1].mean(-1, keepdims=True)
    if kind == "mass":
        return (u ** 2).sum(1).mean(-1, keepdims=True)
    raise ValueError(kind)


def project(pred: np.ndarray, u0: np.ndarray, kind: str, T: float = 0.0) -> np.ndarray:
    p = pred.copy()
    if kind in ("mean", "mean+l2"):
        m0 = u0[:, 0].mean(-1, keepdims=True)
        p[:, 0] += m0 - p[:, 0].mean(-1, keepdims=True)
        if kind == "mean+l2":
            target = (u0[:, 0] ** 2).mean(-1, keepdims=True) - m0 ** 2  # variance to match
            dev = p[:, 0] - m0
            a = np.sqrt(np.maximum(target, 0) / np.maximum((dev ** 2).mean(-1, keepdims=True), 1e-30))
            p[:, 0] = m0 + a * dev
    elif kind == "wave":
        mt = u0[:, 1].mean(-1, keepdims=True)
        p[:, 1] += mt - p[:, 1].mean(-1, keepdims=True)
        p[:, 0] += u0[:, 0].mean(-1, keepdims=True) + T * mt - p[:, 0].mean(-1, keepdims=True)
    elif kind == "mass":
        M0 = (u0 ** 2).sum(1).mean(-1)
        M = (p ** 2).sum(1).mean(-1)
        p *= np.sqrt(M0 / np.maximum(M, 1e-30))[:, None, None]
    return p


def rel(pred, true):
    B = len(true)
    return np.linalg.norm((pred - true).reshape(B, -1), axis=1) / np.linalg.norm(true.reshape(B, -1), axis=1)


def drift(u, u0, kind):
    """|I(u) - I(u0)| per invariant, scaled so it reads as a fraction: linear invariants (means)
    by the RMS of u0 (zero-mean fields would make a relative change meaningless), quadratic
    ones (sum of squares, mass) by their initial value."""
    a, b = invariants(u, kind), invariants(u0, kind)
    rms = np.sqrt((u0 ** 2).mean(axis=(1, 2)))[:, None]
    quadratic = {"mean": [False], "mean+l2": [False, True], "wave": [False], "mass": [True]}[kind]
    scale = np.where(quadratic, np.abs(b), rms)
    return np.abs(a - b) / np.maximum(scale, 1e-30)


def part_a() -> dict:
    out = {}
    cells = {**by_cell(runs("experiments/train_core.yaml")), **by_cell(runs("experiments/train_next.yaml"))}
    for pde, kind in INVARIANTS.items():
        te = load(pde, "test", 128)
        T = SUITE[pde].T
        truth_drift = drift(te.uT, te.u0, kind)
        res = {"kind": kind, "truth_drift_max": truth_drift.max(axis=0).tolist(),
               "truth_drift_mean": truth_drift.mean(axis=0).tolist(), "models": {}}
        for m in MODELS:
            before, after, d_before = [], [], []
            for j in sorted(cells.get((pde, m), []), key=lambda j: j["seed"]):
                pred, true = predict_cached(j["out"], pde, 128)
                pp = project(pred, te.u0, kind, T)
                before.append(rel(pred, true).mean())
                after.append(rel(pp, true).mean())
                d_before.append(drift(pred, te.u0, kind).mean(axis=0).tolist())
            if before:
                res["models"][m] = {"error": seed_stats(before), "error_projected": seed_stats(after),
                                    "change": seed_stats([a / b - 1 for a, b in zip(after, before)]),
                                    "invariant_drift": np.mean(d_before, axis=0).tolist()}
                print(f"{pde:17s} {m:9s} {np.mean(before):.3e} -> {np.mean(after):.3e} "
                      f"({100 * (np.mean(after) / np.mean(before) - 1):+.1f}%)  drift {np.mean(d_before, axis=0)}"
                      f"  truth drift {truth_drift.mean(axis=0)}", flush=True)
        out[pde] = res
    return out


@torch.no_grad()
def rollout(net, u0, steps, kind=None, T=0.0):
    x = u0.copy()
    out = [x]
    for _ in range(steps):
        y = net(torch.as_tensor(x, dtype=torch.float32, device=DEV)).double().cpu().numpy()
        if kind:
            y = project(y, x, kind, T)
        out.append(y)
        x = y
    return np.stack(out, axis=1)


def vpt(err, dt):
    over = err > VPT_THRESHOLD
    first = np.where(over.any(axis=1), over.argmax(axis=1), err.shape[1])
    return (first - 1).clip(min=0) * dt


def err_curve(pred, true):
    B, K = true.shape[:2]
    return np.linalg.norm((pred - true).reshape(B, K, -1), axis=-1) / np.linalg.norm(true.reshape(B, K, -1), axis=-1)


def part_b_ks() -> dict:
    p = ROLLOUT["ks"]
    true, _ = load_rollout("ks", "test", p.n_store)
    true = true.astype(np.float64)
    u0, K = true[:, 0], true.shape[1] - 1
    print("KS truth mean drift over the record:", float(np.abs(true[:, :, 0].mean(-1) - true[:, :1, 0].mean(-1)).max()))
    cells = by_cell(runs("experiments/train_hard.yaml"))
    out = {}
    for m in MODELS:
        rows = {"plain": [], "projected": []}
        curves = {"plain": [], "projected": []}
        for j in sorted(cells.get(("ks", m), []), key=lambda j: j["seed"]):
            net, _ = load_surrogate(j["out"], DEV)
            net.eval()
            for key, kind in (("plain", None), ("projected", "mean")):
                e = err_curve(rollout(net, u0, K, kind), true)
                rows[key].append(float(np.median(vpt(e, p.dt_save))))
                curves[key].append(np.median(e, axis=0).tolist())
            print(f"ks {m:9s} s{j['seed']}  VPT {rows['plain'][-1]:.0f} -> {rows['projected'][-1]:.0f}", flush=True)
        out[m] = {"vpt": {k: seed_stats(v) for k, v in rows.items()},
                  "error_curve_median": {k: np.mean(v, axis=0).tolist() for k, v in curves.items()}}
    return out


def part_b_maps() -> dict:
    cells = {**by_cell(runs("experiments/train_core.yaml")), **by_cell(runs("experiments/train_next.yaml"))}
    out = {}
    for name in ("kdv", "nls"):
        pde, kind = SUITE[name], INVARIANTS[name]
        s = _subset(pde.sampler(rng_for(0, "test", name), 1000), 200)
        u0 = pde.initial_state(s, 128)
        assert np.allclose(u0, load(name, "test", 128).u0[:200], atol=1e-6)
        times = [pde.T * k for k in range(1, K_MAPS + 1)]
        ref = pde.restrict(pde.reference(s, pde.n_truth, times), 128)  # (B, K, C, 128)
        ref2 = pde.restrict(pde.reference(_subset(s, 4), 2 * pde.n_truth, times[-1:]), 128)
        conv = float(rel(ref[:4, -1], ref2[:, 0]).max())
        true = np.concatenate([u0[:, None], ref], axis=1)
        tdrift = float(drift(ref[:, -1], u0, kind).max())
        print(f"{name}: reference self-convergence at t = {times[-1]}: {conv:.1e}; truth invariant drift {tdrift:.1e}")
        res = {"times": times, "self_convergence": conv, "truth_drift_max": tdrift, "models": {}}
        for m in MODELS:
            curves = {"plain": [], "projected": []}
            for j in sorted(cells.get((name, m), []), key=lambda j: j["seed"]):
                net, _ = load_surrogate(j["out"], DEV)
                net.eval()
                for key, k in (("plain", None), ("projected", kind)):
                    curves[key].append(err_curve(rollout(net, u0, K_MAPS, k, pde.T), true).mean(axis=0).tolist())
            if curves["plain"]:
                res["models"][m] = {k: {"mean": np.mean(v, axis=0).tolist(), "min": np.min(v, axis=0).tolist(),
                                        "max": np.max(v, axis=0).tolist()} for k, v in curves.items()}
                a, b = res["models"][m]["plain"]["mean"], res["models"][m]["projected"]["mean"]
                print(f"{name} {m:9s} after 1 map {a[1]:.2e} -> {b[1]:.2e}; after {K_MAPS} {a[-1]:.2e} -> {b[-1]:.2e}",
                      flush=True)
        out[name] = res
    return out


if __name__ == "__main__":
    result = {"single_step": part_a(), "ks_rollout": part_b_ks(), "map_rollouts": part_b_maps()}
    print("wrote", save("c1_conservative", result))
