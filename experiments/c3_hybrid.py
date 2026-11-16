"""Contribution 3, hybrid: answer with the surrogate, and hand the predictions the error
indicator flags back to the classical solver.

Needs results/c2_indicator_samples.npz (per-sample indicator and error) and
results/e2_timing.json (times). Uses the E2 test subset (every 5th 1D test sample; all 200
Darcy samples) so that times and errors refer to the same cases.

Deployment: the 5-seed ensemble mean, flagged by its spread (indicator "ensemble" in C2).
The fallback is the classical solver on the cheapest E2 grid whose mean error is at most a
tenth of the ensemble's (the finest grid if none is); its per-sample error is computed here.
Grids coarser than the comparison grid (128 in 1D, 64 for Darcy) are not used as fallbacks.
A hybrid point is "dominated" when some solver grid alone is at least as cheap and at least as
accurate. For a flagged fraction f of queries (highest spread first):
  error(f) = mean over samples of (solver error if flagged else surrogate error)
  cost(f)  = 5 x t_surrogate + f x t_solver          (per query, batched regime, GPU)
against two references: random flagging (same cost, no indicator) and an oracle that flags
by the true error. Reported relative to the solver alone (error and cost at f = 1 for the
solver means cost t_solver, error = solver error).
Writes experiments/results/c3_hybrid.json.
"""

from __future__ import annotations

import json

import numpy as np

from pdebench.analysis import rel_l2, save
from pdebench.data import darcy
from pdebench.data.generate import rng_for
from pdebench.data.io import load
from pdebench.data.pdes import SUITE

FRACTIONS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
IDX_1D = np.arange(0, 1000, 5)


def solver_errors(pde: str, n: int) -> np.ndarray:
    if pde == "darcy":
        psi = darcy.grf_2d(darcy.rng_for(0, "test"), 200)
        u = darcy.pdesolvers.darcy(darcy.coefficient(psi, n), np.ones((n, n)), 1e-10, 0)
        return rel_l2(darcy.block_average(u, 64)[:, None], load("darcy", "test", 64).uT)
    p = SUITE[pde]
    s = p.sampler(rng_for(0, "test", pde), 1000)
    u0 = p.initial_state(s, n)[IDX_1D].reshape(len(IDX_1D), -1)
    u = p.solver(n).trajectories(u0, [p.T], 0).reshape(len(IDX_1D), len(p.channels), n)
    return rel_l2(p.restrict(u, 128), load(pde, "test", 128).uT[IDX_1D])


def curve(order, e_sur, e_sol):
    out = []
    for f in FRACTIONS:
        k = int(round(f * len(e_sur)))
        flagged = np.zeros(len(e_sur), bool)
        flagged[order[:k]] = True
        out.append(float(np.where(flagged, e_sol, e_sur).mean()))
    return out


def main():
    e2 = json.loads(open("experiments/results/e2_timing.json").read())
    smp = np.load("experiments/results/c2_indicator_samples.npz")
    out = {"fractions": list(FRACTIONS), "pdes": {}}
    for pde, d in e2["pdes"].items():
        cmp_n = 64 if pde == "darcy" else 128
        grids = sorted((g for g in d["solver"] if g["n"] >= cmp_n), key=lambda g: g["n"])
        cache = {}
        res = {"solver_grids": [{k: g[k] for k in ("n", "error", "throughput")} for g in d["solver"]], "models": {}}
        for m, sm in d["surrogates"].items():
            key = f"{pde}/{m}"
            if f"{key}/spread" not in smp:
                continue
            sel = slice(None) if pde == "darcy" else IDX_1D
            spread = smp[f"{key}/spread"][sel].astype(float)
            e_sur = smp[f"{key}/error_ensemble"][sel].astype(float)
            fb = next((g for g in grids if g["error"] <= 0.1 * e_sur.mean()), grids[-1])
            if fb["n"] not in cache:
                cache[fb["n"]] = solver_errors(pde, fb["n"])
            e_sol, t_sol = cache[fb["n"]], fb["throughput"]
            t_sur = 5 * sm["times"]["cuda"]["throughput"]
            ind = curve(np.argsort(-spread), e_sur, e_sol)
            ora = curve(np.argsort(-(e_sur - e_sol)), e_sur, e_sol)
            rnd = [float((1 - f) * e_sur.mean() + f * e_sol.mean()) for f in FRACTIONS]
            cost = [t_sur + f * t_sol for f in FRACTIONS]
            dominated = [any(g["throughput"] <= c and g["error"] <= e for g in d["solver"]) for c, e in zip(cost, ind)]
            res["models"][m] = {"fallback_n": fb["n"], "fallback_error": float(e_sol.mean()), "fallback_time": t_sol,
                                "error_indicator": ind, "error_random": rnd, "error_oracle": ora,
                                "cost": cost, "surrogate_time_ensemble": t_sur,
                                "cost_vs_fallback": [c / t_sol for c in cost], "dominated_by_solver": dominated}
            i10, i20 = FRACTIONS.index(0.1), FRACTIONS.index(0.2)
            print(f"{pde:17s} {m:9s} surrogate {ind[0]:.2e}  flag 10%: {ind[i10]:.2e} (random {rnd[i10]:.2e}, "
                  f"oracle {ora[i10]:.2e})  20%: {ind[i20]:.2e}  fallback n={fb['n']} {e_sol.mean():.2e}  "
                  f"cost at 20% = {cost[i20] / t_sol:.3g} x fallback  dominated {sum(dominated)}/{len(dominated)}",
                  flush=True)
        out["pdes"][pde] = res
    print("wrote", save("c3_hybrid", out))


if __name__ == "__main__":
    main()
