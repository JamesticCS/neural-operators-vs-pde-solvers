"""Contribution 2, error indicator: does disagreement between independently trained models
flag the predictions that are wrong?

For every PDE and model, the trained seeds (5) form an ensemble. Per test sample:
  spread s = || std over seeds || / || ensemble mean ||        (no truth needed)
and two deployments are scored against it:
  ensemble   predict with the ensemble mean, indicator = spread of all seeds
  single     predict with seed 0, indicator = spread of seeds 1-4 only (seed 0 is not
             part of its own warning)
Metrics per deployment (mean over test samples where it applies):
  spearman       rank correlation between indicator and actual relative L2 error
  auroc          detecting the worst 10% of predictions (error above the 90th percentile)
  captured@q     share of the total error held by the q% of samples with the highest
                 indicator (q = 10, 20); random flagging captures q%, the oracle (ranking by
                 the true error) is given alongside
  ratio_median   median of error / indicator (how the indicator's scale maps to error)
Writes experiments/results/c2_indicator.json; per-sample indicators and errors for the hybrid
are written to experiments/results/c2_indicator_samples.npz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from pdebench.analysis import by_cell, runs, save
from pdebench.evaluate import predictions

TIERS = {"experiments/train_core.yaml": 128, "experiments/train_next.yaml": 128, "experiments/train_hard.yaml": 64}
QS = (10, 20)


def rel(pred, true):
    B = len(true)
    return np.linalg.norm((pred - true).reshape(B, -1), axis=1) / np.linalg.norm(true.reshape(B, -1), axis=1)


def auroc(score, positive):
    r = rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def captured(score, err, q):
    k = max(1, int(round(len(err) * q / 100)))
    top = np.argsort(-score)[:k]
    oracle = np.argsort(-err)[:k]
    return float(err[top].sum() / err.sum()), float(err[oracle].sum() / err.sum())


def score(ind, err) -> dict:
    pos = err > np.quantile(err, 0.9)
    out = {"spearman": float(spearmanr(ind, err)[0]), "auroc": auroc(ind, pos),
           "error_mean": float(err.mean()), "ratio_median": float(np.median(err / np.maximum(ind, 1e-30)))}
    for q in QS:
        c, o = captured(ind, err, q)
        out[f"captured@{q}"] = c
        out[f"oracle@{q}"] = o
    return out


class Moments:
    """Running mean and variance over ensemble members (one member in memory at a time;
    the 2D Gray-Scott test set is ~200 MB per member)."""

    def __init__(self):
        self.k, self.sum, self.sq = 0, None, None

    def add(self, x):
        x = x.astype(np.float64)
        if self.sum is None:
            self.sum, self.sq = np.zeros_like(x), np.zeros_like(x)
        self.k += 1
        self.sum += x
        self.sq += x * x

    def mean(self):
        return self.sum / self.k

    def spread(self):
        """|| std over members (ddof 1) || / || mean ||, per sample."""
        mu = self.mean()
        var = np.maximum(self.sq - self.k * mu * mu, 0) / (self.k - 1)
        B = mu.shape[0]
        return np.linalg.norm(np.sqrt(var).reshape(B, -1), axis=1) / np.linalg.norm(mu.reshape(B, -1), axis=1)


def main():
    out, samples = {}, {}
    for config, n in TIERS.items():
        cells = by_cell(runs(config))
        for (pde, m), jobs in cells.items():
            jobs = sorted(jobs, key=lambda j: j["seed"])
            if len(jobs) < 3:
                continue
            every, rest, e0, true = Moments(), Moments(), None, None
            for j in jobs:
                p, true, _ = predictions(j["out"], pde, n)
                every.add(p)
                if e0 is None:
                    e0 = rel(p, true)
                else:
                    rest.add(p)
                del p
            s_all = every.spread()
            e_ens = rel(every.mean(), true)
            s_rest = rest.spread()
            del every, rest
            res = {"seeds": len(jobs), "ensemble": score(s_all, e_ens), "single": score(s_rest, e0),
                   "seed0_error_mean": float(e0.mean())}
            out.setdefault(pde, {})[m] = res
            samples[f"{pde}/{m}/spread"] = s_all.astype(np.float32)
            samples[f"{pde}/{m}/error_ensemble"] = e_ens.astype(np.float32)
            samples[f"{pde}/{m}/spread_rest"] = s_rest.astype(np.float32)
            samples[f"{pde}/{m}/error_seed0"] = e0.astype(np.float32)
            a, b = res["ensemble"], res["single"]
            print(f"{pde:17s} {m:9s} ens err {a['error_mean']:.2e} (seed0 {e0.mean():.2e})  "
                  f"rho {a['spearman']:.2f}/{b['spearman']:.2f}  auroc {a['auroc']:.2f}/{b['auroc']:.2f}  "
                  f"top10% holds {100 * a['captured@10']:.0f}% of error (oracle {100 * a['oracle@10']:.0f}%)",
                  flush=True)
    np.savez_compressed(Path("experiments/results/c2_indicator_samples.npz"), **samples)
    print("wrote", save("c2_indicator", out))


if __name__ == "__main__":
    main()
