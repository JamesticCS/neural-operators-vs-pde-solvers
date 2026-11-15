"""E2 speed vs accuracy: classical solvers at several grids against the trained surrogates,
and the break-even number of queries once data generation and training are paid for.

Run on a quiet machine: the script first waits until system CPU load stays below 10% for
three minutes in a row, and records the load before each PDE.

Test cases: 200 test samples per PDE (every 5th of the 1000, so both inviscid Burgers
families are equally represented); Darcy uses all 200 of its test samples. The initial
states are regenerated from the dataset seed and checked against the stored test inputs.

Solver points: grids from 64 (32 for Darcy) up to the training-data reference grid. A
solver's answer is compared with the stored truth on the 128 grid (64 for Darcy) when it is
at least that fine, otherwise on its own grid. Surrogates: every trained seed for the error,
seed 0 for the timing.

Two regimes, per sample:
  latency     one query at a time: solver on 1 thread; surrogate with batch 1 on the GPU
              (host -> device -> host included) and on 1 CPU thread.
  throughput  200 queries at once: solver on all cores; surrogate with batch 200 on the GPU
              and on the CPU with PyTorch's default threads.
Each time is the median over repeats (at least 3 unless one repeat exceeds 20 s).

Break-even (per regime, GPU surrogate): offline cost = generation time of the train and val
splits as recorded in the data files + training time of seed 0. The matched solver is the
cheapest solver point whose error is at most the surrogate's mean error. Queries to break
even = offline / (t_matched_solver - t_surrogate); "never" if the surrogate is not faster.

    python experiments/e2_timing.py            # writes experiments/results/e2_timing.json
    python experiments/e2_timing.py --no-wait  # skip the idle check (for a quick test)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import psutil
import torch

from pdebench.analysis import rel_l2, save
from pdebench.data import darcy
from pdebench.data.generate import rng_for
from pdebench.data.io import load
from pdebench.data.pdes import SUITE
from pdebench.train import load_surrogate

PDES_1D = ("advection", "heat", "wave", "burgers_viscous", "burgers_inviscid", "kdv", "allen_cahn", "nls")
MODELS = ("fno", "deeponet", "unet")
N_LAT = 20  # samples timed one by one (single-thread solver)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wait_until_quiet(threshold=10.0, minutes=3):
    calm = 0
    log(f"waiting for CPU load < {threshold}% for {minutes} min")
    while calm < minutes:
        load = psutil.cpu_percent(interval=60)
        calm = calm + 1 if load < threshold else 0
        log(f"  cpu {load:.1f}%  ({calm}/{minutes} calm minutes)")


def timed(fn, budget=20.0, min_rep=3, max_rep=7) -> float:
    fn()  # warm-up (allocations, CUDA kernels, FFT plans)
    ts = []
    while len(ts) < max_rep:
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
        if ts[-1] > budget or (len(ts) >= min_rep and sum(ts) > budget):
            break
    return statistics.median(ts)


def checkpoints(pde: str):
    out = {}
    for m in MODELS:
        seeds = sorted(Path("checkpoints", pde).glob(f"{m}_s[0-9].pt"))
        if seeds:
            out[m] = seeds
    return out


def time_surrogate(path, x: np.ndarray) -> dict:
    res = {}
    for dev in ([DEV] if DEV.type == "cuda" else []) + [torch.device("cpu")]:
        net, _ = load_surrogate(path, dev)
        net.eval()
        sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

        def run(batch):
            with torch.no_grad():
                y = net(torch.as_tensor(batch, dtype=torch.float32, device=dev)).cpu()
            sync()
            return y

        one = x[:1]
        if dev.type == "cpu":
            default = torch.get_num_threads()
            torch.set_num_threads(1)
            lat = min(timed(lambda: run(one), budget=5, min_rep=20, max_rep=50) for _ in range(1))
            torch.set_num_threads(default)
        else:
            lat = timed(lambda: run(one), budget=5, min_rep=20, max_rep=50)
        thr = timed(lambda: run(x), budget=10, min_rep=5, max_rep=20) / len(x)
        res[dev.type] = {"latency": lat, "throughput": thr}
    return res


def surrogate_errors(paths, x, y) -> list[float]:
    errs = []
    for p in paths:
        net, _ = load_surrogate(p, DEV)
        net.eval()
        with torch.no_grad():
            pred = net(torch.as_tensor(x, dtype=torch.float32, device=DEV)).double().cpu().numpy()
        errs.append(float(rel_l2(pred, y).mean()))
    return errs


def offline_cost(pde: str, path, res: int) -> dict:
    gen = 0.0
    with h5py.File(Path("data", pde, f"n{res}.h5")) as f:
        for split in ("train", "val"):
            gen += float(f[split].attrs["generation_seconds"])
    train = json.loads(Path(path).with_suffix(".json").read_text())["train_seconds"]
    return {"generation_seconds": gen, "train_seconds": train, "total": gen + train}


def break_even(solver_pts: list[dict], surr_err: float, t_surr: float, regime: str, offline: float) -> dict:
    ok = [s for s in solver_pts if s["error"] <= surr_err]
    if not ok:
        return {"matched_solver_n": None, "queries": None, "note": "no solver point this inaccurate measured"}
    best = min(ok, key=lambda s: s[regime])
    saving = best[regime] - t_surr
    q = offline / saving if saving > 0 else None
    return {"matched_solver_n": best["n"], "solver_time": best[regime], "saving_per_query": saving,
            "queries": q, "note": "" if q else "surrogate not faster than the matched solver"}


def run_1d(name: str) -> dict:
    pde = SUITE[name]
    s = pde.sampler(rng_for(0, "test", name), 1000)
    idx = np.arange(0, 1000, 5)
    stored = load(name, "test", 128)
    u0_128 = pde.initial_state(s, 128)
    assert np.allclose(u0_128, stored.u0, atol=1e-6), f"{name}: regenerated test inputs differ"
    grids = sorted({64, 128, 256, 512, pde.n_truth})
    truth = {n: load(name, "test", n).uT[idx] for n in (64, 128)}
    pts = []
    for n in grids:
        u0 = pde.initial_state(s, n)[idx].reshape(len(idx), -1)
        solver = pde.solver(n)
        out = {}

        def solve(k, threads):
            out["u"] = solver.trajectories(u0[:k], [pde.T], threads)

        lat = timed(lambda: solve(N_LAT, 1)) / N_LAT
        thr = timed(lambda: solve(len(idx), 0)) / len(idx)
        u = out["u"].reshape(len(idx), len(pde.channels), n)
        cmp_n = 128 if n >= 128 else n
        err = float(rel_l2(pde.restrict(u, cmp_n), truth[cmp_n]).mean())
        pts.append({"n": n, "error": err, "latency": lat, "throughput": thr, "compared_at": cmp_n})
        log(f"  solver n={n:5d}  err {err:.2e}  latency {lat * 1e3:9.3f} ms  throughput {thr * 1e3:9.3f} ms")
    return finish(name, pts, stored.u0[idx], stored.uT[idx], 128)


def run_darcy() -> dict:
    psi = darcy.grf_2d(darcy.rng_for(0, "test"), 200)
    stored = load("darcy", "test", 64)
    assert np.allclose(darcy.coefficient(psi, 64), stored.u0[:, 0], atol=1e-6), "darcy: regenerated test inputs differ"
    truth = {n: load("darcy", "test", n).uT for n in (32, 64)}
    pts = []
    for n in (32, 64, 128, 256):
        a = darcy.coefficient(psi, n)
        f = np.ones((n, n))
        out = {}

        def solve(k, threads):
            out["u"] = darcy.pdesolvers.darcy(a[:k], f, 1e-10, threads)

        lat = timed(lambda: solve(N_LAT, 1)) / N_LAT
        thr = timed(lambda: solve(200, 0)) / 200
        cmp_n = 64 if n >= 64 else n
        err = float(rel_l2(darcy.block_average(out["u"], cmp_n)[:, None], truth[cmp_n]).mean())
        pts.append({"n": n, "error": err, "latency": lat, "throughput": thr, "compared_at": cmp_n})
        log(f"  solver n={n:5d}  err {err:.2e}  latency {lat * 1e3:9.3f} ms  throughput {thr * 1e3:9.3f} ms")
    return finish("darcy", pts, stored.u0, stored.uT, 64)


def finish(name, pts, x, y, res) -> dict:
    out = {"solver": pts, "surrogates": {}}
    for m, paths in checkpoints(name).items():
        errs = surrogate_errors(paths, x, y)
        t = time_surrogate(paths[0], x)
        off = offline_cost(name, paths[0], res)
        e = float(np.mean(errs))
        be = {}
        if "cuda" in t:
            be = {r: break_even(pts, e, t["cuda"][r], r, off["total"]) for r in ("latency", "throughput")}
        out["surrogates"][m] = {"error_mean": e, "error_per_seed": errs, "times": t, "offline": off, "break_even": be}
        g = t.get("cuda", t["cpu"])
        log(f"  {m:9s} err {e:.2e}  gpu latency {g['latency'] * 1e3:7.3f} ms  throughput {g['throughput'] * 1e6:8.2f} us"
            f"  cpu latency {t['cpu']['latency'] * 1e3:7.3f} ms  | break-even "
            + ", ".join(f"{r}: {('%.3g' % v['queries']) if v.get('queries') else '-'}" for r, v in be.items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--pdes", nargs="*", default=list(PDES_1D) + ["darcy"])
    ap.add_argument("--name", default="e2_timing")
    a = ap.parse_args()
    if not a.no_wait:
        wait_until_quiet()
    t_start = time.time()
    meta = {"cpu": psutil.cpu_count(logical=True), "torch_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
    out = {"meta": meta, "pdes": {}}
    for name in a.pdes:
        load_now = psutil.cpu_percent(interval=2)
        log(f"{name}  (system cpu {load_now:.0f}% before start)")
        res = run_darcy() if name == "darcy" else run_1d(name)
        res["cpu_load_before"] = load_now
        out["pdes"][name] = res
        save(a.name, out)  # partial results survive an interruption
    meta["duration_seconds"] = round(time.time() - t_start)
    log("wrote", save(a.name, out))


if __name__ == "__main__":
    main()
