"""Run a list of training jobs from a YAML file, several at once, skipping finished ones.

    python -m pdebench.queue experiments/train_core.yaml --workers 3

YAML:
    defaults: {epochs: 100, batch_size: 64, lr: 1.0e-3}
    jobs:
      - {pde: heat, model: fno, seeds: [0, 1, 2]}
      - {pde: kdv, model: unet, seeds: [0], n_train: 2000, tag: n2000}
A job is done when its checkpoint .json exists, so an interrupted queue resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


def expand(cfg: dict) -> list[dict]:
    d = cfg.get("defaults", {})
    out = []
    for job in cfg["jobs"]:
        for seed in job.get("seeds", [0]):
            j = {**d, **{k: v for k, v in job.items() if k != "seeds"}, "seed": seed}
            tag = f"_{j['tag']}" if j.get("tag") else ""
            j["out"] = f"{cfg.get('checkpoints', 'checkpoints')}/{j['pde']}/{j['model']}{tag}_s{seed}.pt"
            out.append(j)
    return out


MANIFESTS = Path("runs/queues")


def write_manifest(config: str, jobs: list[dict]) -> Path:
    """Job list as plain JSON, so scripts/progress.py can run with a bare Python."""
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    path = MANIFESTS / f"{Path(config).stem}.jobs.json"
    path.write_text(json.dumps(jobs, indent=1))
    return path


def free_ram_gb() -> float:
    """Physical memory currently available, in GB."""
    if sys.platform == "win32":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "total_page", "avail_page",
                                                  "total_virtual", "avail_virtual", "avail_ext")]

        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.avail / 2**30
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30


def _low_priority() -> dict:
    """Run training below normal priority so the machine stays usable."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    return {"preexec_fn": lambda: os.nice(10)}


def command(j: dict) -> list[str]:
    cmd = [sys.executable, "-m", "pdebench.train", "--pde", j["pde"], "--model", j["model"],
           "--seed", str(j["seed"]), "--out", j["out"]]
    for key, flag in (("epochs", "--epochs"), ("batch_size", "--batch-size"), ("lr", "--lr"), ("n_train", "--n-train"), ("loss", "--loss"),
                      ("val_every", "--val-every")):
        if key in j:
            cmd += [flag, str(j[key])]
    if j.get("model_kwargs"):
        cmd += ["--model-kwargs", json.dumps(j["model_kwargs"])]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel training processes (each needs ~1.1 GB of RAM)")
    ap.add_argument("--min-free-gb", type=float, default=5.0,
                    help="start an extra parallel job only while at least this much RAM is free")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    all_jobs = expand(yaml.safe_load(Path(args.config).read_text()))
    write_manifest(args.config, all_jobs)
    jobs = [j for j in all_jobs if not Path(j["out"]).with_suffix(".json").exists()]
    print(f"{len(jobs)} jobs to run", flush=True)
    if args.dry_run:
        for j in jobs:
            print(" ".join(command(j)))
        return
    running: list[tuple[subprocess.Popen, dict, float]] = []
    pending = iter(jobs)
    failed = 0
    last_start = 0.0
    while True:
        while len(running) < args.workers:
            # A second job waits until the first has finished starting up (its memory
            # is then counted) and only starts if enough RAM stays free for other apps.
            if running and (time.time() - last_start < 60 or free_ram_gb() < args.min_free_gb):
                break
            j = next(pending, None)
            if j is None:
                break
            last_start = time.time()
            log = Path(j["out"]).with_suffix(".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.Popen(command(j), stdout=log.open("w"), stderr=subprocess.STDOUT, **_low_priority())
            running.append((p, j, time.time()))
        if not running:
            break
        time.sleep(2)
        for item in list(running):
            p, j, t0 = item
            if p.poll() is not None:
                running.remove(item)
                status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode})"
                failed += p.returncode != 0
                print(f"{status:10s} {j['pde']:18s} {j['model']:9s} seed {j['seed']} {j.get('tag', '')} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    print(f"done, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
