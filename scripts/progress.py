"""Live view of training queues (refreshes every 15 s; Ctrl-C to quit).

    python scripts/progress.py experiments/tune.yaml [experiments/train_core.yaml ...] [--once]

Standard library only, so any Python 3.9+ can run it (it reads the job list the
queue writes to runs/queues/<name>.jobs.json). psutil, if installed, adds CPU load.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def load_jobs(config: str) -> list[dict]:
    manifest = Path("runs/queues") / f"{Path(config).stem}.jobs.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    try:  # no manifest yet: expand the YAML directly (needs pyyaml)
        import yaml

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pdebench.queue import expand

        return expand(yaml.safe_load(Path(config).read_text()))
    except ImportError:
        return []


def ram_gb() -> tuple[float, float] | None:
    if os.name != "nt":
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return (m.ullTotalPhys - m.ullAvailPhys) / 2**30, m.ullTotalPhys / 2**30


EPOCH = re.compile(r"epoch\s+(\d+) train ([\d.e+-]+) val ([\d.e+-]+)(?: elapsed (\d+)s)?")


def fmt(seconds: float) -> str:
    s = int(max(seconds, 0))
    h, m = divmod(s // 60, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s % 60:02d}s"


def system_line() -> str:
    parts = []
    ram = ram_gb()
    if ram:
        parts.append(f"RAM {ram[0]:.1f}/{ram[1]:.1f} GB")
    try:
        import psutil

        parts.append(f"CPU {psutil.cpu_percent(interval=0.5):.0f}%")
    except ImportError:
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
        u, mu, mt, t = (x.strip() for x in out.split(","))
        parts.append(f"GPU {u}%   {int(mu) / 1024:.1f}/{int(mt) / 1024:.1f} GB   {t} C")
    except Exception:
        pass
    return "   |   ".join(parts)


def label(j: dict) -> str:
    extra = f" {j['tag']}" if j.get("tag") else ""
    return f"{j['pde']}/{j['model']}{extra} s{j['seed']}"


def render(configs: list[str]) -> str:
    jobs = []
    for c in configs:
        jobs += load_jobs(c)
    done, running, pending = [], [], []
    now = time.time()
    for j in jobs:
        out = Path(j["out"])
        log = out.with_suffix(".log")
        if out.with_suffix(".json").exists():
            done.append((j, json.loads(out.with_suffix(".json").read_text())))
        elif log.exists() and now - log.stat().st_mtime < 900:
            running.append(j)
        else:
            pending.append(j)

    # time per job, by model, scaled by epochs
    per_epoch: dict[str, list[float]] = {}
    for j, info in done:
        per_epoch.setdefault(j["model"], []).append(info["train_seconds"] / max(info["epochs"], 1))
    all_rates = [r for v in per_epoch.values() for r in v]
    default_rate = sum(all_rates) / len(all_rates) if all_rates else 3.0

    def rate(model: str) -> float:
        v = per_epoch.get(model)
        return sum(v) / len(v) if v else default_rate

    lines = [f"Training progress   ({', '.join(Path(c).name for c in configs)})      {time.strftime('%H:%M:%S')}", ""]
    remaining = 0.0
    run_lines = []
    for j in running:
        log = Path(j["out"]).with_suffix(".log")
        hits = EPOCH.findall(log.read_text(errors="ignore"))
        total = j.get("epochs", 100)
        if hits:
            ep, _, val, el = hits[-1]
            ep = int(ep) + 1
            if el:  # elapsed training time printed by train.py
                left = float(el) / ep * (total - ep)
                per_epoch.setdefault(j["model"], []).append(float(el) / ep)
            else:  # older logs: fall back to the model's typical speed
                left = rate(j["model"]) * (total - ep)
            bar = "#" * int(30 * ep / total) + "-" * (30 - int(30 * ep / total))
            run_lines.append(f"  now: {label(j):34s} epoch {ep:3d}/{total}  val {float(val):.2e}  ~{fmt(left)} left")
            run_lines.append(f"       [{bar}]")
        else:
            left = rate(j["model"]) * total
            run_lines.append(f"  now: {label(j):34s} starting up")
        remaining += left
    remaining += sum(rate(j["model"]) * j.get("epochs", 100) for j in pending)
    remaining /= max(len(running), 1)  # jobs running side by side share the remaining work
    n = len(jobs)
    frac = len(done) / n if n else 1.0
    bar = "#" * int(40 * frac) + "-" * (40 - int(40 * frac))
    lines.append(f"  [{bar}]  {len(done)}/{n} runs done, {len(running)} running, {len(pending)} waiting")
    lines.append(f"  estimated time left: ~{fmt(remaining)}" if (running or pending) else "  all runs finished")
    lines.append(f"  {system_line()}")
    lines.append("")
    lines += run_lines or ["  nothing running right now"]
    lines.append("")
    if done:
        lines.append(f"  {'finished (most recent last)':36s} {'best val error':>14s} {'time':>8s}")
        recent = sorted(done, key=lambda d: Path(d[0]["out"]).with_suffix(".json").stat().st_mtime)[-10:]
        for j, info in recent:
            lines.append(f"  {label(j):36s} {info['best_val']:14.2e} {fmt(info['train_seconds']):>8s}")
    lines.append("")
    lines.append("  (refreshes every 15 s, Ctrl-C to quit; this window uses no Claude tokens)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=float, default=15)
    a = ap.parse_args()
    while True:
        text = render(a.configs)
        if a.once:
            print(text)
            return
        os.system("cls" if os.name == "nt" else "clear")
        print(text, flush=True)
        try:
            time.sleep(a.every)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
