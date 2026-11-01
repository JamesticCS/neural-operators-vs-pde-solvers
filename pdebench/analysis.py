"""Shared helpers for the experiment scripts: which runs exist, cached predictions."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from .evaluate import predictions
from .queue import expand

RESULTS = Path("experiments/results")
MODELS = ("fno", "deeponet", "unet")
LABELS = {"fno": "FNO", "deeponet": "DeepONet", "unet": "U-Net"}


def runs(config: str = "experiments/train_core.yaml") -> list[dict]:
    """Finished runs of a queue config (jobs whose checkpoint exists)."""
    jobs = expand(yaml.safe_load(Path(config).read_text()))
    return [j for j in jobs if Path(j["out"]).exists() and Path(j["out"]).with_suffix(".json").exists()]


def by_cell(jobs: list[dict]) -> dict[tuple[str, str], list[dict]]:
    out: dict[tuple[str, str], list[dict]] = {}
    for j in jobs:
        out.setdefault((j["pde"], j["model"]), []).append(j)
    return out


@lru_cache(maxsize=256)
def predict_cached(ckpt: str, pde: str, n: int = 128) -> tuple[np.ndarray, np.ndarray]:
    pred, true, _ = predictions(ckpt, pde, n)
    return pred, true


def save(name: str, obj) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(obj, indent=1, default=float))
    return path


def load_result(name: str):
    return json.loads((RESULTS / f"{name}.json").read_text())


def rel_l2(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    d = np.linalg.norm((pred - true).reshape(len(true), -1), axis=1)
    return d / np.maximum(np.linalg.norm(true.reshape(len(true), -1), axis=1), 1e-300)


def seed_stats(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "seeds": len(v), "per_seed": v.tolist()}
