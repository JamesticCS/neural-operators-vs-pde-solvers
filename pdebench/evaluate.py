"""Evaluate trained surrogates on the test split at any stored resolution."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .data.io import load, load_pairs
from .train import ROLLOUT_PDES, load_surrogate, predict

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rel_l2_np(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    d = np.linalg.norm((pred - true).reshape(len(true), -1), axis=1)
    return d / np.maximum(np.linalg.norm(true.reshape(len(true), -1), axis=1), 1e-300)


@lru_cache(maxsize=64)
def _test(pde: str, n: int, root: str):
    # trajectory datasets (KS, Gray-Scott): the one-step pairs the surrogate was trained on
    return (load_pairs if pde in ROLLOUT_PDES else load)(pde, "test", n, root)


def checkpoint_path(pde: str, model: str, seed: int = 0, tag: str = "", root: str = "checkpoints") -> Path:
    return Path(root) / pde / f"{model}{'_' + tag if tag else ''}_s{seed}.pt"


def predictions(ckpt: str | Path, pde: str, n: int = 128, data_root: str = "data") -> tuple[np.ndarray, np.ndarray, dict]:
    """(prediction, truth, info) on the test split at resolution n."""
    net, info = load_surrogate(ckpt, DEVICE)
    te = _test(pde, n, data_root)
    return predict(net, te.u0, DEVICE), te.uT, info


def test_errors(ckpt: str | Path, pde: str, n: int = 128, data_root: str = "data") -> np.ndarray:
    pred, true, _ = predictions(ckpt, pde, n, data_root)
    return rel_l2_np(pred, true)
