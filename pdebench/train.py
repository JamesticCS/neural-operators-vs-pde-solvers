"""Train one surrogate on one PDE.

    python -m pdebench.train --pde heat --model fno --seed 0 [--n-train 10000] [--epochs 200]

Loss is the per-sample relative L2 error in physical units (the metric reported
everywhere). The checkpoint with the best validation error is kept.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data.io import Split, load, load_pairs
from .models import build, count_parameters

DEFAULTS = {
    "fno": {"width": 64, "modes": 16, "layers": 4},
    "deeponet": {"width": 256, "depth": 4, "basis": 128},
    "unet": {"base": 32, "levels": 4},
}
# 2D problems (Darcy): smaller FNO as in Li et al. (width 32, 12 modes); "dim" selects the 2D classes
DEFAULTS_2D = {
    "fno": {"width": 32, "modes": 12, "layers": 4, "dim": 2},
    "deeponet": {"width": 256, "depth": 4, "basis": 128, "dim": 2},
    "unet": {"base": 32, "levels": 4, "dim": 2},
}
TRAIN_RES = {"darcy": 64, "ks": 64, "gray_scott": 64}  # training grid per PDE (default 128)
ROLLOUT_PDES = {"ks", "gray_scott"}  # trajectory datasets: learn the one-step map
# per-PDE architecture settings: 2D models default to walls (Darcy), Gray-Scott is periodic;
# on KS's 64-point grid the DeepONet sensors and U-Net grid match the data (1D default 128)
PDE_MODEL_KWARGS = {
    "gray_scott": {m: {"periodic": True} for m in ("fno", "deeponet", "unet")},
    "ks": {"deeponet": {"sensors": 64}, "unet": {"grid": 64}},
}


class Surrogate(nn.Module):
    """Model plus per-channel input/output normalisation: physical u0 -> physical u(T)."""

    def __init__(self, model: nn.Module, in_mean, in_std, out_mean, out_std):
        super().__init__()
        self.model = model
        for name, v in (("in_mean", in_mean), ("in_std", in_std), ("out_mean", out_mean), ("out_std", out_std)):
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float32).reshape(1, -1, 1))

    def forward(self, u0: torch.Tensor) -> torch.Tensor:
        # buffers are stored as (1, C, 1); add one trailing axis per extra spatial dimension
        view = lambda b: b.reshape(1, -1, *([1] * (u0.dim() - 2)))
        z = self.model((u0 - view(self.in_mean)) / view(self.in_std))
        return z * view(self.out_std) + view(self.out_mean)


def first_n(split: Split, n: int) -> Split:
    """The first n training samples, keeping the share of each initial-condition family.

    Splits generated from several families (inviscid Burgers: smooth fields, then step
    functions) are stored family by family, so a plain slice would hold only the first family.
    Here each family contributes its first floor(n * share) samples, remainders going to the
    first families, so subsets stay nested (300 within 1000 within 3000). Splits without a
    `family` label are drawn i.i.d. and get the plain slice."""
    fam = split.meta.get("family")
    if fam is None or n >= len(fam):
        return split.subset(slice(0, n))
    labels, counts = np.unique(fam, return_counts=True)
    take = n * counts // len(fam)
    take[: n - take.sum()] += 1
    idx = np.concatenate([np.flatnonzero(fam == lab)[:k] for lab, k in zip(labels, take)])
    return split.subset(idx)


def rel_l2(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Per-sample relative L2 over all channels and points."""
    d = (pred - true).flatten(1).norm(dim=1)
    return d / true.flatten(1).norm(dim=1).clamp_min(1e-12)


def rel_l2_per_channel(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Per-sample mean over channels of each channel's relative L2 (every channel weighs the same)."""
    return ((pred - true).norm(dim=-1) / true.norm(dim=-1).clamp_min(1e-12)).mean(dim=1)


LOSSES = {"flat": rel_l2, "per_channel": rel_l2_per_channel}


def defaults(model_name: str, spatial_dims: int) -> dict:
    return dict((DEFAULTS_2D if spatial_dims == 2 else DEFAULTS)[model_name])


def make_surrogate(model_name: str, u0: np.ndarray, uT: np.ndarray, model_kwargs: dict | None = None) -> Surrogate:
    kwargs = {**defaults(model_name, u0.ndim - 2), **(model_kwargs or {})}
    model = build(model_name, u0.shape[1], uT.shape[1], **kwargs)
    axes = (0,) + tuple(range(2, u0.ndim))  # all but the channel axis
    stats = lambda a: (a.mean(axis=axes), a.std(axis=axes) + 1e-8)
    return Surrogate(model, *stats(u0), *stats(uT))


@torch.no_grad()
def predict(model: nn.Module, u0: np.ndarray, device, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(u0), batch):
        x = torch.as_tensor(u0[i : i + batch], dtype=torch.float32, device=device)
        out.append(model(x).double().cpu().numpy())
    return np.concatenate(out)


def train(pde: str, model_name: str, seed: int = 0, n_train: int | None = None, epochs: int = 200,
          batch_size: int = 32, lr: float = 1e-3, weight_decay: float = 1e-4, model_kwargs: dict | None = None,
          data_root: str = "data", out: str | None = None, device: str | None = None, log_every: int = 5,
          verbose: bool = True, loss: str = "flat", val_every: int = 1) -> dict:
    """Train on `loss` (default: relative L2 over all channels); the checkpoint kept and the
    reported validation error always use the flat relative L2."""
    model_kwargs = {**PDE_MODEL_KWARGS.get(pde, {}).get(model_name, {}), **(model_kwargs or {})}
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    res = TRAIN_RES.get(pde, 128)
    loader = load_pairs if pde in ROLLOUT_PDES else load
    tr, va = loader(pde, "train", res, data_root), loader(pde, "val", res, data_root)
    if n_train is not None:
        tr = first_n(tr, n_train)
    net = make_surrogate(model_name, tr.u0, tr.uT, model_kwargs).to(device)
    x = torch.as_tensor(tr.u0, dtype=torch.float32, device=device)
    y = torch.as_tensor(tr.uT, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(x) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=0.1)
    gen = torch.Generator(device=device).manual_seed(seed)
    loss_fn = LOSSES[loss]

    best, best_state, history = math.inf, None, []
    t0 = time.perf_counter()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(x), device=device, generator=gen)
        tot = 0.0
        for i in range(0, len(x), batch_size):
            idx = perm[i : i + batch_size]
            batch_loss = loss_fn(net(x[idx]), y[idx]).mean()
            opt.zero_grad(set_to_none=True)
            batch_loss.backward()
            opt.step()
            sched.step()
            tot += batch_loss.item() * len(idx)
        if ep % val_every and ep != epochs - 1:
            continue  # validate every val_every epochs (and at the end)
        val = float(rel_l2(torch.as_tensor(predict(net, va.u0, device)), torch.as_tensor(va.uT)).mean())
        history.append({"epoch": ep, "train": tot / len(x), "val": val})
        if val < best:
            best = val
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if verbose and ((ep // val_every) % log_every == 0 or ep == epochs - 1):
            print(f"[{pde}/{model_name}/s{seed}] epoch {ep:4d} train {tot / len(x):.3e} val {val:.3e} "
                  f"elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    train_seconds = time.perf_counter() - t0
    net.load_state_dict(best_state)

    info = {
        "pde": pde, "model": model_name, "seed": seed, "n_train": len(x), "epochs": epochs,
        "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay, "loss": loss, "val_every": val_every,
        "model_kwargs": {**defaults(model_name, tr.u0.ndim - 2), **(model_kwargs or {})}, "train_res": res,
        "parameters": count_parameters(net.model), "best_val": best, "train_seconds": train_seconds,
        "device": str(device), "history": history,
    }
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "info": info,
                    "in_channels": tr.u0.shape[1], "out_channels": tr.uT.shape[1]}, out)
        out.with_suffix(".json").write_text(json.dumps({k: v for k, v in info.items() if k != "history"}, indent=2))
    info["surrogate"] = net
    return info


def load_surrogate(path: str | Path, device=None) -> tuple[Surrogate, dict]:
    ck = torch.load(path, map_location=device or "cpu", weights_only=False)
    info = ck["info"]
    model = build(info["model"], ck["in_channels"], ck["out_channels"], **info["model_kwargs"])
    c_in, c_out = ck["in_channels"], ck["out_channels"]
    net = Surrogate(model, np.zeros(c_in), np.ones(c_in), np.zeros(c_out), np.ones(c_out))
    net.load_state_dict(ck["state_dict"])
    return net.to(device or "cpu"), info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pde", required=True)
    ap.add_argument("--model", required=True, choices=sorted(DEFAULTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--loss", default="flat", choices=sorted(LOSSES))
    ap.add_argument("--model-kwargs", default=None, help='JSON, e.g. {"modes": 32}')
    ap.add_argument("--val-every", type=int, default=1, help="validate every k epochs (and at the end)")
    a = ap.parse_args(argv)
    out = a.out or f"checkpoints/{a.pde}/{a.model}_s{a.seed}.pt"
    info = train(a.pde, a.model, a.seed, a.n_train, a.epochs, a.batch_size, a.lr, data_root=a.data, out=out, loss=a.loss,
                 model_kwargs=json.loads(a.model_kwargs) if a.model_kwargs else None, val_every=a.val_every)
    print(f"best val rel L2 {info['best_val']:.3e}  ({info['parameters']} params, {info['train_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
