"""Why DeepONet fails on the Gray-Scott one-step map (experiments/GATES.md, hard tier).

Best achievable test error of a fixed linear output basis, per channel, against the
DeepONet's own train/test error (seed 0):
  * top-p PCA modes of the training targets (p = 128 is the DeepONet's basis size);
  * the span of the trained trunk (its 128 functions plus a constant);
  * Fourier modes |k| <= K per axis (the trunk's frequency cap is K = 8);
  * the same 128-mode floor for the one-step increment, which bounds a residual DeepONet.
CPU only. Writes experiments/results/deeponet_floor.json.

    python experiments/deeponet_floor.py
"""

from __future__ import annotations

import numpy as np
import torch

from pdebench.analysis import save
from pdebench.data.io import load_pairs
from pdebench.train import load_surrogate, predict

CKPT = "checkpoints/gray_scott/deeponet_s0.pt"
N_TRAIN_CHECK = 2000  # training pairs used for the in-sample numbers


def rel(p: np.ndarray, t: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm((p - t).reshape(len(t), -1), axis=1) / np.linalg.norm(t.reshape(len(t), -1), axis=1)))


def errors(p: np.ndarray, t: np.ndarray) -> dict:
    return {"all": rel(p, t), "u": rel(p[:, 0], t[:, 0]), "v": rel(p[:, 1], t[:, 1])}


def pca_basis(A: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    A = A.reshape(len(A), -1).astype(np.float64)
    m = A.mean(0)
    _, V = np.linalg.eigh((A - m).T @ (A - m))
    return m, V[:, ::-1][:, :p]


def project(Y: np.ndarray, bases: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    P = np.zeros_like(Y)
    for c, (m, V) in enumerate(bases):
        T = Y[:, c].reshape(len(Y), -1) - m
        P[:, c] = (T @ V @ V.T + m).reshape(Y[:, c].shape)
    return P


def main():
    tr, te = load_pairs("gray_scott", "train", 64), load_pairs("gray_scott", "test", 64)
    X, Y = te.u0.astype(np.float64), te.uT.astype(np.float64)
    Yt = tr.uT[:N_TRAIN_CHECK].astype(np.float64)
    res = {"persistence": errors(X, Y), "pca": {}, "fourier": {}}

    for p in (128, 512, 2000):
        bases = [pca_basis(tr.uT[:, c], p) for c in (0, 1)]
        res["pca"][str(p)] = errors(project(Y, bases), Y)
        if p == 128:
            res["pca_128_train_in_sample"] = errors(project(Yt, bases), Yt)

    k = np.fft.fftfreq(64, 1 / 64)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    F = np.fft.fft2(Y)
    for K in (4, 8, 16):
        mask = (abs(KX) <= K) & (abs(KY) <= K)
        res["fourier"][str(K)] = {"modes": int(mask.sum()), **errors(np.fft.ifft2(F * mask).real, Y)}

    net, _ = load_surrogate(CKPT, torch.device("cpu"))
    pred = predict(net, te.u0, "cpu")
    res["deeponet_test"] = errors(pred, Y)
    res["deeponet_train"] = errors(predict(net, tr.u0[:N_TRAIN_CHECK], "cpu"), Yt)
    mask8 = (abs(KX) <= 8) & (abs(KY) <= 8)
    low = np.fft.ifft2((np.fft.fft2(pred) - F) * mask8).real
    res["deeponet_error_energy_in_k_le_8"] = float((low ** 2).sum() / ((pred - Y) ** 2).sum())

    with torch.no_grad():
        m = net.model
        t = m.trunk_act(m.trunk(m.trunk_features(64, 64, "cpu"))).double().numpy()
    Q, _ = np.linalg.qr(np.concatenate([t, np.ones((len(t), 1))], 1))
    T = Y.reshape(len(Y), 2, -1)
    res["trained_trunk_span"] = errors((T @ Q @ Q.T).reshape(Y.shape), Y)

    # residual DeepONet bound: 128-mode floor of the increment u(t_k+1) - u(t_k)
    D = Y - X
    bases = [pca_basis((tr.uT - tr.u0)[:, c], 128) for c in (0, 1)]
    R = D - project(D, bases)
    nR = np.linalg.norm(R.reshape(len(R), -1), axis=1)
    res["increment_pca_128"] = {
        "relative_to_field": float(np.mean(nR / np.linalg.norm(Y.reshape(len(Y), -1), axis=1))),
        "relative_to_increment": float(np.mean(nR / np.linalg.norm(D.reshape(len(D), -1), axis=1)))}

    for key, v in res.items():
        print(f"{key:34s} {v}")
    print("wrote", save("deeponet_floor", res))


if __name__ == "__main__":
    main()
