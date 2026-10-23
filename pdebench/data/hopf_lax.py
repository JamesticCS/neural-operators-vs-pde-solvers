"""Exact entropy solution of inviscid Burgers u_t + (u^2/2)_x = 0 (Hopf-Lax / Lax-Oleinik).

    W(x, t) = min_y [ U0(y) + (x - y)^2 / (2t) ],   U0(y) = int_0^y u0,   u = W_x.

Cell averages follow exactly from W at the cell edges: (W(x_{i+1}) - W(x_i)) / h.
This gives ground truth with no discretisation error at shocks, independent of
the finite-volume solver it is used to validate.
"""

from __future__ import annotations

import numpy as np

from .fields import FourierField, PiecewiseConstant


def _fourier_u0(c: np.ndarray, L: float, y: np.ndarray):
    """u0, u0' and U0 (antiderivative from 0) at points y for one field's coefficients c."""
    k = np.arange(1, c.shape[0])
    w = 2 * np.pi * k / L
    e = np.exp(1j * np.multiply.outer(y, w))  # (..., K)
    ck = c[1:]
    u = c[0].real + np.real(e @ ck)
    du = np.real((e * (1j * w)) @ ck)
    U = c[0].real * y + np.real(((e - 1.0) / (1j * w)) @ ck)
    return u, du, U


def _hopf_lax_fourier(c: np.ndarray, L: float, x: np.ndarray, t: float, grid: int = 4096) -> np.ndarray:
    """W(x, t) for a single Fourier field. x: (P,) edge positions."""
    # coarse search on a uniform y grid covering all characteristic feet
    u_lo_hi = _fourier_u0(c, L, np.linspace(0, L, 1024, endpoint=False))[0]
    umin, umax = u_lo_hi.min(), u_lo_hi.max()
    pad = 0.05 * L + (umax - umin) * t
    y0, y1 = x.min() - umax * t - pad, x.max() - umin * t + pad
    Y = np.linspace(y0, y1, int(np.ceil((y1 - y0) / L * grid)) + 1)
    _, _, UY = _fourier_u0(c, L, Y)
    dy = Y[1] - Y[0]
    lo = np.searchsorted(Y, x - umax * t - 4 * dy) - 1
    hi = np.searchsorted(Y, x - umin * t + 4 * dy) + 1
    width = int(np.max(hi - lo)) + 1
    idx = np.clip(lo[:, None] + np.arange(width)[None, :], 0, len(Y) - 1)
    yw = Y[idx]
    phi = UY[idx] + (x[:, None] - yw) ** 2 / (2 * t)
    # up to two best interior local minima per x (two branches meet at a shock)
    interior = np.zeros_like(phi, dtype=bool)
    interior[:, 1:-1] = (phi[:, 1:-1] <= phi[:, :-2]) & (phi[:, 1:-1] <= phi[:, 2:])
    cand = np.where(interior, phi, np.inf)
    best = np.argsort(cand, axis=1)[:, :2]
    W = np.full(x.shape, np.inf)
    for j in range(best.shape[1]):
        ys = np.take_along_axis(yw, best[:, j : j + 1], axis=1)[:, 0]
        valid = np.isfinite(np.take_along_axis(cand, best[:, j : j + 1], axis=1)[:, 0])
        # Newton on the characteristic equation y + t u0(y) = x, kept inside +-dy
        y = ys.copy()
        for _ in range(8):
            u, du, _ = _fourier_u0(c, L, y)
            g = y + t * u - x
            gp = 1.0 + t * du
            step = np.where(gp > 1e-12, g / np.where(gp > 1e-12, gp, 1.0), 0.0)
            y = np.clip(y - step, ys - dy, ys + dy)
        _, _, Uy = _fourier_u0(c, L, y)
        val = Uy + (x - y) ** 2 / (2 * t)
        W = np.where(valid, np.minimum(W, val), W)
    return W


def _hopf_lax_pwc(xs: np.ndarray, vs: np.ndarray, L: float, x: np.ndarray, t: float) -> np.ndarray:
    """W(x, t) for a periodic step function: exact, piece by piece over 3 periods."""
    breaks = np.concatenate([[0.0], xs, [L]])
    vals = np.concatenate([[vs[-1]], vs])
    mean = np.sum(np.diff(breaks) * vals) / L
    a_list, b_list, v_list, Ua_list = [], [], [], []
    cum = np.concatenate([[0.0], np.cumsum(np.diff(breaks) * vals)])
    for img in (-1, 0, 1):
        a_list.append(breaks[:-1] + img * L)
        b_list.append(breaks[1:] + img * L)
        v_list.append(vals)
        Ua_list.append(cum[:-1] + img * mean * L)
    a, b, v, Ua = (np.concatenate(z) for z in (a_list, b_list, v_list, Ua_list))
    # on piece [a, b]: U0(y) = Ua + v (y - a); Phi is quadratic, minimiser x - v t clipped
    y = np.clip(x[:, None] - v[None, :] * t, a[None, :], b[None, :])
    phi = Ua[None, :] + v[None, :] * (y - a[None, :]) + (x[:, None] - y) ** 2 / (2 * t)
    return phi.min(axis=1)


def burgers_exact_cell_averages(field, n: int, t: float) -> np.ndarray:
    """Exact cell averages of the entropy solution at time t, shape (B, n)."""
    L = field.L
    if t == 0:
        return field.cell_averages(n)
    x = np.arange(n + 1) * L / n
    out = np.zeros((_batch(field), n))
    for b in range(_batch(field)):
        if isinstance(field, FourierField):
            W = _hopf_lax_fourier(field.coeffs[b], L, x, t)
        elif isinstance(field, PiecewiseConstant):
            W = _hopf_lax_pwc(field.jumps[b], field.values[b], L, x, t)
        else:
            raise TypeError(type(field))
        out[b] = np.diff(W) * n / L
    return out


def _batch(field) -> int:
    return field.coeffs.shape[0] if isinstance(field, FourierField) else len(field.jumps)
