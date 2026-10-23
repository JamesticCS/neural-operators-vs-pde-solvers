"""Random initial conditions, stored as resolution-independent descriptions.

Every initial condition is a continuous periodic function on [0, L), so it can be
evaluated at any grid size: as point values (spectral solvers) or as exact cell
averages (finite-volume solver). That keeps the input at every test resolution
consistent with the one used for training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Number of Fourier modes in a Gaussian random field. Fixed (not tied to the grid),
# so the same field is exactly representable at every resolution n >= 2 * K_MAX + 1.
K_MAX = 63


@dataclass
class FourierField:
    """u(x) = Re sum_{k=0}^{K} c_k exp(2 pi i k x / L). coeffs has shape (B, K+1)."""

    coeffs: np.ndarray
    L: float

    def points(self, n: int) -> np.ndarray:
        """Point values on x_j = j L / n, shape (B, n)."""
        K = self.coeffs.shape[1] - 1
        if n < 2 * K + 1:
            # coarser grid than the field: point values alias the high modes (by design:
            # that is what sampling the continuous field at n points gives)
            x = np.arange(n) * self.L / n
            k = np.arange(K + 1)
            ph = np.exp(2j * np.pi * np.outer(k, x) / self.L)
            return np.real(self.coeffs @ ph)
        spec = np.zeros((self.coeffs.shape[0], n // 2 + 1), dtype=complex)
        spec[:, : K + 1] = self.coeffs
        spec[:, 1:] *= 0.5  # Re(c e^{ikx}) = (c e^{ikx} + conj) / 2
        return np.fft.irfft(spec * n, n)

    def cell_averages(self, n: int) -> np.ndarray:
        """Exact averages over cells [i L/n, (i+1) L/n), shape (B, n)."""
        K = self.coeffs.shape[1] - 1
        k = np.arange(K + 1)
        h = self.L / n
        # average of exp(i w x) over a cell centred at x_c: exp(i w x_c) sinc(w h / 2)
        w = 2 * np.pi * k / self.L
        factor = np.sinc(w * h / (2 * np.pi))  # np.sinc(z) = sin(pi z)/(pi z)
        xc = (np.arange(n) + 0.5) * h
        ph = np.exp(1j * np.outer(w, xc))
        return np.real((self.coeffs * factor) @ ph)


def gaussian_random_field(
    rng: np.random.Generator,
    batch: int,
    L: float,
    alpha: np.ndarray | float,
    tau: float = 3.0,
    std: float = 1.0,
    mean: float = 0.0,
    k_max: int = K_MAX,
) -> tuple[FourierField, np.ndarray]:
    """Periodic Gaussian random fields with spectrum (tau^2 + k^2)^(-alpha/2).

    alpha is the smoothness exponent (larger = smoother); one value or one per sample.
    Each sample is rescaled to the given standard deviation (over x), so smoothness and
    amplitude are controlled separately. Returns the field and the per-sample alpha.
    """
    alpha = np.broadcast_to(np.asarray(alpha, dtype=float), (batch,)).copy()
    k = np.arange(k_max + 1)
    amp = (tau**2 + k[None, :] ** 2) ** (-alpha[:, None] / 2)
    amp[:, 0] = 0.0
    c = (rng.standard_normal((batch, k_max + 1)) + 1j * rng.standard_normal((batch, k_max + 1))) * amp
    # Parseval: var_x of Re sum c_k e^{ikx} (k >= 1) = sum |c_k|^2 / 2
    s = np.sqrt(0.5 * np.sum(np.abs(c) ** 2, axis=1))
    c *= (std / s)[:, None]
    c[:, 0] = mean
    return FourierField(c, L), alpha


@dataclass
class PiecewiseConstant:
    """Periodic step functions: jumps at sorted positions, value values[i] on [x_i, x_{i+1})."""

    jumps: list[np.ndarray]
    values: list[np.ndarray]
    L: float

    def cell_averages(self, n: int) -> np.ndarray:
        out = np.zeros((len(self.jumps), n))
        edges = np.arange(n + 1) * self.L / n
        for b, (xs, vs) in enumerate(zip(self.jumps, self.values)):
            # antiderivative F(x) = int_0^x u, with u periodic and xs[0] > 0
            breaks = np.concatenate([[0.0], xs, [self.L]])
            vals = np.concatenate([[vs[-1]], vs])  # value on [0, xs[0]) wraps from the last piece
            cum = np.concatenate([[0.0], np.cumsum(np.diff(breaks) * vals)])
            idx = np.clip(np.searchsorted(breaks, edges, side="right") - 1, 0, len(vals) - 1)
            F = cum[idx] + (edges - breaks[idx]) * vals[idx]
            out[b] = np.diff(F) * n / self.L
        return out

    def points(self, n: int) -> np.ndarray:
        x = (np.arange(n) + 0.5) * self.L / n  # cell centres (avoid sampling on a jump)
        out = np.zeros((len(self.jumps), n))
        for b, (xs, vs) in enumerate(zip(self.jumps, self.values)):
            idx = np.searchsorted(xs, x, side="right") - 1  # -1 wraps to the last value
            out[b] = vs[idx]
        return out


def piecewise_constant(rng: np.random.Generator, batch: int, L: float, n_jumps=(2, 6), amp: float = 1.0):
    jumps, values = [], []
    for _ in range(batch):
        m = rng.integers(n_jumps[0], n_jumps[1] + 1)
        xs = np.sort(rng.uniform(0.02 * L, 0.98 * L, m))
        while np.min(np.diff(xs), initial=L) < 0.03 * L:  # keep pieces resolvable
            xs = np.sort(rng.uniform(0.02 * L, 0.98 * L, m))
        jumps.append(xs)
        values.append(rng.uniform(-amp, amp, m))
    return PiecewiseConstant(jumps, values, L)


@dataclass
class SolitonField:
    """Superposition of KdV solitons (c/2) sech^2(sqrt(c)/2 (x - x0)), periodic images summed."""

    speeds: np.ndarray  # (B, m)
    centres: np.ndarray  # (B, m)
    L: float

    def points(self, n: int) -> np.ndarray:
        x = np.arange(n) * self.L / n
        out = np.zeros((self.speeds.shape[0], n))
        for img in (-2, -1, 0, 1, 2):
            z = 0.5 * np.sqrt(self.speeds[:, :, None]) * (x[None, None, :] - self.centres[:, :, None] + img * self.L)
            out += np.sum(0.5 * self.speeds[:, :, None] / np.cosh(z) ** 2, axis=1)
        return out


def random_solitons(rng: np.random.Generator, batch: int, L: float, m: int = 3, c_range=(0.5, 2.5)):
    speeds = rng.uniform(*c_range, size=(batch, m))
    centres = np.zeros((batch, m))
    for b in range(batch):  # well separated: at least L/(2m) apart on the circle
        while True:
            xs = np.sort(rng.uniform(0, L, m))
            gaps = np.diff(np.concatenate([xs, [xs[0] + L]]))
            if gaps.min() > L / (2 * m):
                break
        centres[b] = xs
    return SolitonField(speeds, centres, L)
