"""The PDE suite: domain, parameters, initial-condition distribution and ground truth.

Each entry produces, for a batch of random initial conditions:
  * the initial state at any resolution n (exact evaluation of the IC function), and
  * the reference solution at time T on a fine grid, which is then restricted to
    each target resolution (point subsampling for spectral data, block averaging
    for cell averages).
Times T are chosen relative to the physics (e.g. a few shock-formation times for
Burgers), and are recorded in every file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

import pdesolvers

from .fields import FourierField, gaussian_random_field, piecewise_constant, random_solitons
from .hopf_lax import burgers_exact_cell_averages

ALPHA_RANGE = (1.5, 4.0)  # GRF smoothness exponent, sampled uniformly per sample


@dataclass
class Sample:
    """A batch of initial conditions plus per-sample metadata."""

    fields: list  # one field object per channel (each holds the whole batch)
    meta: dict[str, np.ndarray]
    batch: int


@dataclass
class PDE:
    name: str
    L: float
    T: float
    channels: tuple[str, ...]
    representation: str  # "point" (x_j = j L/n) or "cell" (averages over [jL/n, (j+1)L/n))
    params: dict
    n_truth: int  # reference grid for train/val (stored at 128)
    n_truth_test: int  # reference grid for the test split (stored at 64..1024)
    sampler: Callable[[np.random.Generator, int], Sample]
    solver: Callable[[int], object]  # n -> pdesolvers solver on the reference grid
    exact: Callable | None = None  # optional exact solution (fields, n, t) -> (B, C, n)
    description: str = ""
    extra: dict = field(default_factory=dict)

    # -- evaluation helpers -------------------------------------------------
    def initial_state(self, s: Sample, n: int) -> np.ndarray:
        get = (lambda f: f.cell_averages(n)) if self.representation == "cell" else (lambda f: f.points(n))
        return np.stack([get(f) for f in s.fields], axis=1)

    def restrict(self, u: np.ndarray, n: int) -> np.ndarray:
        """Fine (..., N) -> coarse (..., n). N must be a multiple of n."""
        N = u.shape[-1]
        if N % n:
            raise ValueError(f"{N} is not a multiple of {n}")
        r = N // n
        if self.representation == "cell":
            return u.reshape(*u.shape[:-1], n, r).mean(-1)
        return u[..., ::r]

    def reference(self, s: Sample, n: int, times: list[float]) -> np.ndarray:
        """Reference solution on an n-point grid at the given times: (B, K, C, n)."""
        if self.exact is not None:
            return np.stack([self.exact(s, n, t) for t in times], axis=1)
        u0 = self.initial_state(s, n).reshape(s.batch, -1)
        traj = self.solver(n).trajectories(u0, list(times))
        return traj.reshape(s.batch, len(times), len(self.channels), n)


# --------------------------------------------------------------------------
# samplers


def _grf_sampler(L: float, std: float, channels: int = 1, stds=None):
    stds = stds or [std] * channels

    def sample(rng: np.random.Generator, batch: int) -> Sample:
        alpha = rng.uniform(*ALPHA_RANGE, size=batch)
        fs = [gaussian_random_field(rng, batch, L, alpha, std=sd)[0] for sd in stds]
        return Sample(fs, {"alpha": alpha}, batch)

    return sample


def _burgers_mixed_sampler(L: float, std: float):
    """Half smooth GRFs (shocks form during the run), half step functions (shocks at t=0)."""

    def sample(rng: np.random.Generator, batch: int) -> Sample:
        n_grf = batch // 2
        alpha = rng.uniform(*ALPHA_RANGE, size=batch)
        grf, _ = gaussian_random_field(rng, n_grf, L, alpha[:n_grf], std=std)
        pwc = piecewise_constant(rng, batch - n_grf, L)
        family = np.r_[np.zeros(n_grf, int), np.ones(batch - n_grf, int)]
        alpha[n_grf:] = np.nan
        return Sample([_Mixed(grf, pwc)], {"alpha": alpha, "family": family}, batch)

    return sample


class _Mixed:
    """Concatenation of two field batches behind the common interface."""

    def __init__(self, a, b):
        self.parts = (a, b)
        self.L = a.L

    def cell_averages(self, n):
        return np.concatenate([p.cell_averages(n) for p in self.parts])

    def points(self, n):
        return np.concatenate([p.points(n) for p in self.parts])


def _burgers_exact(s: Sample, n: int, t: float) -> np.ndarray:
    (f,) = s.fields
    out = np.concatenate([burgers_exact_cell_averages(p, n, t) for p in f.parts])
    return out[:, None, :]


def _soliton_sampler(L: float, m: int, c_range):
    def sample(rng: np.random.Generator, batch: int) -> Sample:
        f = random_solitons(rng, batch, L, m=m, c_range=c_range)
        return Sample([f], {"speeds": f.speeds, "centres": f.centres}, batch)

    return sample


# --------------------------------------------------------------------------
# the suite (core tier)

STD = 0.5  # amplitude of every GRF (std over x), so smoothness is the only varied property

CORE: dict[str, PDE] = {}


def _register(p: PDE) -> PDE:
    CORE[p.name] = p
    return p


_register(PDE(
    name="advection", L=1.0, T=0.3, channels=("u",), representation="point",
    params={"c": 1.0}, n_truth=128, n_truth_test=1024,
    sampler=_grf_sampler(1.0, STD),
    solver=lambda n: pdesolvers.Advection(n, 1.0, 1.0),
    description="u_t + c u_x = 0; exact spectral shift",
))

_register(PDE(
    name="heat", L=1.0, T=0.2, channels=("u",), representation="point",
    params={"nu": 0.01}, n_truth=128, n_truth_test=1024,
    sampler=_grf_sampler(1.0, STD),
    solver=lambda n: pdesolvers.Heat(n, 1.0, 0.01),
    description="u_t = nu u_xx; exact spectral",
))

_register(PDE(
    name="wave", L=1.0, T=0.2, channels=("u", "u_t"), representation="point",
    params={"c": 1.0}, n_truth=128, n_truth_test=1024,
    sampler=_grf_sampler(1.0, STD, stds=[STD, 6.0 * STD]),
    solver=lambda n: pdesolvers.Wave(n, 1.0, 1.0),
    description="u_tt = c^2 u_xx, state (u, u_t); exact spectral",
))


def _visc_burgers_solver(n: int):
    dt = 2e-4 * 1024 / n  # explicit-nonlinear stability: dt * max|u| * k_cut = O(1)
    return pdesolvers.ViscousBurgers(n, 1.0, 0.01, dt)


_register(PDE(
    name="burgers_viscous", L=1.0, T=0.2, channels=("u",), representation="point",
    params={"nu": 0.01}, n_truth=1024, n_truth_test=2048,
    sampler=_grf_sampler(1.0, STD),
    solver=_visc_burgers_solver,
    description="u_t + (u^2/2)_x = nu u_xx; ETDRK4 pseudo-spectral",
))

_register(PDE(
    name="burgers_inviscid", L=1.0, T=0.2, channels=("u",), representation="cell",
    params={}, n_truth=128, n_truth_test=1024,
    sampler=_burgers_mixed_sampler(1.0, STD),
    solver=lambda n: pdesolvers.InviscidBurgers(n, 1.0, "muscl", 0.45),
    exact=_burgers_exact,
    description="u_t + (u^2/2)_x = 0; exact entropy solution (Hopf-Lax) as truth, "
    "finite volume (MUSCL/Godunov) as the classical solver",
))


def _kdv_solver(n: int):
    dt = 1e-3 * 512 / n
    return pdesolvers.KdV(n, 30.0, dt)


_register(PDE(
    name="kdv", L=30.0, T=3.0, channels=("u",), representation="point",
    params={"solitons": 3, "c_range": [0.5, 2.5]}, n_truth=512, n_truth_test=2048,
    sampler=_soliton_sampler(30.0, 3, (0.5, 2.5)),
    solver=_kdv_solver,
    description="u_t + 6 u u_x + u_xxx = 0; ETDRK4; random 3-soliton superpositions",
))
