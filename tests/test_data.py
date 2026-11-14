import numpy as np
import pytest

import pdesolvers
from pdebench.data import fields
from pdebench.data.generate import generate
from pdebench.data.hopf_lax import burgers_exact_cell_averages
from pdebench.data.io import load
from pdebench.data.pdes import CORE


def test_grf_std_and_smoothness_control():
    rng = np.random.default_rng(0)
    f, alpha = fields.gaussian_random_field(rng, 50, 1.0, 2.5, std=0.5)
    u = f.points(256)
    np.testing.assert_allclose(u.std(axis=1), 0.5, rtol=1e-12)
    np.testing.assert_allclose(u.mean(axis=1), 0.0, atol=1e-14)
    rough, _ = fields.gaussian_random_field(rng, 200, 1.0, 1.5)
    smooth, _ = fields.gaussian_random_field(rng, 200, 1.0, 4.0)
    tail = lambda g: np.mean(np.sum(np.abs(g.coeffs[:, 20:]) ** 2, 1) / np.sum(np.abs(g.coeffs) ** 2, 1))
    assert tail(rough) > 100 * tail(smooth)


def test_fourier_field_points_and_cell_averages_consistent():
    rng = np.random.default_rng(1)
    f, _ = fields.gaussian_random_field(rng, 3, 2.0, 2.0)
    fine = f.points(8192)
    fine_avg = f.cell_averages(8192)
    for n in (64, 128):
        np.testing.assert_allclose(f.points(n), fine[:, :: 8192 // n], atol=1e-12)
        # averages nest exactly: coarse cell = mean of its fine cells
        np.testing.assert_allclose(f.cell_averages(n), fine_avg.reshape(3, n, -1).mean(-1), atol=1e-12)
    # and match midpoint quadrature (error h^2 u''/24 with h = L/8192, a few 1e-6 here)
    k = np.arange(f.coeffs.shape[1])
    xm = (np.arange(8192) + 0.5) * f.L / 8192
    mid = np.real(f.coeffs @ np.exp(2j * np.pi * np.outer(k, xm) / f.L))
    np.testing.assert_allclose(f.cell_averages(64), mid.reshape(3, 64, -1).mean(-1), atol=1e-5)


def test_piecewise_constant_cell_averages_exact():
    pw = fields.PiecewiseConstant([np.array([0.25, 0.6])], [np.array([2.0, -1.0])], 1.0)
    # value -1 on [0, .25) (wraps), 2 on [.25, .6), -1 on [.6, 1); 0.6 is a cell edge
    u = pw.cell_averages(10)[0]
    np.testing.assert_allclose(u, [-1, -1, 0.5, 2, 2, 2, -1, -1, -1, -1], atol=1e-14)


def test_hopf_lax_matches_shock_rarefaction():
    pw = fields.PiecewiseConstant([np.array([0.2, 0.6])], [np.array([1.0, 0.0])], 1.0)
    t, n = 0.4, 500
    F = lambda x: np.select(
        [x <= 0.2, x <= 0.2 + t, x <= 0.6 + 0.5 * t],
        [0.0, (x - 0.2) ** 2 / (2 * t), 0.5 * t + (x - 0.2 - t)],
        0.5 * t + (0.6 + 0.5 * t - 0.2 - t),
    )
    exact = np.diff(F(np.arange(n + 1) / n)) * n
    np.testing.assert_allclose(burgers_exact_cell_averages(pw, n, t)[0], exact, atol=1e-12)


def test_hopf_lax_agrees_with_finite_volume_on_grf():
    rng = np.random.default_rng(3)
    f, _ = fields.gaussian_random_field(rng, 2, 1.0, 2.5, std=0.5)
    ex = burgers_exact_cell_averages(f, 128, 0.2)
    fv = pdesolvers.InviscidBurgers(8192, 1.0, "muscl", 0.45).trajectories(f.cell_averages(8192), [0.2])[:, 0]
    fv = fv.reshape(2, 128, -1).mean(-1)
    assert np.abs(fv - ex).mean() < 1e-4


@pytest.mark.parametrize("pde", ["heat", "burgers_inviscid", "kdv"])
def test_generation_is_deterministic_and_records_metadata(tmp_path, pde):
    a = generate(CORE[pde], "val", 6, seed=5, out_dir=tmp_path / "a")
    generate(CORE[pde], "val", 6, seed=5, out_dir=tmp_path / "b")
    da, db = load(pde, "val", 128, tmp_path / "a"), load(pde, "val", 128, tmp_path / "b")
    np.testing.assert_array_equal(da.u0, db.u0)
    np.testing.assert_array_equal(da.uT, db.uT)
    assert da.u0.shape == (6, len(CORE[pde].channels), 128)
    for key in ("solver_version", "seed", "params", "T", "L", "representation", "n_reference"):
        assert key in da.attrs
    assert da.attrs["seed"] == 5
    assert da.attrs["solver_version"] == pdesolvers.version()
    assert a["self_convergence"] < 1e-6


def test_different_pdes_get_independent_initial_conditions(tmp_path):
    generate(CORE["heat"], "val", 4, seed=0, out_dir=tmp_path)
    generate(CORE["advection"], "val", 4, seed=0, out_dir=tmp_path)
    assert not np.allclose(load("heat", "val", 128, tmp_path).u0, load("advection", "val", 128, tmp_path).u0)


def test_test_split_is_restricted_from_one_reference(tmp_path):
    generate(CORE["burgers_viscous"], "test", 3, seed=0, out_dir=tmp_path)
    fine = load("burgers_viscous", "test", 1024, tmp_path)
    for n in (64, 128, 256, 512):
        coarse = load("burgers_viscous", "test", n, tmp_path)
        np.testing.assert_array_equal(coarse.uT, fine.uT[..., :: 1024 // n])
    generate(CORE["burgers_inviscid"], "test", 4, seed=0, out_dir=tmp_path)
    fine = load("burgers_inviscid", "test", 1024, tmp_path)
    coarse = load("burgers_inviscid", "test", 128, tmp_path)
    np.testing.assert_allclose(coarse.uT, fine.uT.reshape(4, 1, 128, 8).mean(-1), atol=1e-13)


def test_first_n_keeps_family_shares():
    import numpy as np
    from pdebench.data.io import Split
    from pdebench.train import first_n

    fam = np.r_[np.zeros(6, int), np.ones(4, int)]  # stored family by family, 60/40
    u = np.arange(10, dtype=float)[:, None, None]
    s = Split(u, u, {"family": fam}, {})
    sub = first_n(s, 5)
    assert list(sub.meta["family"]) == [0, 0, 0, 1, 1]
    assert list(sub.u0[:, 0, 0]) == [0, 1, 2, 6, 7]
    assert set(first_n(s, 3).u0[:, 0, 0]) <= set(sub.u0[:, 0, 0])  # nested
    plain = Split(u, u, {}, {})
    assert list(first_n(plain, 4).u0[:, 0, 0]) == [0, 1, 2, 3]  # no families: plain slice
