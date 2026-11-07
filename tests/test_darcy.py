import numpy as np
import pytest

pytest.importorskip("pdesolvers")
import pdesolvers  # noqa: E402

from pdebench.data import darcy  # noqa: E402
from pdebench.data.io import load  # noqa: E402


def test_coefficient_is_binary_and_resolution_consistent():
    psi = darcy.grf_2d(np.random.default_rng(0), 3)
    a64, a128 = darcy.coefficient(psi, 64), darcy.coefficient(psi, 128)
    assert set(np.unique(a64)) <= {darcy.A_LOW, darcy.A_HIGH}
    # both phases present in every sample (zero-mean field)
    frac = (a128 == darcy.A_HIGH).mean(axis=(1, 2))
    assert np.all((frac > 0.05) & (frac < 0.95))
    # the coarse coefficient is the threshold of psi at its own cell centres
    x = (np.arange(64) + 0.5) / 64
    k = np.arange(darcy.K_MAX)
    phi = np.cos(np.pi * np.outer(x, k))
    direct = np.where(phi @ psi.coeffs[1] @ phi.T >= 0, darcy.A_HIGH, darcy.A_LOW)
    np.testing.assert_array_equal(direct, a64[1])


def test_solution_positive_and_converging():
    psi = darcy.grf_2d(np.random.default_rng(1), 2)
    u64, u128, u256 = (darcy.solve(psi, n) for n in (64, 128, 256))
    assert np.all(u64 > 0)
    d1 = np.linalg.norm(darcy.block_average(u128, 32) - darcy.block_average(u64, 32))
    d2 = np.linalg.norm(darcy.block_average(u256, 32) - darcy.block_average(u128, 32))
    assert d2 < 0.7 * d1


def test_binding_rejects_bad_shapes():
    with pytest.raises(ValueError):
        pdesolvers.darcy(np.ones((2, 8, 9)), np.ones((8, 9)))
    with pytest.raises(ValueError):
        pdesolvers.darcy(np.ones((2, 8, 8)), np.ones((4, 4)))
    with pytest.raises(RuntimeError):
        a = np.ones((1, 8, 8))
        a[0, 3, 3] = -1.0
        pdesolvers.darcy(a, np.ones((8, 8)))


def test_generate_writes_loadable_splits(tmp_path):
    darcy.generate("test", 3, seed=0, out_dir=tmp_path, n_ref=256, audit=False, chunk=2)
    for n in darcy.TEST_RES:
        s = load("darcy", "test", n, tmp_path)
        assert s.u0.shape == (3, 1, n, n) and s.uT.shape == (3, 1, n, n)
    coarse, fine = load("darcy", "test", 32, tmp_path), load("darcy", "test", 256, tmp_path)
    np.testing.assert_allclose(darcy.block_average(fine.uT[:, 0], 32), coarse.uT[:, 0], rtol=1e-12)
