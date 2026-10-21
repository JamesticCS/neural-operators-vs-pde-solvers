import numpy as np
import pytest

import pdebench
import pdesolvers


def test_module_imports():
    assert pdesolvers.version() == pdebench.__version__


def test_openmp_flag_is_bool():
    assert isinstance(pdesolvers.has_openmp(), bool)


def test_heat_matches_numpy_spectral():
    n, L, nu, T = 64, 2 * np.pi, 0.05, 0.8
    x = np.arange(n) * L / n
    u0 = np.exp(np.sin(x)) + 0.3 * np.cos(5 * x)
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    ref = np.fft.irfft(np.fft.rfft(u0) * np.exp(-nu * k**2 * T), n)
    out = pdesolvers.Heat(n, L, nu).evolve(u0, T)
    np.testing.assert_allclose(out, ref, atol=1e-13)


def test_evolve_does_not_modify_input():
    u0 = np.sin(np.linspace(0, 2 * np.pi, 32, endpoint=False))
    before = u0.copy()
    pdesolvers.Advection(32, 2 * np.pi, 1.0).evolve(u0, 0.5)
    np.testing.assert_array_equal(u0, before)


def test_trajectories_agree_with_sequential_evolve():
    n = 128
    rng = np.random.default_rng(0)
    U0 = 0.5 * rng.standard_normal((6, n))
    U0 = np.fft.irfft(np.fft.rfft(U0)[:, :9], n)  # smooth it
    solver = pdesolvers.ViscousBurgers(n, 2 * np.pi, 0.05, 1e-2)
    times = [0.0, 0.25, 1.0]
    traj = solver.trajectories(U0, times)
    assert traj.shape == (6, 3, n)
    np.testing.assert_array_equal(traj[:, 0], U0)
    for b in range(6):
        u = solver.evolve(U0[b], 0.25)
        np.testing.assert_allclose(traj[b, 1], u, atol=1e-12)
        u = solver.evolve(u, 0.75)
        np.testing.assert_allclose(traj[b, 2], u, atol=1e-12)


def test_trajectories_independent_of_thread_count():
    n = 256
    x = (np.arange(n) + 0.5) / n
    U0 = np.stack([np.where((x > a) & (x < a + 0.3), 1.0, 0.0) for a in np.linspace(0.1, 0.6, 8)])
    s = pdesolvers.InviscidBurgers(n, 1.0, "muscl", 0.45)
    one = s.trajectories(U0, [0.3], nthreads=1)
    many = s.trajectories(U0, [0.3], nthreads=4)
    np.testing.assert_array_equal(one, many)


def test_advection_and_wave_match_numpy_spectral():
    n, L, c, T = 64, 1.0, 1.0, 0.37
    x = np.arange(n) * L / n
    u0 = np.exp(np.sin(2 * np.pi * x))
    v0 = np.cos(4 * np.pi * x)
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    ref = np.fft.irfft(np.fft.rfft(u0) * np.exp(-1j * c * k * T), n)
    np.testing.assert_allclose(pdesolvers.Advection(n, L, c).evolve(u0, T), ref, atol=1e-12)
    w = c * k
    sinc = np.where(w == 0, T, np.sin(w * T) / np.where(w == 0, 1, w))
    U = np.fft.rfft(u0) * np.cos(w * T) + np.fft.rfft(v0) * sinc
    out = pdesolvers.Wave(n, L, c).evolve(np.concatenate([u0, v0]), T)
    np.testing.assert_allclose(out[:n], np.fft.irfft(U, n), atol=1e-12)


def test_kdv_matches_soliton_through_bindings():
    n, L, c, x0, T = 256, 40.0, 2.0, 15.0, 2.0
    x = np.arange(n) * L / n
    sol = lambda t: sum(0.5 * c / np.cosh(0.5 * np.sqrt(c) * (x - x0 - c * t + m * L)) ** 2 for m in (-1, 0, 1))
    out = pdesolvers.KdV(n, L, 1e-3).evolve(sol(0), T)
    assert np.linalg.norm(out - sol(T)) / np.linalg.norm(sol(T)) < 1e-7


def test_pseudospectral_threads_and_uneven_times():
    n, L = 128, 30.0
    x = np.arange(n) * L / n
    U0 = np.stack([np.exp(-((x - 10 - 2 * b) ** 2)) for b in range(10)])
    s = pdesolvers.KdV(n, L, 2e-3)
    times = [0.0, 0.13, 0.5, 1.37]
    a = s.trajectories(U0, times, nthreads=1)
    b = s.trajectories(U0, times, nthreads=6)
    np.testing.assert_array_equal(a, b)
    assert np.all(np.isfinite(a))


def test_wave_state_is_two_fields():
    assert pdesolvers.Wave(32, 1.0, 1.0).state_size == 64


def test_bad_shapes_raise():
    s = pdesolvers.KdV(64, 40.0, 1e-3)
    with pytest.raises(ValueError):
        s.evolve(np.zeros(10), 1.0)
    with pytest.raises(ValueError):
        s.trajectories(np.zeros((2, 64)), [1.0, 0.5])
    with pytest.raises(ValueError):
        pdesolvers.InviscidBurgers(64, 1.0, "weno")
    with pytest.raises(ValueError):
        s.evolve(np.zeros(64), -1.0)
    with pytest.raises(ValueError):
        pdesolvers.KdV(64, 40.0, 0.0)
    with pytest.raises(ValueError):
        pdesolvers.InviscidBurgers(64, 1.0, "muscl", 1.5)
