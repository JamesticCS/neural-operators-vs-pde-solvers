import math

import numpy as np
import pytest
import torch

from pdebench.models import FNO1d, build, count_parameters
from pdebench.models.resample import fourier_resample
from pdebench.train import Surrogate, make_surrogate, rel_l2

torch.manual_seed(0)


def bandlimited(n, k_max=10, batch=4, channels=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.arange(n, dtype=torch.float64) / n
    u = torch.zeros(batch, channels, n, dtype=torch.float64)
    for k in range(1, k_max + 1):
        a, b = torch.randn(2, batch, channels, 1, generator=g, dtype=torch.float64) / k
        u += a * torch.cos(2 * math.pi * k * x) + b * torch.sin(2 * math.pi * k * x)
    return u


@pytest.mark.parametrize("n_out", [32, 64, 96, 256, 1024])
def test_fourier_resample_is_exact_for_bandlimited_data(n_out):
    u = bandlimited(128, k_max=12)
    v = fourier_resample(u, n_out)
    ref = bandlimited(n_out, k_max=12)
    np.testing.assert_allclose(v.numpy(), ref.numpy(), atol=1e-12)


def test_fourier_resample_nyquist_round_trip():
    # a pure Nyquist cosine on 64 points survives 64 -> 128 -> 64
    u = torch.cos(math.pi * torch.arange(64, dtype=torch.float64)).reshape(1, 1, 64)
    np.testing.assert_allclose(fourier_resample(fourier_resample(u, 128), 64).numpy(), u.numpy(), atol=1e-12)


@pytest.mark.parametrize("n", [33, 64, 128, 256, 1024])
def test_fno_runs_at_any_resolution(n):
    model = FNO1d(2, 2, width=16, modes=12)
    out = model(torch.randn(3, 2, n))
    assert out.shape == (3, 2, n)
    assert torch.all(torch.isfinite(out))


def test_fno_is_approximately_discretisation_invariant():
    # Same band-limited function at two resolutions -> outputs agree where grids overlap
    # (not exactly: the pointwise nonlinearity creates modes the coarse grid aliases).
    model = FNO1d(1, 1, width=16, modes=8).double()
    u_fine = bandlimited(512, k_max=6)
    u_coarse = u_fine[..., ::4]
    with torch.no_grad():
        a, b = model(u_fine)[..., ::4], model(u_coarse)
    assert (a - b).norm() / a.norm() < 1e-2


@pytest.mark.parametrize("name", ["fno", "deeponet", "unet"])
def test_models_build_and_accept_other_resolutions(name):
    m = build(name, 1, 1)
    assert count_parameters(m) > 1000
    for n in (64, 128, 256):
        assert m(torch.randn(2, 1, n)).shape == (2, 1, n)


@pytest.mark.parametrize("name", ["fno", "deeponet", "unet"])
def test_smoke_overfits_a_tiny_dataset(name):
    """A small network must drive the training error down on 16 heat-like samples."""
    torch.manual_seed(0)
    u0 = bandlimited(128, k_max=8, batch=16).float().numpy()
    k = np.fft.rfftfreq(128, 1 / 128)
    uT = np.fft.irfft(np.fft.rfft(u0) * np.exp(-0.002 * (2 * np.pi * k) ** 2), 128).astype(np.float32)
    small = {"fno": {"width": 32, "modes": 12}, "deeponet": {"width": 128, "basis": 64}, "unet": {"base": 16}}[name]
    net = make_surrogate(name, u0, uT, small)
    x, y = torch.as_tensor(u0), torch.as_tensor(uT)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for _ in range(400):
        loss = rel_l2(net(x), y).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05, f"{name} did not overfit: {loss.item():.3f}"


def test_circular_conv_matches_builtin_circular_padding():
    from pdebench.models.unet import CircularConv1d

    ref = torch.nn.Conv1d(5, 7, 3, padding=1, padding_mode="circular")
    ours = CircularConv1d(5, 7)
    ours.load_state_dict(ref.state_dict())
    x = torch.randn(3, 5, 33)
    np.testing.assert_allclose(ours(x).detach().numpy(), ref(x).detach().numpy(), atol=1e-6)


def test_surrogate_normalisation_round_trip():
    model = torch.nn.Identity()
    s = Surrogate(model, [2.0], [3.0], [2.0], [3.0])
    x = torch.randn(4, 1, 16)
    np.testing.assert_allclose(s(x).numpy(), x.numpy(), atol=1e-6)


# --- 2D (Darcy) -------------------------------------------------------------

from pdebench.train import DEFAULTS_2D  # noqa: E402


@pytest.mark.parametrize("name", ["fno", "deeponet", "unet"])
@pytest.mark.parametrize("n", [32, 64, 128])
def test_2d_models_run_at_any_resolution(name, n):
    kwargs = {**DEFAULTS_2D[name]}
    if name == "fno":
        kwargs.update(width=8, modes=6)
    model = build(name, 1, 1, **kwargs)
    assert model(torch.randn(2, 1, n, n)).shape == (2, 1, n, n)


def test_surrogate_2d_normalises_per_channel():
    u0 = np.random.default_rng(0).normal(5.0, 2.0, size=(16, 2, 8, 8))
    uT = np.random.default_rng(1).normal(-1.0, 0.1, size=(16, 1, 8, 8))
    s = make_surrogate("unet", u0, uT, {"base": 8, "levels": 2, "grid": 8})
    assert s.in_mean.shape == (1, 2, 1)
    np.testing.assert_allclose(s.in_mean.flatten().numpy(), u0.mean(axis=(0, 2, 3)), rtol=1e-5)
    np.testing.assert_allclose(s.out_std.flatten().numpy(), uT.std(axis=(0, 2, 3)), rtol=1e-4)
    assert s(torch.as_tensor(u0, dtype=torch.float32)).shape == (16, 1, 8, 8)


def test_fno2d_padding_is_a_fixed_fraction_of_the_domain():
    # a constant field: the padded box has the same physical size at every n, so the
    # network sees the same function and the outputs agree up to discretisation
    model = build("fno", 1, 1, dim=2, width=8, modes=4, layers=2).double()
    outs = []
    for n in (32, 64, 128):
        y = model(torch.ones(1, 1, n, n, dtype=torch.float64))
        outs.append(y.reshape(1, 1, 32, n // 32, 32, n // 32).mean(dim=(3, 5)))
    assert torch.allclose(outs[1], outs[2], rtol=0.05, atol=0.05 * outs[2].abs().max().item())


def test_periodic_unet2d_commutes_with_shifts():
    # (the FNO is not shift-equivariant by design: its grid features encode position)
    model = build("unet", 2, 2, **{**DEFAULTS_2D["unet"], "periodic": True}).double().eval()
    u = torch.randn(1, 2, 64, 64, dtype=torch.float64)
    shift = (8, 16)  # multiples of the U-Net's total pooling factor (8)
    a = torch.roll(model(u), shift, dims=(-2, -1))
    b = model(torch.roll(u, shift, dims=(-2, -1)))
    assert torch.allclose(a, b, atol=1e-10)


def test_periodic_fno2d_has_no_seam():
    # periodic FNO: a field that is smooth across x = 1 gives an output smooth across x = 1
    model = build("fno", 1, 1, **{**DEFAULTS_2D["fno"], "width": 8, "modes": 6, "periodic": True}).double()
    x = torch.arange(64, dtype=torch.float64) / 64
    u = torch.sin(2 * math.pi * x)[:, None] * torch.cos(2 * math.pi * x)[None, :]
    y = model(u.reshape(1, 1, 64, 64))[0, 0]
    jump_at_seam = (y[0] - y[-1]).abs().max()
    typical_jump = (y[1:] - y[:-1]).abs().max()
    assert jump_at_seam <= 1.5 * typical_jump
