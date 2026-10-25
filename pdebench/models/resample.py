"""Periodic Fourier resampling, used to feed fixed-size models at other resolutions."""

from __future__ import annotations

import torch


def fourier_resample(u: torch.Tensor, n_out: int) -> torch.Tensor:
    """Trigonometric interpolation of periodic point values (..., n) -> (..., n_out).

    Upsampling is exact for band-limited data. Downsampling truncates to the modes the
    coarse grid can hold (no aliasing). With norm="forward" the rfft coefficients X_k
    satisfy u = sum_{|k| <= n/2} X_k e^{ikx}; the Nyquist mode appears once in that
    sum, every other mode k > 0 twice (with its conjugate), which fixes the factors.
    """
    n = u.shape[-1]
    if n == n_out:
        return u
    uh = torch.fft.rfft(u, norm="forward")
    out = torch.zeros(*uh.shape[:-1], n_out // 2 + 1, dtype=uh.dtype, device=u.device)
    if n_out > n:
        out[..., : n // 2 + 1] = uh
        if n % 2 == 0:  # input Nyquist becomes an ordinary (two-sided) mode
            out[..., n // 2] = 0.5 * uh[..., n // 2]
    else:
        out[...] = uh[..., : n_out // 2 + 1]
        if n_out % 2 == 0:  # ordinary mode becomes the one-sided Nyquist: c e + conj -> 2 Re(c)
            out[..., n_out // 2] = 2.0 * uh[..., n_out // 2].real
    return torch.fft.irfft(out, n=n_out, norm="forward")
