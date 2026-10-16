#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

#include "pocketfft_hdronly.h"

namespace pde {

using cplx = std::complex<double>;

// Real FFT of length n with its own plan and scratch buffer (no shared cache,
// so one instance per thread is safe).
//   forward: U_k = sum_j u_j exp(-2 pi i j k / n),  k = 0..n/2   (unnormalised)
//   inverse: u_j = (1/n) sum_k U_k exp(2 pi i j k / n)            (Hermitian completion)
class RFFT {
 public:
  explicit RFFT(std::size_t n) : n_(n), plan_(n), buf_(n) {}

  std::size_t size() const { return n_; }
  std::size_t modes() const { return n_ / 2 + 1; }

  void forward(const double* u, cplx* out) {
    std::copy(u, u + n_, buf_.begin());
    plan_.exec(buf_.data(), 1.0, true);
    // FFTPACK half-complex order: r0, r1, i1, r2, i2, ..., [r_{n/2}]
    out[0] = cplx(buf_[0], 0.0);
    const std::size_t pairs = (n_ - 1) / 2;
    for (std::size_t k = 1; k <= pairs; ++k) out[k] = cplx(buf_[2 * k - 1], buf_[2 * k]);
    if (n_ % 2 == 0) out[n_ / 2] = cplx(buf_[n_ - 1], 0.0);
  }

  void inverse(const cplx* in, double* u) {
    buf_[0] = in[0].real();
    const std::size_t pairs = (n_ - 1) / 2;
    for (std::size_t k = 1; k <= pairs; ++k) {
      buf_[2 * k - 1] = in[k].real();
      buf_[2 * k] = in[k].imag();
    }
    if (n_ % 2 == 0) buf_[n_ - 1] = in[n_ / 2].real();
    plan_.exec(buf_.data(), 1.0 / static_cast<double>(n_), false);
    std::copy(buf_.begin(), buf_.end(), u);
  }

 private:
  std::size_t n_;
  pocketfft::detail::pocketfft_r<double> plan_;
  std::vector<double> buf_;
};

// Complex FFT of length n, same conventions (inverse carries the 1/n).
class CFFT {
 public:
  explicit CFFT(std::size_t n) : n_(n), plan_(n) {}

  std::size_t size() const { return n_; }

  void forward(cplx* data) {
    plan_.exec(reinterpret_cast<pocketfft::detail::cmplx<double>*>(data), 1.0, true);
  }
  void inverse(cplx* data) {
    plan_.exec(reinterpret_cast<pocketfft::detail::cmplx<double>*>(data),
               1.0 / static_cast<double>(n_), false);
  }

 private:
  std::size_t n_;
  pocketfft::detail::pocketfft_c<double> plan_;
};

}  // namespace pde
