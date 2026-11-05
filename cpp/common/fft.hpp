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

// 2D real FFT of an n0 x n1 row-major array (rows: real transforms of length n1,
// then complex transforms of length n0 down each of the n1/2+1 columns). Output is
// n0 x (n1/2+1), row-major; same normalisation conventions as above (inverse carries
// 1/(n0 n1)). Built from per-instance 1D plans: pocketfft's multi-axis API uses a
// global plan cache that is unlocked when POCKETFFT_NO_MULTITHREADING is defined.
class RFFT2 {
 public:
  RFFT2(std::size_t n0, std::size_t n1) : n0_(n0), n1_(n1), m1_(n1 / 2 + 1), row_(n1), col_(n0), buf_(n0) {}

  std::size_t rows() const { return n0_; }
  std::size_t cols() const { return n1_; }
  std::size_t spectral_size() const { return n0_ * m1_; }

  void forward(const double* u, cplx* out) {
    for (std::size_t i = 0; i < n0_; ++i) row_.forward(u + i * n1_, out + i * m1_);
    for (std::size_t j = 0; j < m1_; ++j) {
      for (std::size_t i = 0; i < n0_; ++i) buf_[i] = out[i * m1_ + j];
      col_.forward(buf_.data());
      for (std::size_t i = 0; i < n0_; ++i) out[i * m1_ + j] = buf_[i];
    }
  }

  // in is not modified
  void inverse(const cplx* in, double* u) {
    tmp_.assign(in, in + spectral_size());
    for (std::size_t j = 0; j < m1_; ++j) {
      for (std::size_t i = 0; i < n0_; ++i) buf_[i] = tmp_[i * m1_ + j];
      col_.inverse(buf_.data());
      for (std::size_t i = 0; i < n0_; ++i) tmp_[i * m1_ + j] = buf_[i];
    }
    for (std::size_t i = 0; i < n0_; ++i) row_.inverse(tmp_.data() + i * m1_, u + i * n1_);
  }

 private:
  std::size_t n0_, n1_, m1_;
  RFFT row_;
  CFFT col_;
  std::vector<cplx> buf_, tmp_;
};

}  // namespace pde
