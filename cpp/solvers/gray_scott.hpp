#pragma once

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "common/etdrk4.hpp"
#include "common/fft.hpp"
#include "common/grid.hpp"
#include "common/solver.hpp"

namespace pde {

// Gray-Scott reaction-diffusion on the periodic square [0, L)^2:
//   u_t = Du lap u - u v^2 + F (1 - u)
//   v_t = Dv lap v + u v^2 - (F + k) v
// Pseudo-spectral in space, ETDRK4 in time with the diagonal linear part
// (-Du |k|^2 - F, -Dv |k|^2 - (F + k)) treated exactly and the nonlinear part
// (F - u v^2, u v^2). The cubic product is dealiased with a square mask keeping
// |k_x|, |k_y| < keep_fraction * n / 2 (1/2 = exact for cubics).
// State: [u (n x n, row-major, index i * n + j = (x_i, y_j)), v (n x n)].
class GrayScott2D : public Solver {
 public:
  GrayScott2D(int n, double length, double Du, double Dv, double F, double k, double dt,
              double keep_fraction = 0.5)
      : n_(n), length_(length), Du_(Du), Dv_(Dv), F_(F), k_(k), dt_(dt), keep_(keep_fraction),
        fft_(n, n), m_(static_cast<std::size_t>(n) * (n / 2 + 1)) {
    if (n < 4 || n % 2) throw std::invalid_argument("n must be even and >= 4");
    if (!(dt > 0.0) || !(length > 0.0)) throw std::invalid_argument("dt and L must be positive");
    if (Du < 0 || Dv < 0 || F < 0 || k < 0) throw std::invalid_argument("parameters must be non-negative");
    k2_.resize(m_);
    mask_.resize(m_);
    const double cut = keep_fraction * n / 2.0;
    for (int i = 0; i < n; ++i) {
      const int a = i <= n / 2 ? i : i - n;
      for (int j = 0; j <= n / 2; ++j) {
        const double kx = 2 * kPi * a / length, ky = 2 * kPi * j / length;
        const std::size_t p = static_cast<std::size_t>(i) * (n / 2 + 1) + j;
        k2_[p] = kx * kx + ky * ky;
        mask_[p] = (std::abs(a) < cut && j < cut && i != n / 2 && j != n / 2) ? 1.0 : 0.0;
      }
    }
    vhat_.resize(2 * m_);
    phys_u_.resize(static_cast<std::size_t>(n) * n);
    phys_v_.resize(static_cast<std::size_t>(n) * n);
  }

  int state_size() const override { return 2 * n_ * n_; }

  std::unique_ptr<Solver> clone() const override {
    return std::make_unique<GrayScott2D>(n_, length_, Du_, Dv_, F_, k_, dt_, keep_);
  }

  void evolve(double* state, double t) override {
    if (!(t > 0.0)) return;
    const int steps = std::max(1, static_cast<int>(std::ceil(t / dt_ - 1e-9)));
    const double h = t / steps;
    if (std::abs(h - etd_.h()) > 1e-12 * h) etd_.setup(linear_symbol(), h);
    const std::size_t S = static_cast<std::size_t>(n_) * n_;
    fft_.forward(state, vhat_.data());
    fft_.forward(state + S, vhat_.data() + m_);
    for (std::size_t p = 0; p < m_; ++p) {
      vhat_[p] *= mask_[p];
      vhat_[m_ + p] *= mask_[p];
    }
    auto nl = [this](const cplx* in, cplx* out) { nonlinear(in, out); };
    for (int s = 0; s < steps; ++s) etd_.step(vhat_, nl);
    fft_.inverse(vhat_.data(), state);
    fft_.inverse(vhat_.data() + m_, state + S);
  }

 private:
  std::vector<cplx> linear_symbol() const {
    std::vector<cplx> L(2 * m_);
    for (std::size_t p = 0; p < m_; ++p) {
      L[p] = -Du_ * k2_[p] - F_;
      L[m_ + p] = -Dv_ * k2_[p] - (F_ + k_);
    }
    return L;
  }

  void nonlinear(const cplx* in, cplx* out) {
    fft_.inverse(in, phys_u_.data());
    fft_.inverse(in + m_, phys_v_.data());
    for (std::size_t q = 0; q < phys_u_.size(); ++q) {
      const double r = phys_u_[q] * phys_v_[q] * phys_v_[q];
      phys_u_[q] = F_ - r;
      phys_v_[q] = r;
    }
    fft_.forward(phys_u_.data(), out);
    fft_.forward(phys_v_.data(), out + m_);
    for (std::size_t p = 0; p < m_; ++p) {
      out[p] *= mask_[p];
      out[m_ + p] *= mask_[p];
    }
  }

  int n_;
  double length_, Du_, Dv_, F_, k_, dt_, keep_;
  RFFT2 fft_;
  std::size_t m_;
  std::vector<double> k2_, mask_, phys_u_, phys_v_;
  std::vector<cplx> vhat_;
  ETDRK4 etd_;
};

}  // namespace pde
