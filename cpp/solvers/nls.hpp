#pragma once

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "common/solver.hpp"

namespace pde {

// Focusing cubic nonlinear Schroedinger equation
//   i psi_t + (1/2) psi_xx + |psi|^2 psi = 0   on [0, L), periodic,
// by Strang split-step Fourier: half a nonlinear step (exact: |psi| is constant
// under it, psi *= exp(i |psi|^2 h/2)), a full linear step (exact in Fourier space:
// psi_k *= exp(-i k^2 h / 2)), then the other half nonlinear step. Second order in
// time, spectral in space; both sub-steps preserve the mass int |psi|^2 exactly.
// State: [Re psi (n values), Im psi (n values)].
class NLS : public Solver {
 public:
  NLS(int n, double length, double dt)
      : n_(n), length_(length), dt_(dt), fft_(n), psi_(n), lin_(n) {
    if (n < 4) throw std::invalid_argument("n must be >= 4");
    if (!(dt > 0.0) || !(length > 0.0)) throw std::invalid_argument("dt and L must be positive");
    k_.resize(n);
    for (int j = 0; j < n; ++j) {
      const int m = j <= n / 2 ? j : j - n;
      k_[j] = 2.0 * kPi * m / length;
    }
  }

  int state_size() const override { return 2 * n_; }

  std::unique_ptr<Solver> clone() const override { return std::make_unique<NLS>(n_, length_, dt_); }

  void evolve(double* state, double t) override {
    if (!(t > 0.0)) return;
    const int steps = std::max(1, static_cast<int>(std::ceil(t / dt_ - 1e-9)));
    const double h = t / steps;
    if (h != h_) {
      h_ = h;
      for (int j = 0; j < n_; ++j) lin_[j] = std::exp(cplx(0.0, -0.5 * k_[j] * k_[j] * h));
    }
    for (int j = 0; j < n_; ++j) psi_[j] = cplx(state[j], state[n_ + j]);
    nonlinear(0.5 * h);
    for (int s = 0; s < steps; ++s) {
      fft_.forward(psi_.data());
      for (int j = 0; j < n_; ++j) psi_[j] *= lin_[j];
      fft_.inverse(psi_.data());
      nonlinear(s + 1 < steps ? h : 0.5 * h);  // merge adjacent half steps
    }
    for (int j = 0; j < n_; ++j) {
      state[j] = psi_[j].real();
      state[n_ + j] = psi_[j].imag();
    }
  }

 private:
  void nonlinear(double tau) {
    for (cplx& p : psi_) p *= std::exp(cplx(0.0, std::norm(p) * tau));
  }

  int n_;
  double length_, dt_, h_ = -1.0;
  CFFT fft_;
  std::vector<double> k_;
  std::vector<cplx> psi_, lin_;
};

}  // namespace pde
