#pragma once

#include <cmath>
#include <memory>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "common/solver.hpp"

namespace pde {

// u_t + c u_x = 0 on [0, L), periodic. Exact in time in Fourier space:
// U_k(t) = U_k(0) exp(-i c k t).
class Advection : public Solver {
 public:
  Advection(int n, double length, double c)
      : n_(n), length_(length), c_(c), fft_(n), k_(rfft_wavenumbers(n, length)), uh_(n / 2 + 1) {}

  int state_size() const override { return n_; }

  void evolve(double* u, double t) override {
    fft_.forward(u, uh_.data());
    for (int j = 0; j <= n_ / 2; ++j) {
      const double ph = c_ * k_[j] * t;
      if (n_ % 2 == 0 && j == n_ / 2)
        uh_[j] *= std::cos(ph);  // Nyquist mode must stay real
      else
        uh_[j] *= cplx(std::cos(ph), -std::sin(ph));
    }
    fft_.inverse(uh_.data(), u);
  }

  std::unique_ptr<Solver> clone() const override {
    return std::make_unique<Advection>(n_, length_, c_);
  }

 private:
  int n_;
  double length_, c_;
  RFFT fft_;
  std::vector<double> k_;
  std::vector<cplx> uh_;
};

}  // namespace pde
