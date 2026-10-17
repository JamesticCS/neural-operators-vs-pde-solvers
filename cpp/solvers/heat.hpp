#pragma once

#include <cmath>
#include <memory>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "common/solver.hpp"

namespace pde {

// u_t = nu u_xx on [0, L), periodic. Exact in time: U_k(t) = U_k(0) exp(-nu k^2 t).
class Heat : public Solver {
 public:
  Heat(int n, double length, double nu)
      : n_(n), length_(length), nu_(nu), fft_(n), k_(rfft_wavenumbers(n, length)), uh_(n / 2 + 1) {}

  int state_size() const override { return n_; }

  void evolve(double* u, double t) override {
    fft_.forward(u, uh_.data());
    for (int j = 0; j <= n_ / 2; ++j) uh_[j] *= std::exp(-nu_ * k_[j] * k_[j] * t);
    fft_.inverse(uh_.data(), u);
  }

  std::unique_ptr<Solver> clone() const override {
    return std::make_unique<Heat>(n_, length_, nu_);
  }

 private:
  int n_;
  double length_, nu_;
  RFFT fft_;
  std::vector<double> k_;
  std::vector<cplx> uh_;
};

}  // namespace pde
