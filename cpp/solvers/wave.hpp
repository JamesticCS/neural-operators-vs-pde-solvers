#pragma once

#include <cmath>
#include <memory>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "common/solver.hpp"

namespace pde {

// u_tt = c^2 u_xx on [0, L), periodic. State is [u, u_t] (length 2n).
// Exact in Fourier space:
//   U(t) = U0 cos(ckt) + V0 sin(ckt)/(ck),   V(t) = -ck U0 sin(ckt) + V0 cos(ckt)
// with sin(ckt)/(ck) -> t at k = 0 (so the mean of u drifts if mean(u_t) != 0).
class Wave : public Solver {
 public:
  Wave(int n, double length, double c)
      : n_(n), length_(length), c_(c), fft_(n), k_(rfft_wavenumbers(n, length)),
        uh_(n / 2 + 1), vh_(n / 2 + 1) {}

  int state_size() const override { return 2 * n_; }

  void evolve(double* s, double t) override {
    double* u = s;
    double* v = s + n_;
    fft_.forward(u, uh_.data());
    fft_.forward(v, vh_.data());
    for (int j = 0; j <= n_ / 2; ++j) {
      const double w = c_ * k_[j];
      const double cs = std::cos(w * t);
      const double sn_over_w = (w == 0.0) ? t : std::sin(w * t) / w;
      const double w_sn = w * std::sin(w * t);
      const cplx U = uh_[j], V = vh_[j];
      uh_[j] = U * cs + V * sn_over_w;
      vh_[j] = -U * w_sn + V * cs;
    }
    fft_.inverse(uh_.data(), u);
    fft_.inverse(vh_.data(), v);
  }

  std::unique_ptr<Solver> clone() const override {
    return std::make_unique<Wave>(n_, length_, c_);
  }

 private:
  int n_;
  double length_, c_;
  RFFT fft_;
  std::vector<double> k_;
  std::vector<cplx> uh_, vh_;
};

}  // namespace pde
