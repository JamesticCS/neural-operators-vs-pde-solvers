#pragma once

#include <memory>
#include <stdexcept>
#include <vector>

#include "common/pseudospectral.hpp"

namespace pde {

// Allen-Cahn  u_t = eps^2 u_xx + u - u^3  on [0, L), periodic.
// Linear symbol 1 - eps^2 k^2 (the "+u" is treated exactly), nonlinear term -F[u^3].
// The cubic needs the 1/2 rule for exact dealiasing. ETDRK4 (Kassam-Trefethen).
class AllenCahn : public PseudoSpectral1D {
 public:
  AllenCahn(int n, double length, double eps, double dt)
      : PseudoSpectral1D(n, length, dt, 0.5), eps_(eps) {
    if (!(eps > 0.0)) throw std::invalid_argument("eps must be positive");
  }

  std::unique_ptr<Solver> clone() const override {
    return std::make_unique<AllenCahn>(n_, length_, eps_, dt_);
  }

 protected:
  std::vector<cplx> linear_symbol() const override {
    std::vector<cplx> L(k_.size());
    for (std::size_t j = 0; j < k_.size(); ++j) L[j] = 1.0 - eps_ * eps_ * k_[j] * k_[j];
    return L;
  }

  void nonlinear(const cplx* vhat, cplx* out) override {
    to_physical(vhat);
    for (double& w : work_) w = w * w * w;
    fft_.forward(work_.data(), out);
    for (std::size_t j = 0; j < k_.size(); ++j) out[j] *= -mask_[j];
  }

 private:
  double eps_;
};

}  // namespace pde
