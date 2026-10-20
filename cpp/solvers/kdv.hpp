#pragma once

#include <memory>
#include <vector>

#include "common/pseudospectral.hpp"

namespace pde {

// KdV  u_t + 6 u u_x + u_xxx = 0  on [0, L), periodic.
// Written as u_t = -u_xxx - 3 (u^2)_x: linear symbol i k^3 (purely dispersive),
// nonlinear term -3 i k F[u^2] with 2/3-rule dealiasing. ETDRK4 (Kassam-Trefethen).
class KdV : public PseudoSpectral1D {
 public:
  KdV(int n, double length, double dt) : PseudoSpectral1D(n, length, dt, 2.0 / 3.0) {}

  std::unique_ptr<Solver> clone() const override {
    return std::make_unique<KdV>(n_, length_, dt_);
  }

 protected:
  std::vector<cplx> linear_symbol() const override {
    std::vector<cplx> L(k_.size());
    for (std::size_t j = 0; j < k_.size(); ++j) L[j] = cplx(0.0, k_[j] * k_[j] * k_[j]);
    return L;
  }

  void nonlinear(const cplx* vhat, cplx* out) override {
    to_physical(vhat);
    for (double& w : work_) w = w * w;
    fft_.forward(work_.data(), out);
    for (std::size_t j = 0; j < k_.size(); ++j) out[j] *= cplx(0.0, -3.0 * k_[j]) * mask_[j];
  }
};

}  // namespace pde
