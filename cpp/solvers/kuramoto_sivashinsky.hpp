#pragma once

#include <memory>
#include <vector>

#include "common/pseudospectral.hpp"

namespace pde {

// Kuramoto-Sivashinsky  u_t + u u_x + u_xx + u_xxxx = 0  on [0, L), periodic.
// Linear symbol k^2 - k^4 (long waves grow, short waves are damped), nonlinear term
// -(1/2) i k F[u^2] with 2/3-rule dealiasing. ETDRK4 (Kassam-Trefethen 2005, whose
// test problem this is). Chaotic for L >~ 13; L = 22 is the standard small domain.
class KuramotoSivashinsky : public PseudoSpectral1D {
 public:
  KuramotoSivashinsky(int n, double length, double dt) : PseudoSpectral1D(n, length, dt, 2.0 / 3.0) {}

  std::unique_ptr<Solver> clone() const override {
    return std::make_unique<KuramotoSivashinsky>(n_, length_, dt_);
  }

 protected:
  std::vector<cplx> linear_symbol() const override {
    std::vector<cplx> L(k_.size());
    for (std::size_t j = 0; j < k_.size(); ++j) {
      const double k2 = k_[j] * k_[j];
      L[j] = k2 - k2 * k2;
    }
    return L;
  }

  void nonlinear(const cplx* vhat, cplx* out) override {
    to_physical(vhat);
    for (double& w : work_) w = w * w;
    fft_.forward(work_.data(), out);
    for (std::size_t j = 0; j < k_.size(); ++j) out[j] *= cplx(0.0, -0.5 * k_[j]) * mask_[j];
  }
};

}  // namespace pde
