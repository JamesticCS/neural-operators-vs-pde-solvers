#pragma once

#include <memory>
#include <vector>

#include "common/pseudospectral.hpp"

namespace pde {

// u_t + (u^2/2)_x = nu u_xx on [0, L), periodic. Pseudo-spectral, ETDRK4,
// 2/3-rule dealiasing of the quadratic term.
class ViscousBurgers : public PseudoSpectral1D {
 public:
  ViscousBurgers(int n, double length, double nu, double dt)
      : PseudoSpectral1D(n, length, dt, 2.0 / 3.0), nu_(nu) {}

  std::unique_ptr<Solver> clone() const override {
    return std::make_unique<ViscousBurgers>(n_, length_, nu_, dt_);
  }

 protected:
  std::vector<cplx> linear_symbol() const override {
    std::vector<cplx> L(k_.size());
    for (std::size_t j = 0; j < k_.size(); ++j) L[j] = -nu_ * k_[j] * k_[j];
    return L;
  }

  void nonlinear(const cplx* vhat, cplx* out) override {
    to_physical(vhat);
    for (double& w : work_) w = w * w;
    fft_.forward(work_.data(), out);
    for (std::size_t j = 0; j < k_.size(); ++j) out[j] *= cplx(0.0, -0.5 * k_[j]) * mask_[j];
  }

 private:
  double nu_;
};

}  // namespace pde
