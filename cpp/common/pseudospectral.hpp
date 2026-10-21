#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "common/etdrk4.hpp"
#include "common/fft.hpp"
#include "common/grid.hpp"
#include "common/solver.hpp"

namespace pde {

// Base for 1D periodic semilinear PDEs u_t = L u + N(u) on [0, L), advanced with
// ETDRK4 at a step no larger than dt. Derived classes supply the diagonal linear
// symbol and the dealiased nonlinear term.
class PseudoSpectral1D : public Solver {
 public:
  PseudoSpectral1D(int n, double length, double dt, double keep_fraction)
      : n_(check_n(n)), length_(length), dt_(dt), fft_(n),
        k_(rfft_wavenumbers(n, length)), mask_(dealias_mask(n, keep_fraction)),
        vhat_(n / 2 + 1), work_hat_(n / 2 + 1), work_(n) {
    if (!(dt > 0.0) || !(length > 0.0)) throw std::invalid_argument("dt and L must be positive");
  }

  int state_size() const override { return n_; }

  // t == 0 is the identity (the input is returned unfiltered). For t > 0 the state
  // is projected onto the dealiased modes first, so content above the cut-off in
  // the input is discarded: initial data should be resolved on this grid.
  void evolve(double* u, double t) override {
    if (!(t > 0.0)) return;
    const int steps = std::max(1, static_cast<int>(std::ceil(t / dt_ - 1e-9)));
    const double h = t / steps;
    if (std::abs(h - etd_.h()) > 1e-12 * h) etd_.setup(linear_symbol(), h);
    fft_.forward(u, vhat_.data());
    for (std::size_t j = 0; j < vhat_.size(); ++j) vhat_[j] *= mask_[j];
    auto nl = [this](const cplx* in, cplx* out) { nonlinear(in, out); };
    for (int s = 0; s < steps; ++s) etd_.step(vhat_, nl);
    fft_.inverse(vhat_.data(), u);
  }

 protected:
  static int check_n(int n) {
    if (n < 4) throw std::invalid_argument("n must be >= 4");
    return n;
  }

  virtual std::vector<cplx> linear_symbol() const = 0;
  virtual void nonlinear(const cplx* vhat, cplx* out) = 0;

  // Physical-space values of a (masked) spectrum into work_.
  void to_physical(const cplx* vhat) {
    for (std::size_t j = 0; j < work_hat_.size(); ++j) work_hat_[j] = vhat[j];
    fft_.inverse(work_hat_.data(), work_.data());
  }

  int n_;
  double length_, dt_;
  RFFT fft_;
  std::vector<double> k_, mask_;
  std::vector<cplx> vhat_, work_hat_;
  std::vector<double> work_;
  ETDRK4 etd_;
};

}  // namespace pde
