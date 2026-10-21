#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "common/finite_volume.hpp"
#include "common/solver.hpp"

namespace pde {

enum class FvScheme { Godunov, MUSCL };

// u_t + (u^2/2)_x = 0 on [0, L), periodic, finite volume on n cells.
// The state holds CELL AVERAGES (not point values).
//   Godunov: first order, forward Euler, CFL <= 1.
//   MUSCL:   minmod-limited linear reconstruction, Godunov flux at interfaces,
//            SSP-RK2 in time, CFL <= 0.5.
// The time step adapts to max|u| each step; the last step lands exactly on t.
class InviscidBurgers : public Solver {
 public:
  InviscidBurgers(int n, double length, FvScheme scheme, double cfl)
      : n_(n), length_(length), dx_(length / n), scheme_(scheme), cfl_(cfl),
        flux_(n), slope_(n), u1_(n), rhs_(n) {
    if (n < 3) throw std::invalid_argument("n must be >= 3");
    if (!(length > 0.0)) throw std::invalid_argument("L must be positive");
    if (!(cfl > 0.0 && cfl <= 1.0)) throw std::invalid_argument("cfl must be in (0, 1]");
  }

  int state_size() const override { return n_; }

  void evolve(double* u, double t) override {
    double time = 0.0;
    while (t - time > 1e-14 * std::max(1.0, t)) {
      double umax = 0.0;
      for (int i = 0; i < n_; ++i) {
        if (!std::isfinite(u[i])) {  // never loop forever on bad input
          std::fill(u, u + n_, std::numeric_limits<double>::quiet_NaN());
          return;
        }
        umax = std::max(umax, std::abs(u[i]));
      }
      double dt = cfl_ * dx_ / std::max(umax, 1e-12);
      if (time + dt > t) dt = t - time;
      if (scheme_ == FvScheme::Godunov) {
        compute_rhs(u, false);
        for (int i = 0; i < n_; ++i) u[i] += dt * rhs_[i];
      } else {
        compute_rhs(u, true);
        for (int i = 0; i < n_; ++i) u1_[i] = u[i] + dt * rhs_[i];
        compute_rhs(u1_.data(), true);
        for (int i = 0; i < n_; ++i) u[i] = 0.5 * u[i] + 0.5 * (u1_[i] + dt * rhs_[i]);
      }
      time += dt;
    }
  }

  std::unique_ptr<Solver> clone() const override {
    return std::make_unique<InviscidBurgers>(n_, length_, scheme_, cfl_);
  }

 private:
  // rhs_i = -(F_{i+1/2} - F_{i-1/2}) / dx ; flux_[i] stores F_{i+1/2}.
  void compute_rhs(const double* u, bool reconstruct) {
    const int n = n_;
    if (reconstruct) {
      for (int i = 0; i < n; ++i) {
        const double um = u[(i - 1 + n) % n], up = u[(i + 1) % n];
        slope_[i] = minmod(u[i] - um, up - u[i]);
      }
    }
    for (int i = 0; i < n; ++i) {
      const int ip = (i + 1) % n;
      double ul = u[i], ur = u[ip];
      if (reconstruct) {
        ul += 0.5 * slope_[i];
        ur -= 0.5 * slope_[ip];
      }
      flux_[i] = godunov_burgers(ul, ur);
    }
    for (int i = 0; i < n; ++i) rhs_[i] = -(flux_[i] - flux_[(i - 1 + n) % n]) / dx_;
  }

  int n_;
  double length_, dx_;
  FvScheme scheme_;
  double cfl_;
  std::vector<double> flux_, slope_, u1_, rhs_;
};

}  // namespace pde
