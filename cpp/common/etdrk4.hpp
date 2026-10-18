#pragma once

#include <complex>
#include <cstddef>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"

namespace pde {

// Fourth-order exponential time differencing Runge-Kutta (Cox & Matthews 2002)
// for v' = L v + N(v) with diagonal L, using the contour-integral evaluation of
// the phi-functions from Kassam & Trefethen (SIAM J. Sci. Comput. 26, 2005).
// The contour is the full circle of radius 1 around each h*L_k, so the same code
// handles real (diffusive) and imaginary (dispersive) linear parts.
class ETDRK4 {
 public:
  ETDRK4() = default;

  ETDRK4(const std::vector<cplx>& L, double h, int M = 64) { setup(L, h, M); }

  void setup(const std::vector<cplx>& L, double h, int M = 64) {
    h_ = h;
    const std::size_t m = L.size();
    E_.resize(m); E2_.resize(m); Q_.resize(m); f1_.resize(m); f2_.resize(m); f3_.resize(m);
    std::vector<cplx> r(M);
    for (int j = 0; j < M; ++j) r[j] = std::exp(cplx(0.0, 2.0 * kPi * (j + 0.5) / M));
    for (std::size_t k = 0; k < m; ++k) {
      const cplx hL = h * L[k];
      E_[k] = std::exp(hL);
      E2_[k] = std::exp(0.5 * hL);
      cplx q = 0, a = 0, b = 0, c = 0;
      for (int j = 0; j < M; ++j) {
        const cplx z = hL + r[j];
        const cplx ez = std::exp(z), ez2 = std::exp(0.5 * z);
        const cplx z2 = z * z, z3 = z2 * z;
        q += (ez2 - 1.0) / z;
        a += (-4.0 - z + ez * (4.0 - 3.0 * z + z2)) / z3;
        b += (2.0 + z + ez * (-2.0 + z)) / z3;
        c += (-4.0 - 3.0 * z - z2 + ez * (4.0 - z)) / z3;
      }
      Q_[k] = h * q / double(M);
      f1_[k] = h * a / double(M);
      f2_[k] = h * b / double(M);
      f3_[k] = h * c / double(M);
    }
    Nv_.resize(m); a_.resize(m); Na_.resize(m); b_.resize(m); Nb_.resize(m); c_.resize(m); Nc_.resize(m);
  }

  double h() const { return h_; }

  // One step. nonlin(const cplx* in, cplx* out) evaluates N in spectral space.
  template <class NL>
  void step(std::vector<cplx>& v, NL&& nonlin) {
    const std::size_t m = v.size();
    nonlin(v.data(), Nv_.data());
    for (std::size_t k = 0; k < m; ++k) a_[k] = E2_[k] * v[k] + Q_[k] * Nv_[k];
    nonlin(a_.data(), Na_.data());
    for (std::size_t k = 0; k < m; ++k) b_[k] = E2_[k] * v[k] + Q_[k] * Na_[k];
    nonlin(b_.data(), Nb_.data());
    for (std::size_t k = 0; k < m; ++k) c_[k] = E2_[k] * a_[k] + Q_[k] * (2.0 * Nb_[k] - Nv_[k]);
    nonlin(c_.data(), Nc_.data());
    for (std::size_t k = 0; k < m; ++k)
      v[k] = E_[k] * v[k] + Nv_[k] * f1_[k] + 2.0 * (Na_[k] + Nb_[k]) * f2_[k] + Nc_[k] * f3_[k];
  }

 private:
  double h_ = 0.0;
  std::vector<cplx> E_, E2_, Q_, f1_, f2_, f3_;
  std::vector<cplx> Nv_, a_, Na_, b_, Nb_, c_, Nc_;
};

}  // namespace pde
