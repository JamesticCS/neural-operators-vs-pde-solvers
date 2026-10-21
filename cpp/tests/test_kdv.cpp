#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "helpers.hpp"
#include "solvers/kdv.hpp"

namespace {

// One soliton of u_t + 6 u u_x + u_xxx = 0: u = (c/2) sech^2( sqrt(c)/2 (x - x0 - c t) ),
// summed over periodic images (tail interaction is ~1e-17 here).
double soliton(double x, double t, double c, double x0, double L) {
  double s = 0;
  for (int m = -2; m <= 2; ++m) {
    const double z = 0.5 * std::sqrt(c) * (x - x0 - c * t + m * L);
    const double sech = 1.0 / std::cosh(z);
    s += 0.5 * c * sech * sech;
  }
  return s;
}

// Two-soliton solution u = 2 (log tau)_xx (Hirota), tau = 1 + e1 + e2 + A e1 e2,
// eta_i = k_i (x - x_i) - k_i^3 t, A = ((k1 - k2)/(k1 + k2))^2. Speeds k_i^2.
double two_soliton(double x, double t, double k1, double x1, double k2, double x2) {
  const double e1 = std::exp(k1 * (x - x1) - k1 * k1 * k1 * t);
  const double e2 = std::exp(k2 * (x - x2) - k2 * k2 * k2 * t);
  const double A = std::pow((k1 - k2) / (k1 + k2), 2);
  const double e12 = A * e1 * e2;
  const double tau = 1 + e1 + e2 + e12;
  const double tp = k1 * e1 + k2 * e2 + (k1 + k2) * e12;
  const double tpp = k1 * k1 * e1 + k2 * k2 * e2 + (k1 + k2) * (k1 + k2) * e12;
  return 2.0 * (tau * tpp - tp * tp) / (tau * tau);
}

struct Invariants {
  double mass, momentum, energy;
};

// mass = int u, momentum = int u^2, energy = int (u^3 - u_x^2 / 2), spectral u_x.
Invariants invariants(const std::vector<double>& u, double L) {
  const int n = static_cast<int>(u.size());
  pde::RFFT fft(n);
  std::vector<pde::cplx> uh(n / 2 + 1);
  fft.forward(u.data(), uh.data());
  auto k = pde::rfft_wavenumbers(n, L);
  for (int j = 0; j <= n / 2; ++j) uh[j] *= pde::cplx(0.0, k[j]);
  if (n % 2 == 0) uh[n / 2] = 0;
  std::vector<double> ux(n);
  fft.inverse(uh.data(), ux.data());
  const double dx = L / n;
  Invariants inv{0, 0, 0};
  for (int j = 0; j < n; ++j) {
    inv.mass += u[j] * dx;
    inv.momentum += u[j] * u[j] * dx;
    inv.energy += (u[j] * u[j] * u[j] - 0.5 * ux[j] * ux[j]) * dx;
  }
  return inv;
}

}  // namespace

TEST_CASE("KdV: single soliton, fourth order in time") {
  const double L = 40.0, c = 4.0, x0 = 18.0, T = 1.0;
  const int n = 512;
  std::vector<double> errs;
  for (double dt : {4e-3, 2e-3, 1e-3}) {
    pde::KdV s(n, L, dt);
    auto u = testing::sample(n, L, [&](double x) { return soliton(x, 0, c, x0, L); });
    s.evolve(u.data(), T);
    auto ex = testing::sample(n, L, [&](double x) { return soliton(x, T, c, x0, L); });
    errs.push_back(testing::rel_l2(u, ex));
    std::printf("kdv soliton dt=%.0e rel err %.3e\n", dt, errs.back());
  }
  const double p = testing::order(errs[0], errs[1]), p2 = testing::order(errs[1], errs[2]);
  std::printf("kdv soliton order %.2f, %.2f\n", p, p2);
  REQUIRE(p > 3.5);
  REQUIRE(p < 4.5);
  REQUIRE(p2 > 3.5);
  REQUIRE(p2 < 4.5);
  REQUIRE(errs.back() < 1e-6);
}

TEST_CASE("KdV: spectral convergence in n, including odd n") {
  const double L = 40.0, c = 2.0, x0 = 18.0, T = 1.0, dt = 5e-4;
  std::vector<double> errs;
  for (int n : {96, 128, 192, 255}) {
    pde::KdV s(n, L, dt);
    auto u = testing::sample(n, L, [&](double x) { return soliton(x, 0, c, x0, L); });
    s.evolve(u.data(), T);
    auto ex = testing::sample(n, L, [&](double x) { return soliton(x, T, c, x0, L); });
    errs.push_back(testing::rel_l2(u, ex));
    std::printf("kdv n=%d rel err %.3e\n", n, errs.back());
  }
  REQUIRE(errs[1] < 0.1 * errs[0]);
  REQUIRE(errs[2] < 0.01 * errs[1]);
  REQUIRE(errs[3] < 1e-8);
}

TEST_CASE("KdV: two solitons pass through each other (Hirota solution) and invariants hold") {
  const double L = 60.0, T = 7.0;
  const double k1 = 2.0, x1 = 15.0, k2 = 1.4, x2 = 25.0;
  const int n = 512;
  pde::KdV s(n, L, 1e-3);
  auto u = testing::sample(n, L, [&](double x) { return two_soliton(x, 0, k1, x1, k2, x2); });
  const auto inv0 = invariants(u, L);
  s.evolve(u.data(), T);
  auto ex = testing::sample(n, L, [&](double x) { return two_soliton(x, T, k1, x1, k2, x2); });
  const auto inv1 = invariants(u, L);
  const double err = testing::rel_l2(u, ex);
  std::printf("kdv two-soliton rel err %.3e; drift mass %.1e momentum %.1e energy %.1e\n", err,
              std::abs(inv1.mass - inv0.mass) / inv0.mass,
              std::abs(inv1.momentum - inv0.momentum) / inv0.momentum,
              std::abs(inv1.energy - inv0.energy) / std::abs(inv0.energy));
  REQUIRE(err < 1e-6);
  REQUIRE(std::abs(inv1.mass - inv0.mass) / inv0.mass < 1e-12);
  REQUIRE(std::abs(inv1.momentum - inv0.momentum) / inv0.momentum < 1e-8);
  REQUIRE(std::abs(inv1.energy - inv0.energy) / std::abs(inv0.energy) < 1e-7);
}
