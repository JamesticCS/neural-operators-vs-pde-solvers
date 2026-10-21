#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "common/grid.hpp"
#include "helpers.hpp"
#include "solvers/burgers_viscous.hpp"

using pde::kPi;
const double L2pi = 2.0 * kPi;

namespace {
// Cole-Hopf: phi = 1 + a exp(-nu t) cos x solves phi_t = nu phi_xx, and
// u = -2 nu phi_x / phi solves u_t + u u_x = nu u_xx. Bounded for |a| < 1
// (no exp overflow for small nu, unlike the Gaussian-kernel form).
double cole_hopf(double x, double t, double nu, double a) {
  const double e = a * std::exp(-nu * t);
  return 2.0 * nu * e * std::sin(x) / (1.0 + e * std::cos(x));
}
}  // namespace

TEST_CASE("viscous Burgers: ETDRK4 is fourth order in time (Cole-Hopf)") {
  const double nu = 0.1, a = 0.5, T = 2.0;
  const int n = 64;
  std::vector<double> errs;
  for (double dt : {0.2, 0.1, 0.05, 0.025}) {
    pde::ViscousBurgers s(n, L2pi, nu, dt);
    auto u = testing::sample(n, L2pi, [&](double x) { return cole_hopf(x, 0, nu, a); });
    s.evolve(u.data(), T);
    auto ex = testing::sample(n, L2pi, [&](double x) { return cole_hopf(x, T, nu, a); });
    errs.push_back(testing::max_abs(u, ex));
  }
  for (std::size_t i = 1; i < errs.size(); ++i)
    std::printf("burgers dt-refinement: err=%.3e order=%.2f\n", errs[i], testing::order(errs[i - 1], errs[i]));
  const double p = testing::order(errs[2], errs[3]);
  REQUIRE(p > 3.6);
  REQUIRE(p < 4.5);
  REQUIRE(errs.back() < 1e-6);
}

TEST_CASE("viscous Burgers: fourth order in time with strong nonlinearity") {
  // a = 0.95, nu = 0.1: max|u| ~ 0.6 with a steep front, so N(u) dominates the step error
  const double nu = 0.1, a = 0.95, T = 1.0;
  const int n = 256;
  std::vector<double> errs;
  for (double dt : {0.1, 0.05, 0.025}) {
    pde::ViscousBurgers s(n, L2pi, nu, dt);
    auto u = testing::sample(n, L2pi, [&](double x) { return cole_hopf(x, 0, nu, a); });
    s.evolve(u.data(), T);
    auto ex = testing::sample(n, L2pi, [&](double x) { return cole_hopf(x, T, nu, a); });
    errs.push_back(testing::max_abs(u, ex));
  }
  const double p1 = testing::order(errs[0], errs[1]), p2 = testing::order(errs[1], errs[2]);
  std::printf("burgers strong: err %.3e %.3e %.3e, order %.2f %.2f\n", errs[0], errs[1], errs[2], p1, p2);
  REQUIRE(p1 > 3.5);
  REQUIRE(p1 < 4.5);
  REQUIRE(p2 > 3.5);
  REQUIRE(p2 < 4.5);
}

TEST_CASE("viscous Burgers: spectral convergence in n for a steep front") {
  const double nu = 0.02, a = 0.9, T = 1.0, dt = 2e-3;
  std::vector<double> errs;
  for (int n : {32, 64, 128, 256}) {
    pde::ViscousBurgers s(n, L2pi, nu, dt);
    auto u = testing::sample(n, L2pi, [&](double x) { return cole_hopf(x, 0, nu, a); });
    s.evolve(u.data(), T);
    auto ex = testing::sample(n, L2pi, [&](double x) { return cole_hopf(x, T, nu, a); });
    errs.push_back(testing::max_abs(u, ex));
    std::printf("burgers n=%d err=%.3e\n", n, errs.back());
  }
  REQUIRE(errs[1] < 0.1 * errs[0]);
  REQUIRE(errs[2] < 0.01 * errs[1]);
  REQUIRE(errs[3] < 1e-8);
}

TEST_CASE("viscous Burgers: mean is conserved") {
  const int n = 128;
  pde::ViscousBurgers s(n, L2pi, 0.05, 0.01);
  auto u = testing::sample(n, L2pi, [](double x) { return 0.4 + std::sin(x) + 0.3 * std::cos(3 * x); });
  const double m0 = testing::sum(u);
  s.evolve(u.data(), 3.0);
  REQUIRE(std::abs(testing::sum(u) - m0) / std::abs(m0) < 1e-12);
}
