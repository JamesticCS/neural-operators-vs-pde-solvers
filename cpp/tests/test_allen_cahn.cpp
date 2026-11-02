#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "helpers.hpp"
#include "solvers/allen_cahn.hpp"

namespace {

// Ginzburg-Landau energy  E = int eps^2/2 u_x^2 + (u^2 - 1)^2 / 4  (non-increasing in time).
double energy(const std::vector<double>& u, double L, double eps) {
  const int n = static_cast<int>(u.size());
  pde::RFFT fft(n);
  std::vector<pde::cplx> uh(n / 2 + 1);
  fft.forward(u.data(), uh.data());
  auto k = pde::rfft_wavenumbers(n, L);
  for (int j = 0; j <= n / 2; ++j) uh[j] *= pde::cplx(0.0, k[j]);
  if (n % 2 == 0) uh[n / 2] = 0;
  std::vector<double> ux(n);
  fft.inverse(uh.data(), ux.data());
  double e = 0;
  for (int j = 0; j < n; ++j) e += 0.5 * eps * eps * ux[j] * ux[j] + 0.25 * std::pow(u[j] * u[j] - 1, 2);
  return e * L / n;
}

double smooth_ic(double x) {  // |u| < 1, a few modes on [0, 2 pi)
  return 0.5 * std::sin(x) + 0.3 * std::cos(3 * x + 0.4) - 0.15 * std::sin(5 * x + 1.0);
}

}  // namespace

TEST_CASE("Allen-Cahn: spatially uniform state follows the logistic-cubic ODE", "[allen_cahn]") {
  // u_t = u - u^3  =>  u(t) = u0 e^t / sqrt(1 + u0^2 (e^{2t} - 1))
  const double u0 = 0.2, t = 2.0;
  const double exact = u0 * std::exp(t) / std::sqrt(1 + u0 * u0 * (std::exp(2 * t) - 1));
  auto error = [&](double dt) {
    pde::AllenCahn s(32, 1.0, 0.05, dt);
    std::vector<double> u(32, u0);
    s.evolve(u.data(), t);
    double e = 0;
    for (double v : u) e = std::max(e, std::abs(v - exact));
    return e;
  };
  const double e1 = error(0.02), e2 = error(0.01);
  std::printf("uniform state errors %.2e %.2e order %.2f\n", e1, e2, testing::order(e1, e2));
  REQUIRE(testing::order(e1, e2) > 3.8);
  REQUIRE(error(0.001) < 1e-13);
}

TEST_CASE("Allen-Cahn: a well-separated front pair is stationary", "[allen_cahn]") {
  // Each tanh((x - a) / (sqrt2 eps)) is an exact stationary front on the line; two of
  // them a distance pi apart interact only through tails ~ exp(-sqrt2 pi / eps) ~ 1e-38.
  const double L = 2 * pde::kPi, eps = 0.05, a = 0.5 * pde::kPi, b = 1.5 * pde::kPi;
  const int n = 1024;
  auto front_pair = [&](double x) {
    return -std::tanh((x - a) / (std::sqrt(2.0) * eps)) * std::tanh((x - b) / (std::sqrt(2.0) * eps));
  };
  auto u = testing::sample(n, L, front_pair);
  const auto u0 = u;
  pde::AllenCahn s(n, L, eps, 1e-3);
  s.evolve(u.data(), 5.0);
  const double drift = testing::max_abs(u, u0);
  std::printf("front pair drift after t=5: %.2e\n", drift);
  REQUIRE(drift < 1e-6);
}

TEST_CASE("Allen-Cahn: fourth-order convergence in time", "[allen_cahn]") {
  const double L = 2 * pde::kPi, eps = 0.1, T = 1.0;
  const int n = 128;
  auto run = [&](double dt) {
    auto u = testing::sample(n, L, smooth_ic);
    pde::AllenCahn s(n, L, eps, dt);
    s.evolve(u.data(), T);
    return u;
  };
  const auto ref = run(1e-3);
  const double e1 = testing::max_abs(run(0.1), ref), e2 = testing::max_abs(run(0.05), ref),
               e3 = testing::max_abs(run(0.025), ref);
  std::printf("allen-cahn dt errors %.2e %.2e %.2e orders %.2f %.2f\n", e1, e2, e3, testing::order(e1, e2),
              testing::order(e2, e3));
  REQUIRE(testing::order(e1, e2) > 3.6);
  REQUIRE(testing::order(e2, e3) > 3.6);
}

TEST_CASE("Allen-Cahn: energy decreases and the maximum principle holds", "[allen_cahn]") {
  // The maximum principle holds for the PDE; a spectral discretisation keeps it only up
  // to its (exponentially small) resolution error, so the fronts (width ~ sqrt2 eps = 0.07)
  // are resolved with ~20 points each here.
  const double L = 2 * pde::kPi, eps = 0.05;
  const int n = 1024;
  auto u = testing::sample(n, L, smooth_ic);
  pde::AllenCahn s(n, L, eps, 1e-3);
  double e_prev = energy(u, L, eps);
  for (int k = 0; k < 40; ++k) {
    s.evolve(u.data(), 0.1);
    const double e = energy(u, L, eps);
    REQUIRE(e <= e_prev + 1e-12);
    e_prev = e;
    for (double v : u) REQUIRE(std::abs(v) <= 1.0 + 1e-8);
  }
}
