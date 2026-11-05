#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "common/grid.hpp"
#include "helpers.hpp"
#include "solvers/kuramoto_sivashinsky.hpp"

namespace {

const double L22 = 22.0;

double ic(double x) {  // smooth, O(1), several unstable modes
  const double q = 2 * pde::kPi / L22;
  return std::cos(q * x) + 0.5 * std::sin(2 * q * x + 0.3) - 0.3 * std::cos(3 * q * x + 1.1);
}

double norm(const std::vector<double>& u) {
  double s = 0;
  for (double v : u) s += v * v;
  return std::sqrt(s);
}

}  // namespace

TEST_CASE("KS: a tiny single mode grows or decays at the linear rate", "[ks]") {
  const int n = 64;
  for (int m : {1, 2, 4}) {  // q = 0.29, 0.57 (unstable), 1.14 (stable)
    const double q = 2 * pde::kPi * m / L22, eps = 1e-9, t = 3.0;
    auto u = testing::sample(n, L22, [&](double x) { return eps * std::cos(q * x); });
    pde::KuramotoSivashinsky s(n, L22, 0.05);
    s.evolve(u.data(), t);
    const double g = std::exp((q * q - q * q * q * q) * t);
    const auto exact = testing::sample(n, L22, [&](double x) { return eps * g * std::cos(q * x); });
    const double rel = testing::max_abs(u, exact) / (eps * g);
    std::printf("ks mode %d growth %.4f rel error %.2e\n", m, g, rel);
    REQUIRE(rel < 1e-6);  // the nonlinear term is O(eps) relative
  }
}

TEST_CASE("KS: the mean is conserved and the step is fourth order", "[ks]") {
  // The stiff k^4 term delays the asymptotic regime: observed orders are 3.15, 3.39 for
  // dt = 0.1 -> 0.025 and 3.69, 3.85 for dt = 0.02 -> 0.005, approaching 4 from below
  // (stiff order reduction of ETDRK4, Hochbruck & Ostermann 2005). The data use dt = 0.01.
  const int n = 64;
  const double T = 5.0;
  auto run = [&](double dt) {
    auto u = testing::sample(n, L22, ic);
    pde::KuramotoSivashinsky s(n, L22, dt);
    s.evolve(u.data(), T);
    return u;
  };
  const auto ref = run(1e-4);
  const double m0 = testing::sum(testing::sample(n, L22, ic));
  REQUIRE(std::abs(testing::sum(ref) - m0) < 1e-11);
  const double e1 = testing::max_abs(run(0.02), ref), e2 = testing::max_abs(run(0.01), ref),
               e3 = testing::max_abs(run(0.005), ref);
  std::printf("ks dt errors %.2e %.2e %.2e orders %.2f %.2f\n", e1, e2, e3, testing::order(e1, e2),
              testing::order(e2, e3));
  REQUIRE(testing::order(e1, e2) > 3.6);
  REQUIRE(testing::order(e2, e3) > 3.75);
}

TEST_CASE("KS: spatial resolution, n = 64 is converged on L = 22", "[ks]") {
  // The attractor's spectrum falls off exponentially: 64 points (21 retained modes after
  // dealiasing) agree with 128 to ~2e-8 after t = 20 (about one Lyapunov time).
  auto run = [&](int n) {
    auto u = testing::sample(n, L22, ic);
    pde::KuramotoSivashinsky s(n, L22, 0.01);
    s.evolve(u.data(), 20.0);
    return u;
  };
  const auto a = run(64), b = run(128);
  double e = 0;
  for (int j = 0; j < 64; ++j) e = std::max(e, std::abs(a[j] - b[2 * j]));
  std::printf("ks n=64 vs n=128 at t=20: %.2e\n", e);
  REQUIRE(e < 1e-7);
}

TEST_CASE("KS: chaotic on L = 22, leading Lyapunov exponent", "[ks]") {
  // Twin trajectories renormalised every tau. Published values for L = 22 are ~0.04-0.05.
  const int n = 64;
  const double dt = 0.05, tau = 1.0, d0 = 1e-8;
  pde::KuramotoSivashinsky s(n, L22, dt);
  auto u = testing::sample(n, L22, ic);
  s.evolve(u.data(), 500.0);  // onto the attractor
  auto v = u;
  for (int j = 0; j < n; ++j) v[j] += d0 * std::cos(2 * pde::kPi * 3 * j / n + 0.7);
  {  // normalise the initial separation
    std::vector<double> d(n);
    for (int j = 0; j < n; ++j) d[j] = v[j] - u[j];
    const double r = d0 / norm(d);
    for (int j = 0; j < n; ++j) v[j] = u[j] + r * d[j];
  }
  double sum = 0, amp = 0;
  const int steps = 20000;
  for (int k = 0; k < steps; ++k) {
    s.evolve(u.data(), tau);
    s.evolve(v.data(), tau);
    std::vector<double> d(n);
    for (int j = 0; j < n; ++j) d[j] = v[j] - u[j];
    const double r = norm(d);
    sum += std::log(r / d0);
    for (int j = 0; j < n; ++j) v[j] = u[j] + d[j] * (d0 / r);
    amp = std::max(amp, norm(u) / std::sqrt(n));
  }
  const double lambda = sum / (steps * tau);
  std::printf("ks L=22 leading Lyapunov exponent %.4f (Lyapunov time %.1f), max rms %.2f\n", lambda, 1 / lambda,
              amp);
  REQUIRE(lambda > 0.03);
  REQUIRE(lambda < 0.06);
  REQUIRE(amp < 5.0);
}
