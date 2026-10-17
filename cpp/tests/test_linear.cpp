#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "helpers.hpp"
#include "solvers/advection.hpp"
#include "solvers/heat.hpp"
#include "solvers/wave.hpp"

using pde::kPi;
const double L2pi = 2.0 * kPi;

TEST_CASE("advection: exact shift of smooth periodic data") {
  const double c = 1.0, T = 1.3;
  auto f = [](double x) { return std::exp(std::sin(x)); };
  pde::Advection s(64, L2pi, c);
  auto u = testing::sample(64, L2pi, f);
  s.evolve(u.data(), T);
  auto ex = testing::sample(64, L2pi, [&](double x) { return f(x - c * T); });
  REQUIRE(testing::max_abs(u, ex) < 1e-12);
}

TEST_CASE("advection: spectral (geometric) convergence in n") {
  auto f = [](double x) { return std::exp(std::sin(x)); };
  std::vector<double> errs;
  for (int n : {8, 16, 32}) {
    pde::Advection s(n, L2pi, 1.0);
    auto u = testing::sample(n, L2pi, f);
    s.evolve(u.data(), 0.77);
    auto ex = testing::sample(n, L2pi, [&](double x) { return f(x - 0.77); });
    errs.push_back(testing::max_abs(u, ex));
  }
  REQUIRE(errs[0] > 1e-5);
  REQUIRE(errs[1] < 1e-3 * errs[0]);
  REQUIRE(errs[2] < 1e-13);
}

TEST_CASE("heat: matches the Fourier-series solution and conserves the mean") {
  const double nu = 0.1, T = 0.7;
  const int n = 64;
  auto exact = [&](double x, double t) {
    double s = 0.3 + std::cos(3.0 * x) * std::exp(-9.0 * nu * t);
    for (int k = 1; k <= 5; ++k) s += std::sin(k * x) / k * std::exp(-nu * k * k * t);
    return s;
  };
  pde::Heat h(n, L2pi, nu);
  auto u = testing::sample(n, L2pi, [&](double x) { return exact(x, 0.0); });
  const double mean0 = testing::sum(u) / n;
  h.evolve(u.data(), T);
  auto ex = testing::sample(n, L2pi, [&](double x) { return exact(x, T); });
  REQUIRE(testing::max_abs(u, ex) < 1e-13);
  REQUIRE(std::abs(testing::sum(u) / n - mean0) < 1e-14);
}

namespace {
// Wave energy E = 1/2 int (u_t^2 + c^2 u_x^2) dx, evaluated spectrally (Parseval).
double wave_energy(const std::vector<double>& s, int n, double L, double c) {
  pde::RFFT fft(n);
  std::vector<pde::cplx> uh(n / 2 + 1), vh(n / 2 + 1);
  fft.forward(s.data(), uh.data());
  fft.forward(s.data() + n, vh.data());
  auto k = pde::rfft_wavenumbers(n, L);
  double e = 0;
  for (int j = 0; j <= n / 2; ++j) {
    const double w = (j == 0 || (n % 2 == 0 && j == n / 2)) ? 1.0 : 2.0;
    e += w * (std::norm(vh[j]) + c * c * k[j] * k[j] * std::norm(uh[j]));
  }
  return 0.5 * e * L / (double(n) * n);
}
}  // namespace

TEST_CASE("wave: d'Alembert solution and exact energy conservation") {
  const int n = 64;
  const double c = 1.5, T = 0.9;
  auto f = [](double x) { return std::exp(std::sin(x)); };
  auto g = [](double x) { return std::cos(2.0 * x); };
  std::vector<double> s(2 * n);
  for (int j = 0; j < n; ++j) {
    const double x = j * L2pi / n;
    s[j] = f(x);
    s[n + j] = g(x);
  }
  const double e0 = wave_energy(s, n, L2pi, c);
  pde::Wave w(n, L2pi, c);
  w.evolve(s.data(), T);
  std::vector<double> u(s.begin(), s.begin() + n);
  auto ex = testing::sample(n, L2pi, [&](double x) {
    return 0.5 * (f(x - c * T) + f(x + c * T)) +
           (std::sin(2.0 * (x + c * T)) - std::sin(2.0 * (x - c * T))) / (4.0 * c);
  });
  REQUIRE(testing::max_abs(u, ex) < 1e-12);
  REQUIRE(std::abs(wave_energy(s, n, L2pi, c) - e0) / e0 < 1e-12);
}
