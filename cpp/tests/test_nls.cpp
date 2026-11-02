#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "solvers/nls.hpp"

namespace {

using cplx = std::complex<double>;

// Moving bright soliton of i psi_t + psi_xx / 2 + |psi|^2 psi = 0:
//   psi = a sech(a (x - x0 - v t)) exp(i (v x - (v^2 - a^2) t / 2)).
// On [0, L) with v L a multiple of 2 pi the phase is periodic; images are summed
// (tails at distance L/2 = 25 are ~e^{-25}).
cplx soliton(double x, double t, double a, double v, double x0, double L) {
  double env = 0;
  for (int m = -2; m <= 2; ++m) env += a / std::cosh(a * (x - x0 - v * t + m * L));
  return env * std::exp(cplx(0.0, v * x - 0.5 * (v * v - a * a) * t));
}

std::vector<double> state_of(int n, double L, double t, double a, double v, double x0) {
  std::vector<double> s(2 * n);
  for (int j = 0; j < n; ++j) {
    const cplx p = soliton(j * L / n, t, a, v, x0, L);
    s[j] = p.real();
    s[n + j] = p.imag();
  }
  return s;
}

double err(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size() / 2; ++i)
    m = std::max(m, std::abs(cplx(a[i] - b[i], a[i + a.size() / 2] - b[i + a.size() / 2])));
  return m;
}

double mass(const std::vector<double>& s, double L) {
  const std::size_t n = s.size() / 2;
  double m = 0;
  for (std::size_t j = 0; j < n; ++j) m += s[j] * s[j] + s[n + j] * s[n + j];
  return m * L / n;
}

// Hamiltonian H = int |psi_x|^2 / 2 - |psi|^4 / 2 (spectral derivative).
double hamiltonian(const std::vector<double>& s, double L) {
  const int n = static_cast<int>(s.size() / 2);
  std::vector<cplx> p(n);
  for (int j = 0; j < n; ++j) p[j] = cplx(s[j], s[n + j]);
  std::vector<cplx> px = p;
  pde::CFFT fft(n);
  fft.forward(px.data());
  for (int j = 0; j < n; ++j) {
    const int m = j <= n / 2 ? j : j - n;
    px[j] *= cplx(0.0, 2 * pde::kPi * m / L);
  }
  if (n % 2 == 0) px[n / 2] = 0;
  fft.inverse(px.data());
  double h = 0;
  for (int j = 0; j < n; ++j) h += 0.5 * std::norm(px[j]) - 0.5 * std::norm(p[j]) * std::norm(p[j]);
  return h * L / n;
}

const double L = 16 * pde::kPi, A = 1.0, V = 0.5, X0 = 8 * pde::kPi;  // V L = 8 pi

}  // namespace

TEST_CASE("NLS: moving soliton, second order in time", "[nls]") {
  const int n = 512;
  const double T = 4.0;
  const auto exact = state_of(n, L, T, A, V, X0);
  double prev = 0;
  for (double dt : {0.02, 0.01, 0.005}) {
    auto s = state_of(n, L, 0.0, A, V, X0);
    pde::NLS solver(n, L, dt);
    solver.evolve(s.data(), T);
    const double e = err(s, exact);
    std::printf("nls dt=%.3f error %.2e", dt, e);
    if (prev > 0) std::printf("  order %.2f", std::log2(prev / e));
    std::printf("\n");
    if (prev > 0) REQUIRE(std::log2(prev / e) > 1.9);
    prev = e;
  }
  REQUIRE(prev < 1e-4);
}

TEST_CASE("NLS: mass exactly conserved, energy to O(dt^2)", "[nls]") {
  const int n = 256;
  // two solitons of different amplitude that collide
  auto initial = [&] {
    std::vector<double> s(2 * n);
    for (int j = 0; j < n; ++j) {
      const double x = j * L / n;
      const cplx p = soliton(x, 0, 1.2, 0.5, 0.35 * L, L) + soliton(x, 0, 0.8, -0.25, 0.65 * L, L);
      s[j] = p.real();
      s[n + j] = p.imag();
    }
    return s;
  };
  auto max_energy_drift = [&](double dt) {
    auto s = initial();
    const double m0 = mass(s, L), h0 = hamiltonian(s, L);
    pde::NLS solver(n, L, dt);
    double drift = 0;
    for (int k = 0; k < 20; ++k) {
      solver.evolve(s.data(), 1.0);
      REQUIRE(std::abs(mass(s, L) - m0) < 1e-12 * m0);  // exact for split-step
      drift = std::max(drift, std::abs(hamiltonian(s, L) - h0) / std::abs(h0));
    }
    return drift;
  };
  const double d1 = max_energy_drift(0.004), d2 = max_energy_drift(0.002);
  std::printf("nls relative energy drift %.2e %.2e order %.2f\n", d1, d2, std::log2(d1 / d2));
  REQUIRE(std::log2(d1 / d2) > 1.8);
  REQUIRE(d2 < 1e-4);
}

TEST_CASE("NLS: t = 0 is the identity and bad arguments are rejected", "[nls]") {
  auto s = state_of(64, L, 0.0, A, V, X0);
  const auto s0 = s;
  pde::NLS solver(64, L, 0.01);
  solver.evolve(s.data(), 0.0);
  REQUIRE(s == s0);
  REQUIRE_THROWS(pde::NLS(2, L, 0.01));
  REQUIRE_THROWS(pde::NLS(64, L, 0.0));
}
