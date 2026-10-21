#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "common/grid.hpp"
#include "helpers.hpp"
#include "solvers/burgers_inviscid.hpp"

using pde::FvScheme;
using pde::kPi;

namespace {

// Smooth data, before the shock forms: u(x,t) = u0(xi), xi + t u0(xi) = x.
double u0_smooth(double x) { return 0.5 + 0.25 * std::sin(2.0 * kPi * x); }

double exact_smooth(double x, double t) {
  double xi = x;
  for (int it = 0; it < 60; ++it) {
    const double f = xi + t * u0_smooth(xi) - x;
    const double fp = 1.0 + t * 0.25 * 2.0 * kPi * std::cos(2.0 * kPi * xi);
    const double d = f / fp;
    xi -= d;
    if (std::abs(d) < 1e-15) break;
  }
  return u0_smooth(xi);
}

// Shock + rarefaction from u0 = 1 on [0.2, 0.6), 0 elsewhere (on [0,1)).
// Valid until the fan catches the shock at t = 0.8. Antiderivative for exact
// cell averages.
double antideriv_riemann(double x, double t) {
  const double a = 0.2, xr = a + t, xs = 0.6 + 0.5 * t;  // fan edge, shock (RH speed 1/2)
  if (x <= a) return 0.0;
  if (x <= xr) return (x - a) * (x - a) / (2.0 * t);
  if (x <= xs) return 0.5 * t + (x - xr);
  return 0.5 * t + (xs - xr);
}

std::vector<double> exact_riemann_avg(int n, double t) {
  std::vector<double> u(n);
  const double dx = 1.0 / n;
  for (int i = 0; i < n; ++i) u[i] = (antideriv_riemann((i + 1) * dx, t) - antideriv_riemann(i * dx, t)) / dx;
  return u;
}

// Position where u crosses 0.5 going down, searching x in (lo, hi).
double shock_position(const std::vector<double>& u, double lo, double hi) {
  const int n = static_cast<int>(u.size());
  const double dx = 1.0 / n;
  for (int i = 0; i < n - 1; ++i) {
    const double x0 = (i + 0.5) * dx;
    if (x0 < lo || x0 > hi) continue;
    if (u[i] >= 0.5 && u[i + 1] < 0.5) return x0 + dx * (u[i] - 0.5) / (u[i] - u[i + 1]);
  }
  return -1.0;
}

std::vector<double> run(int n, FvScheme s, double cfl, std::vector<double> u, double T) {
  pde::InviscidBurgers b(n, 1.0, s, cfl);
  b.evolve(u.data(), T);
  return u;
}

}  // namespace

TEST_CASE("inviscid Burgers: L1 order on smooth pre-shock data (1 Godunov, 2 MUSCL)") {
  const double T = 0.3;  // shock forms at t* = 1/(0.5 pi) ~ 0.64
  for (auto [scheme, cfl, lo, hi, name] :
       {std::tuple{FvScheme::Godunov, 0.9, 0.85, 1.2, "godunov"},
        std::tuple{FvScheme::MUSCL, 0.45, 1.7, 2.3, "muscl"}}) {
    std::vector<double> errs;
    for (int n : {64, 128, 256, 512}) {
      auto u0 = testing::cell_averages(n, 1.0, u0_smooth);
      auto u = run(n, scheme, cfl, u0, T);
      auto ex = testing::cell_averages(n, 1.0, [&](double x) { return exact_smooth(x, T); });
      errs.push_back(testing::l1(u, ex, 1.0 / n));
    }
    const double p = testing::order(errs[2], errs[3]);
    std::printf("%s smooth L1: %.3e -> %.3e, order %.2f\n", name, errs[2], errs[3], p);
    REQUIRE(p > lo);
    REQUIRE(p < hi);
  }
}

TEST_CASE("inviscid Burgers: shock + rarefaction Riemann problem converges in L1") {
  const double T = 0.4;
  double prev_g = 0, prev_m = 0;
  for (int n : {200, 400, 800, 1600}) {
    std::vector<double> u0(n);  // jumps at 0.2 and 0.6 fall on cell edges
    for (int i = 0; i < n; ++i) {
      const double x = (i + 0.5) / n;
      u0[i] = (x >= 0.2 && x < 0.6) ? 1.0 : 0.0;
    }
    auto ex = exact_riemann_avg(n, T);
    const double eg = testing::l1(run(n, FvScheme::Godunov, 0.9, u0, T), ex, 1.0 / n);
    const double em = testing::l1(run(n, FvScheme::MUSCL, 0.45, u0, T), ex, 1.0 / n);
    if (prev_g > 0)
      std::printf("riemann n=%d godunov %.3e (p=%.2f)  muscl %.3e (p=%.2f)\n", n, eg,
                  testing::order(prev_g, eg), em, testing::order(prev_m, em));
    if (n == 1600) {
      REQUIRE(testing::order(prev_g, eg) > 0.6);
      REQUIRE(testing::order(prev_m, em) > 0.6);
      REQUIRE(em < eg);
    }
    prev_g = eg;
    prev_m = em;
  }
}

TEST_CASE("inviscid Burgers: shock moves at the Rankine-Hugoniot speed") {
  const int n = 1600;
  std::vector<double> u0(n);
  for (int i = 0; i < n; ++i) {
    const double x = (i + 0.5) / n;
    u0[i] = (x >= 0.2 && x < 0.6) ? 1.0 : 0.0;
  }
  auto u1 = run(n, FvScheme::MUSCL, 0.45, u0, 0.2);
  auto u2 = run(n, FvScheme::MUSCL, 0.45, u0, 0.6);
  const double x1 = shock_position(u1, 0.6, 0.9), x2 = shock_position(u2, 0.75, 0.99);
  const double speed = (x2 - x1) / 0.4;
  std::printf("shock: x(0.2)=%.5f (exact 0.70000)  x(0.6)=%.5f (exact 0.90000)  speed=%.5f\n", x1, x2, speed);
  REQUIRE(std::abs(x1 - 0.7) < 2.0 / n);
  REQUIRE(std::abs(x2 - 0.9) < 2.0 / n);
  REQUIRE(std::abs(speed - 0.5) < 0.01);
}

TEST_CASE("inviscid Burgers: transonic rarefaction (entropy condition, no expansion shock)") {
  // On [0,1): u0 = -1 on [0, 0.5), +1 on [0.5, 1). The jump at 0.5 must open
  // into the fan u = (x - 0.5)/t; the jump at 0 is a stationary shock.
  const int n = 400;
  const double T = 0.2;
  std::vector<double> u0(n);
  for (int i = 0; i < n; ++i) u0[i] = ((i + 0.5) / n < 0.5) ? -1.0 : 1.0;
  for (auto s : {FvScheme::Godunov, FvScheme::MUSCL}) {
    auto u = run(n, s, s == FvScheme::Godunov ? 0.9 : 0.45, u0, T);
    double err = 0;
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
      const double x = (i + 0.5) / n;
      if (x < 0.15 || x > 0.85) continue;
      double ex = (x - 0.5) / T;
      ex = std::max(-1.0, std::min(1.0, ex));
      err += std::abs(u[i] - ex);
      ++cnt;
    }
    err /= cnt;
    const double mid = 0.5 * (u[n / 2 - 1] + u[n / 2]);
    std::printf("transonic fan: mean |err| = %.3e, u(0.5) = %.2e\n", err, mid);
    REQUIRE(err < 0.02);
    REQUIRE(std::abs(u[n / 2 - 1]) < 0.05);  // an expansion shock would leave -1 / +1 here
    REQUIRE(std::abs(u[n / 2]) < 0.05);
  }
}

namespace {
std::vector<double> random_steps(int n, unsigned seed) {
  // deterministic pseudo-random piecewise-constant data with mixed signs
  std::vector<double> u(n);
  unsigned s = seed;
  auto rnd = [&]() { s = s * 1664525u + 1013904223u; return (s >> 8) / double(1u << 24); };
  double v = 2 * rnd() - 1;
  int next = 0;
  for (int i = 0; i < n; ++i) {
    if (i == next) { v = 2 * rnd() - 1; next = i + 10 + static_cast<int>(rnd() * n / 5); }
    u[i] = v;
  }
  return u;
}

double total_variation(const std::vector<double>& u) {
  double tv = 0;
  for (std::size_t i = 0; i < u.size(); ++i) tv += std::abs(u[(i + 1) % u.size()] - u[i]);
  return tv;
}
}  // namespace

TEST_CASE("inviscid Burgers: reflection symmetry u(x) -> -u(-x) holds to round-off") {
  // Exercises every sign combination of the Godunov flux (left- and right-moving shocks).
  const int n = 256;
  for (auto s : {FvScheme::Godunov, FvScheme::MUSCL}) {
    for (unsigned seed : {1u, 2u, 3u}) {
      auto u0 = random_steps(n, seed);
      std::vector<double> v0(n);
      for (int i = 0; i < n; ++i) v0[i] = -u0[n - 1 - i];
      auto u = run(n, s, 0.45, u0, 0.3);
      auto v = run(n, s, 0.45, v0, 0.3);
      double m = 0;
      for (int i = 0; i < n; ++i) m = std::max(m, std::abs(v[i] + u[n - 1 - i]));
      REQUIRE(m < 1e-12);
    }
  }
}

TEST_CASE("inviscid Burgers: left-moving shock at the Rankine-Hugoniot speed") {
  // u0 = 0.5 on [0, 0.5), -1 on [0.5, 1): shock at 0.5 with speed (0.5 - 1)/2 = -0.25.
  const int n = 1600;
  std::vector<double> u0(n);
  for (int i = 0; i < n; ++i) u0[i] = ((i + 0.5) / n < 0.5) ? 0.5 : -1.0;
  auto pos = [&](const std::vector<double>& u) {  // where u crosses -0.25 going down, x in (0.3, 0.5)
    for (int i = 0; i < n - 1; ++i) {
      const double x0 = (i + 0.5) / n;
      if (x0 > 0.3 && x0 < 0.5 && u[i] >= -0.25 && u[i + 1] < -0.25)
        return x0 + (u[i] + 0.25) / (u[i] - u[i + 1]) / n;
    }
    return -1.0;
  };
  for (auto s : {FvScheme::Godunov, FvScheme::MUSCL}) {
    const double x1 = pos(run(n, s, 0.45, u0, 0.1)), x2 = pos(run(n, s, 0.45, u0, 0.5));
    std::printf("left shock: x(0.1)=%.5f (0.47500) x(0.5)=%.5f (0.37500) speed=%.5f\n", x1, x2, (x2 - x1) / 0.4);
    REQUIRE(std::abs(x1 - 0.475) < 3.0 / n);
    REQUIRE(std::abs(x2 - 0.375) < 3.0 / n);
    REQUIRE(std::abs((x2 - x1) / 0.4 + 0.25) < 0.01);
  }
}

TEST_CASE("inviscid Burgers: total variation non-increasing and maximum principle") {
  const int n = 400;
  for (auto s : {FvScheme::Godunov, FvScheme::MUSCL}) {
    auto u0 = random_steps(n, 7u);
    const double lo = *std::min_element(u0.begin(), u0.end());
    const double hi = *std::max_element(u0.begin(), u0.end());
    auto u = u0;
    double tv = total_variation(u0);
    pde::InviscidBurgers b(n, 1.0, s, 0.45);
    for (int k = 0; k < 20; ++k) {
      b.evolve(u.data(), 0.05);
      const double tv_new = total_variation(u);
      REQUIRE(tv_new <= tv + 1e-12);
      tv = tv_new;
      for (double v : u) {
        REQUIRE(v >= lo - 1e-12);
        REQUIRE(v <= hi + 1e-12);
      }
    }
  }
}

TEST_CASE("inviscid Burgers: non-finite input returns NaN instead of hanging") {
  std::vector<double> u(32, 0.1);
  u[5] = std::numeric_limits<double>::infinity();
  pde::InviscidBurgers b(32, 1.0, FvScheme::MUSCL, 0.45);
  b.evolve(u.data(), 0.1);
  REQUIRE(std::isnan(u[0]));
}

TEST_CASE("inviscid Burgers: total mass conserved to round-off") {
  const int n = 256;
  auto u0 = testing::cell_averages(n, 1.0, [](double x) { return std::sin(2 * kPi * x) + 0.5 * std::cos(6 * kPi * x) + 0.2; });
  const double m0 = testing::sum(u0);
  for (auto s : {FvScheme::Godunov, FvScheme::MUSCL}) {
    auto u = run(n, s, 0.45, u0, 1.5);  // well past shock formation
    REQUIRE(std::abs(testing::sum(u) - m0) < 1e-12 * n);
  }
}
