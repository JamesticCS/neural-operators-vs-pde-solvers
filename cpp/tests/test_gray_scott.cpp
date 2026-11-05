#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "helpers.hpp"
#include "solvers/gray_scott.hpp"

namespace {

using cplx = std::complex<double>;
const double PI = pde::kPi;
const double DU = 2e-5, DV = 1e-5, FF = 0.04, KK = 0.06;

// u = 1 - 0.5 b, v = 0.25 b with b a sum of smooth Gaussian bumps (periodised).
std::vector<double> bumps(int n, double L) {
  const double cx[3] = {0.5, 0.3, 0.7}, cy[3] = {0.5, 0.65, 0.35}, w[3] = {0.08, 0.05, 0.06};
  std::vector<double> s(2 * n * n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double b = 0;
      for (int q = 0; q < 3; ++q)
        for (int mx = -1; mx <= 1; ++mx)
          for (int my = -1; my <= 1; ++my) {
            const double dx = i * L / n - cx[q] * L + mx * L, dy = j * L / n - cy[q] * L + my * L;
            b += std::exp(-(dx * dx + dy * dy) / (2 * w[q] * w[q] * L * L));
          }
      s[i * n + j] = 1 - 0.5 * b;
      s[n * n + i * n + j] = 0.25 * b;
    }
  return s;
}

std::vector<double> run(int n, double dt, double T, std::vector<double> s, double L = 1.0) {
  pde::GrayScott2D g(n, L, DU, DV, FF, KK, dt);
  g.evolve(s.data(), T);
  return s;
}

}  // namespace

TEST_CASE("RFFT2 matches the direct 2D DFT and round-trips", "[gray_scott][fft]") {
  const int n0 = 6, n1 = 8;
  std::vector<double> u(n0 * n1);
  for (int i = 0; i < n0 * n1; ++i) u[i] = std::sin(1.3 * i) + 0.1 * i;
  pde::RFFT2 f(n0, n1);
  std::vector<cplx> U(f.spectral_size());
  f.forward(u.data(), U.data());
  double err = 0;
  for (int a = 0; a < n0; ++a)
    for (int b = 0; b <= n1 / 2; ++b) {
      cplx s = 0;
      for (int i = 0; i < n0; ++i)
        for (int j = 0; j < n1; ++j)
          s += u[i * n1 + j] * std::exp(cplx(0, -2 * PI * (double(a) * i / n0 + double(b) * j / n1)));
      err = std::max(err, std::abs(s - U[a * (n1 / 2 + 1) + b]));
    }
  REQUIRE(err < 1e-12);
  std::vector<double> back(n0 * n1);
  const auto U0 = U;
  f.inverse(U.data(), back.data());
  REQUIRE(U == U0);  // input untouched
  REQUIRE(testing::max_abs(back, u) < 1e-13);
}

TEST_CASE("Gray-Scott: a spatially uniform state follows the reaction ODE", "[gray_scott]") {
  // reference: classical RK4 with a tiny step
  auto rhs = [](double u, double v, double& du, double& dv) {
    du = -u * v * v + FF * (1 - u);
    dv = u * v * v - (FF + KK) * v;
  };
  double u = 0.6, v = 0.3;
  const double T = 50.0, h = 1e-3;
  for (int s = 0; s < static_cast<int>(T / h); ++s) {
    double k1u, k1v, k2u, k2v, k3u, k3v, k4u, k4v;
    rhs(u, v, k1u, k1v);
    rhs(u + 0.5 * h * k1u, v + 0.5 * h * k1v, k2u, k2v);
    rhs(u + 0.5 * h * k2u, v + 0.5 * h * k2v, k3u, k3v);
    rhs(u + h * k3u, v + h * k3v, k4u, k4v);
    u += h / 6 * (k1u + 2 * k2u + 2 * k3u + k4u);
    v += h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v);
  }
  auto err = [&](double dt) {
    const int n = 8;
    std::vector<double> s(2 * n * n);
    for (int i = 0; i < n * n; ++i) {
      s[i] = 0.6;
      s[n * n + i] = 0.3;
    }
    s = run(n, dt, T, s);
    double e = 0;
    for (int i = 0; i < n * n; ++i) e = std::max({e, std::abs(s[i] - u), std::abs(s[n * n + i] - v)});
    return e;
  };
  const double e1 = err(1.0), e2 = err(0.5);
  std::printf("gray-scott uniform ODE errors %.2e %.2e order %.2f\n", e1, e2, testing::order(e1, e2));
  REQUIRE(testing::order(e1, e2) > 3.7);
  REQUIRE(err(0.05) < 1e-9);
}

TEST_CASE("Gray-Scott: with v = 0, u relaxes linearly and exactly", "[gray_scott]") {
  // v = 0 stays 0; u - 1 obeys u_t = Du lap u - F (u - 1): each mode decays at Du |k|^2 + F.
  const int n = 32;
  const double L = 1.0, eps = 0.3, T = 40.0;
  std::vector<double> s(2 * n * n, 0.0), exact(2 * n * n, 0.0);
  const double kx = 2 * PI * 3 / L, ky = 2 * PI * 2 / L, rate = DU * (kx * kx + ky * ky) + FF;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const double c = std::cos(kx * i * L / n + ky * j * L / n);
      s[i * n + j] = 1 + eps * c;
      exact[i * n + j] = 1 + eps * std::exp(-rate * T) * c;
    }
  s = run(n, 1.0, T, s, L);
  std::printf("gray-scott linear relaxation error %.2e\n", testing::max_abs(s, exact));
  REQUIRE(testing::max_abs(s, exact) < 1e-12);
}

TEST_CASE("Gray-Scott: fourth order in time on a pattern-forming run", "[gray_scott]") {
  const int n = 64;
  const double T = 200.0;
  const auto s0 = bumps(n, 1.0);
  const auto ref = run(n, 0.05, T, s0);
  const double e1 = testing::max_abs(run(n, 2.0, T, s0), ref), e2 = testing::max_abs(run(n, 1.0, T, s0), ref),
               e3 = testing::max_abs(run(n, 0.5, T, s0), ref);
  std::printf("gray-scott dt errors %.2e %.2e %.2e orders %.2f %.2f\n", e1, e2, e3, testing::order(e1, e2),
              testing::order(e2, e3));
  REQUIRE(testing::order(e2, e3) > 3.6);
}

TEST_CASE("Gray-Scott: spatial convergence and transpose symmetry", "[gray_scott]") {
  const double T = 200.0, dt = 0.5;
  auto diff = [&](int n) {  // n vs 2n, at the points of the n grid
    const auto a = run(n, dt, T, bumps(n, 1.0)), b = run(2 * n, dt, T, bumps(2 * n, 1.0));
    double e = 0;
    for (int c = 0; c < 2; ++c)
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          e = std::max(e, std::abs(a[c * n * n + i * n + j] - b[c * 4 * n * n + 2 * i * 2 * n + 2 * j]));
    return e;
  };
  // Spectral convergence once the spots are resolved. Measured max differences n vs 2n:
  // 1.4e-1 (64), 3.2e-3 (128), 6.9e-6 (256; omitted here, the 512 run takes ~70 s).
  // With the exact 1/2 dealiasing rule n = 64 keeps only 32 modes per direction.
  const double e64 = diff(64), e128 = diff(128);
  std::printf("gray-scott n vs 2n at t=200: n=64 %.2e, n=128 %.2e\n", e64, e128);
  REQUIRE(e128 < 0.05 * e64);
  REQUIRE(e128 < 1e-2);

  // transposing the initial state transposes the solution
  const int n = 32;
  auto s = bumps(n, 1.0), st = s;
  for (int c = 0; c < 2; ++c)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) st[c * n * n + j * n + i] = s[c * n * n + i * n + j];
  s = run(n, dt, 50.0, s);
  st = run(n, dt, 50.0, st);
  double asym = 0;
  for (int c = 0; c < 2; ++c)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        asym = std::max(asym, std::abs(st[c * n * n + j * n + i] - s[c * n * n + i * n + j]));
  REQUIRE(asym < 1e-12);
}
