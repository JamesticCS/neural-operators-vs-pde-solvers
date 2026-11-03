#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

#include <Eigen/SparseCholesky>

#include "common/grid.hpp"
#include "helpers.hpp"
#include "solvers/darcy.hpp"

namespace {

using F2 = std::function<double(double, double)>;
const double PI = pde::kPi;

std::vector<double> cells(int n, const F2& f) {  // values at cell centres, row-major (x index first)
  std::vector<double> v(static_cast<std::size_t>(n) * n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) v[i * n + j] = f((i + 0.5) / n, (j + 0.5) / n);
  return v;
}

std::vector<double> solve(int n, const F2& a, const F2& f) {
  pde::Darcy2D s(n, 1e-12);
  auto av = cells(n, a), fv = cells(n, f);
  std::vector<double> u(av.size());
  s.solve(av.data(), fv.data(), u.data());
  return u;
}

double max_error(int n, const std::vector<double>& u, const F2& exact) {
  return testing::max_abs(u, cells(n, exact));
}

// 2 x 2 block averages: n x n -> n/2 x n/2
std::vector<double> coarsen(int n, const std::vector<double>& u) {
  const int m = n / 2;
  std::vector<double> c(static_cast<std::size_t>(m) * m);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j)
      c[i * m + j] = 0.25 * (u[2 * i * n + 2 * j] + u[2 * i * n + 2 * j + 1] + u[(2 * i + 1) * n + 2 * j] +
                             u[(2 * i + 1) * n + 2 * j + 1]);
  return c;
}

}  // namespace

TEST_CASE("Darcy: smooth coefficient, manufactured solution, second order", "[darcy]") {
  const F2 a = [](double x, double y) { return 2.0 + std::sin(2 * PI * x) * std::cos(2 * PI * y); };
  const F2 u = [](double x, double y) { return std::sin(PI * x) * std::sin(PI * y); };
  const F2 f = [&](double x, double y) {
    const double ax = 2 * PI * std::cos(2 * PI * x) * std::cos(2 * PI * y);
    const double ay = -2 * PI * std::sin(2 * PI * x) * std::sin(2 * PI * y);
    const double ux = PI * std::cos(PI * x) * std::sin(PI * y), uy = PI * std::sin(PI * x) * std::cos(PI * y);
    return 2 * PI * PI * a(x, y) * u(x, y) - (ax * ux + ay * uy);
  };
  double prev = 0;
  for (int n : {32, 64, 128}) {
    const double e = max_error(n, solve(n, a, f), u);
    std::printf("darcy smooth n=%d max error %.2e", n, e);
    if (prev > 0) {
      std::printf("  order %.2f", testing::order(prev, e));
      REQUIRE(testing::order(prev, e) > 1.8);
    }
    std::printf("\n");
    prev = e;
  }
  REQUIRE(prev < 1e-3);
}

TEST_CASE("Darcy: layered medium with the interface on a face, second order", "[darcy]") {
  // a = a1 (x < 1/2), a2 (x > 1/2). u = sin(2 pi x) sin(pi y) / a(x) is continuous
  // (zero at x = 1/2) with continuous flux a u_x, and -div(a grad u) = 5 pi^2 sin(2 pi x) sin(pi y).
  const double a1 = 1.0, a2 = 10.0;
  const F2 a = [&](double x, double) { return x < 0.5 ? a1 : a2; };
  const F2 u = [&](double x, double y) { return std::sin(2 * PI * x) * std::sin(PI * y) / a(x, y); };
  const F2 f = [](double x, double y) { return 5 * PI * PI * std::sin(2 * PI * x) * std::sin(PI * y); };
  double prev = 0;
  for (int n : {32, 64, 128}) {
    const double e = max_error(n, solve(n, a, f), u);
    std::printf("darcy layered n=%d max error %.2e", n, e);
    if (prev > 0) {
      std::printf("  order %.2f", testing::order(prev, e));
      REQUIRE(testing::order(prev, e) > 1.8);
    }
    std::printf("\n");
    prev = e;
  }
}

TEST_CASE("Darcy: curved jump (12 inside a disc, 3 outside) converges at least at first order", "[darcy]") {
  // An interface that cuts cells puts the coefficient jump O(h) out of place, so only
  // first order is guaranteed; for block averages we observe ~1.4-1.5 (errors partly
  // cancel along the curve). Checked by self-convergence of 2 x 2 block averages.
  const F2 a = [](double x, double y) { return std::hypot(x - 0.5, y - 0.45) < 0.3 ? 12.0 : 3.0; };
  const F2 one = [](double, double) { return 1.0; };
  std::vector<std::vector<double>> sol;
  for (int n : {64, 128, 256, 512}) sol.push_back(solve(n, a, one));
  auto diff = [&](int k) {  // || coarsen(sol[k+1]) - sol[k] || relative, on the 64 grid
    std::vector<double> fine = sol[k + 1], coarse = sol[k];
    int n = 64 << (k + 1);
    while (n > 64) {
      fine = coarsen(n, fine);
      n /= 2;
    }
    n = 64 << k;
    while (n > 64) {
      coarse = coarsen(n, coarse);
      n /= 2;
    }
    return testing::rel_l2(coarse, fine);
  };
  const double d0 = diff(0), d1 = diff(1), d2 = diff(2);
  std::printf("darcy disc self-convergence %.2e %.2e %.2e orders %.2f %.2f\n", d0, d1, d2, testing::order(d0, d1),
              testing::order(d1, d2));
  REQUIRE(testing::order(d1, d2) > 0.8);
  REQUIRE(d2 < 1e-2);
}

TEST_CASE("Darcy: CG matches a direct solve; maximum principle; symmetry", "[darcy]") {
  const int n = 48;
  std::mt19937 gen(7);
  std::bernoulli_distribution coin(0.5);
  std::vector<double> a(n * n), at(n * n), f(n * n, 1.0);
  for (double& v : a) v = coin(gen) ? 12.0 : 3.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) at[j * n + i] = a[i * n + j];

  pde::Darcy2D s(n, 1e-12);
  std::vector<double> u(n * n), ut(n * n);
  s.solve(a.data(), f.data(), u.data());
  REQUIRE(s.iterations() > 0);
  s.solve(at.data(), f.data(), ut.data());

  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> direct(Eigen::SparseMatrix<double>(s.assemble(a.data())));
  const Eigen::VectorXd ud = direct.solve(Eigen::Map<Eigen::VectorXd>(f.data(), n * n));
  std::vector<double> uds(ud.data(), ud.data() + n * n);
  std::printf("darcy CG iterations %d, CG vs LDLT rel diff %.2e\n", s.iterations(), testing::rel_l2(u, uds));
  REQUIRE(testing::rel_l2(u, uds) < 1e-10);

  for (double v : u) REQUIRE(v > 0.0);
  double asym = 0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) asym = std::max(asym, std::abs(ut[j * n + i] - u[i * n + j]));
  REQUIRE(asym < 1e-10);
}

TEST_CASE("Darcy: batch matches single solves; bad input rejected", "[darcy]") {
  const int n = 32, B = 5;
  std::mt19937 gen(3);
  std::uniform_real_distribution<double> unif(1.0, 5.0);
  std::vector<double> a(B * n * n), f(n * n, 1.0), u(B * n * n);
  for (double& v : a) v = unif(gen);
  const int iters = pde::darcy_batch(n, B, a.data(), f.data(), u.data(), 1e-12, 2);
  REQUIRE(iters > 0);
  pde::Darcy2D s(n, 1e-12);
  for (int b = 0; b < B; ++b) {
    std::vector<double> one(n * n);
    s.solve(a.data() + b * n * n, f.data(), one.data());
    REQUIRE(testing::max_abs(one, std::vector<double>(u.begin() + b * n * n, u.begin() + (b + 1) * n * n)) == 0.0);
  }
  a[17] = 0.0;
  REQUIRE_THROWS(pde::darcy_batch(n, B, a.data(), f.data(), u.data()));
  REQUIRE_THROWS(pde::Darcy2D(1));
}
