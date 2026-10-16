#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <vector>

#include "common/fft.hpp"
#include "common/grid.hpp"
#include "helpers.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("rfft round trip, even and odd lengths") {
  for (int n : {16, 17, 128, 243}) {
    pde::RFFT fft(n);
    auto u = testing::sample(n, 1.0, [](double x) { return std::sin(6.0 * x) + x * x; });
    std::vector<pde::cplx> uh(fft.modes());
    std::vector<double> back(n);
    fft.forward(u.data(), uh.data());
    fft.inverse(uh.data(), back.data());
    REQUIRE(testing::max_abs(u, back) < 1e-13);
  }
}

TEST_CASE("rfft of a single cosine lands in the right mode") {
  const int n = 32;
  pde::RFFT fft(n);
  auto u = testing::sample(n, 2.0 * pde::kPi, [](double x) { return std::cos(3.0 * x); });
  std::vector<pde::cplx> uh(fft.modes());
  fft.forward(u.data(), uh.data());
  REQUIRE_THAT(uh[3].real(), WithinAbs(n / 2.0, 1e-12));
  REQUIRE_THAT(uh[3].imag(), WithinAbs(0.0, 1e-12));
  REQUIRE_THAT(std::abs(uh[2]), WithinAbs(0.0, 1e-12));
}

TEST_CASE("dealias mask follows the strict 2/3 rule") {
  auto m = pde::dealias_mask(96, 2.0 / 3.0);  // keep j < 32
  REQUIRE(m[31] == 1.0);
  REQUIRE(m[32] == 0.0);
  REQUIRE(m[48] == 0.0);
}
