#pragma once

#include <cmath>
#include <numbers>
#include <vector>

namespace pde {

constexpr double kPi = std::numbers::pi;

// Periodic grid x_j = j L / n, j = 0..n-1.
inline std::vector<double> grid_points(int n, double L) {
  std::vector<double> x(n);
  for (int j = 0; j < n; ++j) x[j] = j * L / n;
  return x;
}

// Wavenumbers of the real FFT: k_j = 2 pi j / L, j = 0..n/2.
inline std::vector<double> rfft_wavenumbers(int n, double L) {
  std::vector<double> k(n / 2 + 1);
  for (int j = 0; j <= n / 2; ++j) k[j] = 2.0 * kPi * j / L;
  return k;
}

// Dealiasing mask on the rfft modes: keep mode j iff j < keep_fraction * n / 2.
// keep_fraction = 2/3 removes aliasing of quadratic products exactly,
// keep_fraction = 1/2 does the same for cubic products. The Nyquist mode
// is always removed, which also keeps odd derivatives real.
inline std::vector<double> dealias_mask(int n, double keep_fraction) {
  std::vector<double> m(n / 2 + 1, 0.0);
  const double cut = keep_fraction * n / 2.0;
  for (int j = 0; j <= n / 2; ++j) m[j] = (j < cut) ? 1.0 : 0.0;
  if (n % 2 == 0) m[n / 2] = 0.0;
  return m;
}

}  // namespace pde
