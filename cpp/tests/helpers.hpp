#pragma once

#include <cmath>
#include <functional>
#include <vector>

#include "common/grid.hpp"

namespace testing {

inline std::vector<double> sample(int n, double L, const std::function<double(double)>& f) {
  std::vector<double> u(n);
  for (int j = 0; j < n; ++j) u[j] = f(j * L / n);
  return u;
}

inline double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    num += (a[i] - b[i]) * (a[i] - b[i]);
    den += b[i] * b[i];
  }
  return std::sqrt(num / den);
}

inline double max_abs(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

// L1 norm of a - b with cell width dx.
inline double l1(const std::vector<double>& a, const std::vector<double>& b, double dx) {
  double s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) s += std::abs(a[i] - b[i]);
  return s * dx;
}

inline double sum(const std::vector<double>& a) {
  double s = 0;
  for (double v : a) s += v;
  return s;
}

// Observed order from errors at successive refinements by factor r.
inline double order(double e_coarse, double e_fine, double r = 2.0) {
  return std::log(e_coarse / e_fine) / std::log(r);
}

// Cell averages of f on n cells of [0, L) by 4-point Gauss-Legendre per cell.
inline std::vector<double> cell_averages(int n, double L, const std::function<double(double)>& f) {
  static const double gx[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
  static const double gw[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
  const double dx = L / n;
  std::vector<double> u(n);
  for (int i = 0; i < n; ++i) {
    const double c = (i + 0.5) * dx;
    double s = 0;
    for (int q = 0; q < 4; ++q) s += gw[q] * f(c + 0.5 * dx * gx[q]);
    u[i] = 0.5 * s;
  }
  return u;
}

}  // namespace testing
