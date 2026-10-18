#pragma once

#include <algorithm>
#include <cmath>

namespace pde {

// Exact Godunov flux for Burgers' flux f(u) = u^2 / 2 (LeVeque 2002, sec. 12.2),
// including the transonic rarefaction (flux 0) that enforces the entropy condition.
inline double godunov_burgers(double ul, double ur) {
  if (ul <= ur) {  // rarefaction
    if (ul > 0.0) return 0.5 * ul * ul;
    if (ur < 0.0) return 0.5 * ur * ur;
    return 0.0;
  }
  const double s = 0.5 * (ul + ur);  // shock, Rankine-Hugoniot speed
  return (s > 0.0) ? 0.5 * ul * ul : 0.5 * ur * ur;
}

inline double minmod(double a, double b) {
  if (a * b <= 0.0) return 0.0;
  return (std::abs(a) < std::abs(b)) ? a : b;
}

}  // namespace pde
