#include "common/version.hpp"

namespace pde {

std::string version() { return PDE_VERSION; }

bool has_openmp() {
#ifdef PDE_HAVE_OPENMP
  return true;
#else
  return false;
#endif
}

}  // namespace pde
