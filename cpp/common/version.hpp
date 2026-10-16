#pragma once

#include <string>

namespace pde {

// Solver version, written into every generated HDF5 file.
std::string version();

// True if the library was built with OpenMP batch parallelism.
bool has_openmp();

}  // namespace pde
