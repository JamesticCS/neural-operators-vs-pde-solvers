#include <pybind11/pybind11.h>

#include "common/version.hpp"

namespace py = pybind11;

PYBIND11_MODULE(pdesolvers, m) {
  m.doc() = "Validated classical PDE solvers (C++) for the neural-operator benchmark";
  m.def("version", &pde::version, "Solver library version");
  m.def("has_openmp", &pde::has_openmp, "Built with OpenMP batch parallelism");
}
