#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "common/solver.hpp"
#include "common/version.hpp"
#include "solvers/advection.hpp"
#include "solvers/allen_cahn.hpp"
#include "solvers/burgers_inviscid.hpp"
#include "solvers/burgers_viscous.hpp"
#include "solvers/heat.hpp"
#include "solvers/kdv.hpp"
#include "solvers/nls.hpp"
#include "solvers/wave.hpp"

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

Array evolve(pde::Solver& s, const Array& u0, double t) {
  const int S = s.state_size();
  if (u0.ndim() != 1 || u0.shape(0) != S)
    throw std::invalid_argument("state must be 1-D of length " + std::to_string(S));
  if (!(t >= 0.0)) throw std::invalid_argument("t must be non-negative");
  Array out(S);
  std::copy(u0.data(), u0.data() + S, out.mutable_data());
  {
    py::gil_scoped_release release;
    s.evolve(out.mutable_data(), t);
  }
  return out;
}

Array trajectories(const pde::Solver& s, const Array& U0, const std::vector<double>& times, int nthreads) {
  const int S = s.state_size();
  if (U0.ndim() != 2 || U0.shape(1) != S)
    throw std::invalid_argument("initial states must have shape (B, " + std::to_string(S) + ")");
  for (std::size_t k = 0; k < times.size(); ++k)
    if (times[k] < 0 || (k > 0 && times[k] < times[k - 1]))
      throw std::invalid_argument("times must be non-negative and non-decreasing");
  const int B = static_cast<int>(U0.shape(0));
  const int K = static_cast<int>(times.size());
  Array out({B, K, S});
  {
    py::gil_scoped_release release;
    pde::batch_trajectories(s, B, U0.data(), times, out.mutable_data(), nthreads);
  }
  return out;
}

pde::FvScheme parse_scheme(const std::string& name) {
  if (name == "godunov") return pde::FvScheme::Godunov;
  if (name == "muscl") return pde::FvScheme::MUSCL;
  throw std::invalid_argument("scheme must be 'godunov' or 'muscl'");
}

}  // namespace

PYBIND11_MODULE(pdesolvers, m) {
  m.doc() = "Validated classical PDE solvers (C++) for the neural-operator benchmark";
  m.def("version", &pde::version, "Solver library version");
  m.def("has_openmp", &pde::has_openmp, "Built with OpenMP batch parallelism");

  py::class_<pde::Solver>(m, "Solver")
      .def_property_readonly("state_size", &pde::Solver::state_size)
      .def("evolve", &evolve, py::arg("u0"), py::arg("t"),
           "Return the state after time t (input is not modified)")
      .def("trajectories", &trajectories, py::arg("U0"), py::arg("times"), py::arg("nthreads") = 0,
           "Evolve a batch (B, S) and return states at each time, shape (B, K, S)");

  py::class_<pde::Advection, pde::Solver>(m, "Advection")
      .def(py::init<int, double, double>(), py::arg("n"), py::arg("L"), py::arg("c"));
  py::class_<pde::Heat, pde::Solver>(m, "Heat")
      .def(py::init<int, double, double>(), py::arg("n"), py::arg("L"), py::arg("nu"));
  py::class_<pde::Wave, pde::Solver>(m, "Wave", "State is [u, u_t] of length 2n")
      .def(py::init<int, double, double>(), py::arg("n"), py::arg("L"), py::arg("c"));
  py::class_<pde::ViscousBurgers, pde::Solver>(m, "ViscousBurgers")
      .def(py::init<int, double, double, double>(), py::arg("n"), py::arg("L"), py::arg("nu"), py::arg("dt"));
  py::class_<pde::InviscidBurgers, pde::Solver>(m, "InviscidBurgers", "State holds cell averages")
      .def(py::init([](int n, double L, const std::string& scheme, double cfl) {
             return new pde::InviscidBurgers(n, L, parse_scheme(scheme), cfl);
           }),
           py::arg("n"), py::arg("L"), py::arg("scheme") = "muscl", py::arg("cfl") = 0.45);
  py::class_<pde::KdV, pde::Solver>(m, "KdV")
      .def(py::init<int, double, double>(), py::arg("n"), py::arg("L"), py::arg("dt"));
  py::class_<pde::AllenCahn, pde::Solver>(m, "AllenCahn")
      .def(py::init<int, double, double, double>(), py::arg("n"), py::arg("L"), py::arg("eps"), py::arg("dt"));
  py::class_<pde::NLS, pde::Solver>(m, "NLS", "State is [Re psi, Im psi] of length 2n")
      .def(py::init<int, double, double>(), py::arg("n"), py::arg("L"), py::arg("dt"));
}
