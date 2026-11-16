// WebAssembly entry points for the browser demo (docs/). One C function per PDE, taking
// the same constructor arguments as the Python bindings; the page reads them, and the time
// step for each grid, from docs/data/pdes.json, which scripts/export_demo.py writes from
// pdebench.data.pdes, so Python stays the single source of truth for parameters.
//
// Each call evolves one state of length state_size in place from t = 0 to t = T.
// Build: web/build.sh (em++, -O3, no threads, no OpenMP).

#include <emscripten/emscripten.h>

#include "solvers/allen_cahn.hpp"
#include "solvers/burgers_inviscid.hpp"
#include "solvers/burgers_viscous.hpp"
#include "solvers/heat.hpp"
#include "solvers/kdv.hpp"
#include "solvers/nls.hpp"

extern "C" {

EMSCRIPTEN_KEEPALIVE void heat(int n, double L, double nu, double T, double* u) {
  pde::Heat(n, L, nu).evolve(u, T);
}

EMSCRIPTEN_KEEPALIVE void burgers_viscous(int n, double L, double nu, double dt, double T, double* u) {
  pde::ViscousBurgers(n, L, nu, dt).evolve(u, T);
}

// scheme: 0 = Godunov, 1 = MUSCL
EMSCRIPTEN_KEEPALIVE void burgers_inviscid(int n, double L, int scheme, double cfl, double T, double* u) {
  pde::InviscidBurgers(n, L, scheme ? pde::FvScheme::MUSCL : pde::FvScheme::Godunov, cfl).evolve(u, T);
}

EMSCRIPTEN_KEEPALIVE void kdv(int n, double L, double dt, double T, double* u) {
  pde::KdV(n, L, dt).evolve(u, T);
}

EMSCRIPTEN_KEEPALIVE void allen_cahn(int n, double L, double eps, double dt, double T, double* u) {
  pde::AllenCahn(n, L, eps, dt).evolve(u, T);
}

// state is [Re psi (n), Im psi (n)]
EMSCRIPTEN_KEEPALIVE void nls(int n, double L, double dt, double T, double* u) {
  pde::NLS(n, L, dt).evolve(u, T);
}

}  // extern "C"
