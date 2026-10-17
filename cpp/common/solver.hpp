#pragma once

#include <algorithm>
#include <memory>
#include <vector>

#ifdef PDE_HAVE_OPENMP
#include <omp.h>
#endif

namespace pde {

// Common interface: a solver owns its plans and workspace and advances a flat
// state vector (length state_size()) in place. clone() builds an independent
// copy so each thread can own one.
class Solver {
 public:
  virtual ~Solver() = default;
  virtual int state_size() const = 0;
  virtual void evolve(double* state, double t) = 0;
  virtual std::unique_ptr<Solver> clone() const = 0;
};

// Evolve B initial states (B x S, row-major) and record them at the given
// increasing times (>= 0). Output is B x K x S. Parallel over samples.
inline void batch_trajectories(const Solver& proto, int B, const double* in,
                               const std::vector<double>& times, double* out,
                               int nthreads = 0) {
  const int S = proto.state_size();
  const int K = static_cast<int>(times.size());
#ifdef PDE_HAVE_OPENMP
  if (nthreads <= 0) nthreads = omp_get_max_threads();
#pragma omp parallel num_threads(nthreads)
#endif
  {
    auto solver = proto.clone();
    std::vector<double> state(S);
#ifdef PDE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (int b = 0; b < B; ++b) {
      std::copy(in + static_cast<long long>(b) * S, in + static_cast<long long>(b + 1) * S, state.begin());
      double t = 0.0;
      for (int k = 0; k < K; ++k) {
        solver->evolve(state.data(), times[k] - t);
        t = times[k];
        std::copy(state.begin(), state.end(), out + (static_cast<long long>(b) * K + k) * S);
      }
    }
  }
  (void)nthreads;
}

}  // namespace pde
