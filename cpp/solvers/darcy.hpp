#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCore>

#ifdef PDE_HAVE_OPENMP
#include <omp.h>
#endif

namespace pde {

// Steady Darcy flow  -div(a grad u) = f  on the unit square, u = 0 on the boundary.
//
// Cell-centred finite volumes on an n x n grid (h = 1/n), unknowns at cell centres
// ((i + 1/2) h, (j + 1/2) h), stored row-major as u[i * n + j] with i the x index.
// The flux through an interior face uses the harmonic mean of the two cell
// coefficients, which is exact for layered media whose interfaces lie on faces and
// keeps the scheme second order there; across a boundary face the Dirichlet value
// sits h/2 from the cell centre. The matrix is a symmetric M-matrix, so f >= 0
// gives u >= 0 (discrete maximum principle). Solved by conjugate gradients with an
// incomplete-Cholesky preconditioner.
class Darcy2D {
 public:
  using SpMat = Eigen::SparseMatrix<double, Eigen::RowMajor>;

  explicit Darcy2D(int n, double tol = 1e-10, int max_iter = 20000)
      : n_(n), tol_(tol), max_iter_(max_iter) {
    if (n < 2) throw std::invalid_argument("n must be >= 2");
    if (!(tol > 0.0)) throw std::invalid_argument("tol must be positive");
  }

  int n() const { return n_; }
  int iterations() const { return iterations_; }
  double residual() const { return residual_; }

  // Assemble the operator for cell coefficients a (n*n, all > 0).
  SpMat assemble(const double* a) const {
    const int n = n_;
    const double ih2 = static_cast<double>(n) * n;
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(5 * static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        const int p = i * n + j;
        const double ap = a[p];
        if (!(ap > 0.0)) throw std::invalid_argument("coefficient must be positive");
        double diag = 0.0;
        auto face = [&](int ii, int jj) {
          if (ii < 0 || ii >= n || jj < 0 || jj >= n) {
            diag += 2.0 * ap * ih2;  // Dirichlet value h/2 away
            return;
          }
          const int q = ii * n + jj;
          const double w = 2.0 * ap * a[q] / (ap + a[q]) * ih2;
          diag += w;
          t.emplace_back(p, q, -w);
        };
        face(i - 1, j);
        face(i + 1, j);
        face(i, j - 1);
        face(i, j + 1);
        t.emplace_back(p, p, diag);
      }
    }
    SpMat A(n * n, n * n);
    A.setFromTriplets(t.begin(), t.end());
    return A;
  }

  // Solve for u (n*n) given coefficients a (n*n) and right-hand side f (n*n).
  void solve(const double* a, const double* f, double* u) {
    const SpMat A = assemble(a);
    Eigen::ConjugateGradient<SpMat, Eigen::Lower | Eigen::Upper, Eigen::IncompleteCholesky<double>> cg;
    cg.setTolerance(tol_);
    cg.setMaxIterations(max_iter_);
    cg.compute(A);
    if (cg.info() != Eigen::Success) throw std::runtime_error("incomplete Cholesky failed");
    const Eigen::Map<const Eigen::VectorXd> b(f, static_cast<Eigen::Index>(n_) * n_);
    Eigen::Map<Eigen::VectorXd> x(u, static_cast<Eigen::Index>(n_) * n_);
    x = cg.solve(b);
    iterations_ = static_cast<int>(cg.iterations());
    residual_ = cg.error();
    if (cg.info() != Eigen::Success)
      throw std::runtime_error("CG did not converge (relative residual " + std::to_string(residual_) + ")");
  }

 private:
  int n_;
  double tol_;
  int max_iter_;
  int iterations_ = 0;
  double residual_ = 0.0;
};

// B independent solves (a: B x n x n, f: one n x n field shared by all samples,
// u: B x n x n), parallel over samples. Returns the largest CG iteration count.
inline int darcy_batch(int n, int B, const double* a, const double* f, double* u, double tol = 1e-10,
                       int nthreads = 0) {
  const long long S = static_cast<long long>(n) * n;
  int max_iter = 0;
  std::string error;
#ifdef PDE_HAVE_OPENMP
  if (nthreads <= 0) nthreads = omp_get_max_threads();
#pragma omp parallel num_threads(nthreads)
#endif
  {
    Darcy2D solver(n, tol);
    int local_max = 0;
#ifdef PDE_HAVE_OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (int b = 0; b < B; ++b) {
      try {
        solver.solve(a + b * S, f, u + b * S);
        local_max = std::max(local_max, solver.iterations());
      } catch (const std::exception& e) {
#ifdef PDE_HAVE_OPENMP
#pragma omp critical
#endif
        error = e.what();
      }
    }
#ifdef PDE_HAVE_OPENMP
#pragma omp critical
#endif
    max_iter = std::max(max_iter, local_max);  // (OpenMP 2.0 has no max reduction)
  }
  (void)nthreads;
  if (!error.empty()) throw std::runtime_error(error);
  return max_iter;
}

}  // namespace pde
