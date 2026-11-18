# When do neural operators beat classical PDE solvers?

This was a pet project, mainly for learning more about neural operators.

The project is a head-to-head comparison on eleven PDEs (heat equation, Burgers, KdV,
Kuramoto-Sivashinsky, 2D Darcy flow, etc.). On one side are C++ solvers I wrote; on the other,
three neural operators (FNO, DeepONet and U-Net, written from scratch in PyTorch) trained on
data from those solvers. I compare them on accuracy, speed, and whether the physics holds up.

**[Try the demo](https://jamesticcs.github.io/neural-operators-vs-pde-solvers/)**: it runs
both in your browser, on test cases or on a curve you draw.

## What I found

- On smooth problems the networks get to about 0.1% error, but a decent solver is still more
  accurate.
- They're only faster on a GPU, in big batches, and training only pays for itself after
  millions of queries (hundreds of thousands on Allen-Cahn).
- For a single query, the solver usually wins.
- They struggle with shocks, chaos and focusing NLS, and nothing makes them conserve mass or
  energy (NLS mass drifts by up to 17%).
- They do win on one thing: coarse-grid pattern formation (Gray-Scott).

The full numbers and caveats are in [RESULTS.md](RESULTS.md).

## A few plots

**Speed vs accuracy.** 200 queries at once. A network below and left of the black solver
curve is faster at the same accuracy. That happens on the nonlinear problems, but by a wide
margin only on Allen-Cahn.

![E2](figures/e2_pareto_throughput.png)

**Rough vs smooth inputs.** Every model gets worse as the initial conditions get rougher.

![E1](figures/e1_accuracy_heatmap.png)

**Changing the grid.** Trained at 128 points, FNO and U-Net mostly don't care about finer
grids, except on shocks.

![E3](figures/e3_resolution.png)

**Rollouts.** On chaotic Kuramoto-Sivashinsky a cheap solver stays on track longer than any
network. On Gray-Scott, U-Net and FNO beat a solver on the same coarse grid.

![E5](figures/e5_rollouts.png)

More in [RESULTS.md](RESULTS.md): data efficiency, error by Fourier mode, and three things I
tried on top: projecting predictions onto conserved quantities (halves FNO's error on KdV
rollouts, I think because it keeps the solitons in phase), using disagreement between trained copies as
an error estimate (works well), and a network/solver hybrid (mostly not worth it).

## The PDEs

| PDE | solver (C++) |
|---|---|
| advection, heat, wave | exact spectral |
| viscous Burgers | ETDRK4 pseudo-spectral |
| inviscid Burgers | MUSCL / Godunov finite volume |
| KdV | ETDRK4 |
| Allen-Cahn | ETDRK4 |
| focusing NLS | Strang split-step Fourier |
| Darcy 2D | finite volume, preconditioned CG |
| Kuramoto-Sivashinsky | ETDRK4 |
| Gray-Scott 2D | pseudo-spectral ETDRK4 |

Every solver has tests (`cpp/tests/`). The 1D problems use 10,000 training samples, and every
model is trained the same way, with 5 seeds.

## Running it

Needs a C++20 compiler, CMake 3.24+, Python 3.10+ and PyTorch (CUDA optional).

```sh
pip install cmake ninja pybind11 scikit-build-core
make build          # Python package with the C++ solvers, plus the C++ tests
make test           # Catch2 + pytest
make data           # all datasets (Darcy references take 2-3 h)
make train-all WORKERS=2
make experiments    # every analysis -> experiments/results/*.json
make figures
make demo           # browser demo in docs/ (needs Emscripten)
```

Everything ran on one laptop (12-core CPU, RTX 3050 Ti with 4 GB); training took several days.

## Caveats

- Mostly 1D. Higher dimensions, where solvers get expensive, aren't covered, and I think
  that's where networks have the best shot.
- Timings are from one laptop, and I didn't tune the solver grids per accuracy target.
- One learning rate per model, not tuned per PDE.

## License

MIT, see [LICENSE](LICENSE).
