# When do neural operators beat classical PDE solvers?

Validated C++ solvers for eleven PDEs generate the data and serve as the baseline. Three
neural operators (FNO, DeepONet, U-Net), written from scratch in PyTorch, are trained on
all of them under one protocol. The result is a map of where the learned models work,
where they fail, and why, measured against solvers whose own error is known.

**[Try it in your browser](https://jamesticcs.github.io/neural-operators-vs-solvers/)**: the
C++ solvers compiled to WebAssembly and a trained FNO run side by side on test cases, or on an
initial condition you draw.

Everything here is reproducible from the configs in `experiments/`: data generation,
training, every analysis and every figure. Decisions, and the changes to them, are logged
with dates in [`experiments/GATES.md`](experiments/GATES.md), including the ones made
after seeing results (marked *post hoc*) and the bugs found along the way.

## Findings at a glance

- **On smooth problems the surrogates are accurate, but the classical solvers are better
  still.** FNO and U-Net reach 0.04-0.1% error on heat, viscous Burgers and Allen-Cahn.
  For the linear problems the spectral solvers are exact and take microseconds, so there is
  nothing to gain.
- **Speed: surrogates win only in bulk, on a GPU, and pay off late.** At matched accuracy and
  200 queries at once, FNO and U-Net on the GPU are 1.3-6.7x faster than the classical
  solver on all CPU cores on the nonlinear 1D problems, and 19-47x on Allen-Cahn. Run on
  the same CPU, they are slower than the solver on most of these problems. Allen-Cahn is
  the exception (4-9x). Counting data generation and one training run, the GPU speedup
  pays off after 7-50 million queries (Allen-Cahn: 600,000-800,000). The solver grids
  were not tuned per accuracy target, so these are upper bounds. For a single query a
  solver on one CPU thread usually answers faster than a GPU model call (1-6 ms). The
  exceptions are Allen-Cahn, FNO and U-Net on Darcy, and marginally DeepONet on KdV and
  NLS.
- **Architecture decides less than the problem does.** FNO with its default 16 Fourier modes
  loses to U-Net on advection and wave because of the mode cutoff: on both, 99% of its squared
  error is above mode 16. In a post hoc ablation (3 seeds, 4x the parameters), a 64-mode FNO is
  best on both. U-Net is most accurate on shocks (inviscid Burgers) at the training grid,
  though FNO overtakes it on finer grids, and on Darcy. DeepONet is the least accurate model
  on every problem but advection (where it edges out the 16-mode FNO). It is usually 5-20x
  behind the best model, 36x on wave, and fails outright on Gray-Scott (worse than
  predicting no change).
- **The hardest cases are focusing NLS and chaos.** On NLS the best model has 6%
  error and none reproduces the fine-scale content. On Kuramoto-Sivashinsky, a 32-point
  classical solver tracks the true trajectory 1.6x longer than the best surrogate, despite
  a larger one-step error.
- **Rollout errors grow faster than one perturbation would.** Started from the truth plus a
  single perturbation the size of a model's one-step error, the reference solver stays
  valid 50-100% longer than that model does. Part of the gap is expected: a model adds a
  new error at every step, not just once.
- **Where surrogates do win: coarse-grid rollouts of pattern formation.** On Gray-Scott, U-Net
  and FNO beat a classical solver on their own 64x64 grid by 5-13x after 100 steps (a finer
  solver still beats them).
- **No model conserves anything by construction.** Mass drifts 0.3-17% on NLS. On shocks,
  19-33% of FNO and U-Net predictions overshoot the data range by more than 1%, and 35-37%
  add total variation (DeepONet: about 60% for each). Enforcing the invariants afterwards
  barely changes one-step error, but halves FNO's error over ten chained KdV steps.
- **Five trained copies of a model can tell when it is wrong.** How much they disagree ranks
  the actual errors well (Spearman 0.80-0.99 in 29 of 33 cases). But errors are spread over
  many samples, and the five copies cost 5x. So handing flagged cases to the solver is
  rarely better than the solver alone. Allen-Cahn and a few other settings are exceptions,
  where no power-of-two solver grid is both cheaper and as accurate.
- **Data efficiency** (3 seeds per size). FNO gains least from more data: going from 3,000
  to 10,000 samples lowers its error by 17-28%. DeepONet needs the most data and is still
  improving steeply at 10,000. On shocks, which of FNO and U-Net is better depends
  on how much data there is.

## The PDE suite

| tier | PDE | classical solver (C++) | truth for the data |
|---|---|---|---|
| core | advection | exact spectral shift | exact |
| core | heat | exact spectral | exact |
| core | wave (u, u_t) | exact spectral | exact |
| core | viscous Burgers | ETDRK4 pseudo-spectral | solver on a 1024 grid, self-convergence audited |
| core | inviscid Burgers | MUSCL / Godunov finite volume | exact entropy solution (Hopf-Lax) |
| core | KdV | ETDRK4, 3-soliton initial data | solver on a 512 grid |
| next | Allen-Cahn | ETDRK4 | solver on a 1024 grid |
| next | focusing NLS | Strang split-step Fourier | solver on a 1024 grid |
| hard | Darcy 2D | cell-centred finite volume, preconditioned CG | solver on 512², block-averaged |
| hard | Kuramoto-Sivashinsky | ETDRK4 | solver, trajectories after burn-in |
| hard | Gray-Scott 2D | pseudo-spectral ETDRK4 | solver on 256², trajectories |

Each solver has tests for its order of convergence, conservation laws, exact solutions
or symmetry (Catch2, `cpp/tests/`). The 1D problems are trained at n = 128 (Kuramoto-
Sivashinsky at 64) and tested on grids from 64 to 1024; the 2D ones are trained at 64².

## Models and protocol

- **FNO** (16 Fourier modes in 1D, 12 in 2D), **DeepONet** (MLP branch, Fourier-feature
  trunk), **U-Net** (resamples to its training grid and back). Implemented in
  `pdebench/models/`; no external neural-operator library.
- 10,000 training, 1,000 validation and 1,000 test samples per 1D PDE. Darcy has 1,000
  training samples. KS has 400 training trajectories and Gray-Scott 100, each trained on
  one-step pairs. Relative L2 loss.
  One learning rate per model, tuned on the core tier and kept for the next tier (this
  cost DeepONet 1.6x on wave; see GATES.md). The hard tier was tuned separately.
- 5 seeds for every main result (data efficiency and the ablations: 3). Numbers are the mean
  over seeds of the per-run mean test error, with the seed spread. Timings use seed 0.

## Results

Tables: [core](figures/core_table.md) · [next tier](figures/next_table.md) ·
[hard tier](figures/hard_table.md) · [physics checks (E4)](figures/e4_physics.md).

**E1 Accuracy by initial-condition smoothness.** Every model is worse on rough data (KdV,
which has no smoothness axis, is binned by soliton speed instead). On NLS, FNO and U-Net go
from 2% to 13-18% (DeepONet: 39% to 56%).

![E1](figures/e1_accuracy_heatmap.png)

**E2 Speed vs accuracy, and break-even.** Each solver at several grid sizes against each
surrogate on GPU and CPU, one query at a time and batched. The break-even number of
queries counts the time spent generating training data and training
([table](figures/e2_break_even.md)). Below: 200 queries at once, the solver on all
cores. A model point below and left of the black solver curve is faster at equal
accuracy. That happens on the nonlinear problems, by a wide margin only on Allen-Cahn. On
KdV and NLS the cheapest grid tested (64) is already 2-3x more accurate than the models, so
their speedup there is partly the solver's spare accuracy. Hollow markers are the same
models on the CPU, where only Allen-Cahn stays clearly ahead. One query at a time
([figure](figures/e2_pareto_latency.png)), a GPU model call costs 1-6 ms, launch and
transfer overhead included. It loses to a single-threaded solver except on Allen-Cahn,
Darcy (FNO, U-Net) and, marginally, DeepONet on KdV and NLS. The solver grids are powers
of two at each solver's fixed time step. A solver tuned to each accuracy target would do
better, so these speedups are upper bounds. E2 uses a 200-sample subset of the test set,
so its errors differ slightly from the tables.

![E2](figures/e2_pareto_throughput.png)

**E3 Resolution transfer.** Trained at 128, tested at 64-1024. FNO and U-Net are
grid-independent from 128 up, except on inviscid Burgers. There shocks get sharper on finer
grids, errors grow 2-7x, and FNO overtakes U-Net (4.2% vs 5.8% at 256, 6.8% vs 7.9% at 1024).
Below the training grid, at 64, both lose accuracy: 2.5-6x on heat, viscous Burgers and
Allen-Cahn, and U-Net on wave goes from 0.8% to 15.6%. On Darcy (2D, trained at 64²), FNO
changes by 7% from 64² to 256² and U-Net by 39%, and U-Net stays ahead.

![E3](figures/e3_resolution.png)

**E4 Physical consistency.** See the [table](figures/e4_physics.md). Allen-Cahn's energy
decay and maximum principle hold for all models. NLS mass and Hamiltonian do not.

**E5 Rollouts** on Kuramoto-Sivashinsky (chaotic) and Gray-Scott (patterns). Left: valid
prediction time, with each model's *chaos floor* (hollow): how long the exact solver
would last from an error of that size.

![E5](figures/e5_rollouts.png)

A note on the KS statistics: the pre-declared spectral distance made all three models look
equally wrong (0.8-1.0 decades). The cause is eight dissipative modes that hold 2e-8 of the
energy. Over the energy-carrying modes the models match the reference to 0.004-0.014
decades. Both numbers are reported, and the split is marked post hoc.

**E6 Data efficiency.** Every size gets the same number of optimizer steps.

![E6](figures/e6_data_efficiency.png)

**E7 Error by Fourier mode.** The models' error falls far more slowly with k than the true
spectrum does (typically 10-40x across modes for FNO and U-Net, nearly flat on inviscid Burgers).
Where the true spectrum decays fast (heat, Allen-Cahn) that leaves a noise floor above the
signal at high k. On NLS, from k = 32 up every model's error is about as large as the
signal itself.

![E7](figures/e7_spectral.png)

**Post hoc ablations** (declared before running, reported separately): FNO with 32 and 64
modes ([figure](figures/fno_modes.png)), and a per-channel loss for wave
([table](figures/wave_loss.md)).

## Own contributions

**1. Conservative projection.** Each prediction is moved to the nearest state that has its
input's conserved quantities: the mean, also the L2 norm for advection and KdV, and NLS mass.
The data conserve these to 1e-13 on average (NLS mass to 3e-7; worst samples 4e-13 and 1e-5). The models already conserve the means
closely, so one-step error changes by 0-5%. Applied after every step of a ten-step KdV
rollout, it halves FNO's final error (51% to 26%). DeepONet and U-Net improve less (65% to
55-56%). There, amplitude sets soliton speed, so
restoring the norm plausibly keeps the solitons in phase (not tested directly). It does not
help NLS rollouts, where every model is at about 50% error or more by the second step. A
likely cause is that the focused states after one step look little like the training
inputs. There it makes DeepONet (100% to 141%) and FNO (129% to 139%) worse after ten
steps. ([table](figures/c1_conservative.md))

![C1](figures/c1_conservative.png)

**2. Error indicator.** The five trained seeds of a model disagree most where the ensemble
is most wrong. This needs no ground truth. The 10% of test samples with the highest spread
hold nearly as much of the total error as the 10% with the highest true error (at most 4
points short in 28 of 33 cases). Weakest: DeepONet on NLS, all models on Darcy, and U-Net on Gray-Scott.
([table](figures/c2_indicator.md))

![C2](figures/c2_indicator.png)

**3. Hybrid.** The ensemble answers, and the queries it disagrees on most go to the solver
(on a grid at least 10x more accurate). With 10% flagged, the indicator achieves a median
92% of the error reduction that flagging by the true error would. Random flagging achieves
about 30%. Against the solver alone the hybrid mostly loses: some solver grid is both
cheaper and more accurate on the linear problems, viscous Burgers and Darcy, because the
five-model ensemble costs 5x. On Allen-Cahn, at every flagged share up to 50%, and in
parts of KdV, NLS and inviscid Burgers, no solver grid tested is both cheaper and as
accurate. The hybrid fills a gap between two power-of-two grids there, and a solver at an
intermediate setting might fill it as well (not tested). Even a perfect indicator is
limited, because the worst 10% of samples hold only about 30% of the error. Each
comparison uses 200 queries, so 10% is 20 samples.

![C3](figures/c3_hybrid.png)

## Reproducing

Requirements: a C++20 compiler, CMake ≥ 3.24, Python ≥ 3.10, and PyTorch (CUDA optional).

```sh
pip install cmake ninja pybind11 scikit-build-core
make build          # Python package with the C++ solvers, plus the C++ test binaries
make test           # Catch2 + pytest
make data           # all datasets (core: minutes; Darcy reference solves: 2-3 h)
make train-all WORKERS=2
make experiments    # every analysis -> experiments/results/*.json (E2 near the end, on an idle machine; the hybrid after it)
make figures        # figures/ from the results
make demo           # browser demo in docs/ (needs Emscripten; see the Makefile)
```

Training queues skip runs that have already finished, so `make train-all` can be stopped and
resumed. A single run: `python -m pdebench.train --pde heat --model fno --seed 0`.

All results in this repository were produced on one laptop: a 12-core Intel CPU and an
NVIDIA RTX 3050 Ti Laptop GPU (4 GB). The training runs took several days in total.

## Repository layout

```
cpp/solvers/        classical solvers (C++20 headers), cpp/tests/ their tests
bindings/           pybind11 module pdesolvers
pdebench/data/      PDE definitions, initial-condition samplers, dataset generation
pdebench/models/    FNO, DeepONet, U-Net (1D and 2D)
pdebench/train.py   training, checkpoints, evaluation helpers
pdebench/queue.py   runs a YAML list of training jobs in parallel, skipping finished ones
experiments/        configs (*.yaml), analysis scripts (e*.py, contributions c*.py), results/*.json, GATES.md
scripts/            make_figures.py, progress.py (live view of a training queue), export_demo.py
web/, docs/         browser demo: WASM entry points and build script; the page served by GitHub Pages
figures/            generated figures and tables
```

## Limitations

- One learning rate per model across the core and next tiers; per-PDE tuning would help
  DeepONet in places (1.6x on wave).
- FNO keeps its declared 16 modes in the main table; only FNO received a capacity sweep.
- Training budgets are fixed (200 epochs on the 1D tiers); the models may not be at their
  best possible accuracy.
- 1D problems, plus three 2D/rollout problems. Higher dimensions, where classical solvers get
  more expensive, are not covered.
- Timings come from one laptop (RTX 3050 Ti, 12-core CPU). The solver grids are powers of two
  at fixed time-step rules, not tuned per accuracy target.
- The conservative projection is applied after training. An FNO trained with the
  projection as its last layer was not tried.

## License

MIT, see [LICENSE](LICENSE).
