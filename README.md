# When do neural operators beat classical PDE solvers?

Validated C++ solvers for eleven PDEs generate the data and serve as the baseline. Three
neural operators (FNO, DeepONet, U-Net), written from scratch in PyTorch, are trained on
all of them under one protocol. The result is a map of where the learned models work,
where they fail, and why, measured against solvers whose own error is known.

Everything here is reproducible from the configs in `experiments/`: data generation,
training, every analysis and every figure. Decisions, and the changes to them, are logged
with dates in [`experiments/GATES.md`](experiments/GATES.md), including the ones made
after seeing results (marked *post hoc*) and the bugs found along the way.

## Findings at a glance

- **On smooth problems the surrogates are accurate, but the classical solvers are better
  still.** FNO and U-Net reach 0.04-0.1% error on heat, viscous Burgers and Allen-Cahn.
  For the linear problems the spectral solvers are exact and take microseconds, so there is
  nothing to gain (E2 timing; full results pending, see below).
- **Architecture decides less than the problem does.** FNO with its default 16 Fourier modes
  loses to U-Net on advection and wave purely because of the mode cutoff. With 64 modes it
  is best on both. U-Net wins on shocks (inviscid Burgers) and on the discontinuous Darcy
  coefficient. DeepONet is the least accurate model on every problem but advection (where it
  edges out the 16-mode FNO), usually by 5-20x.
- **The hardest cases are dispersive and chaotic.** On focusing NLS the best model has 6%
  error and none reproduces the fine-scale content. On Kuramoto-Sivashinsky, a 32-point
  classical solver tracks the true trajectory 1.6x longer than the best surrogate, despite
  a larger one-step error.
- **Errors compound faster than chaos explains.** Started from the truth plus a perturbation
  the size of their one-step error, the reference solver would stay valid 50-100% longer
  than the surrogates do.
- **Where surrogates do win: coarse-grid rollouts of pattern formation.** On Gray-Scott, U-Net
  and FNO beat a classical solver on their own 64x64 grid by 5-13x after 100 steps (a finer
  solver still beats them).
- **No model conserves anything by construction.** Mass drifts 0.3-17% on NLS. On shocks,
  19-37% of FNO and U-Net predictions overshoot the data range by more than 1% or add
  total variation (DeepONet: about 60%).
- **Data efficiency.** FNO is close to its floor by 3,000 samples. DeepONet needs the most
  data and is still improving at 10,000. On shocks, which of FNO and U-Net is better depends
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
- 10,000 training, 1,000 validation and 1,000 test samples per 1D PDE. Relative L2 loss.
  One learning rate per model, tuned on the core tier and kept for the next tier (this
  cost DeepONet 1.6x on wave; see GATES.md). The hard tier was tuned separately.
- 5 seeds for every main result. Numbers are the mean over seeds of the per-run mean test
  error, with the seed spread.

## Results

Tables: [core](figures/core_table.md) · [next tier](figures/next_table.md) ·
[hard tier](figures/hard_table.md) · [physics checks (E4)](figures/e4_physics.md).

**E1 Accuracy by initial-condition smoothness.** Every model is worse on rough data.
On NLS that is the difference between 2% and 13-18%.

![E1](figures/e1_accuracy_heatmap.png)

**E2 Speed vs accuracy, and break-even.** Each solver at several grid sizes against each
surrogate on GPU and CPU, one query at a time and batched. The break-even number of
queries counts the time spent generating training data and training. *Results pending:
the timing runs on an idle machine and is added when it completes.*

**E3 Resolution transfer.** Trained at 128, tested at 64-1024. FNO and U-Net are
grid-independent from 128 up except on inviscid Burgers, where shocks get sharper on finer
grids. Darcy (2D) behaves the same way: FNO changes by 7% from 64² to 256², U-Net by 39%,
and U-Net stays ahead.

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

**E7 Error by Fourier mode.** The models' errors are roughly flat across modes. Where the
true spectrum decays fast (heat, Allen-Cahn) that leaves a noise floor above the signal at
high k. On NLS, from k = 32 up every model's error equals the signal itself.

![E7](figures/e7_spectral.png)

**Post hoc ablations** (declared before running, reported separately): FNO with 32 and 64
modes ([figure](figures/fno_modes.png)), and a per-channel loss for wave
([table](figures/wave_loss.md)).

## Own contributions

*In progress:* a conservative FNO (predictions projected onto the conserved quantities),
an error indicator from ensemble disagreement, and a hybrid that hands flagged cases back
to the classical solver.

## Reproducing

Requirements: a C++20 compiler, CMake ≥ 3.24, Python ≥ 3.10, and PyTorch (CUDA optional).

```sh
pip install cmake ninja pybind11 scikit-build-core
make build          # Python package with the C++ solvers, plus the C++ test binaries
make test           # Catch2 + pytest
make data           # all datasets (core: minutes; Darcy reference solves: 2-3 h)
make train-all WORKERS=2
make experiments    # every analysis -> experiments/results/*.json (E2 last, on an idle machine)
make figures        # figures/ from the results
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
experiments/        configs (*.yaml), analysis scripts (e*.py), results/*.json, GATES.md
scripts/            make_figures.py, progress.py (live view of a training queue)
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

## License

MIT, see [LICENSE](LICENSE).
