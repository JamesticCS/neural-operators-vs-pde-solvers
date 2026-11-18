# Detailed results

The full numbers and caveats behind the [README](README.md). Decisions, including the ones
changed after seeing results (marked *post hoc*), are logged with dates in
[`experiments/GATES.md`](experiments/GATES.md).

## Summary

- **Smooth problems:** FNO and U-Net get to 0.04-0.1% error on heat, viscous Burgers and
  Allen-Cahn, and a solver still does better. On the linear problems the solvers are exact
  and take microseconds.
- **Speed:** with 200 queries at once, FNO and U-Net on the GPU are 1.3-6.7x faster than an
  equally accurate solver on all CPU cores on the nonlinear 1D problems (19-47x on
  Allen-Cahn). On the same CPU they're slower on most of them, except Allen-Cahn (4-9x).
  Counting data generation and training, the GPU speedup pays off after 7-50 million queries
  (600,000-800,000 for Allen-Cahn). I didn't tune the solver grids for each accuracy target,
  so imo these are upper bounds. For a single query, a one-thread solver usually beats a GPU
  call (1-6 ms), except on Allen-Cahn, Darcy (FNO, U-Net) and, barely, DeepONet on KdV and NLS.
- **Architecture matters less than the problem.** 16-mode FNO loses to U-Net on advection and
  wave only because of the mode cutoff (99% of its squared error is above mode 16); with 64
  modes (post hoc, 3 seeds) it's best on both. U-Net is best on shocks at the training grid
  and on Darcy. DeepONet is last everywhere except advection, usually 5-20x behind the best
  model, and on Gray-Scott it's worse than predicting no change.
- **Hardest:** focusing NLS (best model 6% error, nobody gets the fine detail) and chaos (on
  Kuramoto-Sivashinsky a 32-point solver tracks the truth 1.6x longer than the best network).
- **Rollouts:** errors grow faster than a single perturbation of the same size would explain
  (the reference solver lasts 50-100% longer from one). Part of that is expected, I think: the
  model adds a new error every step.
- **Where networks win:** coarse-grid Gray-Scott rollouts. U-Net and FNO beat a solver on the
  same 64x64 grid by 5-13x after 100 steps (a finer solver still beats them).
- **Conservation:** nothing is conserved unless you force it. NLS mass drifts 0.3-17%; on
  shocks 19-33% of FNO and U-Net predictions overshoot by more than 1%.
- **Knowing when it's wrong:** five seeds of a model disagree most where they're most wrong
  (Spearman 0.80-0.99 in 29 of 33 cases), but five models cost 5x, so routing the flagged
  cases to a solver rarely beats the solver alone.
- **Data:** FNO gains least from more data (17-28% from 3k to 10k samples); DeepONet is still
  improving steeply at 10k.

## PDEs and solvers

| tier | PDE | solver (C++) | reference |
|---|---|---|---|
| core | advection | exact spectral shift | exact |
| core | heat | exact spectral | exact |
| core | wave (u, u_t) | exact spectral | exact |
| core | viscous Burgers | ETDRK4 pseudo-spectral | solver on 1024 points |
| core | inviscid Burgers | MUSCL / Godunov finite volume | exact entropy solution (Hopf-Lax) |
| core | KdV | ETDRK4, 3-soliton initial data | solver on 512 points |
| next | Allen-Cahn | ETDRK4 | solver on 1024 points |
| next | focusing NLS | Strang split-step Fourier | solver on 1024 points |
| hard | Darcy 2D | finite volume, preconditioned CG | solver on 512², block-averaged |
| hard | Kuramoto-Sivashinsky | ETDRK4 | solver, after burn-in |
| hard | Gray-Scott 2D | pseudo-spectral ETDRK4 | solver on 256² |

Each solver is tested for convergence order, conservation, exact solutions or symmetry
(Catch2, `cpp/tests/`). 1D problems are trained at 128 points (KS at 64) and tested from 64
to 1024; 2D ones are trained at 64².

## Setup

- **FNO** (16 modes in 1D, 12 in 2D), **DeepONet** (MLP branch, Fourier-feature trunk),
  **U-Net**. All in `pdebench/models/`, no neural-operator library.
- 10,000 / 1,000 / 1,000 train/val/test samples per 1D problem; Darcy 1,000 training
  samples; KS 400 and Gray-Scott 100 training trajectories, trained as one-step pairs.
  Relative L2 loss.
- One learning rate per model, tuned on the core tier and reused for the next tier (this
  cost DeepONet 1.6x on wave). The hard tier was tuned separately.
- 5 seeds for main results, 3 for data efficiency and ablations. Timings use seed 0.

## Results

Tables: [core](figures/core_table.md) · [next tier](figures/next_table.md) ·
[hard tier](figures/hard_table.md) · [physics checks](figures/e4_physics.md).

**E1: rough vs smooth inputs.** Every model does worse on rough initial conditions. On NLS,
FNO and U-Net go from 2% to 13-18% error.

![E1](figures/e1_accuracy_heatmap.png)

**E2: speed vs accuracy.** 200 queries at once, solver on all cores. A network point below
and left of the black solver curve is faster at the same accuracy; hollow markers are the
networks on the CPU. On KdV and NLS even the 64-point grid is 2-3x more accurate than the
networks, so part of their speedup there is the solver having accuracy to spare.
Single-query timings and the break-even table are [here](figures/e2_pareto_latency.png) and
[here](figures/e2_break_even.md). E2 uses 200 test samples, so its errors differ slightly
from the tables.

![E2](figures/e2_pareto_throughput.png)

**E3: other grids.** From 128 points up, FNO and U-Net are grid-independent, except on
inviscid Burgers, where shocks sharpen, errors grow 2-7x and FNO overtakes U-Net. At 64
points both get worse (U-Net on wave goes from 0.8% to 15.6%). On Darcy, U-Net changes 39%
from 64² to 256² and FNO 7%, but U-Net stays ahead.

![E3](figures/e3_resolution.png)

**E4: physics.** Allen-Cahn's energy decay and maximum principle hold for every model; NLS
mass and Hamiltonian don't ([table](figures/e4_physics.md)).

**E5: rollouts** on Kuramoto-Sivashinsky and Gray-Scott. Hollow markers are each model's
*chaos floor*: how long the exact solver would last starting from an error that size.

![E5](figures/e5_rollouts.png)

The KS spectral distance I declared up front made all three models look equally bad, because
of eight dissipative modes holding 2e-8 of the energy. Over the energy-carrying modes they
match to 0.004-0.014 decades. Both are reported; the split is post hoc.

**E6: data.** Every size gets the same number of optimizer steps.

![E6](figures/e6_data_efficiency.png)

**E7: error by Fourier mode.** The networks' error falls off much more slowly with k than
the true spectrum, which leaves a noise floor at high k on heat and Allen-Cahn. On NLS, from
k = 32 up the error is about as big as the signal.

![E7](figures/e7_spectral.png)

**Post hoc ablations:** FNO with 32 and 64 modes ([figure](figures/fno_modes.png)) and a
per-channel loss for wave ([table](figures/wave_loss.md)).

## Three additions

**1. Projecting onto conserved quantities.** Each prediction is moved to the nearest state
with the input's mean (plus L2 norm for advection and KdV, mass for NLS). One-step error
barely changes (0-5%), but over a ten-step KdV rollout it halves FNO's error (51% to 26%);
DeepONet and U-Net go from 65% to 55-56%. Since amplitude sets soliton speed in KdV, I think
restoring the norm keeps the solitons in phase (not entirely sure, I didn't test that
directly). On NLS it makes DeepONet (100% to 141%) and FNO (129% to 139%) worse, probably
because the states after one step already look nothing like the training data.
([table](figures/c1_conservative.md))

![C1](figures/c1_conservative.png)

**2. Error indicator.** The spread between five seeds needs no ground truth, and the 10% of
samples with the most spread hold nearly as much error as the truly worst 10% (within 4
points in 28 of 33 cases). Weakest on DeepONet/NLS, Darcy and U-Net/Gray-Scott.
([table](figures/c2_indicator.md))

![C2](figures/c2_indicator.png)

**3. Hybrid.** The ensemble answers and the 10% it's least sure about go to a solver (on a
grid at least 10x more accurate). That gets a median 92% of what flagging the truly worst
cases would (random: about 30%). But against the solver alone it mostly loses, since five
networks cost 5x. On Allen-Cahn and parts of KdV, NLS and inviscid Burgers no solver grid I
tried is both cheaper and as accurate, though imo a solver at an in-between setting could
close that gap too (didn't try). The worst 10% of samples hold only about 30% of the error,
so even a perfect indicator is limited.

![C3](figures/c3_hybrid.png)

## Limitations

- One learning rate per model across the 1D tiers; per-PDE tuning would help DeepONet in
  places.
- Only FNO got a capacity sweep, and training budgets are fixed (200 epochs in 1D).
- Mostly 1D. Higher dimensions, where solvers get expensive, aren't covered, and I think
  that's where networks have the best shot.
- Timings are from one laptop, and solver grids are powers of two rather than tuned per
  accuracy target.
- The projection is applied after training, not built into the model.
