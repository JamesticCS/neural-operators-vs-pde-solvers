# When do neural operators beat classical PDE solvers?

I wanted a straight answer to a question that comes up a lot: if you train a neural network
to solve a PDE, is it actually better than just running a solver? So I wrote solvers for
eleven PDEs in C++, tested them until I trusted them, and used them to generate training
data. Then I trained three neural operators (FNO, DeepONet and U-Net, all written from
scratch in PyTorch) on every problem under the same rules, and compared the two sides on
accuracy, speed and physics.

**[Try the demo in your browser](https://jamesticcs.github.io/neural-operators-vs-solvers/).**
It runs the C++ solvers, compiled to WebAssembly, next to a trained FNO, on test cases or on
a starting curve you draw yourself.

Everything here can be rebuilt from the configs in `experiments/`. I kept a dated log of
decisions in [`experiments/GATES.md`](experiments/GATES.md). It includes the ones I changed
after seeing results (marked *post hoc*) and the bugs I found along the way.

## The short version

The networks are good, but the solvers usually win.

- On smooth problems (heat, viscous Burgers, Allen-Cahn), FNO and U-Net get to 0.04-0.1%
  error. That's impressive, and a solver still does better. For the linear problems
  (advection, heat, wave) the solvers are exact and take microseconds, so there's nothing
  to gain at all.
- Speed is where networks are supposed to shine, and they only partly do. With 200 queries
  at once, FNO and U-Net on the GPU are 1.3-6.7x faster than an equally accurate solver
  running on all CPU cores, on the nonlinear 1D problems, and 19-47x faster on Allen-Cahn.
  On the same CPU they're slower than the solver on most of these problems; Allen-Cahn is
  the exception (4-9x). Counting the time to generate data and train once, the GPU speedup
  pays for itself after 7-50 million queries (600,000-800,000 for Allen-Cahn). These are
  upper bounds, since I didn't tune the solver grids for each accuracy target. For a single
  query, a solver on one CPU thread usually beats a GPU call (1-6 ms). The exceptions are
  Allen-Cahn, FNO and U-Net on Darcy, and, barely, DeepONet on KdV and NLS.
- The problem matters more than the architecture. FNO with its default 16 Fourier modes
  loses to U-Net on advection and wave purely because of that cutoff: 99% of its squared
  error sits above mode 16. With 64 modes (a post hoc test, 3 seeds, 4x the parameters) it's
  the best on both. U-Net is the most accurate on shocks at the training grid, though FNO
  overtakes it on finer grids, and on Darcy. DeepONet is the least accurate everywhere
  except advection, where it edges out the 16-mode FNO. It's usually 5-20x behind the best
  model, 36x on wave, and on Gray-Scott it does worse than just predicting no change.
- The hardest problems are focusing NLS and chaos. On NLS the best model has 6% error, and
  none of them get the fine detail. On Kuramoto-Sivashinsky, a 32-point solver stays on the
  true trajectory 1.6x longer than the best network, even though its one-step error is larger.
- Rollout errors grow faster than one perturbation would explain. Start the reference solver
  from the truth plus one perturbation the size of a model's one-step error, and it stays
  valid 50-100% longer than the model does. Some of that gap is expected, since a model adds
  a fresh error every step instead of once.
- Networks do win in one place: coarse-grid rollouts of pattern formation. On Gray-Scott,
  U-Net and FNO beat a solver running on the same 64x64 grid by 5-13x after 100 steps. A
  finer solver still beats them.
- Nothing conserves anything unless you make it. NLS mass drifts 0.3-17%. On shocks, 19-33%
  of FNO and U-Net predictions overshoot the data range by more than 1%, and 35-37% add total
  variation (DeepONet: about 60% for each). Forcing the conserved quantities back afterwards
  barely changes the one-step error, but it halves FNO's error over ten chained KdV steps.
- Five copies of a model can tell you when it's wrong. How much they disagree ranks the real
  errors well (Spearman 0.80-0.99 in 29 of 33 cases). But the errors are spread over many
  samples, and five copies cost 5x to run, so sending the flagged cases to a solver is rarely
  better than using the solver for everything. Allen-Cahn and a few other settings are the
  exceptions: there, no power-of-two solver grid is both cheaper and as accurate.
- On data (3 seeds per size), FNO gains the least from more of it: 17-28% lower error going
  from 3,000 to 10,000 samples. DeepONet needs the most and is still improving steeply at
  10,000. On shocks, whether FNO or U-Net is better depends on how much data you have.

## The problems

| tier | PDE | solver (C++) | where the reference comes from |
|---|---|---|---|
| core | advection | exact spectral shift | exact |
| core | heat | exact spectral | exact |
| core | wave (u, u_t) | exact spectral | exact |
| core | viscous Burgers | ETDRK4 pseudo-spectral | solver on 1024 points, self-convergence checked |
| core | inviscid Burgers | MUSCL / Godunov finite volume | exact entropy solution (Hopf-Lax) |
| core | KdV | ETDRK4, 3-soliton initial data | solver on 512 points |
| next | Allen-Cahn | ETDRK4 | solver on 1024 points |
| next | focusing NLS | Strang split-step Fourier | solver on 1024 points |
| hard | Darcy 2D | cell-centred finite volume, preconditioned CG | solver on 512², block-averaged |
| hard | Kuramoto-Sivashinsky | ETDRK4 | solver, trajectories after burn-in |
| hard | Gray-Scott 2D | pseudo-spectral ETDRK4 | solver on 256², trajectories |

Every solver has tests for its convergence order, conservation laws, exact solutions or
symmetries (Catch2, `cpp/tests/`). The 1D problems are trained at n = 128 (Kuramoto-Sivashinsky
at 64) and tested on grids from 64 to 1024. The 2D ones are trained at 64².

## Models and setup

- **FNO** (16 Fourier modes in 1D, 12 in 2D), **DeepONet** (MLP branch, Fourier-feature
  trunk) and **U-Net** (resamples to its training grid and back). They're all in
  `pdebench/models/`; no neural-operator library is used.
- Each 1D problem has 10,000 training, 1,000 validation and 1,000 test samples. Darcy has
  1,000 training samples. KS has 400 training trajectories and Gray-Scott 100, trained as
  one-step pairs. The loss is relative L2.
- Each model gets one learning rate, tuned on the core tier and reused for the next tier.
  That cost DeepONet 1.6x on wave (see GATES.md). The hard tier was tuned separately.
- Main results use 5 seeds (3 for data efficiency and the ablations). Numbers are the mean
  over seeds of each run's mean test error, with the spread across seeds. Timings use seed 0.

## Results

Tables: [core](figures/core_table.md) · [next tier](figures/next_table.md) ·
[hard tier](figures/hard_table.md) · [physics checks (E4)](figures/e4_physics.md).

**E1: accuracy vs how rough the initial condition is.** Every model does worse on rough
data. (KdV has no roughness knob, so it's binned by soliton speed instead.) On NLS, FNO and
U-Net go from 2% error to 13-18%, and DeepONet from 39% to 56%.

![E1](figures/e1_accuracy_heatmap.png)

**E2: speed vs accuracy, and when training pays off.** I ran each solver at several grid
sizes against each network, on GPU and CPU, one query at a time and in batches. The
break-even count includes the time spent generating training data and training
([table](figures/e2_break_even.md)).

The plot below is 200 queries at once, with the solver on all cores. A network point below
and to the left of the black solver curve is faster at the same accuracy. That happens on
the nonlinear problems, but by a wide margin only on Allen-Cahn. On KdV and NLS even the
cheapest grid I tried (64 points) is 2-3x more accurate than the networks, so part of their
speedup there is just the solver being more accurate than it needs to be. Hollow markers are
the same networks on the CPU, where only Allen-Cahn stays clearly ahead.

One query at a time ([figure](figures/e2_pareto_latency.png)), a GPU call takes 1-6 ms
including launch and transfer overhead. It loses to a single-threaded solver except on
Allen-Cahn, Darcy (FNO, U-Net) and, barely, DeepONet on KdV and NLS. The solver grids are
powers of two, each at that solver's fixed time step. A solver tuned for each accuracy
target would do better, so treat these speedups as upper bounds. E2 uses 200 of the test
samples, so its errors are slightly different from the tables.

![E2](figures/e2_pareto_throughput.png)

**E3: changing the grid.** Trained at 128 points, tested at 64 to 1024. From 128 up, FNO
and U-Net don't care about the grid, except on inviscid Burgers. There the shocks get sharper
on finer grids, errors grow 2-7x, and FNO overtakes U-Net (4.2% vs 5.8% at 256, 6.8% vs 7.9%
at 1024). Below the training grid, at 64, both get worse: 2.5-6x on heat, viscous Burgers and
Allen-Cahn, and U-Net on wave goes from 0.8% to 15.6%. On Darcy (2D, trained at 64²), FNO
changes by 7% between 64² and 256² and U-Net by 39%, and U-Net stays ahead.

![E3](figures/e3_resolution.png)

**E4: physics.** The full [table](figures/e4_physics.md) is separate. Allen-Cahn's energy
decay and maximum principle hold for every model. NLS mass and Hamiltonian don't.

**E5: rollouts** on Kuramoto-Sivashinsky (chaotic) and Gray-Scott (patterns). The left panel
is valid prediction time. The hollow markers are each model's *chaos floor*: how long the
exact solver would last if it started from an error that size.

![E5](figures/e5_rollouts.png)

One note on the KS statistics. The spectral distance I declared up front made all three
models look equally bad (0.8-1.0 decades). That turned out to come from eight dissipative
modes holding 2e-8 of the energy. Over the modes that actually carry energy, the models
match the reference to 0.004-0.014 decades. I report both, and the split is marked post hoc.

**E6: how much data.** Every training-set size gets the same number of optimizer steps.

![E6](figures/e6_data_efficiency.png)

**E7: error by Fourier mode.** The networks' error falls off much more slowly with k than
the true spectrum does (typically 10-40x across modes for FNO and U-Net, and nearly flat on
inviscid Burgers). Where the true spectrum decays fast (heat, Allen-Cahn), that leaves a
noise floor above the signal at high k. On NLS, from k = 32 up, every model's error is about
as big as the signal itself.

![E7](figures/e7_spectral.png)

**Post hoc ablations.** These were declared before running and are reported separately: FNO
with 32 and 64 modes ([figure](figures/fno_modes.png)), and a per-channel loss for wave
([table](figures/wave_loss.md)).

## Three things I added

**1. Projecting onto conserved quantities.** After each prediction, I move it to the closest
state that has the same conserved quantities as the input: the mean, plus the L2 norm for
advection and KdV, and mass for NLS. The data conserve these to 1e-13 on average (NLS mass
to 3e-7; the worst samples are at 4e-13 and 1e-5). The networks already get the means nearly
right, so one-step error only changes by 0-5%.

Applied after every step of a ten-step KdV rollout, though, it halves FNO's final error
(51% to 26%). DeepONet and U-Net improve less (65% to 55-56%). In KdV a soliton's amplitude
sets its speed, so restoring the norm probably keeps the solitons in phase, but I didn't
test that directly. It doesn't help on NLS, where every model is at about 50% error or more
by the second step. That's probably because the focused states after one step look little
like the training inputs. There it actually makes DeepONet (100% to 141%) and FNO (129% to
139%) worse after ten steps. ([table](figures/c1_conservative.md))

![C1](figures/c1_conservative.png)

**2. An error indicator.** Train five copies of a model with different seeds and look at
where they disagree. That needs no ground truth, and they disagree most where their average
is most wrong. The 10% of test samples with the most disagreement hold nearly as much of the
total error as the 10% with the highest true error (at most 4 points short in 28 of 33
cases). It works least well for DeepONet on NLS, all three models on Darcy, and U-Net on
Gray-Scott. ([table](figures/c2_indicator.md))

![C2](figures/c2_indicator.png)

**3. A hybrid.** Let the five-model average answer, and send the queries it's least sure
about to the solver, on a grid at least 10x more accurate. With 10% flagged, this gets a
median 92% of the improvement you'd get by flagging the truly worst cases. Flagging at
random gets about 30%.

Against just running the solver, though, the hybrid mostly loses. On the linear problems,
viscous Burgers and Darcy, some solver grid is both cheaper and more accurate, because five
networks cost 5x. On Allen-Cahn at every flagged share up to 50%, and in parts of KdV, NLS
and inviscid Burgers, none of the solver grids I tried is both cheaper and as accurate. There
the hybrid fills a gap between two power-of-two grids, and a solver at an in-between setting
might fill it too (I didn't try). Even a perfect indicator is limited, because the worst 10%
of samples only hold about 30% of the error. Each comparison uses 200 queries, so 10% is 20
samples.

![C3](figures/c3_hybrid.png)

## Running it yourself

You need a C++20 compiler, CMake 3.24 or newer, Python 3.10 or newer, and PyTorch (CUDA is
optional).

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

Training queues skip runs that have already finished, so you can stop `make train-all` and
pick it up later. For a single run: `python -m pdebench.train --pde heat --model fno --seed 0`.

Everything in this repository was produced on one laptop, with a 12-core Intel CPU and an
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

- Each model uses one learning rate across the core and next tiers. Tuning per PDE would
  help DeepONet in places (1.6x on wave).
- The main table keeps FNO at its declared 16 modes, and only FNO got a capacity sweep.
- Training budgets are fixed (200 epochs on the 1D tiers), so the models may not be at their
  best possible accuracy.
- It's mostly 1D, plus three 2D or rollout problems. Higher dimensions, where solvers get
  more expensive, aren't covered.
- The timings come from one laptop, and the solver grids are powers of two at fixed
  time-step rules rather than tuned for each accuracy target.
- The conservative projection is applied after training. I didn't try an FNO trained with
  the projection built in as its last layer.

## License

MIT, see [LICENSE](LICENSE).
