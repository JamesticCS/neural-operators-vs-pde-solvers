# Phase gates

Each build phase ends with a pass check. Changes to a gate are recorded here with the
date and the reason, including when the change was prompted by results.

## Phase 4: models and training

**Original (2026-10-15):** smoke test overfits, FNO runs at any resolution, FNO beats U-Net on heat.

**First revision (2026-10-24, before any training):** "FNO beats U-Net" replaced by "all
models below an error threshold", because a gate should not presuppose a result.

**Second revision (2026-10-29, after the core runs; prompted by results).** With the core
table in hand an absolute threshold turned out to mix up two different things: a broken
pipeline and a genuine failure of a model (DeepONet tests at 16% on inviscid Burgers and
31% on wave with tight seeds). The gate is meant to catch the first, so it now asks
questions a bug would fail:

1. `tests/test_models.py` smoke tests pass (tiny dataset overfit, any-resolution FNO,
   discretisation invariance, resampling exactness).
2. Every model beats trivial baselines (identity, training mean) by a wide margin on
   every PDE. `experiments/diagnose_core.py` -> `results/diagnose_core.json`.
3. Every model fits 64 training samples of every core PDE to below 1% relative L2 with
   the core training settings (tuned lr, 2000 steps). `experiments/gate_overfit.py`.
4. Seeds agree: spread over seeds small next to the gaps between models.

**Outcome.**
- 1, 2, 4: pass. Largest seed spread is U-Net on advection (one seed at 1.4% against
  0.6% for the others); reported per seed. [2026-11-15: with all 5 seeds, two of five sit at
  1.47% and three at 0.67-0.68%, so the spread is bimodal, not one outlier.]
- 3: 15 of 18 pass, DeepONet on all six PDEs, so its test errors are a generalisation
  result, not a bug. The three misses were followed up (`experiments/gate_followup.py`,
  `results/gate_followup.txt`, settings used only for this diagnosis):
  - FNO-16 on wave (1.6%) and inviscid Burgers (1.04%): with all 64 modes the same
    test gives 0.14% and 0.62%, so the miss is the 16-mode truncation (capacity), the
    same cause as its test errors on advection and wave.
  - U-Net on advection (3.3%; 2.6% with another seed): reaches 0.16% with 6000 steps
    and 0.19% at lr 1e-3, so it is slow optimisation at lr 1e-2 on 64 samples, not an
    inability to represent the map.

Gate passed. The main table keeps the pre-declared settings (FNO with 16 modes, tuned
learning rates); the mode-count ablation is reported separately as post hoc.

## Post hoc ablations on the core PDEs (2026-11-08; prompted by results)

Both were declared in their configs before running (`experiments/fno_modes.yaml`,
`experiments/wave_loss.yaml`); numbers from `experiments/ablations.py` ->
`results/ablations.json`, seeds 0-2, test split at n = 128.

**FNO Fourier modes {16, 32, 64}.** On advection the error goes from 2.4e-2 to 2.9e-4, and
on wave from 1.5e-1 to 3.0e-3. So with all modes FNO ranks first on both (U-Net 9.3e-3 and
8.4e-3); with the pre-declared 16 modes it ranks behind U-Net. Elsewhere the effect is
small: inviscid Burgers improves from 2.2e-2 to 1.6e-2 and still trails U-Net (1.1e-2);
heat, viscous Burgers and KdV change by less than 30%.
- **Mechanism checked, not assumed.** The data are band-limited to k <= 63, and advection
  and wave are diagonal in Fourier space, so 64 modes contain the exact solution operator.
  - With 16 modes, 99% of the squared test error is in k >= 16.
  - Dropping k >= 16 from the truth alone costs 4.0e-2 (advection) and 2.3e-1 (wave).
  - Wave is worst because u_t carries a factor k.
- **Parameters.** The 64-mode FNO has 2.1M parameters, against 0.55M with 16 modes.
- **A cost of more modes.** FNO-64 keeps its accuracy on finer test grids for advection
  and heat, and on wave it improves (1.3e-3 at n = 1024). On KdV its error doubles at
  n >= 256 (1.25e-3 -> 2.6e-3), while FNO-16 is flat (1.29e-3 -> 1.28e-3).
  - Unconfirmed hypothesis: with modes up to the training grid's Nyquist, the pointwise
    nonlinearities alias at n = 128 and the model fits to that aliasing.
  - At n = 64 every 64-mode model fails, as expected: the grid cannot hold the band.
- **Reporting.** The main table keeps 16 modes as pre-declared, and shows the 64-mode
  column beside it marked post hoc. The comparison on transport problems is stated as
  decided by the mode cutoff, not as a win for either architecture. Only FNO got a
  capacity sweep.

**Wave loss (core flat loss vs channels weighted equally).** The flat metric is
effectively the u_t error: u_t carries about 36/37 of the squared norm.
- **Trade-off.** Per-channel weighting cuts the u error 5x (FNO), 12x (DeepONet) and 8x
  (U-Net). For FNO and U-Net it costs u_t accuracy (1.5e-1 -> 1.7e-1; 8.9e-3 -> 2.3e-2,
  the latter with one bad seed).
- **DeepONet.** Its u_t error also improves (3.1e-1 -> 2.3e-1), which suggests its core
  wave result is partly optimisation-limited.
- **Bias.** These runs are biased against the per-channel loss: learning rates were tuned
  and checkpoints selected under the flat metric.

**Follow-ups that need training (declared here; run 2026-11-09, results below).**
- U-Net on advection at a lower lr or for longer, so the baseline gets the same post hoc
  courtesy as FNO.
- The wave-loss comparison with FNO-64.
- A DeepONet lr check on wave.

**Follow-ups, run (2026-11-09; experiments/followups.yaml, analysis experiments/followups.py,
results/followups.json).** Seeds 0-2, test n = 128, mean +- std over seeds.
- *U-Net on advection, lower lr:* 1e-2 (core) 8.8e-3 +- 4.2e-3; 3.3e-3 9.8e-3 +- 3.3e-3;
  1e-3 1.36e-2 +- 6e-5. A lower rate doesn't help. It only removes the seed-to-seed spread.
  The core U-Net advection number stands. Its weakness against FNO-64 isn't a learning-rate
  artefact in this direction (longer training not tested).
- *Wave loss with FNO-64:* the per-channel loss behaves as it does at 16 modes. u error
  drops sixfold (3.13e-3 -> 5.1e-4), and u_t is essentially unchanged (3.04e-3 -> 3.14e-3).
  So the loss effect is separate from the mode cutoff. It trades a few percent of u_t
  accuracy for a much better u, at any capacity.
- *DeepONet on wave, lr:* 1e-3 1.95e-1; 3e-3 (core) 3.08e-1; 9e-3 4.75e-1. The core rate,
  taken from the core tuning and not re-tuned per PDE, was too high for wave. 1e-3 is
  1.6x better and sits on the edge of this check, so DeepONet's core wave number is
  handicapped by the protocol. Ranking unchanged: U-Net 9.0e-3, FNO-16 1.54e-1, FNO-64
  3.0e-3. Reported as a limitation of using one learning rate per model across PDEs, not
  re-run into the core table.

## Next tier: Allen-Cahn and focusing NLS (2026-11-10)

Run as declared in experiments/train_next.yaml: the core protocol unchanged, the core learning
rates (not re-tuned for these PDEs), 200 epochs, 5 seeds. Test error at n = 128 (mean
per-sample relative L2, mean +- std over seeds; experiments/core_results.py, results/next.json):

| | FNO | DeepONet | U-Net |
|---|---|---|---|
| Allen-Cahn | 5.6e-4 +- 1.7e-5 | 8.5e-3 +- 1.6e-4 | 4.6e-4 +- 3.7e-6 |
| NLS (focusing) | 6.2e-2 +- 9.3e-4 | 4.9e-1 +- 5.3e-3 | 7.4e-2 +- 1.0e-3 |

- Allen-Cahn is as easy as heat. FNO and U-Net are within 25% of each other, with U-Net
  ahead. DeepONet is an order of magnitude behind, as on every core PDE.
- Focusing NLS is the hardest problem so far for every model. Even the best mean error is
  6%, and the 95th percentile is 17% (FNO) and 22% (U-Net). DeepONet is near 50%, close to
  uninformative. FNO beats U-Net by 17%, outside the seed spread.
- Caveat carried over from the follow-ups: one learning rate per model across PDEs cost
  DeepONet 1.6x on wave. These numbers are protocol-bound, not each model's best.
  Error by sample and the E1/E3/E4/E7 analyses for these two PDEs are still to do.

## Hard tier: Darcy, and one-step maps for KS and Gray-Scott (2026-11-12)

Run as declared in experiments/train_hard.yaml: full budgets, 5 seeds, learning rates from
results/tune_hard.json. Darcy U-Net and Gray-Scott FNO use edge-of-grid rates (declared
stopping rule). Test error at the training grid n = 64 (mean per-sample relative L2, mean +-
std over seeds; experiments/core_results.py, results/hard.json). KS and Gray-Scott are
one-step maps u(t_k) -> u(t_k+1) on test trajectories. "Persistence" predicts no change.

| | FNO | DeepONet | U-Net | persistence |
|---|---|---|---|---|
| Darcy | 1.16e-2 +- 4.2e-4 | 3.80e-2 +- 4.2e-4 | 6.2e-3 +- 2.4e-4 | - |
| KS (one step) | 3.0e-4 +- 1.1e-5 | 2.33e-3 +- 7.3e-5 | 4.4e-4 +- 1.9e-5 | 1.75e-1 |
| Gray-Scott (one step) | 7.1e-4 +- 6.6e-5 | 2.00e-1 +- 5.7e-4 | 4.7e-4 +- 1.6e-4 | 1.60e-2 |

- *Divergence check (declared because the tuning budget was ~30% of these):* none. In every
  run the final validation error is within 1% of the best. FNO and U-Net reach their best in
  the last 1-17% of training. Gray-Scott FNO at 8.1e-3 is noisy mid-run (validation jumps
  up to 2x between logged epochs) but settles as the rate decays.
- *Darcy:* U-Net beats FNO by 1.9x, well outside the seed spread. Plausibly because of the
  discontinuous (thresholded) coefficient, which a 12-mode spectral layer represents poorly
  (not tested).
- *KS:* FNO beats U-Net by 1.5x. All three models are far below persistence (17.5%).
- *Gray-Scott:* U-Net is ahead of FNO by 1.5x, but its seed spread is wide (2.8e-4 to
  5.2e-4 on validation). All three models generalise worse than they fit with 100 training
  trajectories. Final train vs validation: FNO 2.3e-4 vs 6.5e-4 (seed 0); U-Net 1.8-2.3e-4
  vs 2.8-5.2e-4, the seed spread sitting almost entirely in validation.
- *Gray-Scott DeepONet fails:* 20% error, 12x worse than predicting no change. Per channel
  (seed 0) it is 18% on u and 56% on v, the field holding the localised spots. Its error is
  12x the size of the true one-step change. All five tuned learning rates gave 21-28%, so
  this isn't an optimisation setting. An outside review (Fable) checked normalisation,
  channel layout, sensors (identity at 64), periodic trunk features and train/test loading,
  and found no bug. It measured the cause on the test split (reproduced by
  experiments/deeponet_floor.py, results/deeponet_floor.json). The output is a combination of
  p = 128 trunk functions per channel, and the best any 128-function basis can do caps the
  error well above zero:

  | best achievable test error | all | u | v |
  |---|---|---|---|
  | top-128 PCA modes of training targets, per channel | 12.8% | 10.7% | 41% |
  | span of the trained trunk (128 functions + constant) | 12.4% | 10.6% | 38% |
  | Fourier modes \|k\| <= 8 per axis (the trunk's frequency cap, 289 modes) | 4.4% | 3.3% | 17% |
  | top-2000 PCA modes | 1.1% | | |

  So basis width (p), not the frequency cap, is the binding limit. Spots at arbitrary
  positions need many linear modes: even 2000 barely beat persistence. Generalisation
  makes up the rest. Training error is 7.8% (last epoch; 8.7% re-evaluated on 2000 training
  pairs), at the in-sample 128-mode floor (7.4%),
  against 19.4% on validation: the branch MLP (8192 inputs) doesn't generalise its
  coefficients from 100 trajectories. Roughly, 12% comes from width and the remaining 8%
  from generalisation.
  A residual DeepONet (predicting u(t_k+1) - u(t_k)) would beat persistence by construction
  but stay width-limited. The 128-mode floor for the increment is 67% of its norm, about
  1.1% of the field, so it would land between 1.1% and 1.6%: still 15-20x behind FNO and
  U-Net. Not run. The declared model is reported, and DeepONet rollouts on Gray-Scott (E5)
  carry no information beyond this.
- Evaluation fix found while running this: pdebench/evaluate.py loaded the 1D/Darcy layout
  for every PDE. It now loads the one-step pairs for trajectory datasets, as training does.
  The 1D tiers are unaffected.

## E5: rollouts on KS and Gray-Scott (2026-11-12)

Every hard-tier one-step model is rolled out from the first state of each test trajectory
(experiments/e5_rollout.py, results/e5_rollout.json). KS has 100 trajectories, 200 saved
steps of 1 time unit, and a 1000-step long run for stability and statistics. Gray-Scott has
30 trajectories and 100 saved steps of 10. Medians over trajectories, then over seeds.
VPT is the valid prediction time (relative error first above 0.4).

**KS (chaotic; Lyapunov exponent 0.048, so 1 Lyapunov time = 21 time units).**

| | one-step error | VPT | VPT (Lyapunov times) | chaos floor VPT | blow-up |
|---|---|---|---|---|---|
| FNO | 2.2e-4 | 88 | 4.2 | 136 | 0 |
| U-Net | 3.5e-4 | 84 | 4.0 | 124 | 0 |
| DeepONet | 1.8e-3 | 48 | 2.3 | 96 | 0 |
| solver, 32 points | 7.2e-4 | 140 | 6.7 | - | 0 |
| solver, 64 points, dt 0.25 | 3.1e-5 | 125 | 6.0 | - | 0 |
| persistence | 1.4e-1 | 2 | 0.1 | - | - |

- *Chaos floor:* the reference solver started from the truth plus a perturbation the size
  of the model's one-step error. The models lose a third to a half of the VPT that their
  one-step accuracy would allow (FNO 88 vs 136, U-Net 84 vs 124, DeepONet 48 vs 96). Their
  errors compound faster than chaos alone amplifies a single error.
- Both cheap classical solvers outlast every surrogate: 125-140 vs 88. The 32-point solver
  has a larger one-step error than FNO (7.2e-4 vs 2.2e-4) yet tracks the truth 1.6x longer.
  Its errors stay on the dynamics, while the surrogates' don't. On the trajectory, the
  surrogates aren't competitive with a coarse solver here.
- No model blows up in 1000 steps (5x the record).
- *Attractor statistics:* the value distributions match closely (1-Wasserstein 0.007 for
  every model, value std 1.186 vs 1.185 reference). The declared spectral statistic (mean
  |log10| ratio over modes 1-20) came out at 0.83-0.99 decades for all three. That is an
  artefact of the metric, found when the two disagreed (post hoc, experiments/e5_ks_spectrum.py,
  results/e5_ks_spectrum.json). Over modes 1-12 the models match the reference spectrum to
  0.004 (FNO), 0.006 (U-Net) and 0.014 (DeepONet) decades. Modes 13 and up hold 2e-8 of the
  energy. There every model sits on a noise floor near 1e-6 while the truth falls to 1e-11,
  giving 2.1-2.5 decades. Those eight modes decide the declared number, including its
  ranking (DeepONet "best"). Read correctly: all three reproduce the attractor's
  energy-carrying statistics, and all three carry a small-scale error floor about five
  orders of magnitude above the true dissipative-range spectrum. The declared value is kept
  in e5_rollout.json, and the split is the one interpreted.

**Gray-Scott (spot patterns).** Relative error after k steps (k x 10 time units):

| | 1 | 10 | 25 | 50 | 100 | blow-up |
|---|---|---|---|---|---|---|
| U-Net | 4.7e-4 | 4.8e-3 | 6.2e-3 | 8.2e-3 | 1.9e-2 | 0 |
| FNO | 1.0e-3 | 8.4e-3 | 1.5e-2 | 2.0e-2 | 5.3e-2 | 0 |
| DeepONet | 6.2e-2 | 3.1e-1 | 1.2 | 17 | 4.3e3 | 1.0 |
| solver, 128^2 | 2.2e-6 | 6.5e-4 | 8.8e-4 | 1.9e-3 | 7.9e-3 | 0 |
| solver, 64^2 | 3.1e-4 | 1.4e-2 | 4.2e-2 | 1.0e-1 | 2.5e-1 | 0 |
| persistence | 1.8e-2 | 1.1e-1 | 2.3e-1 | 4.1e-1 | 6.5e-1 | - |

- VPT is saturated (the whole record of 1000) for FNO, U-Net and both solvers, so the error
  curve carries the comparison.
- U-Net and FNO beat the 64^2 solver (the surrogates' own grid) from step 10 on, by 5-13x
  at the end. Their errors grow slowly while the coarse solver's patterns drift. The 128^2
  solver (reference 256^2) stays 2.4x ahead of U-Net at step 100.
- DeepONet blows up in every rollout. Its one-step error is already larger than the
  per-step change (see the hard tier above). This is the expected consequence, not new
  information.
- The rollout one-step errors here are medians of the first step from t = 0. The
  hard-tier table gives means over all steps. So the two differ (FNO 1.0e-3 vs 7.1e-4,
  DeepONet 6.2e-2 vs 0.20) and aren't directly comparable.

## Next tier: E1, E3, E4, E7 (2026-11-12)

Same scripts as the core tier, run on experiments/train_next.yaml (results/*_next.json).
The physics checks for these two PDEs were added to experiments/e4_physics.py before
evaluating, and validated on the reference data first. Truth u0 -> uT conserves NLS mass to
2e-9 and the Hamiltonian to 3e-7. The Allen-Cahn free energy falls in every sample (median
to 0.48 of its initial value).

- *E1, error vs smoothness (median per alpha bin, roughest -> smoothest):* every model is
  worse on rougher data. Allen-Cahn U-Net goes 7.3e-4 -> 1.5e-4 and FNO 8.7e-4 -> 2.9e-4.
  NLS is where it bites: FNO 13% -> 1.8%, U-Net 18% -> 1.7%, DeepONet 56% -> 39%. U-Net
  is worse than FNO on rough NLS data and ties it on smooth data. FNO's NLS lead comes
  from the rough half.
- *E3, test grid 64-1024 (trained at 128):* FNO and U-Net are grid-independent from 128 up
  on both PDEs, to the third digit. At 64 points their Allen-Cahn error rises 5-6x (2.8e-3).
  The fronts have width sqrt(2) eps = 0.035, about two cells at n = 64, so that grid
  undersamples the target itself. DeepONet drifts up 30% from 128 to 1024 on Allen-Cahn.
- *E4, physics:* Allen-Cahn is clean for all three. No prediction raises the free energy
  above E(u0), and the maximum principle holds (DeepONet overshoots by 2e-6 of the bound).
  Free-energy error is 2e-4 for FNO and U-Net and 2.7e-3 for DeepONet. NLS is not:
  mass drift is 0.33% (U-Net), 1.6% (FNO) and 17% (DeepONet), and Hamiltonian drift
  3.4%, 5.6% and 16%. U-Net conserves mass 5x better than FNO despite a 20% higher L2
  error. Neither has any conservation built in.
- *E7, error by mode (NLS):* from k = 32 up, every model's error equals the true spectrum
  at that mode (5.7e-3 vs 5.8e-3 at k = 32, 2.9e-3 vs 3.0e-3 at k = 48, as shares of the
  total norm). The models predict essentially nothing there. Focusing puts real content up
  to the training grid's Nyquist mode, and none of the three models (FNO keeps 16 modes)
  reproduces it. That part of the error is probably architectural, so more training
  likely won't remove it (not tested). On Allen-Cahn the error sits 2-4 orders below the
  signal up to k = 16. Above k = 32 the signal itself is below 1e-5.

## Darcy across test grids (2026-11-12)

Hard-tier Darcy models (trained at 64^2) evaluated on the test coefficients at 32^2-256^2
(experiments/darcy_resolution.py, results/darcy_resolution.json; mean +- std over 5 seeds):

| | 32^2 | 64^2 | 128^2 | 256^2 |
|---|---|---|---|---|
| FNO | 1.50e-2 +- 4.9e-4 | 1.16e-2 +- 4.2e-4 | 1.21e-2 +- 5.5e-4 | 1.24e-2 +- 6.2e-4 |
| DeepONet | 3.78e-2 +- 4.4e-4 | 3.80e-2 +- 4.2e-4 | 3.80e-2 +- 4.0e-4 | 3.81e-2 +- 4.0e-4 |
| U-Net | 1.35e-2 +- 5.7e-4 | 6.19e-3 +- 2.4e-4 | 8.31e-3 +- 3.3e-4 | 8.59e-3 +- 3.0e-4 |

- FNO transfers to finer grids almost unchanged (+7% at 256^2). U-Net, which resamples
  bilinearly to its 64^2 grid and back, loses 39% at 256^2 but stays ahead of FNO at every
  grid from 64^2 up (1.4x at 256^2). On the 2D problem, discretisation invariance narrows
  the gap without reversing it.
- Coarser than training (32^2) hurts both FNO and U-Net (+29%, +118%). There the coarse
  coefficient no longer resolves the thresholded interfaces the models learned from.
- DeepONet is flat within 1%, at an error 2.5-6x higher.

## E6 training-subset bug, found during the run (2026-11-13)

E6 trains on the first n_train samples of each training set. Inviscid Burgers is the one
dataset drawn from two initial-condition families (smooth GRF fields and step functions,
50/50 in every split), and it is stored family by family: samples 0-4999 are GRF, 5000-9999
step functions. Its first 300, 1000 and 3000 samples were therefore all smooth, while half
of the test set starts from steps. The symptom: FNO at n = 3000 reached 1.3% on its own
training samples but 35% mean (11% median) on the test set, against 2.2% for the core FNO
trained on all 10000. That is distribution shift from the subset, not data efficiency.

- Fix: `first_n` in pdebench/train.py takes the first floor(n x share) samples of each
  family (remainders to the first families), so subsets keep the 50/50 mix and stay nested.
  Splits without a family label are drawn i.i.d. and keep the plain slice. Only inviscid
  Burgers carries family labels, and no experiment other than E6 trains on a subset.
- The 24 finished inviscid runs on the ordered subsets are kept in
  checkpoints/e6_ordered_subset/ and are not used. All 27 inviscid runs are redone.
- Heat and viscous Burgers runs are unaffected and kept: first-n of an i.i.d. split is a
  random sample, and `first_n` returns exactly the same samples for them as before.

## E6: data efficiency (2026-11-14)

108 runs (4 PDEs x 3 models x n_train 300/1000/3000 x 3 seeds), no failures; n_train =
10000 is the core run, seeds 0-2. Every run gets ~31k optimizer steps, so small sets are not
also under-trained. Mean test relative L2, mean over 3 seeds
(experiments/e6_data_efficiency.py, results/e6_data_efficiency.json). The slope is the log-log
fit over all four sizes; the 3k->10k column is the last segment alone.

| PDE | model | 300 | 1000 | 3000 | 10000 | slope | 3k->10k |
|---|---|---|---|---|---|---|---|
| heat | FNO | 1.57e-3 | 7.42e-4 | 5.30e-4 | 4.15e-4 | -0.37 | -0.20 |
| heat | DeepONet | 7.85e-2 | 2.31e-2 | 5.25e-3 | 2.15e-3 | -1.06 | -0.74 |
| heat | U-Net | 3.02e-3 | 1.18e-3 | 6.40e-4 | 4.80e-4 | -0.53 | -0.24 |
| burgers_viscous | FNO | 4.10e-3 | 1.38e-3 | 8.64e-4 | 7.02e-4 | -0.50 | -0.17 |
| burgers_viscous | DeepONet | 1.32e-1 | 1.01e-1 | 4.08e-2 | 1.18e-2 | -0.70 | -1.03 |
| burgers_viscous | U-Net | 1.86e-2 | 3.91e-3 | 1.65e-3 | 9.74e-4 | -0.84 | -0.44 |
| burgers_inviscid | FNO | 1.09e-1 | 5.13e-2 | 3.04e-2 | 2.19e-2 | -0.46 | -0.27 |
| burgers_inviscid | DeepONet | 3.62e-1 | 2.91e-1 | 2.41e-1 | 1.60e-1 | -0.23 | -0.34 |
| burgers_inviscid | U-Net | 8.86e-2 | 6.84e-2 | 3.12e-2 | 1.15e-2 | -0.60 | -0.83 |
| kdv | FNO | 1.08e-2 | 2.38e-3 | 1.55e-3 | 1.29e-3 | -0.59 | -0.15 |
| kdv | DeepONet | 3.39e-1 | 1.74e-1 | 1.14e-1 | 2.47e-2 | -0.71 | -1.27 |
| kdv | U-Net | 4.21e-2 | 2.16e-2 | 3.09e-3 | 1.62e-3 | -1.01 | -0.54 |

- FNO is the most data-efficient. With 300 samples it is within 4-8x of its own 10000-sample
  error, and from 3000 to 10000 it gains only 15-27% (slopes -0.15 to -0.27). It is close to
  its floor at this budget, so more data buys little.
- DeepONet is the most data-hungry and is not levelling off: its last segment is the steepest
  of the three models on heat, viscous Burgers and KdV (-0.74 to -1.27); on inviscid Burgers
  it steepens too (-0.23 overall, -0.34 last), though less than U-Net. It is the worst model
  at every size. This experiment cannot tell whether it would catch up with much more data.
- On the smooth and dispersive PDEs U-Net is behind FNO at every size (1.9-4.5x at 300,
  1.2-1.4x at 10000). Inviscid Burgers has no stable ranking: U-Net is ahead at 300
  (8.9e-2 vs 1.1e-1), FNO at 1000 (5.1e-2 vs 6.8e-2), the two are level at 3000
  (3.0e-2 vs 3.1e-2), and U-Net is 1.9x ahead at 10000. The core result that U-Net wins on
  shocks is clear only at the full 10000 samples.
- KdV U-Net improves 7x from 1000 to 3000 samples, the largest single step in the table.
- Inviscid Burgers by family: the smooth GRF half is harder than the step-function half
  for all models at every size (FNO 2.7e-2 vs 1.7e-2 at 10000). A guess, not tested: GRF
  fields steepen into shocks at positions that depend on the whole field, while steps
  start sharp and move at speeds set by the jump values alone.

## Contribution 1: conservative FNO (2026-11-14)

Every prediction is projected onto the states with its input's conserved quantities: the
mean (advection, heat, both Burgers, KdV, KS), also the L2 norm (advection, KdV), the two
wave means (mean u_t conserved, mean u growing by T mean u_t), and NLS mass. The projection
is the nearest state in L2 (shift the mean, then rescale the fluctuation). It is applied
post hoc to the trained models, all seeds, all three architectures
(experiments/c1_conservative.py, results/c1_conservative.json). The reference data conserve
every one of these to 1e-13 or better at n = 128 (NLS mass 3e-7), so a projection cannot
move a prediction away from the truth's invariants.

- *Single step:* the models already conserve the means well. Drift is 1e-5 to 1e-3 of the
  field's RMS, except wave (FNO 0.7%, DeepONet 2.8%). So the projection changes test error by
  0 to 5%, a small improvement in nearly every case (largest: U-Net heat -5.0%, FNO KdV
  -5.1%). On NLS, where mass drifts most (FNO 1.6%, DeepONet 17%, U-Net 0.3%), it barely
  moves FNO (-1.0%) and U-Net (+0.1%) and makes DeepONet worse (+1.5%). The mass error is
  not where the prediction error is.
- *KS rollouts (mean projected every step):* VPT changes by at most 3 time units (U-Net 0 to
  +3, FNO 0 to -1, DeepONet 0), against a VPT of 50-90. The rollouts do not drift in mean.
- *KdV, the T-map applied 10 times (t = 3..30) from 200 test inputs*, against reference
  solves (self-convergence 2e-9): the projection helps more the longer the rollout. FNO
  after 10 maps: 51% -> 26%, crossing 10% error at map 5 instead of 4. DeepONet 65% -> 55%,
  U-Net 65% -> 56%. A plausible mechanism (not tested): soliton speed is tied to amplitude,
  so restoring the L2 norm restores the speeds and slows the phase error that dominates
  long KdV rollouts.
- *NLS, 10 maps (t = 2..20):* every model is above 50% error after the second map with or
  without the projection, and above 100% from map 4. After one map the focused states lie
  outside the training distribution of initial conditions. Mass projection makes DeepONet
  worse (100% -> 141%) and does nothing for the others.
- *Not run:* an FNO trained end-to-end with the projection as its output layer. At one step
  the post hoc projection moves the error by at most 5%, and its rollout effect comes from
  applying it at every step, which the post hoc version already does. Training with it is
  not expected to change these conclusions; that is a judgement, not a measurement.

Summary: conservation by projection is cheap and never hurts on the 1D tiers by more than
0.1%, except DeepONet on NLS (+1.5%). It does little for one-step accuracy and helps where an invariant controls
the dynamics (KdV amplitude-speed), halving FNO's 10-map error there. It cannot rescue a
rollout that has left the training distribution (NLS).

## Contribution 2: error indicator from ensemble disagreement (2026-11-14)

The five trained seeds of each model form an ensemble. The indicator is their per-sample
spread, ||std over seeds|| / ||ensemble mean||, which needs no truth
(experiments/c2_indicator.py, results/c2_indicator.json, per-sample values in
results/c2_indicator_samples.npz). Two deployments: the ensemble mean flagged by the spread
of all five, and seed 0 alone flagged by the spread of seeds 1-4 (so a model is never part
of its own warning). Test sets of all eleven PDEs (KS and Gray-Scott: one-step pairs).

- *It ranks errors well almost everywhere.* Spearman correlation with the actual error is
  0.79-0.99 in 29 of 33 cells (ensemble deployment), and the AUROC for flagging the worst
  10% of predictions is 0.91-1.00 in 28. The seed-0 deployment is as good (within ±0.05 in
  all but three cells). Weakest: DeepONet on NLS (0.67, AUROC 0.79), Darcy (0.72-0.83, AUROC
  0.82-0.87, all three models), U-Net on Gray-Scott (0.75; 0.63 for seed 0).
- *It finds nearly the same samples as an oracle.* The 10% of samples with the highest
  spread hold 14-44% of the total error; ranking by the true error would capture 15-44%.
  The gap is at most 4 percentage points in 28 of 33 cells (largest 6).
- *But errors are not concentrated.* Even the oracle's worst 10% hold only 15-44% of the
  error, typically about 30%. Errors are spread over many samples, not a few failures, so
  replacing the flagged 10% with exact answers can lower the mean error by at most about a
  third. This bounds what the hybrid (contribution 3) can achieve at small flagged
  fractions, however good the indicator.
- *The ensemble mean is itself more accurate* than one model: lower error than seed 0 in 31
  of 33 cells, by up to 2.2x (DeepONet gains most, e.g. heat 2.2e-3 -> 1.0e-3). The
  exceptions are U-Net on advection, where two of the five seeds sit at 1.47% (the others at
  0.67-0.68%) and pull the ensemble mean above seed 0,
  and U-Net on Gray-Scott, where seed 0 is the best of the five. This costs 5x the training
  and 5x the inference.
- Semigroup consistency (comparing one T-step with two T/2-steps) was the other planned
  indicator. It needs models for T/2, which were not trained; not run.

## E2: cost at matched accuracy (about 9 minutes on an idle machine)

experiments/e2_timing.py, results/e2_timing.json, figures/e2_pareto_*.png,
figures/e2_break_even.md. 200 test queries per PDE (every 5th 1D test sample, all 200 Darcy
samples). Solver grids from 64 (Darcy 32) to the data reference grid. One query at a time:
solver on 1 thread vs the surrogate at batch 1 on the GPU (transfers included). Batched: 200
queries, solver on all cores vs surrogate batch 200. Each PDE started with system CPU at 2-8%.
RTX 3050 Ti Laptop GPU, 12-core / 16-thread CPU.

- *Linear PDEs (advection, heat, wave):* the solvers are exact spectral multipliers, at
  machine precision from n = 128 in 1-14 microseconds per query. The surrogates are slower
  (4-60 us batched) and 1e10 times or more less accurate. No break-even exists.
- *Nonlinear 1D, batched:* FNO and U-Net are 1.3-6.7x faster than the cheapest solver grid
  that is at least as accurate. DeepONet shows 1.2-32x, but only because its error is so
  large that a coarse grid matches it. Allen-Cahn is the outlier, at 19-142x: its solver
  needs n = 128 (1.1 ms) to beat the surrogates' 5e-4, and n = 64 has 4e-3 error. Break-even,
  counting data generation and training, is 0.6-0.8 million queries for Allen-Cahn and
  4-51 million elsewhere (2 billion for DeepONet on inviscid Burgers).
- *One query at a time:* a GPU surrogate call takes about 2 ms, dominated by launch and
  transfer overhead, so a 1-thread solver answers faster on most PDEs. The surrogate wins
  on Allen-Cahn (3.0-5.8x), on Darcy (FNO 2.2x, U-Net 5.8x) and, marginally, for DeepONet on
  KdV and NLS (1.1-1.2x). Break-even there is 0.08-0.14 million queries (Allen-Cahn) and
  0.8-1.3 million (Darcy).
- *Darcy:* offline cost is dominated by data generation (8,700 of 9,500 s, the 512^2
  reference solves). The 32^2 solver reaches 1.18% error (scored on the 32^2 truth) at
  0.21 ms batched; FNO reaches 1.16% at 0.47 ms. So batched, FNO's "match" is the 64^2 grid
  only because of a 2% difference in error.
- *Caveats:* solver grids are powers of two, each with its solver's fixed time-step rule.
  A solver tuned per accuracy target (an intermediate grid, a larger step) would sit lower
  on the curve than these points, so the speedups above are upper bounds. Surrogate timing
  uses seed 0 only. GPU and CPU are both laptop parts.

## Contribution 3: hybrid surrogate + solver (2026-11-15)

experiments/c3_hybrid.py, results/c3_hybrid.json, figures/c3_hybrid.png. The 5-seed
ensemble answers every query. The queries with the highest seed spread (C2) go to the
solver, on the cheapest E2 grid that is at least 10x more accurate than the ensemble (the
finest grid if none is). Cost per query = 5 surrogate evaluations + the flagged share of a
solver call (batched timings from E2); errors on the same 200 queries.

- *The indicator does its job.* With 10% of queries flagged it achieves a median 92% (range
  65-99%) of the error reduction that flagging by the true error would, against about 30%
  for random flagging (10-59%). Weakest: U-Net on Darcy (65%) and on inviscid Burgers (73%), FNO on
  Darcy (79%).
- *The hybrid rarely beats the solver alone.* Some solver grid is both cheaper and more
  accurate than every hybrid point on the linear PDEs, viscous Burgers, Darcy (FNO, U-Net)
  and DeepONet on inviscid Burgers. On Darcy the 5-model ensemble alone costs 2.4-2.8 ms per query, more than the 64^2
  solver (1.5 ms), which is also more accurate. On Darcy and viscous Burgers a single
  surrogate is not beaten; the 5-model ensemble needed for the indicator is.
- *Where it works:* Allen-Cahn, all three models, every flagged share up to 50%. Example: the
  FNO ensemble with 20% flagged reaches 2.0e-4 error at 0.31x the cost of the 128 grid,
  where the only cheaper solver grid (64) has 3.9e-3. Partly also KdV, NLS and inviscid
  Burgers, at some flagged shares.
- *Bound from C2:* errors are spread over many samples, so flagging 10% removes about a
  third of the ensemble's error at most. The hybrid moves along a curve between the
  surrogate and a solver grid; it does not jump below the solver's own curve.
- *Caveat:* the solver curve here has only power-of-two grids. Where the hybrid is
  undominated it fills a gap between two grids, and a solver with an intermediate setting
  might fill the same gap. Not tested.
