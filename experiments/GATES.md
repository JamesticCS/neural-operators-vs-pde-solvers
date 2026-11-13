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
  0.6% for the others); reported per seed.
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
  5.2e-4 on validation). FNO trains to 2.3e-4 but validates at 6.5e-4, a generalisation gap
  the other two don't show at this size. DeepONet fails: 20% error, 12x worse than
  predicting no change. Per channel (seed 0) it is 18% on u and 56% on v, the field holding
  the localised spots. Its error is 12x the size of the true one-step change. All five tuned
  learning rates gave 21-28%, so this isn't an optimisation setting. It matches
  DeepONet's output being a sum of p global basis functions with no skip path, which can't
  represent a near-identity map of localised structures. Not tested here: a residual
  DeepONet (predicting u(t_k+1) - u(t_k)) would very likely fix it, but that is a different
  model than the declared one. The result is reported as is, with this explanation marked as
  a hypothesis.
- Evaluation fix found while running this: pdebench/evaluate.py loaded the 1D/Darcy layout
  for every PDE. It now loads the one-step pairs for trajectory datasets, as training does.
  The 1D tiers are unaffected.
