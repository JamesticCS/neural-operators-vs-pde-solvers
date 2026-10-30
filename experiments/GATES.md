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
