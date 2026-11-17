# Regenerate everything:  make build && make data && make train-all && make experiments && make figures
# (make train alone runs only the core tier)
PYTHON ?= python
WORKERS ?= 1

.PHONY: build test test-cpp test-py data tune train train-all experiments figures demo clean

build:
	$(PYTHON) -m pip install --no-build-isolation -e .
	cmake -S . -B build/cpp -DPDE_BUILD_PYTHON=OFF
	cmake --build build/cpp

test: test-cpp test-py

test-cpp:
	ctest --test-dir build/cpp --output-on-failure

test-py:
	$(PYTHON) -m pytest -q

data:
	$(PYTHON) -m pdebench.data.make_all --config experiments/data.yaml
	$(PYTHON) -m pdebench.data.darcy --all
	$(PYTHON) -m pdebench.data.rollout --pde ks --all
	$(PYTHON) -m pdebench.data.rollout --pde gray_scott --all

tune:
	$(PYTHON) -m pdebench.queue experiments/tune.yaml --workers $(WORKERS)
	$(PYTHON) experiments/tune_select.py

train:
	$(PYTHON) -m pdebench.queue experiments/train_core.yaml --workers $(WORKERS)

# Every training run in the order it was done: tuning, core, post hoc ablations and
# follow-ups (declared in their configs), next tier, hard tier (with its learning-rate
# check), E6. Runs already finished are skipped, so this can be interrupted and resumed.
Q = $(PYTHON) -m pdebench.queue
train-all: tune  # experiments/epochs.yaml was stopped early by its rule; not replayed
	$(Q) experiments/train_core.yaml --workers $(WORKERS)
	$(Q) experiments/fno_modes.yaml --workers $(WORKERS)
	$(Q) experiments/wave_loss.yaml --workers $(WORKERS)
	$(Q) experiments/followups.yaml --workers $(WORKERS)
	$(Q) experiments/train_next.yaml --workers $(WORKERS)
	$(Q) experiments/tune_hard.yaml --workers $(WORKERS)
	$(Q) experiments/tune_hard_ext.yaml --workers $(WORKERS)
	$(Q) experiments/tune_hard_ext2.yaml --workers $(WORKERS)
	$(PYTHON) experiments/tune_hard_select.py
	$(Q) experiments/train_hard.yaml --workers $(WORKERS)
	$(Q) experiments/data_efficiency.yaml --workers $(WORKERS)

# Every analysis (inference only) -> experiments/results/*.json. E2 times solvers and
# models, so it waits for an idle machine; run it last and leave the computer alone.
experiments:
	$(PYTHON) experiments/core_results.py
	$(PYTHON) experiments/core_results.py experiments/train_next.yaml next
	$(PYTHON) experiments/core_results.py experiments/train_hard.yaml hard
	$(PYTHON) experiments/diagnose_core.py
	$(PYTHON) experiments/ablations.py
	$(PYTHON) experiments/followups.py
	$(PYTHON) experiments/e1_accuracy.py
	$(PYTHON) experiments/e1_accuracy.py experiments/train_next.yaml e1_accuracy_next
	$(PYTHON) experiments/e3_resolution.py
	$(PYTHON) experiments/e3_resolution.py experiments/train_next.yaml e3_resolution_next
	$(PYTHON) experiments/e4_physics.py
	$(PYTHON) experiments/e4_physics.py experiments/train_next.yaml e4_physics_next
	$(PYTHON) experiments/e7_spectral.py
	$(PYTHON) experiments/e7_spectral.py experiments/train_next.yaml e7_spectral_next
	$(PYTHON) experiments/darcy_resolution.py
	$(PYTHON) experiments/deeponet_floor.py
	$(PYTHON) experiments/e5_rollout.py
	$(PYTHON) experiments/e5_ks_spectrum.py
	$(PYTHON) experiments/e6_data_efficiency.py
	$(PYTHON) experiments/c1_conservative.py
	$(PYTHON) experiments/c2_indicator.py
	$(PYTHON) experiments/e2_timing.py
	$(PYTHON) experiments/c3_hybrid.py

# Browser demo (docs/): data and ONNX models from the trained checkpoints, solvers compiled with
# Emscripten (em++ and node on PATH, e.g. after sourcing emsdk_env), then checked against the
# native solvers.
demo:
	$(PYTHON) scripts/export_demo.py --check
	sh web/build.sh
	node web/check_wasm.mjs

figures:
	$(PYTHON) scripts/make_figures.py

clean:
	rm -rf build
