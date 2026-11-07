# Regenerate everything:  make build && make data && make train && make figures
PYTHON ?= python
WORKERS ?= 1

.PHONY: build test test-cpp test-py data tune train figures clean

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

figures:
	$(PYTHON) scripts/make_figures.py

clean:
	rm -rf build
