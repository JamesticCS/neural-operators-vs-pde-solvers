#!/bin/sh
# Compile the demo's solvers to WebAssembly: docs/wasm/solvers.{js,wasm}.
# Needs Emscripten (em++ on PATH, e.g. after `source emsdk_env.sh`) and the header-only
# dependencies that CMake fetches into build/cpp/_deps (run `make build` once first).
set -e
cd "$(dirname "$0")/.."
DEPS=${DEPS:-build/cpp/_deps}
mkdir -p docs/wasm
em++ -O3 -std=c++20 -DNDEBUG -DPOCKETFFT_NO_MULTITHREADING \
  -Icpp -isystem "$DEPS/pocketfft-src" \
  web/solver_api.cpp -o docs/wasm/solvers.js \
  -sMODULARIZE=1 -sEXPORT_NAME=createSolvers -sENVIRONMENT=web,node \
  -sALLOW_MEMORY_GROWTH=1 \
  -sEXPORTED_FUNCTIONS=_malloc,_free,_heat,_burgers_viscous,_burgers_inviscid,_kdv,_allen_cahn,_nls \
  -sEXPORTED_RUNTIME_METHODS=HEAPF64
ls -l docs/wasm
