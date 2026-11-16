// Calling the WebAssembly solvers (docs/wasm/solvers.js). Shared by the page and by
// web/check_wasm.mjs, so the test exercises the same code the page runs.

// Fine (C x N) -> coarse (C x n): point values are subsampled, cell averages block-averaged.
export function restrict(u, C, N, n, representation) {
  const r = N / n, out = new Float64Array(C * n);
  for (let c = 0; c < C; c++) {
    for (let j = 0; j < n; j++) {
      if (representation === "cell") {
        let s = 0;
        for (let q = 0; q < r; q++) s += u[c * N + j * r + q];
        out[c * n + j] = s / r;
      } else {
        out[c * n + j] = u[c * N + j * r];
      }
    }
  }
  return out;
}

// Evolve one state (C x n, float64) to time T with the PDE's solver on grid n.
// Returns the result and the wall time of the solve itself (allocation excluded).
export function solve(mod, name, p, n, u0) {
  const a = p.solver[String(n)];
  const ptr = mod._malloc(u0.length * 8);
  mod.HEAPF64.set(u0, ptr / 8);
  const call = {
    heat: () => mod._heat(n, p.L, a.nu, p.T, ptr),
    burgers_viscous: () => mod._burgers_viscous(n, p.L, a.nu, a.dt, p.T, ptr),
    burgers_inviscid: () => mod._burgers_inviscid(n, p.L, a.scheme, a.cfl, p.T, ptr),
    kdv: () => mod._kdv(n, p.L, a.dt, p.T, ptr),
    allen_cahn: () => mod._allen_cahn(n, p.L, a.eps, a.dt, p.T, ptr),
    nls: () => mod._nls(n, p.L, a.dt, p.T, ptr),
  }[name];
  const t0 = performance.now();
  call();
  const ms = performance.now() - t0;
  const u = mod.HEAPF64.slice(ptr / 8, ptr / 8 + u0.length);  // HEAPF64 may be replaced on growth
  mod._free(ptr);
  return { u, ms };
}
