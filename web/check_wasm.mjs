// Check the WebAssembly solvers against the native ones (pdesolvers, through Python).
//   python scripts/export_demo.py --check    (writes build/demo_check.json)
//   node web/check_wasm.mjs                  (exit code 1 on a mismatch)
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { restrict, solve } from "../docs/js/solve.mjs";

const require = createRequire(import.meta.url);
const createSolvers = require("../docs/wasm/solvers.js");
const mod = await createSolvers();
const meta = JSON.parse(readFileSync("docs/data/pdes.json", "utf8"));
const check = JSON.parse(readFileSync("build/demo_check.json", "utf8"));

let worst = 0, failed = false;
for (const [name, p] of Object.entries(meta.pdes)) {
  const buf = readFileSync(`docs/data/${name}.bin`);
  const all = new Float64Array(buf.buffer, buf.byteOffset, buf.byteLength / 8);
  const C = p.channels.length, N = meta.n_ic;
  for (const n of meta.grids) {
    let rel = 0;
    for (let s = 0; s < 3; s++) {
      const u0 = all.subarray(s * C * N, (s + 1) * C * N);
      const { u } = solve(mod, name, p, n, restrict(u0, C, N, n, p.representation));
      const ref = check[name][String(n)][s];
      let d = 0, r = 0;
      for (let i = 0; i < ref.length; i++) { d += (u[i] - ref[i]) ** 2; r += ref[i] ** 2; }
      rel = Math.max(rel, Math.sqrt(d / r));
    }
    worst = Math.max(worst, rel);
    const ok = rel < 1e-9;
    failed ||= !ok;
    console.log(`${name.padEnd(17)} n=${String(n).padStart(4)}  max rel diff vs native ${rel.toExponential(1)}  ${ok ? "ok" : "MISMATCH"}`);
  }
}
console.log(`worst ${worst.toExponential(1)}`);
process.exit(failed ? 1 : 0);
