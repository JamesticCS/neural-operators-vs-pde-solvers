import { restrict, solve } from "./solve.mjs";

const $ = (id) => document.getElementById(id);
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const COLORS = { ic: "#8a8a8a", ref: "#cfcfcf", solver: "#191919", fno: "#257de0" };
const FAMILY = { burgers_inviscid: ["smooth", "steps"] };
const DRAW_MODES = 24;
const u = "<i>u</i>", sub = (v, i) => `${v}<sub><i>${i}</i></sub>`;
const EQUATIONS = {
  heat: `${sub(u, "t")} = &nu; ${sub(u, "xx")}, &nbsp;&nu; = 0.01`,
  burgers_viscous: `${sub(u, "t")} + ${u}${sub(u, "x")} = &nu; ${sub(u, "xx")}, &nbsp;&nu; = 0.01`,
  burgers_inviscid: `${sub(u, "t")} + ${u}${sub(u, "x")} = 0 &nbsp;(shocks form)`,
  kdv: `${sub(u, "t")} + 6${u}${sub(u, "x")} + ${sub(u, "xxx")} = 0`,
  allen_cahn: `${sub(u, "t")} = &epsilon;<sup>2</sup>${sub(u, "xx")} + ${u} &minus; ${u}<sup>3</sup>, &nbsp;&epsilon; = 0.025`,
  nls: `<i>i</i>${sub("<i>&psi;</i>", "t")} + &frac12;${sub("<i>&psi;</i>", "xx")} + |<i>&psi;</i>|<sup>2</sup><i>&psi;</i> = 0 &nbsp;(plotted: |<i>&psi;</i>|)`,
};   // the drawn curve keeps Fourier modes |k| <= 24

let meta, wasm;
const cache = {};        // per PDE: { data, session }
const state = { pde: null, sample: 0, grid: 128, drawn: null, drawing: false };
let view = null;         // last plotted curves, for hover and drawing

// ---------------------------------------------------------------- loading

async function init() {
  try {
    ort.env.wasm.wasmPaths = ORT_DIST;
    ort.env.wasm.numThreads = 1;
    [meta, wasm] = await Promise.all([fetch("data/pdes.json").then((r) => r.json()), createSolvers()]);
  } catch (e) {
    return fail(`Could not load the solvers or the model runtime (${e.message}).`);
  }
  for (const [name, p] of Object.entries(meta.pdes)) $("pde").add(new Option(p.label, name));
  for (const n of meta.grids) $("grid").add(new Option(`${n} points`, n));
  $("grid").value = "128";
  $("pde").onchange = () => { state.drawn = null; setDrawing(false); selectPde($("pde").value); };
  $("sample").onchange = () => { state.sample = +$("sample").value; state.drawn = null; run(); };
  $("prev").onclick = () => step(-1);
  $("next").onclick = () => step(1);
  $("grid").onchange = () => { state.grid = +$("grid").value; run(); };
  $("draw").onclick = () => setDrawing(!state.drawing);
  setupPointer();
  window.addEventListener("resize", () => view && plot(view));
  await selectPde("burgers_viscous");
}

async function load(name) {
  if (cache[name]) return cache[name];
  status(`Loading ${meta.pdes[name].label}…`);
  const [buf, session] = await Promise.all([
    fetch(`data/${name}.bin`).then((r) => r.arrayBuffer()),
    ort.InferenceSession.create(`models/${name}.onnx`, { executionProviders: ["wasm"] }),
  ]);
  const p = meta.pdes[name], C = p.channels.length, S = meta.samples, N = meta.n_ic;
  const all = new Float64Array(buf);
  const ic = (s) => all.subarray(s * C * N, (s + 1) * C * N);
  const off = S * C * N;
  const truth = (s) => all.subarray(off + s * C * 128, off + (s + 1) * C * 128);
  const x = new Float32Array(C * 128);
  await session.run({ u0: new ort.Tensor("float32", x, [1, C, 128]) });  // warm-up
  return (cache[name] = { ic, truth, session });
}

async function selectPde(name) {
  state.pde = name;
  $("pde").value = name;
  const p = meta.pdes[name];
  $("pde-desc").innerHTML = `${EQUATIONS[name]}<span class="where">on 0 &le; <i>x</i> &lt; ${p.L} (periodic), up to <i>T</i> = ${p.T}</span>`;
  const sel = $("sample");
  sel.length = 0;
  for (let s = 0; s < meta.samples; s++) {
    const fam = p.families && FAMILY[name] ? ` (${FAMILY[name][p.families[s]]})` : "";
    sel.add(new Option(`Test sample ${s + 1}${fam}`, s));
  }
  state.sample = 0;
  $("draw").disabled = p.channels.length > 1;
  $("draw").title = p.channels.length > 1 ? "Drawing is for one-component PDEs" : "";
  try { await load(name); } catch (e) { return fail(`Could not load ${p.label} (${e.message}).`); }
  run();
}

function step(d) {
  state.sample = (state.sample + d + meta.samples) % meta.samples;
  $("sample").value = state.sample;
  state.drawn = null;
  run();
}

// ---------------------------------------------------------------- running

function bench(fn) {         // mean over repeats, at least ~40 ms of work (timer resolution)
  let reps = 0, total = 0, out;
  while (reps < 1 || (total < 40 && reps < 200)) { const r = fn(); out = r.out; total += r.ms; reps++; }
  return { out, ms: total / reps };
}

async function benchAsync(fn) {
  let reps = 0, total = 0, out;
  while (reps < 1 || (total < 40 && reps < 200)) {
    const t0 = performance.now(); out = await fn(); total += performance.now() - t0; reps++;
  }
  return { out, ms: total / reps };
}

function relErr(a, b) {
  let d = 0, r = 0;
  for (let i = 0; i < b.length; i++) { d += (a[i] - b[i]) ** 2; r += b[i] ** 2; }
  return Math.sqrt(d / r);
}

let runId = 0;
async function run() {
  const id = ++runId, name = state.pde, p = meta.pdes[name], C = p.channels.length, N = meta.n_ic;
  const rep = p.representation, n = state.grid;
  const { ic: getIc, truth, session } = cache[name];
  const ic = state.drawn ?? getIc(state.sample);
  status("Running…");
  await new Promise((r) => setTimeout(r, 0));  // let the status paint

  let ref128, refFine = null;
  if (state.drawn) {
    refFine = solve(wasm, name, p, N, ic.slice()).u;
    ref128 = restrict(refFine, C, N, 128, rep);
  } else {
    ref128 = truth(state.sample);
  }
  const u0n = restrict(ic, C, N, n, rep);
  const sol = bench(() => { const r = solve(wasm, name, p, n, u0n.slice()); return { out: r.u, ms: r.ms }; });

  const x128 = Float32Array.from(restrict(ic, C, N, 128, rep));
  const fno = await benchAsync(async () => {
    const res = await session.run({ u0: new ort.Tensor("float32", x128, [1, C, 128]) });
    return res.uT.data;
  });
  if (id !== runId) return;  // a newer run started meanwhile

  const m = Math.min(n, 128);
  const sErr = relErr(restrict(sol.out, C, n, m, rep), restrict(ref128, C, 128, m, rep));
  const fErr = relErr(Float64Array.from(fno.out), ref128);
  $("s-grid").textContent = n;
  $("s-err").textContent = fmtErr(sErr);
  $("f-err").textContent = fmtErr(fErr);
  $("s-time").textContent = fmtTime(sol.ms);
  $("f-time").textContent = fmtTime(fno.ms);
  $("ref-label").textContent = state.drawn ? "reference (solver, 1024 points)" : "reference";
  status(state.drawn ? "Your drawing, smoothed. The network never saw anything like it in training." : "");

  plot({
    name, p, C,
    curves: [
      { key: "ic", u: ic, n: N },
      { key: "ref", u: refFine ?? ref128, n: refFine ? N : 128 },
      { key: "solver", u: sol.out, n },
      { key: "fno", u: Float64Array.from(fno.out), n: 128 },
    ],
  });
}

const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
function fmtErr(e) {
  if (!isFinite(e)) return "blew up";
  if (e >= 1e-4) return `${(100 * e).toPrecision(2)}%`;
  const [m, x] = e.toExponential(1).split("e");
  return `${m} × 10${String(+x).replace(/./g, (c) => SUP[c])}`;
}
function fmtTime(ms) {
  const us = 1000 * ms;
  if (us < 100) return `${us.toPrecision(2)} µs`;
  if (us < 1000) return `${us.toFixed(0)} µs`;
  return ms < 100 ? `${ms.toPrecision(3)} ms` : `${ms.toFixed(0)} ms`;
}

function status(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}
function fail(text) { status(text, true); }

// ---------------------------------------------------------------- plotting

const SVG = "http://www.w3.org/2000/svg";
const PAD = { l: 52, r: 14, t: 24, b: 34 };

function shown(c, C, n) {          // what is drawn: u, or |psi| for two-component NLS
  if (C === 1) return c.u;
  const out = new Float64Array(n);
  for (let j = 0; j < n; j++) out[j] = Math.hypot(c.u[j], c.u[n + j]);
  return out;
}

function xs(n, L, rep) { return Array.from({ length: n }, (_, j) => ((rep === "cell" ? j + 0.5 : j) * L) / n); }

function niceTicks(lo, hi, count) {
  const span = hi - lo, step0 = span / count, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => span / s <= count) ?? 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toPrecision(12));
  return out;
}

function plot(v) {
  view = v;
  const { p, C } = v;
  const el = $("plot"), W = el.clientWidth, H = el.clientHeight;
  for (const c of v.curves) { c.y = shown(c, C, c.n); c.x = xs(c.n, p.L, p.representation); }

  if (!state.drawing || !v.yr) {
    let lo = Infinity, hi = -Infinity;
    for (const c of v.curves.filter((c) => c.key !== "fno")) for (const y of c.y) { lo = Math.min(lo, y); hi = Math.max(hi, y); }
    const span0 = hi - lo || 1;
    for (const y of v.curves[3].y) if (isFinite(y) && y > lo - span0 && y < hi + span0) { lo = Math.min(lo, y); hi = Math.max(hi, y); }
    const pad = 0.08 * (hi - lo || 1);
    v.yr = [lo - pad, hi + pad];
  }
  const [y0, y1] = v.yr;
  const sx = (x) => PAD.l + ((W - PAD.l - PAD.r) * x) / p.L;
  const sy = (y) => PAD.t + ((H - PAD.t - PAD.b) * (y1 - y)) / (y1 - y0);
  v.sx = sx; v.sy = sy; v.W = W; v.H = H;
  v.ix = (px) => ((px - PAD.l) / (W - PAD.l - PAD.r)) * p.L;
  v.iy = (py) => y1 - ((py - PAD.t) / (H - PAD.t - PAD.b)) * (y1 - y0);

  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const add = (tag, attrs, parent = svg) => {
    const e = document.createElementNS(SVG, tag);
    for (const [k, val] of Object.entries(attrs)) e.setAttribute(k, val);
    parent.appendChild(e);
    return e;
  };
  for (const t of niceTicks(y0, y1, 6)) {
    add("line", { x1: PAD.l, x2: W - PAD.r, y1: sy(t), y2: sy(t), stroke: "#ececec" });
    add("text", { x: PAD.l - 8, y: sy(t) + 4, "text-anchor": "end", "font-size": 11, fill: "#5c5c5c" }).textContent = t;
  }
  for (const t of niceTicks(0, p.L, 6)) {
    add("text", { x: sx(t), y: H - PAD.b + 18, "text-anchor": "middle", "font-size": 11, fill: "#5c5c5c" }).textContent = t;
  }
  add("line", { x1: PAD.l, x2: W - PAD.r, y1: H - PAD.b, y2: H - PAD.b, stroke: "#bdbdbd" });
  add("text", { x: W - PAD.r, y: H - 4, "text-anchor": "end", "font-size": 11, fill: "#5c5c5c" }).textContent = "x";
  add("text", { x: PAD.l - 8, y: 12, "text-anchor": "end", "font-size": 11, fill: "#5c5c5c" }).textContent = C > 1 ? "|ψ|" : "u";

  const clip = add("clipPath", { id: "clip" });
  add("rect", { x: PAD.l, y: PAD.t, width: W - PAD.l - PAD.r, height: H - PAD.t - PAD.b }, clip);
  const g = add("g", { "clip-path": "url(#clip)" });
  const style = {
    ic: { stroke: COLORS.ic, "stroke-width": 1.5, "stroke-dasharray": "2 3" },
    ref: { stroke: COLORS.ref, "stroke-width": 6, "stroke-linejoin": "round" },
    solver: { stroke: COLORS.solver, "stroke-width": 1.5 },
    fno: { stroke: COLORS.fno, "stroke-width": 2 },
  };
  for (const c of v.curves) {
    const pts = Array.from(c.y, (y, j) => `${sx(c.x[j]).toFixed(1)},${sy(isFinite(y) ? y : y0).toFixed(1)}`).join(" ");
    add("polyline", { points: pts, fill: "none", ...style[c.key] }, g);
  }
  v.cross = add("line", { y1: PAD.t, y2: H - PAD.b, stroke: "#9a9a9a", "stroke-width": 1, visibility: "hidden" });
  el.replaceChildren(svg);
}

// ---------------------------------------------------------------- hover and drawing

const LABEL = { ic: "start", ref: "reference", solver: "solver", fno: "network" };

function setupPointer() {
  const el = $("plot"), tip = $("tip");
  let stroke = null;
  el.addEventListener("pointermove", (e) => {
    if (!view) return;
    const r = el.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    const x = view.ix(px);
    if (state.drawing && stroke) { addStroke(stroke, x, view.iy(py)); return; }
    if (x < 0 || x > view.p.L) { hideTip(); return; }
    view.cross.setAttribute("x1", px); view.cross.setAttribute("x2", px); view.cross.setAttribute("visibility", "visible");
    const rows = view.curves.map((c) => {
      const j = Math.min(c.n - 1, Math.max(0, Math.round((x / view.p.L) * c.n - (view.p.representation === "cell" ? 0.5 : 0))));
      return `<div class="row"><span class="sw" style="background:${COLORS[c.key]}"></span>${LABEL[c.key]} ${c.y[j].toPrecision(4)}</div>`;
    });
    tip.innerHTML = `<div>x = ${x.toPrecision(3)}</div>${rows.join("")}`;
    tip.hidden = false;
    tip.style.left = `${Math.min(e.clientX + 14, window.innerWidth - 150)}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  const hideTip = () => { tip.hidden = true; view?.cross?.setAttribute("visibility", "hidden"); };
  el.addEventListener("pointerleave", hideTip);
  el.addEventListener("pointerdown", (e) => {
    if (!state.drawing || !view) return;
    el.setPointerCapture(e.pointerId);
    stroke = { vals: new Float64Array(meta.n_ic).fill(NaN), last: null };
    const r = el.getBoundingClientRect();
    addStroke(stroke, view.ix(e.clientX - r.left), view.iy(e.clientY - r.top));
  });
  el.addEventListener("pointerup", () => {
    if (!stroke) return;
    const u = finishStroke(stroke.vals);
    stroke = null;
    if (u) { state.drawn = u; run(); }
  });
}

function addStroke(st, x, y) {
  const N = meta.n_ic, L = view.p.L;
  const j = Math.round(((x / L) * N - (view.p.representation === "cell" ? 0.5 : 0)));
  if (j < 0 || j >= N) return;
  if (st.last) {                             // fill between successive pointer samples
    const [j0, y0] = st.last, d = j - j0;
    for (let q = 1; q < Math.abs(d); q++) st.vals[j0 + Math.sign(d) * q] = y0 + ((y - y0) * q) / Math.abs(d);
  }
  st.vals[j] = y;
  st.last = [j, y];
  // live preview of the stroke
  const svg = $("plot").querySelector("svg");
  let pl = svg.querySelector("#stroke");
  if (!pl) { pl = document.createElementNS(SVG, "polyline"); pl.id = "stroke"; pl.setAttribute("fill", "none");
    pl.setAttribute("stroke", COLORS.solver); pl.setAttribute("stroke-width", 2); svg.appendChild(pl); }
  const pts = [];
  st.vals.forEach((v, q) => { if (isFinite(v)) pts.push(`${view.sx(((q + 0.5) * L) / N).toFixed(1)},${view.sy(v).toFixed(1)}`); });
  pl.setAttribute("points", pts.join(" "));
}

// Periodic linear interpolation over the gaps, then keep only the low Fourier modes.
function finishStroke(vals) {
  const N = vals.length, set = [];
  vals.forEach((v, j) => isFinite(v) && set.push(j));
  if (set.length < N / 8) { status("Draw across most of the domain (at least an eighth of it)."); return null; }
  const u = Float64Array.from(vals);
  for (let a = 0; a < set.length; a++) {
    const j0 = set[a], j1 = set[(a + 1) % set.length], gap = (j1 - j0 + N) % N;
    for (let q = 1; q < gap; q++) u[(j0 + q) % N] = vals[j0] + ((vals[j1] - vals[j0]) * q) / gap;
  }
  const out = new Float64Array(N);
  for (let k = 0; k <= DRAW_MODES; k++) {
    let re = 0, im = 0;
    for (let j = 0; j < N; j++) { const t = (2 * Math.PI * k * j) / N; re += u[j] * Math.cos(t); im -= u[j] * Math.sin(t); }
    const w = (k === 0 ? 1 : 2) / N;
    for (let j = 0; j < N; j++) { const t = (2 * Math.PI * k * j) / N; out[j] += w * (re * Math.cos(t) - im * Math.sin(t)); }
  }
  return out;
}

function setDrawing(on) {
  state.drawing = on;
  $("draw").setAttribute("aria-pressed", on);
  $("draw").textContent = on ? "Drawing: on" : "Draw your own";
  $("draw-hint").hidden = !on;
  $("plot").classList.toggle("drawing", on);
}

init();
