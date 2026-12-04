import { initGPU, makeBench, lookAt, perspective, mul } from "./lib/gpu.js?v=1.9.15";
import { makeTables, wignerClenshaw, qfunc } from "./lib/wigner.js?v=1.9.15";
import { coherent, cat, fock, squeezed, kerr, density, moments } from "./lib/physics.js?v=1.9.15";
import { strings, detectLang } from "./lib/i18n.js?v=1.9.15";
import { HashState, DEFAULTS } from "./lib/hashstate.js?v=1.9.15";
import { download, wignerCSV, wignerJSON, canvasToPNG, contourSVG, drawCaption } from "./lib/export.js?v=1.9.15";

// Fock levels. 40 covers coherent, cat and Fock states; squeezing needs more:
// at r = 2 the mean photon number is 13.15, but it saturates at 10.15 with 40
// levels and 12.54 with 80, and max|W - W(N=240)| is 0.093 at 40 and 0.036 at
// 80. At 120 levels the mean is 13.03 and the Wigner difference is 0.014, so
// that is what squeezing gets. It is a per-state choice, and the bench, the
// tables and the CPU worker all follow it.
const N_DEFAULT = 40;
const N_SQUEEZED = 120;
const LIM = 5.5;
const TAU = 2 * Math.PI;
const REV = new URL(import.meta.url).searchParams.get("v") || "dev";

const hashState = new HashState();

const state = {
  kind: "coherent",
  alpha: 2.5,
  n: 1,
  r: 1.0,
  theta: 0,
  t: 0,
  view: "3d",
  mode: "gpu",
  grid: 384,
  playing: true,
  rate: 10,        // degrees per second of the pattern turning in phase space
  loop: true,
  lightDeg: 46,
  lightAuto: false,
  gridOn: false,
  caption: true,
  peaks: true,
  theme: "dark",
  opacity: 1,
  checkerCells: 7,
  iso: 0,
  isoOn: false,
  yaw: -55,
  pitch: 32,
  dist: 2.3,
  lang: "en",
  tab: "wigner",
};

const levels = () => (state.kind === "squeezed" ? N_SQUEEZED : N_DEFAULT);

const el = (id) => document.getElementById(id);
const t = (key) => strings[state.lang][key] ?? key;
const isQ = () => state.tab === "q";
const field = () => (isQ() ? "Q" : "W");
const Q_SCALE = 0.16;
let qNorm = Q_SCALE;
let qNormDirty = true;
const qScale = () => Math.max(qNorm, 0.02);
const zScale = () => (isQ() ? Math.min(8, Math.max(1.5, 0.55 / qScale())) : 1.75);

// Coarse Q maximum for the display scale. It runs only when the state
// parameters change, not every frame: a smooth per-frame chase made the
// surface visibly grow/shrink after a slider move.
function estimateQMax(psi, N, grid = 48) {
  const xs = new Float64Array(grid);
  const step = (2 * LIM) / (grid - 1);
  for (let i = 0; i < grid; i++) xs[i] = -LIM + i * step;
  const q = qfunc(psi.re, psi.im, N, xs, xs);
  let mx = 0;
  for (let i = 0; i < q.length; i++) if (q[i] > mx) mx = q[i];
  return mx * 1.02;
}

let gpu = null;
let bench = null;
let canvas = null;
let ctx2d = null;
let tables = makeTables(levels());
let xs = null, ys = null;
let dx = 0, dy = 0;

let camera = { yaw: -55, pitch: 32, dist: 2.3 };

function syncCameraState() {
  state.yaw = camera.yaw;
  state.pitch = camera.pitch;
  state.dist = camera.dist;
}
let lastGpuGrid = 256;
let dragging = null;

let __frames = 0;
let lastFrame = 0;
let frameMs = 16;
let stateMs = 0;
let gpuMs = 0;
let lastProbe = 0;
let probeBusy = false;

let live = { min: 0, max: 0, integral: 1, negativity: 0 };
let reduceBusy = false;
let lastReduce = 0;
let lastStats = { mean: 0, variance: 0, norm: 1 };

let imported = null;

let peaks = [];
let surfaceW = null;
let peakKey = "";
let peakBusy = false;
let peakScreen = [];

let cpuWorker = null;
let cpuBusy = false;
let cpuResult = null;
let cpuSeq = 0;

// ---------------------------------------------------------------- language

function applyTheme(theme) {
  state.theme = theme;
  localStorage.setItem("theme", theme);
  document.body.classList.toggle("light", theme === "light");
  const button = el("themeToggle");
  if (button) {
    button.innerHTML = theme === "light" ? "&#9728;" : "&#9789;";
    button.setAttribute("aria-label", theme === "light" ? "dark theme" : "light theme");
  }
  if (bench) bench.setTheme(theme === "light");
}

function syncTabUi() {
  const q = isQ();
  const labels = document.querySelectorAll(".legend .legendLabel");
  if (labels[0]) labels[0].textContent = t(q ? "legendQLow" : "legendNeg");
  if (labels[1]) labels[1].textContent = t(q ? "legendQHigh" : "legendPos");
  const hint = document.querySelector('[data-i18n="resultsHint"]');
  if (hint) hint.textContent = t(q ? "resultsHintQ" : "resultsHint");
  for (const b of document.querySelectorAll("#tabs button")) {
    b.classList.toggle("on", b.dataset.tab === state.tab);
  }
}

function renderSubtitle() {
  const node = el("subtitle");
  if (!node) return;
  node.innerHTML = `<a href="https://github.com/mikech76/qutip-wigner" target="_blank" rel="noopener">${t("subtitlePrefix")}</a>${t("subtitleRest")}`;
}

function applyLang(lang) {
  state.lang = lang;
  localStorage.setItem("lang", lang);
  document.documentElement.lang = lang;
  for (const node of document.querySelectorAll("[data-i18n]")) {
    node.textContent = t(node.dataset.i18n);
  }
  for (const node of document.querySelectorAll("[data-i18n-title]")) {
    node.title = t(node.dataset.i18nTitle);
  }
  syncTabUi();
  renderSubtitle();
  const toggle = el("langToggle");
  if (toggle) {
    toggle.textContent = lang.toUpperCase();
    toggle.setAttribute("aria-label", lang === "ru" ? "switch to English" : "переключить на русский");
  }
  updatePlayButton();
  renderStats();
  renderProfiler();
  updateBadge();
}

// ------------------------------------------------------------------ state

function buildState() {
  const N = levels();
  const base = state.kind === "cat" ? cat(N, state.alpha)
    : state.kind === "fock" ? fock(N, state.n)
    : state.kind === "squeezed" ? squeezed(N, state.r, state.theta)
    : coherent(N, state.alpha);
  return kerr(base, state.t);
}

function makeGrid(grid) {
  xs = new Float64Array(grid);
  ys = new Float64Array(grid);
  dx = (2 * LIM) / (grid - 1);
  for (let i = 0; i < grid; i++) {
    xs[i] = -LIM + i * dx;
    ys[i] = -LIM + i * dx;
  }
  dy = dx;
}

// ------------------------------------------------------------------- gpu

async function setupCanvas() {
  const host = el("canvasHost");
  host.innerHTML = "";
  canvas = document.createElement("canvas");
  host.appendChild(canvas);

  gpu = await initGPU();
  if (!gpu) {
    ctx2d = canvas.getContext("2d");
    state.mode = "cpu";
    state.view = "2d";
    setSeg(el("modeSeg"), "mode", "cpu");
    setSeg(el("viewSeg"), "view", "2d");
    el("badge").textContent = t("noWebgpu");
    return;
  }
  buildBench();
}

// the surface mesh can be finer than the physics grid: the vertex shader
// samples the W buffer with a cubic, so 128x128 data still draws smoothly
function meshFor(grid) {
  const cap = window.matchMedia("(max-width: 900px)").matches ? 256 : 512;
  return Math.min(cap, Math.max(2 * grid, 256));
}

function buildBench() {
  makeGrid(state.grid);
  bench = makeBench(gpu, canvas, { nx: state.grid, ny: state.grid, M: levels(), mesh: meshFor(state.grid) });
  bench.setTables(tables);
  bench.setGrid(-LIM, dx, -LIM, dy);
  bench.setTheme(state.theme === "light");
  resizeCanvas();
}

function resizeCanvas() {
  if (!canvas) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  // recScale is only non-1 while recording: the canvas is drawn bigger than
  // the window so the video is not stuck at the CSS size
  const dpr = Math.min(window.devicePixelRatio || 1, 2) * recScale;
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (bench) bench.resize(w, h);
  else if (ctx2d) { canvas.width = w; canvas.height = h; }
}

// --------------------------------------------------------------- cpu worker

function ensureWorker() {
  if (cpuWorker) return cpuWorker;
  cpuWorker = new Worker(new URL(`./lib/wigner_worker.js?v=${REV}`, import.meta.url), { type: "module" });
  cpuWorker.onmessage = (event) => {
    const data = event.data;
    cpuBusy = false;
    if (data.id !== cpuSeq) return;
    cpuResult = data;
  };
  cpuWorker.onerror = () => { cpuBusy = false; };
  return cpuWorker;
}

function requestCPU() {
  if (cpuBusy) return;
  cpuBusy = true;
  cpuSeq += 1;
  ensureWorker().postMessage({
    id: cpuSeq,
    kind: state.kind,
    alpha: state.alpha,
    n: state.n,
    r: state.r,
    theta: state.theta,
    t: state.t,
    N: levels(),
    grid: state.grid,
    lim: LIM,
    mode: isQ() ? "q" : "wigner",
  });
}

// --------------------------------------------------------------- rendering

function cameraEye() {
  const az = (camera.yaw * Math.PI) / 180;
  const elv = (camera.pitch * Math.PI) / 180;
  return [
    camera.dist * Math.cos(elv) * Math.cos(az),
    camera.dist * Math.cos(elv) * Math.sin(az),
    camera.dist * Math.sin(elv),
  ];
}

function aimCamera() {
  const lightAz = (state.lightDeg * Math.PI) / 180;
  if (state.view === "3d") {
    bench.setCamera({ eye: cameraEye(), target: [0, 0, 0], fov: 0.85, zScale: zScale(), extent: 1, lightAz, gridOn: state.gridOn, opacity: state.opacity, checkerAngle: 0, checkerCells: state.checkerCells, iso: state.iso, isoOn: state.isoOn ? 1 : 0, qMode: isQ() ? 1 : 0, qScale: qScale() });
  } else {
    bench.setCamera({ eye: [0, 0, 3], target: [0, 0, 0], fov: 0.85, zScale: zScale(), extent: 1, lightAz, gridOn: state.gridOn, opacity: 1, qMode: isQ() ? 1 : 0, qScale: qScale() });
  }
}

function num(v, dflt) {
  const n = Number(v);
  return Number.isFinite(n) ? n : dflt;
}

function finishW(W, nx, ny, grid, warning) {
  if (nx !== ny) return null;
  const x0 = num(grid.x0, -LIM);
  const dx = num(grid.dx, (2 * LIM) / (nx - 1));
  const y0 = num(grid.y0, -LIM);
  const dy = num(grid.dy, (2 * LIM) / (ny - 1));
  let mn = Infinity, mx = -Infinity, sum = 0, abs = 0;
  for (let i = 0; i < W.length; i++) {
    const v = W[i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
    sum += v;
    abs += Math.abs(v);
  }
  return { W, nx, ny, x0, dx, y0, dy, min: mn, max: mx, integral: sum * dx * dy, negativity: (abs * dx * dy - sum * dx * dy) / 2, warning };
}

function matrixToW(rows) {
  const ny = rows.length;
  const nx = rows[0].length;
  const W = new Float32Array(nx * ny);
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) W[iy * nx + ix] = num(rows[iy][ix], 0);
  }
  return { W, nx, ny };
}

function gridVec(nx, grid) {
  const xs = new Float64Array(nx);
  const x0 = num(grid.x0, -LIM);
  const dx = num(grid.dx, (2 * LIM) / (nx - 1));
  for (let i = 0; i < nx; i++) xs[i] = x0 + i * dx;
  return xs;
}

function fromRho(reRows, imRows, grid) {
  const N = reRows.length;
  const re = new Float64Array(N * N);
  const im = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      re[i * N + j] = num(reRows[i][j], 0);
      im[i * N + j] = num(imRows[i][j], 0);
    }
  }
  let hermi = 0;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      hermi = Math.max(hermi, Math.abs(re[i * N + j] - re[j * N + i]), Math.abs(im[i * N + j] + im[j * N + i]));
    }
  }
  const nx = grid && grid.nx ? grid.nx : state.grid;
  const xs = gridVec(nx, grid || {});
  const ys = gridVec(nx, grid || {});
  const W = wignerClenshaw(re, im, N, xs, ys, makeTables(N));
  return finishW(Float32Array.from(W), nx, nx, { ...(grid || {}), nx }, hermi > 1e-8 ? "rho is not Hermitian" : null);
}

function fromAmps(reArr, imArr, grid) {
  const N = reArr.length;
  const re = new Float64Array(N * N);
  const im = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const a = num(reArr[i], 0), b = num(imArr[i], 0);
      const c = num(reArr[j], 0), d = num(imArr[j], 0);
      re[i * N + j] = a * c + b * d;
      im[i * N + j] = b * c - a * d;
    }
  }
  const nx = grid && grid.nx ? grid.nx : state.grid;
  const xs = gridVec(nx, grid || {});
  const ys = gridVec(nx, grid || {});
  const W = wignerClenshaw(re, im, N, xs, ys, makeTables(N));
  return finishW(Float32Array.from(W), nx, nx, { ...(grid || {}), nx }, null);
}

function fromJSON(j) {
  if (Array.isArray(j)) {
    const m = matrixToW(j);
    return finishW(m.W, m.nx, m.ny, {}, null);
  }
  if (Array.isArray(j.wigner)) {
    const m = matrixToW(j.wigner);
    return finishW(m.W, m.nx, m.ny, j.grid || {}, null);
  }
  if (Array.isArray(j.W)) {
    const m = matrixToW(j.W);
    return finishW(m.W, m.nx, m.ny, j.grid || j, null);
  }
  if (Array.isArray(j.rho_re) && Array.isArray(j.rho_im)) return fromRho(j.rho_re, j.rho_im, j.grid || {});
  if (Array.isArray(j.amplitudes_re) && Array.isArray(j.amplitudes_im)) return fromAmps(j.amplitudes_re, j.amplitudes_im, j.grid || {});
  return null;
}

function fromCSV(text) {
  const clean = text.split(String.fromCharCode(13)).join("");
  const lines = clean.split(String.fromCharCode(10)).filter((l) => l.trim() && !l.trim().startsWith("#"));
  if (lines.length < 3) return null;
  const cols = lines[0].split(",").length;
  const rows = [];
  for (const line of lines.slice(1)) {
    const cells = line.split(",");
    if (cells.length !== cols) continue;
    rows.push(cells.slice(1).map((c) => num(c, 0)));
  }
  if (!rows.length) return null;
  const m = matrixToW(rows);
  return finishW(m.W, m.nx, m.ny, {}, null);
}

async function handleImport(file) {
  let obj = null;
  try {
    const text = await file.text();
    try {
      obj = fromJSON(JSON.parse(text));
    } catch {
      obj = fromCSV(text);
    }
    if (obj) setImported(obj, file.name);
    else alert(t("importHint"));
  } catch (err) {
    alert(String(err));
  }
}

function setImported(obj, name) {
  if (isQ()) { state.tab = "wigner"; syncTabUi(); }
  imported = { ...obj, name };
  const sel = el("grid");
  if (![...sel.options].some((o) => Number(o.value) === imported.nx)) {
    const opt = document.createElement("option");
    opt.value = String(imported.nx);
    opt.textContent = `${imported.nx} × ${imported.nx}`;
    sel.appendChild(opt);
  }
  state.grid = imported.nx;
  sel.value = String(imported.nx);
  lastGpuGrid = imported.nx;
  rebuild();
  const note = el("importNote");
  note.hidden = false;
  note.innerHTML = `<b>${imported.name}</b> · ${imported.nx}² · <a href="#" id="importReset">${state.lang === "ru" ? "сбросить" : "reset"}</a>${imported.warning ? ` · ${imported.warning}` : ""}`;
  el("importReset").onclick = (e) => { e.preventDefault(); clearImported(); };
  peakKey = "";
}

function clearImported() {
  imported = null;
  const note = el("importNote");
  note.hidden = true;
  note.textContent = "";
}

function renderImported() {
  const t0 = performance.now();
  live = { min: imported.min, max: imported.max, integral: imported.integral, negativity: imported.negativity };
  lastStats = { mean: NaN, variance: NaN, norm: NaN };
  if (bench) {
    bench.uploadW(imported.W);
    aimCamera();
    bench.frame(state.view, { compute: false });
  } else {
    drawFlat2D(imported.W, imported.nx, imported.ny);
  }
  stateMs = performance.now() - t0;
  renderStats();
  renderProfiler();
  renderCaption();
  renderPeaks();
  composeRecording(performance.now());
}

function render(now) {
  if (imported) { renderImported(); return; }
  const psi = buildState();
  lastStats = moments(psi);
  const mode = isQ() ? "q" : "wigner";
  if (isQ() && qNormDirty) {
    qNorm = Math.max(estimateQMax(psi, levels()), 0.02);
    qNormDirty = false;
  }

  const t0 = performance.now();

  if (state.mode === "gpu" && bench) {
    if (mode === "q") {
      bench.setState(Float32Array.from(psi.re), Float32Array.from(psi.im));
    } else {
      const rho = density(psi);
      bench.setState(Float32Array.from(rho.re), Float32Array.from(rho.im));
    }
    aimCamera();
    bench.frame(state.view, { mode });
    if (!probeBusy && now - lastProbe > 1200) {
      probeBusy = true;
      lastProbe = now;
      const p0 = performance.now();
      gpu.device.queue.onSubmittedWorkDone().then(() => { gpuMs = performance.now() - p0; probeBusy = false; });
    }
    if (!reduceBusy && now - lastReduce > 350) {
      reduceBusy = true;
      lastReduce = now;
      bench.reduce().then((r) => {
        live = {
          min: r.min,
          max: r.max,
          integral: r.sum * dx * dy,
          negativity: (r.abs * dx * dy - r.sum * dx * dy) / 2,
        };
        reduceBusy = false;
      }).catch(() => { reduceBusy = false; });
    }
  } else {
    requestCPU();
    if (cpuResult && cpuResult.grid === state.grid && cpuResult.mode === mode) {
      live = {
        min: cpuResult.min,
        max: cpuResult.max,
        integral: cpuResult.sum * dx * dy,
        negativity: (cpuResult.abs * dx * dy - cpuResult.sum * dx * dy) / 2,
      };
      const W = new Float32Array(cpuResult.W);
      if (bench) {
        bench.uploadW(W);
        aimCamera();
        bench.frame(state.view, { compute: false });
      } else {
        drawFlat2D(W, state.grid, state.grid, isQ());
      }
      stateMs = cpuResult.ms;
    } else if (bench) {
      aimCamera();
      bench.frame(state.view, { compute: false });
    }
  }

  if (state.mode !== "cpu" || !cpuResult) stateMs = performance.now() - t0;

  renderStats();
  renderFockChart(psi);
  renderProfiler();
  renderCaption();
  renderPeaks();
  ensureSurface();
  composeRecording(now);
}

const COLORS = { pos: [255, 148, 41], neg: [46, 140, 255], zero: [15, 18, 26] };
function colorFor(w, q = false, scale = Q_SCALE) {
  if (q) {
    const t = Math.max(0, Math.min(1, w / scale));
    const a = Math.pow(t, 0.72);
    return [15 + Math.round(240 * a), 18 + Math.round(202 * a), 26 + Math.round(76 * a)];
  }
  const v = Math.max(-1, Math.min(1, w / 0.32));
  const a = Math.pow(Math.abs(v), 0.85);
  const c = v >= 0 ? COLORS.pos : COLORS.neg;
  return COLORS.zero.map((z, i) => Math.round(z + (c[i] - z) * a));
}

let off = null;
function drawFlat2D(W, nx, ny, q = false) {
  const scale = q ? qScale() : 0.32;
  if (!off) off = document.createElement("canvas");
  off.width = nx; off.height = ny;
  const octx = off.getContext("2d");
  const img = octx.createImageData(nx, ny);
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const [r, g, b] = colorFor(W[iy * nx + ix], q, scale);
      const o = (iy * nx + ix) * 4;
      img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  const cw = canvas.width, ch = canvas.height;
  ctx2d.fillStyle = "#0b0e14";
  ctx2d.fillRect(0, 0, cw, ch);
  const side = Math.min(cw, ch);
  ctx2d.imageSmoothingEnabled = true;
  ctx2d.drawImage(off, (cw - side) / 2, (ch - side) / 2, side, side);
}

// ------------------------------------------------------------------ panel

// Topographic prominence: a bump on the flank of a taller one merges with it
// when the level drops, so only the top of each massif survives. Two peaks
// separated by a deep dip stay separate even if one is much lower.
function prominent(W, G, sign) {
  const N = G * G;
  const order = new Array(N);
  for (let i = 0; i < N; i++) order[i] = i;
  order.sort((a, b) => sign * W[b] - sign * W[a]);

  const parent = new Int32Array(N).fill(-1);
  const peakIdx = new Int32Array(N);
  const peakVal = new Float64Array(N);
  const prom = new Float64Array(N);
  const find = (a) => {
    while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; }
    return a;
  };

  let last = 0;
  for (const idx of order) {
    parent[idx] = idx;
    peakIdx[idx] = idx;
    peakVal[idx] = sign * W[idx];
    last = sign * W[idx];
    const x = idx % G, y = (idx / G) | 0;
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= G || ny >= G) continue;
      const j = ny * G + nx;
      if (parent[j] === -1) continue;
      const a = find(idx), b = find(j);
      if (a === b) continue;
      const hi = peakVal[a] >= peakVal[b] ? a : b;
      const lo = hi === a ? b : a;
      prom[peakIdx[lo]] = peakVal[lo] - sign * W[idx];
      parent[lo] = hi;
      if (peakVal[lo] > peakVal[hi]) { peakVal[hi] = peakVal[lo]; peakIdx[hi] = peakIdx[lo]; }
    }
  }
  let maxV = -Infinity, maxI = 0;
  for (let i = 0; i < N; i++) { const v = sign * W[i]; if (v > maxV) { maxV = v; maxI = i; } }
  prom[maxI] = maxV - last;

  const out = [];
  for (let i = 0; i < N; i++) {
    if (prom[i] <= 0) continue;
    const x = i % G, y = (i / G) | 0;
    if (x < 1 || y < 1 || x >= G - 1 || y >= G - 1) continue;
    const v = sign * W[i];
    let isMax = true;
    for (let dy = -1; dy <= 1 && isMax; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        if (sign * W[(y + dy) * G + x + dx] > v) { isMax = false; break; }
      }
    }
    if (isMax) out.push({ ix: x, iy: y, v: W[i], prom: prom[i] });
  }
  return out;
}

function findPeaks(W, G, q = false) {
  let maxAbs = 0;
  for (let i = 0; i < W.length; i++) maxAbs = Math.max(maxAbs, Math.abs(W[i]));
  const threshold = maxAbs * 0.08;

  const all = (q ? [...prominent(W, G, 1)] : [...prominent(W, G, 1), ...prominent(W, G, -1)])
    .filter((c) => c.prom > threshold)
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v));

  const kept = [];
  for (const c of all) {
    const x = ((c.ix / (G - 1)) - 0.5) * 2;
    const y = ((c.iy / (G - 1)) - 0.5) * 2;
    if (kept.every((q) => Math.hypot(q.x - x, q.y - y) > 0.08)) kept.push({ x, y, v: c.v });
    if (kept.length >= 14) break;
  }
  return kept;
}

// One readback per still frame gives both the extrema and the height the
// cursor is over. While the state moves there is nothing stable to show.
async function ensureSurface() {
  if (state.playing || dragging || state.view !== "3d" || !bench) {
    if (peaks.length) peaks = [];
    if (surfaceW) surfaceW = null;
    peakKey = "";
    return;
  }
  const key = `${state.peaks}|${state.kind}|${state.alpha}|${state.n}|${state.r}|${state.theta}|${state.t.toFixed(4)}|${state.grid}`;
  if (key === peakKey || peakBusy) return;
  peakBusy = true;
  try {
    const W = state.mode === "cpu" && cpuResult ? new Float32Array(cpuResult.W) : await bench.readback();
    surfaceW = W;
    peaks = state.peaks ? findPeaks(W, state.grid, isQ()) : [];
    peakKey = key;
  } catch {
    /* a readback can race with the reduction; try again next frame */
  } finally {
    peakBusy = false;
  }
}

const vnorm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const vcross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function heightAt(x, y) {
  if (!surfaceW) return null;
  if (x < -1 || x > 1 || y < -1 || y > 1) return null;
  const f = ((x + 1) / 2) * (state.grid - 1);
  const g = ((y + 1) / 2) * (state.grid - 1);
  const x0 = Math.floor(f), y0 = Math.floor(g);
  const x1 = Math.min(x0 + 1, state.grid - 1), y1 = Math.min(y0 + 1, state.grid - 1);
  const tx = f - x0, ty = g - y0;
  const a = surfaceW[y0 * state.grid + x0], b = surfaceW[y0 * state.grid + x1];
  const c = surfaceW[y1 * state.grid + x0], d = surfaceW[y1 * state.grid + x1];
  const w = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
  return { h: w * zScale(), w };
}

// Where on the surface is the cursor? March the ray, then bisect the crossing
// so the level does not jump from one sample to the next on a steep face.
function pickSurface(clientX, clientY) {
  if (!surfaceW) return null;
  const rect = canvas.getBoundingClientRect();
  const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
  const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
  const eye = cameraEye();
  const fwd = vnorm([-eye[0], -eye[1], -eye[2]]);
  const right = vnorm(vcross(fwd, [0, 0, 1]));
  const up = vcross(right, fwd);
  const th = Math.tan(0.85 / 2);
  const aspect = rect.width / Math.max(1, rect.height);
  const dir = vnorm([
    fwd[0] + right[0] * ndcX * th * aspect + up[0] * ndcY * th,
    fwd[1] + right[1] * ndcX * th * aspect + up[1] * ndcY * th,
    fwd[2] + right[2] * ndcX * th * aspect + up[2] * ndcY * th,
  ]);

  const at = (t) => {
    const x = eye[0] + dir[0] * t;
    const y = eye[1] + dir[1] * t;
    const z = eye[2] + dir[2] * t;
    const s = heightAt(x, y);
    return { x, y, z, h: s ? s.h : null, w: s ? s.w : 0 };
  };
  const diff = (t) => {
    const p = at(t);
    return p.h === null ? null : p.z - p.h;
  };

  const steps = 900;
  let prevT = null;
  let prevD = null;
  for (let i = 0; i <= steps; i++) {
    const t = 0.1 + (i / steps) * 12;
    const d = diff(t);
    if (d === null) { prevT = null; prevD = null; continue; }
    if (prevD !== null && Math.sign(d) !== Math.sign(prevD)) {
      let a = prevT, b = t, fa = prevD;
      for (let k = 0; k < 26; k++) {
        const m = (a + b) / 2;
        const fm = diff(m);
        if (fm === null) break;
        if (Math.sign(fm) === Math.sign(fa)) { a = m; fa = fm; } else { b = m; }
      }
      const hit = at((a + b) / 2);
      return { x: hit.x, y: hit.y, w: hit.w };
    }
    prevT = t;
    prevD = d;
  }
  return null;
}

function peakCopy(p) {
  return `${field()} = ${p.v.toFixed(4)} at x = ${(p.x * 5.5).toFixed(3)}, p = ${(p.y * 5.5).toFixed(3)}, chi*t = ${state.t.toFixed(4)} (${(state.t / Math.PI).toFixed(3)} pi), ${state.kind} ${paramText()}, grid ${state.grid}, N ${levels()}`;
}

let toastTimer = null;
function toast(text) {
  const node = el("toast");
  node.textContent = text;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 1400);
}

// March from the eye to the point; if the surface is above the ray anywhere in
// between, the peak is behind a hump and its marker would float in the air.
function peakVisible(p) {
  if (!surfaceW) return true;
  const eye = cameraEye();
  const z = p.v * zScale();
  const steps = 64;
  let prev = null;
  for (let i = 1; i <= steps; i++) {
    const f = i / steps;
    const x = eye[0] + (p.x - eye[0]) * f;
    const y = eye[1] + (p.y - eye[1]) * f;
    const zr = eye[2] + (z - eye[2]) * f;
    if (x <= -1 || x >= 1 || y <= -1 || y >= 1) { prev = null; continue; }
    const gx = Math.round((x / 2 + 0.5) * (state.grid - 1));
    const gy = Math.round((y / 2 + 0.5) * (state.grid - 1));
    const h = surfaceW[gy * state.grid + gx] * zScale();
    const diff = zr - h;
    // the sheet crosses the ray before the point: it is behind a hump
    if (prev !== null && Math.sign(diff) !== Math.sign(prev) && i < steps - 1) return false;
    prev = diff;
  }
  return true;
}

let peaksKey = "";

function projectPeak(p) {
  const rect = canvas.getBoundingClientRect();
  const vp = mul(perspective(0.85, rect.width / Math.max(1, rect.height), 0.05, 60), lookAt(cameraEye(), [0, 0, 0], [0, 0, 1]));
  const z = p.v * zScale();
  const cx = vp[0] * p.x + vp[4] * p.y + vp[8] * z + vp[12];
  const cy = vp[1] * p.x + vp[5] * p.y + vp[9] * z + vp[13];
  const cw = vp[3] * p.x + vp[7] * p.y + vp[11] * z + vp[15];
  if (cw <= 0.001) return null;
  const sx = (cx / cw * 0.5 + 0.5) * rect.width;
  const sy = (1 - (cy / cw * 0.5 + 0.5)) * rect.height;
  if (sx < 0 || sy < 0 || sx > rect.width || sy > rect.height) return null;
  return { sx, sy };
}

function renderPeaks() {
  const host = el("peaks");
  if (!state.peaks || state.view !== "3d" || !peaks.length || state.playing || dragging) {
    if (host.childElementCount) { host.innerHTML = ""; peaksKey = ""; }
    peakScreen = [];
    return;
  }
  const rect = canvas.getBoundingClientRect();
  const key = `${peaks.length}|${peaks[0].v.toFixed(4)}|${camera.yaw.toFixed(2)}|${camera.pitch.toFixed(2)}|${camera.dist.toFixed(2)}|${rect.width}|${rect.height}}`;
  if (key !== peaksKey) {
    peaksKey = key;
    const parts = [];
    peakScreen = [];
    peaks.forEach((p, i) => {
      const at = projectPeak(p);
      if (!at) return;
      if (!peakVisible(p)) return;
      peakScreen.push({ i, x: at.sx, y: at.sy });
      const cls = p.v < 0 ? "peak neg" : "peak";
      const copy = peakCopy(p);
      parts.push(`<div class="${cls}" data-i="${i}" style="left:${at.sx.toFixed(1)}px;top:${at.sy.toFixed(1)}px" data-copy="${copy}"><i class="dot"></i><span>${field()} = ${p.v.toFixed(3)}</span></div>`);
    });
    host.innerHTML = parts.join("");
  }
}

// nearest marker within ~4 dot diameters, so aiming is not pixel hunting.
// Projects on demand: a click also lands while the drag has hidden the markers.
function hitPeak(clientX, clientY) {
  // clicking the label counts too, it is easier to hit than the dot
  for (const node of el("peaks").querySelectorAll(".peak")) {
    const span = node.querySelector("span");
    if (!span) continue;
    const r = span.getBoundingClientRect();
    if (clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom) {
      return Number(node.dataset.i);
    }
  }
  const rect = canvas.getBoundingClientRect();
  const x = clientX - rect.left;
  const y = clientY - rect.top;
  let best = -1;
  let bestD = 52;
  peaks.forEach((p, i) => {
    const at = projectPeak(p);
    if (!at) return;
    const d = Math.hypot(at.sx - x, at.sy - y);
    if (d < bestD) { bestD = d; best = i; }
  });
  return best;
}

function stageLabel() {
  if (state.kind !== "coherent") return "";
  const p = ((state.t % TAU) + TAU) % TAU;
  const near = (x, tol) => Math.abs(p - x) < tol;
  if (near(0, 0.08) || near(TAU, 0.08)) return t("stageInitial");
  if (near(Math.PI / 2, 0.08)) return t("stageCat");
  if (near(Math.PI, 0.08)) return t("stageRevival");
  return "";
}

// The parameters of the current state, as one short string. ASCII on purpose:
// it ends up in CSV headers and file names as well.
function paramText(ascii = false) {
  if (state.kind === "fock") return `n = ${state.n}`;
  if (state.kind === "squeezed") {
    const th = ascii ? "theta" : "θ";
    return `r = ${state.r.toFixed(2)}, ${th} = ${state.theta.toFixed(2)}`;
  }
  return `${ascii ? "alpha" : "α"} = ${state.alpha.toFixed(2)}`;
}

// The same three lines end up on the page and inside the exported PNG.
function captionLines() {
  if (imported) {
    return [
      `W(x,p) · ${t("importedCaption")}`,
      `${imported.name} · ${imported.nx}²`,
      `min ${imported.min.toFixed(3)} · max ${imported.max.toFixed(3)} · negativity ${imported.negativity.toFixed(3)}`,
      "Mikech76 · MIT · mikech76.github.io/qutip-wigner",
    ];
  }
  const kindKey = state.kind === "cat" ? "kindCatLong" : state.kind === "fock" ? "kindFock"
    : state.kind === "squeezed" ? "kindSqueezedLong" : "kindCoherent";
  const stage = stageLabel();
  const q = isQ();
  const label = q ? "Q(x,p)" : "W(x,p)";
  const tail = q
    ? `${stage ? stage + " · " : ""}⟨n⟩ = ${lastStats.mean.toFixed(2)} · ∫Q = ${live.integral.toFixed(3)}`
    : `${stage ? stage + " · " : ""}⟨n⟩ = ${lastStats.mean.toFixed(2)} · negativity = ${live.negativity.toFixed(3)}`;
  return [
    `${label} · ${t(kindKey)}, ${paramText()}`,
    `χt = ${state.t.toFixed(3)} (${(state.t / Math.PI).toFixed(2)}π) · ${state.grid}² · N = ${levels()}`,
    tail,
    "Mikech76 · MIT · mikech76.github.io/qutip-wigner",
  ];
}

let captionCache = "";
function renderCaption() {
  const html = state.caption ? captionLines().map((line, i) => (i === 0 ? `<b>${line}</b>` : line)).join("<br>") : "";
  if (html !== captionCache) {
    el("caption").innerHTML = html;
    captionCache = html;
  }
}

function setNum(id, text) {
  const node = el(id);
  if (document.activeElement !== node) node.value = text;
}

function renderStats() {
  const box = el("stats");
  box.innerHTML = "";
  const q = isQ();
  const rows = [
    [t("statMean"), Number.isFinite(lastStats.mean) ? lastStats.mean.toFixed(3) : "—"],
    [t("statVar"), Number.isFinite(lastStats.variance) ? lastStats.variance.toFixed(3) : "—"],
    [t(q ? "statMinQ" : "statMin"), live.min.toFixed(4)],
    [t(q ? "statMaxQ" : "statMax"), live.max.toFixed(4)],
    ...(q ? [] : [[t("statNeg"), live.negativity.toFixed(4)]]),
    [t(q ? "statIntegralQ" : "statIntegral"), live.integral.toFixed(4)],
  ];
  for (const [k, v] of rows) {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    box.append(dt, dd);
  }
}

function renderProfiler() {
  const hint = el("perfHint");
  if (hint) {
    if (state.mode === "cpu" && cpuResult && cpuResult.ms > 250) {
      hint.hidden = false;
      hint.textContent = t("perfHint").replace("{ms}", Math.round(cpuResult.ms));
    } else {
      hint.hidden = true;
    }
  }
  const box = el("prof");
  box.innerHTML = "";
  const rows = [
    [t("profFrame"), `${frameMs.toFixed(1)} ms`],
    [t("profFps"), (1000 / Math.max(1, frameMs)).toFixed(0)],
    [t("profState"), `${stateMs.toFixed(1)} ms`],
    [t("profGpu"), state.mode === "gpu" ? `${gpuMs.toFixed(1)} ms` : "—"],
    [t("profGrid"), `${state.grid}²`],
    [t("profMode"), state.mode === "gpu" ? t("badgeGpu") : t("badgeCpu")],
  ];
  for (const [k, v] of rows) {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    box.append(dt, dd);
  }
}

function renderFockChart(psi) {
  const c = el("fockChart");
  const g = c.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = c.clientWidth || 300, h = 64;
  if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  let maxP = 1e-9;
  const probs = [];
  const N = levels();
  for (let n = 0; n < N; n++) { const p = psi.re[n] ** 2 + psi.im[n] ** 2; probs.push(p); if (p > maxP) maxP = p; }
  const bw = w / N;
  for (let n = 0; n < N; n++) {
    const bh = (probs[n] / maxP) * (h - 6);
    g.fillStyle = n % 2 ? "#ff8a3d" : "#ffb35c";
    g.fillRect(n * bw, h - bh, Math.max(1, bw - 1), bh);
  }
  g.fillStyle = "#8a93a8";
  g.font = "10px Segoe UI, sans-serif";
  g.fillText("|c_n|²", 2, 10);
}

const ICON_PLAY = '<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor" aria-hidden="true"><path d="M6 5h4v14H6zM14 5h4v14h-4z"/></svg>';

function updatePlayButton() {
  const b = el("play");
  b.classList.toggle("on", state.playing);
  b.innerHTML = state.playing ? "&#10074;&#10074;" : "&#9654;";
  b.setAttribute("aria-label", state.playing ? t("pause") : t("play"));
  const stage = el("playStage");
  if (stage) {
    stage.innerHTML = state.playing ? ICON_PAUSE : ICON_PLAY;
    stage.setAttribute("aria-label", state.playing ? t("pause") : t("play"));
  }
}

function updateBadge() {
  if (!canvas) return;
  if (!gpu) { el("badge").textContent = t("noWebgpu"); return; }
  const mode = state.mode === "gpu" ? t("badgeGpu") : t("badgeCpu");
  const busy = state.mode === "cpu" && !cpuResult ? " · …" : "";
  el("badge").textContent = `${mode} · ${(1000 / Math.max(1, frameMs)).toFixed(0)} fps${busy}`;
}

// ------------------------------------------------------------------ loop

// `rate` is the apparent turn of the pattern in phase space: H = chi n^2 moves
// a coherent state at 2*chi*<n> radians per unit chi*t, so this converts
// degrees per second into d(chi t)/dt.
// How much chi*t passes per second, as a rate: 2*(<n> + sd(n)/2) radians per
// unit. A displaced state's lobes turn at 2*<n>, but the interference fringes -
// what the eye tracks, and the only thing a squeezed state has - turn faster
// the wider the photon distribution is: measured against qutip the apparent
// rotation is 716 deg/unit for the cat (2*<n> = 12.5 rad) and 850..1100 for
// r = 1.5 (2*<n> = 9.1 rad). Without it a squeezed state runs through its whole
// dynamics while the cat has barely moved. It is only a speed: nothing on the
// surface rotates rigidly, so it must not be used to turn the checkerboard.
function patternTurn() {
  const mean = Number.isFinite(lastStats.mean) ? lastStats.mean : 0;
  const sd = Number.isFinite(lastStats.variance) ? Math.sqrt(Math.max(0, lastStats.variance)) : 0;
  return Math.max(1, 2 * (mean + sd / 2));
}

// The slider is chi*t; the readout converts it to the animation seconds at the
// current speed, which is what a person actually expects to see next to a clock.
function chiSeconds() {
  const rate = ((state.rate * Math.PI) / 180) / patternTurn();
  return state.t / Math.max(1e-9, rate);
}

function renderTimeSeconds() {
  const node = el("timeSec");
  if (!node) return;
  const rate = ((state.rate * Math.PI) / 180) / patternTurn();
  const v = chiSeconds();
  node.max = String(Math.max(1, Math.round(TAU / Math.max(1e-9, rate))));
  setNum("timeSec", String(Math.round(v)));
}

function setTimeFromSeconds() {
  const node = el("timeSec");
  const s = Number(node.value);
  if (!Number.isFinite(s)) { renderTimeSeconds(); return; }
  const rate = ((state.rate * Math.PI) / 180) / patternTurn();
  state.t = Math.max(0, Math.min(TAU, s * rate));
  el("time").value = state.t.toFixed(3);
  qNormDirty = true;
  cpuResult = null;
  renderTimeSeconds();
  hashState.sync(state, { force: true });
}

function advance(dt) {
  const dchi = (((state.rate * Math.PI) / 180) / patternTurn()) * dt;
  let next = state.t + dchi;
  if (next >= TAU) {
    if (state.loop) {
      next = next % TAU;
    } else {
      next = TAU;
      state.playing = false;
      updatePlayButton();
    }
  }
  state.t = next;
}

function loop(now) {
  __frames++;
  const delta = lastFrame ? now - lastFrame : 16;
  const dt = Math.min(0.06, delta / 1000);
  frameMs = frameMs * 0.9 + delta * 0.1;
  lastFrame = now;

  if (state.lightAuto) {
    state.lightDeg = (state.lightDeg - 1.5 * state.rate * dt + 360) % 360;
    el("light").value = state.lightDeg.toFixed(1);
    setNum("lightOut", state.lightDeg.toFixed(1));
  }
  if (state.playing) {
    advance(dt);
    el("time").value = state.t.toFixed(3);
  }
  render(now);
  renderTimeSeconds();
  hashState.sync(state);
  updateBadge();
  requestAnimationFrame(loop);
}

// ------------------------------------------------------------------ events

function setSeg(container, key, value) {
  for (const b of container.querySelectorAll("button")) {
    b.classList.toggle("on", b.dataset[key] === value);
  }
}

function wireControls() {
  el("langToggle").onclick = () => applyLang(state.lang === "ru" ? "en" : "ru");
  el("reset").onclick = resetAll;
  el("themeToggle").onclick = () => applyTheme(state.theme === "light" ? "dark" : "light");

  for (const b of document.querySelectorAll("#kindSeg button")) {
    b.onclick = () => {
      if (imported) clearImported();
      const previous = levels();
      state.kind = b.dataset.kind;
      qNormDirty = true;
      setSeg(el("kindSeg"), "kind", state.kind);
      el("alphaRow").hidden = !(state.kind === "coherent" || state.kind === "cat");
      el("fockRow").hidden = state.kind !== "fock";
      el("squeezeRows").hidden = state.kind !== "squeezed";
      cpuResult = null;
      if (levels() !== previous) syncLevels();
    };
  }

  el("squeezeR").oninput = (e) => {
    if (imported) clearImported();
    state.r = Number(e.target.value);
    qNormDirty = true;
    setNum("squeezeROut", state.r.toFixed(2));
    cpuResult = null;
  };
  el("squeezeTheta").oninput = (e) => {
    if (imported) clearImported();
    state.theta = Number(e.target.value);
    qNormDirty = true;
    setNum("squeezeThetaOut", state.theta.toFixed(2));
    cpuResult = null;
  };

  el("alpha").oninput = (e) => {
    if (imported) clearImported();
    state.alpha = Number(e.target.value);
    qNormDirty = true;
    setNum("alphaOut", state.alpha.toFixed(2));
    cpuResult = null;
  };
  el("fockN").oninput = (e) => {
    if (imported) clearImported();
    state.n = Number(e.target.value);
    qNormDirty = true;
    setNum("fockOut", String(state.n));
    cpuResult = null;
  };

  const togglePlay = () => {
    state.playing = !state.playing;
    if (!state.playing) qNormDirty = true;
    updatePlayButton();
  };
  el("play").onclick = togglePlay;
  el("playStage").onclick = togglePlay;
  el("time").oninput = (e) => {
    if (imported) clearImported();
    state.t = Number(e.target.value);
    qNormDirty = true;
    renderTimeSeconds();
    cpuResult = null;
  };
  el("timeSec").onchange = setTimeFromSeconds;

  el("rate").oninput = (e) => {
    state.rate = Number(e.target.value);
    setNum("rateOut", String(state.rate));
    renderTimeSeconds();
  };
  el("loopOn").onchange = (e) => { state.loop = e.target.checked; };

  for (const b of document.querySelectorAll("#viewSeg button")) {
    b.onclick = () => { state.view = b.dataset.view; setSeg(el("viewSeg"), "view", state.view); };
  }
  for (const b of document.querySelectorAll("#modeSeg button")) {
    b.onclick = () => {
      const previous = state.mode;
      state.mode = b.dataset.mode;
      setSeg(el("modeSeg"), "mode", state.mode);
      cpuResult = null;
      // no automatic downgrade: the grid is the user's choice, CPU mode just
      // reports how slow it is (see perfHint)
      if (state.mode === "gpu" && previous === "cpu" && state.grid < 384) {
        state.grid = 384;
        el("grid").value = String(state.grid);
        rebuild();
      }
    };
  }
  el("grid").onchange = (e) => { state.grid = Number(e.target.value); rebuild(); };

  el("light").oninput = (e) => {
    state.lightDeg = Number(e.target.value);
    setNum("lightOut", String(state.lightDeg));
  };
  el("lightAuto").onchange = (e) => { state.lightAuto = e.target.checked; };
  el("gridOn").onchange = (e) => {
    state.gridOn = e.target.checked;
    el("checkerRow").hidden = !state.gridOn;
  };
  el("captionOn").onchange = (e) => { state.caption = e.target.checked; captionCache = ""; };
  const link = (numId, rangeId) => {
    const num = el(numId);
    num.onchange = () => {
      const v = Number(num.value);
      if (!Number.isFinite(v)) return;
      el(rangeId).value = String(v);
      el(rangeId).dispatchEvent(new Event("input"));
    };
  };
  link("alphaOut", "alpha");
  link("fockOut", "fockN");
  link("squeezeROut", "squeezeR");
  link("squeezeThetaOut", "squeezeTheta");
  link("rateOut", "rate");
  link("lightOut", "light");
  link("checkerOut", "checkerCells");
  link("opacityOut", "opacity");

  el("opacity").oninput = (e) => {
    state.opacity = Number(e.target.value) / 100;
    setNum("opacityOut", e.target.value);
  };
  el("checkerCells").oninput = (e) => {
    state.checkerCells = Number(e.target.value);
    setNum("checkerOut", e.target.value);
  };
  el("peaksOn").onchange = (e) => {
    state.peaks = e.target.checked;
    peaks = [];
    peaksAt = 0;
    if (!state.peaks) el("peaks").innerHTML = "";
  };

  el("import").onclick = () => el("importFile").click();
  el("importFile").onchange = (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) handleImport(file);
    e.target.value = "";
  };

  el("csv").onclick = exportCSV;
  el("recOpen").onclick = () => {
    const open = el("recPanel").hidden;
    showRecPanel(open);
    if (open && !lastRec && !rec) recPanel("idle");
  };
  el("recStart").onclick = startRec;
  el("recStop").onclick = stopRec;
  el("recVideo").onclick = () => {
    if (!lastRec || !lastRec.videoBlob) return;
    const ext = lastRec.mime.startsWith("video/mp4") ? "mp4" : "webm";
    download(`${isQ() ? "q" : "wigner"}_${state.kind}_${Math.round(lastRec.seconds)}s.${ext}`, lastRec.videoBlob);
  };
  el("recDelete").onclick = () => {
    lastRec = null;
    recPanel("idle");
    el("recVideo").textContent = t("recVideo");
  };
  el("json").onclick = exportJSON;
  el("png").onclick = () => canvasToPNG(
    canvas,
    `${isQ() ? "q" : "wigner"}_${state.kind}_${state.t.toFixed(2)}.png`,
    state.caption ? captionLines() : [],
    state.theme,
  );
  el("share").onclick = share;

  for (const b of document.querySelectorAll("#tabs button")) {
    b.onclick = () => {
      if (state.tab === b.dataset.tab) return;
      state.tab = b.dataset.tab;
      qNorm = Q_SCALE;
      qNormDirty = true;
      cpuResult = null;
      peaks = [];
      peakKey = "";
      if (imported) clearImported();
      syncTabUi();
      renderStats();
      renderCaption();
      renderProfiler();
    };
  }

  let downAt = null;
  const pointers = new Map();
  let pinch = null;

  canvas.addEventListener("pointerdown", (e) => {
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    try { canvas.setPointerCapture(e.pointerId); } catch { /* synthetic pointer */ }
    if (pointers.size === 1) {
      downAt = { x: e.clientX, y: e.clientY };
      dragging = { x: e.clientX, y: e.clientY, yaw: camera.yaw, pitch: camera.pitch };
    } else if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = { dist: Math.hypot(a.x - b.x, a.y - b.y), camDist: camera.dist };
      dragging = null;
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pinch && pointers.size >= 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      camera.dist = Math.max(0.35, Math.min(8, pinch.camDist * (pinch.dist / Math.max(1, d))));
      syncCameraState();
      return;
    }
    if (dragging) {
      camera.yaw = dragging.yaw - (e.clientX - dragging.x) * 0.35;
      camera.pitch = Math.max(-85, Math.min(85, dragging.pitch + (e.clientY - dragging.y) * 0.3));
      syncCameraState();
      return;
    }
    if (state.view === "2d") { hoverReadout(e); return; }

    if (!state.playing && surfaceW) {
      const hit = pickSurface(e.clientX, e.clientY);
      const tip = el("slice");
      if (hit) {
        // a light exponential follow: exact to the eye, but the line glides
        // instead of snapping between fringes
        state.iso = state.isoOn ? state.iso + (hit.w - state.iso) * 0.5 : hit.w;
        state.isoOn = true;
        tip.style.display = "block";
        tip.textContent = `${t("sliceLabel")} ${field()} = ${hit.w.toFixed(3)}`;
        tip.style.left = `${e.clientX - canvas.getBoundingClientRect().left + 26}px`;
        tip.style.top = `${e.clientY - canvas.getBoundingClientRect().top + 18}px`;
      } else {
        state.isoOn = false;
        tip.style.display = "none";
      }
    }
  });
  // leaving the stage, not the canvas: moving to the record button or the panel
  // used to drop the level line, so it could never be in a recording
  el("stage").addEventListener("pointerleave", () => {
    if (rec) return;
    state.isoOn = false;
    el("slice").style.display = "none";
  });
  const endPointer = (e) => {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinch = null;
    if (pointers.size === 0) dragging = null;
  };
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  canvas.addEventListener("click", async (e) => {
    if (state.view !== "3d" || !state.peaks) return;
    if (downAt && Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) > 6) return;
    const idx = hitPeak(e.clientX, e.clientY);
    if (idx < 0) return;
    const p = peaks[idx];
    if (!p) return;
    try {
      await navigator.clipboard.writeText(peakCopy(p));
      toast(t("copied"));
    } catch { /* clipboard blocked */ }
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camera.dist = Math.max(0.35, Math.min(8, camera.dist * (1 + Math.sign(e.deltaY) * 0.08)));
    syncCameraState();
  }, { passive: false });

  window.addEventListener("keydown", (e) => {
    if (e.code === "Space") { e.preventDefault(); state.playing = !state.playing; updatePlayButton(); }
  });

  new ResizeObserver(() => resizeCanvas()).observe(el("stage"));
}

function hoverReadout(e) {
  if (!xs) return;
  const rect = canvas.getBoundingClientRect();
  const side = Math.min(rect.width, rect.height);
  const ox = (rect.width - side) / 2, oy = (rect.height - side) / 2;
  const u = (e.clientX - rect.left - ox) / side;
  const v = 1 - (e.clientY - rect.top - oy) / side;
  if (u < 0 || u > 1 || v < 0 || v > 1) { el("readout").textContent = ""; return; }
  const x = -LIM + u * 2 * LIM;
  const y = -LIM + v * 2 * LIM;
  const psi = buildState();
  const rho = density(psi);
  const w = wignerClenshaw(rho.re, rho.im, levels(), [x], [y], tables)[0];
  el("readout").textContent = `x=${x.toFixed(2)}  p=${y.toFixed(2)}  ${field()}=${w.toFixed(4)}`;
}

// The Fock cutoff is per state, so switching to or from squeezing resizes the
// laguerre tables and the bench buffers (M is baked into them at creation).
function syncLevels() {
  tables = makeTables(levels());
  peaks = [];
  peakKey = "";
  surfaceW = null;
  if (gpu && bench) {
    bench = makeBench(gpu, canvas, { nx: state.grid, ny: state.grid, M: levels(), mesh: meshFor(state.grid) });
    bench.setTables(tables);
    bench.setGrid(-LIM, dx, -LIM, dy);
    bench.setTheme(state.theme === "light");
    resizeCanvas();
  }
}

function rebuild() {
  cpuResult = null;
  makeGrid(state.grid);
  if (gpu && bench) {
    bench = makeBench(gpu, canvas, { nx: state.grid, ny: state.grid, M: levels(), mesh: meshFor(state.grid) });
    bench.setTables(tables);
    bench.setGrid(-LIM, dx, -LIM, dy);
    bench.setTheme(state.theme === "light");
    resizeCanvas();
  }
}

// ---------------------------------------------------------------- exports

function currentW() {
  const psi = buildState();
  const rho = density(psi);
  if (state.mode === "cpu" || !bench) {
    return { W: wignerClenshaw(rho.re, rho.im, levels(), xs, ys, tables), nx: state.grid, ny: state.grid };
  }
  return { promise: bench.readback().then((W) => ({ W, nx: state.grid, ny: state.grid })) };
}

function currentQ() {
  const psi = buildState();
  if (state.mode === "cpu" || !bench) {
    return { W: qfunc(psi.re, psi.im, levels(), xs, ys), nx: state.grid, ny: state.grid };
  }
  return { promise: bench.readback().then((W) => ({ W, nx: state.grid, ny: state.grid })) };
}

async function exportCSV() {
  const q = isQ();
  const got = q ? currentQ() : currentW();
  const { W, nx, ny } = got.promise ? await got.promise : got;
  const blob = wignerCSV({
    W, nx, ny, x0: -LIM, dx, y0: -LIM, dy,
    field: q ? "Q" : "W",
    meta: { kind: state.kind, param: paramText(true), N: levels(), chiT: state.t },
  });
  download(`${q ? "q" : "wigner"}_${state.kind}_${state.t.toFixed(2)}.csv`, blob);
}

async function exportJSON() {
  const q = isQ();
  const got = q ? currentQ() : currentW();
  const { W, nx, ny } = got.promise ? await got.promise : got;
  const blob = wignerJSON({
    W, nx, ny, x0: -LIM, dx, y0: -LIM, dy,
    field: q ? "Q" : "W",
    meta: { kind: state.kind, param: paramText(true), N: levels(), chiT: state.t },
    moments: lastStats, integral: live.integral, negativity: q ? null : live.negativity,
  });
  download(`${q ? "q" : "wigner"}_${state.kind}_${state.t.toFixed(2)}.json`, blob);
}

// ---------------------------------------------------------------- recording
//
// The recorded frame is the WebGPU canvas plus the caption box and the HTML
// overlays, drawn into a 2D canvas every frame; MediaRecorder reads that
// canvas, so the video says what the page says.
const REC_FPS = 30;
const REC_MAX_SECONDS = 60;

let rec = null;                  // active session
let lastRec = null;              // finished file, waiting for download/delete
let recTicker = 0;
let recScale = 1;
const recCanvas = document.createElement("canvas");
let recCtx = null;

function videoMime() {
  if (!window.MediaRecorder) return null;
  const list = [
    "video/mp4;codecs=avc1.42E01E",
    "video/mp4",
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
  ];
  return list.find((m) => MediaRecorder.isTypeSupported(m)) || null;
}

function recPanel(state) {
  el("recIdle").hidden = state !== "idle";
  el("recLive").hidden = state !== "live";
  el("recDone").hidden = state !== "done";
  el("recActions").hidden = state !== "done";
  el("recOpen").classList.toggle("on", state === "live");
}

function showRecPanel(open) {
  el("recPanel").hidden = !open;
}

function mediaDuration(blob, fallback) {
  return new Promise((resolve) => {
    const v = document.createElement("video");
    v.preload = "metadata";
    v.onloadedmetadata = () => {
      const d = v.duration;
      URL.revokeObjectURL(v.src);
      resolve(Number.isFinite(d) && d > 0 ? d : fallback);
    };
    v.onerror = () => resolve(fallback);
    v.src = URL.createObjectURL(blob);
  });
}

function recFileInfo(blob, seconds) {
  const mb = (blob.size / 1048576).toFixed(1);
  return t("recInfo").replace("{mb}", mb).replace("{s}", seconds.toFixed(1));
}

async function startRec() {
  if (rec) return;
  if (!canvas || !bench) return;
  const mime = videoMime();
  if (!mime) {
    toast(t("recUnsupported"));
    return;
  }
  // at least 1280 px wide, at most twice the window resolution
  const cssW = canvas.clientWidth || 900;
  recScale = Math.min(2, Math.max(1, 1280 / cssW));
  resizeCanvas();
  // the resize reallocates the swap chain; give it a few frames
  await new Promise((resolve) => setTimeout(resolve, 350));
  if (!canvas) return;

  const w = canvas.width, h = canvas.height;
  recCanvas.width = w;
  recCanvas.height = h;
  recCtx = recCanvas.getContext("2d", { alpha: false });

  // one composite before the stream starts, otherwise the first frame is blank
  recCtx.drawImage(canvas, 0, 0, w, h);
  drawCaption(recCtx, w, h, captionLines(), state.theme);
  drawOverlays(recCtx, w, h);

  const stream = recCanvas.captureStream(REC_FPS);
  const bits = Math.min(24e6, Math.max(6e6, Math.round(w * h * REC_FPS * 0.1)));
  const chunks = [];
  const recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: bits });
  const session = {
    mime, recorder, stream, chunks,
    started: 0,
    seconds: 0,
    stopped: false,
    videoBlob: null,
  };
  rec = session;

  recorder.ondataavailable = (event) => {
    if (event.data && event.data.size) chunks.push(event.data);
    // the encoder needs a moment after start(); until the first chunk arrives
    // there are no frames, and counting from the click made short clips
    if (!session.started) session.started = performance.now();
  };
  recorder.onstop = async () => {
    clearInterval(recTicker);
    recTicker = 0;
    for (const track of stream.getTracks()) track.stop();
    session.videoBlob = new Blob(chunks, { type: mime.split(";")[0] });
    // the encoder drops the first frames while it spins up, so the file is
    // shorter than the wall clock; take the duration from the file itself
    const wall = session.started ? (performance.now() - session.started) / 1000 : 0;
    session.seconds = await mediaDuration(session.videoBlob, wall);
    rec = null;
    recScale = 1;
    resizeCanvas();
    lastRec = session;
    recPanel("done");
    el("recInfo").textContent = recFileInfo(session.videoBlob, session.seconds);
    el("recVideo").textContent = `${t("recVideo")} ${(session.videoBlob.size / 1048576).toFixed(1)}`;
  };

  recorder.start(250);
  recPanel("live");
  el("recTime").textContent = "0.0 s";
  recTicker = setInterval(() => {
    if (!rec) return;
    const seconds = rec.started ? (performance.now() - rec.started) / 1000 : 0;
    el("recTime").textContent = `${seconds.toFixed(1)} s`;
    if (seconds >= REC_MAX_SECONDS) stopRec();
  }, 100);
}

function stopRec() {
  if (!rec || rec.stopped) return;
  rec.stopped = true;
  rec.recorder.stop();
}

// The extrema labels, the cursor readout and the height plate are HTML on top
// of the canvas, so a plain canvas capture misses them. Redraw them into the
// composite from their own layout boxes: same text, same place, same colours.
function drawOverlays(g, W, H) {
  const stage = el("stage").getBoundingClientRect();
  if (!stage.width || !stage.height) return;
  const k = W / stage.width;
  const dark = state.theme !== "light";
  const card = dark ? "rgba(8,10,16,0.9)" : "rgba(255,255,255,0.94)";
  const ink = dark ? "#e9ebf1" : "#1b1f28";
  const accent = dark ? "rgba(255,179,92,0.95)" : "rgba(196,106,20,0.95)";
  const blue = dark ? "rgba(76,157,255,0.95)" : "rgba(47,116,208,0.95)";
  const grey = "rgba(140,150,170,0.65)";

  const tag = (text, x, y, w, h, color) => {
    if (!text) return;
    g.beginPath();
    g.roundRect(x, y, Math.max(w, 10 * k), Math.max(h, 8 * k), 5 * k);
    g.fillStyle = card;
    g.fill();
    g.strokeStyle = color;
    g.lineWidth = Math.max(1, k);
    g.stroke();
    g.fillStyle = ink;
    g.font = `${Math.round(11 * k)}px "Segoe UI", system-ui, sans-serif`;
    g.textBaseline = "middle";
    g.fillText(text, x + 6 * k, y + h / 2 + 0.5 * k);
  };

  for (const node of document.querySelectorAll("#peaks .peak")) {
    const r = node.getBoundingClientRect();
    const cx = (r.left - stage.left) * k;
    const cy = (r.top - stage.top) * k;
    const neg = node.classList.contains("neg");
    g.beginPath();
    g.arc(cx, cy, 5.5 * k, 0, Math.PI * 2);
    g.fillStyle = neg ? "rgba(76,157,255,0.18)" : "rgba(255,179,92,0.18)";
    g.fill();
    g.strokeStyle = neg ? blue : accent;
    g.lineWidth = Math.max(1, 1.5 * k);
    g.stroke();
    const span = node.querySelector("span");
    if (span) {
      const sr = span.getBoundingClientRect();
      tag(span.textContent, (sr.left - stage.left) * k, (sr.top - stage.top) * k,
        sr.width * k, sr.height * k, neg ? blue : accent);
    }
  }

  for (const id of ["readout", "slice"]) {
    const node = el(id);
    if (!node || !node.textContent) continue;
    if (id === "slice" && node.style.display === "none") continue;
    const r = node.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    tag(node.textContent, (r.left - stage.left) * k, (r.top - stage.top) * k,
      r.width * k, r.height * k, grey);
  }
}

// Called from render() after the frame is on the WebGPU canvas.
function composeRecording(now) {
  if (!rec || rec.stopped || !recCtx) return;
  const w = recCanvas.width, h = recCanvas.height;
  recCtx.drawImage(canvas, 0, 0, w, h);
  drawCaption(recCtx, w, h, captionLines(), state.theme);
  drawOverlays(recCtx, w, h);
}

async function share() {
  const url = location.href.split("#")[0] + hashState.serialize(state);
  let copied = false;
  try { await navigator.clipboard.writeText(url); copied = true; } catch { /* blocked */ }
  if (typeof navigator.share === "function") {
    try { await navigator.share({ title: document.title, url }); } catch { /* cancelled */ }
  }
  if (!copied) window.prompt("URL", url);
}

// ------------------------------------------------------------- parity

const parityTables = new Map();
const parityBenches = new Map();

// The parity table recomputes qutip's numbers in the tab. Running 129x129
// complex sums on the main thread stalled the animation for two seconds a few
// seconds after load, so the CPU half runs in its own worker; the GPU half is
// small and stays here.
let parityWorker = null;
let paritySeq = 0;
const parityPending = new Map();

function parityCPU(params) {
  if (!parityWorker) {
    parityWorker = new Worker(new URL(`./lib/wigner_worker.js?v=${REV}`, import.meta.url), { type: "module" });
    parityWorker.onmessage = (event) => {
      const done = parityPending.get(event.data.id);
      if (!done) return;
      parityPending.delete(event.data.id);
      done(event.data);
    };
    parityWorker.onerror = () => {
      for (const done of parityPending.values()) done(null);
      parityPending.clear();
    };
  }
  const id = ++paritySeq;
  return new Promise((resolve) => {
    parityPending.set(id, resolve);
    parityWorker.postMessage({ ...params, id });
  });
}

async function parityCheck() {
  const body = el("parityBody");
  let ref;
  try {
    ref = await (await fetch("ref/qutip_ref.json")).json();
  } catch {
    body.innerHTML = `<tr><td colspan="3" class="muted">reference not found</td></tr>`;
    return;
  }
  const cases = ref.cases;
  const rows = [];
  const G = ref.grid, LIMR = ref.lim;
  const xr = new Float64Array(G), yr = new Float64Array(G);
  const dr = (2 * LIMR) / (G - 1);
  for (let i = 0; i < G; i++) { xr[i] = -LIMR + i * dr; yr[i] = xr[i]; }
  // the cutoff is per case: squeezing runs at 80 levels
  const tableFor = (n) => {
    if (!parityTables.has(n)) parityTables.set(n, makeTables(n));
    return parityTables.get(n);
  };

  const sample = ref.sample;
  const idx = [];
  for (let i = 0; i < G; i += sample) idx.push(i);

  for (const c of cases) {
    const N = c.N ?? ref.N;
    const data = await parityCPU({
      kind: c.kind, alpha: ref.alpha, n: c.n, r: c.r, theta: c.theta,
      t: c.phase, N, grid: G, lim: LIMR,
      parity: { w: Float64Array.from(c.w.flat()), side: c.w.length, step: sample },
    });
    if (!data) {
      body.innerHTML = `<tr><td colspan="3" class="muted">reference not found</td></tr>`;
      return;
    }
    const cpuMs = data.ms;
    const maxCpu = data.cpu;

    let maxGpu = null;
    if (gpu) {
      const base = c.kind === "cat" ? cat(N, ref.alpha)
        : c.kind === "fock" ? fock(N, c.n)
        : c.kind === "squeezed" ? squeezed(N, c.r, c.theta)
        : coherent(N, ref.alpha);
      const rho = density(kerr(base, c.phase));
      let pb = parityBenches.get(N);
      if (!pb) {
        const cv = document.createElement("canvas");
        cv.width = cv.height = 64;
        pb = makeBench(gpu, cv, { nx: G, ny: G, M: N });
        pb.resize(64, 64);
        pb.setTables(tableFor(N));
        pb.setGrid(-LIMR, dr, -LIMR, dr);
        parityBenches.set(N, pb);
      }
      pb.setState(Float32Array.from(rho.re), Float32Array.from(rho.im));
      pb.frame("2d");
      const Wg = await pb.readback();
      maxGpu = 0;
      for (let j = 0; j < idx.length; j++) {
        for (let i = 0; i < idx.length; i++) {
          const a = Wg[idx[j] * G + idx[i]];
          const b = c.w[j][i];
          maxGpu = Math.max(maxGpu, Math.abs(a - b));
        }
      }
    }

    rows.push({ name: c.label, cpu: maxCpu, gpu: maxGpu, cpuMs });
    body.innerHTML = rows.map((r) => `<tr><td>${t(r.name)}</td>
      <td class="ok">${r.cpu.toExponential(1)}</td>
      <td class="${r.gpu !== null && r.gpu < 1e-5 ? "ok" : ""}">${r.gpu === null ? "—" : r.gpu.toExponential(1)}</td></tr>`).join("");
    await new Promise((r) => (window.requestIdleCallback ? requestIdleCallback(r, { timeout: 800 }) : setTimeout(r, 30)));
  }
}

// HTML itself is cached by the host for a few minutes, so a stale page may
// still point at an old rev. Ask for the current one and offer a reload.
async function checkVersion() {
  try {
    const res = await fetch("version.json", { cache: "no-store" });
    const data = await res.json();
    if (data.rev && data.rev !== REV) {
      const bar = document.createElement("button");
      bar.className = "reload";
      bar.innerHTML = `${t("newVersion")} <b>${data.rev}</b>`;
      bar.onclick = () => location.reload();
      document.body.appendChild(bar);
    }
  } catch {
    /* offline, or the file is not there */
  }
}

// Pick the heaviest grid this device can animate smoothly at the default
// speed, so the first thing a visitor sees is not 12 fps.
// Measures GPU work, not rAF: ten frames submitted back to back, then the
// queue drained. Vsync cannot hide a slow device this way.
async function measureGPU(n = 10) {
  if (!bench || !gpu) return 999;
  try {
    bench.frame(state.view);
    await gpu.device.queue.onSubmittedWorkDone();
    const t0 = performance.now();
    for (let i = 0; i < n; i++) bench.frame(state.view);
    await gpu.device.queue.onSubmittedWorkDone();
    return (performance.now() - t0) / n;
  } catch {
    return 999;
  }
}

async function autoTuneGrid() {
  if (state.mode !== "gpu" || !bench) return;
  const steps = [384, 256, 192, 128];
  const budget = 11; // ms of GPU work per frame, leaves room for 60 fps
  const badge = el("badge");
  badge.textContent = t("tuning");
  const log = [];
  for (const grid of steps) {
    if (grid !== state.grid) {
      state.grid = grid;
      el("grid").value = String(grid);
      rebuild();
    }
    const ms = await measureGPU(10);
    log.push([grid, Math.round(ms)]);
    if (ms <= budget) break;
  }
  window.__tune = log;
  el("grid").value = String(state.grid);
  lastGpuGrid = state.grid;
  frameMs = 16;
}

// ------------------------------------------------------------------ boot

function applyStateToControls() {
  applyLang(state.lang);
  el("alpha").value = state.alpha;
  setNum("alphaOut", state.alpha.toFixed(2));
  el("fockN").value = state.n;
  setNum("fockOut", String(state.n));
  el("time").value = state.t;
  renderTimeSeconds();
  el("rate").value = state.rate;
  setNum("rateOut", String(state.rate));
  el("loopOn").checked = state.loop;
  el("light").value = state.lightDeg;
  setNum("lightOut", String(state.lightDeg));
  el("gridOn").checked = state.gridOn;
  el("checkerRow").hidden = !state.gridOn;
  el("captionOn").checked = state.caption;
  el("peaksOn").checked = state.peaks;
  el("checkerCells").value = String(state.checkerCells);
  setNum("checkerOut", String(state.checkerCells));
  el("opacity").value = String(Math.round(state.opacity * 100));
  setNum("opacityOut", String(Math.round(state.opacity * 100)));
  el("grid").value = String(state.grid);
  setSeg(el("kindSeg"), "kind", state.kind);
  setSeg(el("viewSeg"), "view", state.view);
  setSeg(el("modeSeg"), "mode", state.mode);
  el("alphaRow").hidden = !(state.kind === "coherent" || state.kind === "cat");
  el("fockRow").hidden = state.kind !== "fock";
  el("squeezeRows").hidden = state.kind !== "squeezed";
  el("squeezeR").value = state.r;
  setNum("squeezeROut", state.r.toFixed(2));
  el("squeezeTheta").value = state.theta;
  setNum("squeezeThetaOut", state.theta.toFixed(2));
  tables = makeTables(levels());
  updatePlayButton();
}

function resetAll() {
  if (imported) clearImported();
  const keep = { lang: state.lang, theme: state.theme };
  Object.assign(state, DEFAULTS, keep);
  camera.yaw = state.yaw;
  camera.pitch = state.pitch;
  camera.dist = state.dist;
  cpuResult = null;
  peaks = [];
  peakKey = "";
  qNormDirty = true;
  applyStateToControls();
  if (gpu && bench) rebuild();
  else makeGrid(state.grid);
  applyTheme(state.theme);
  hashState.sync(state, { force: true });
  toast(t("resetDone"));
}

async function boot() {
  const cfg = hashState.read();
  Object.assign(state, cfg);
  if (cfg.lang === undefined) state.lang = detectLang();
  if (cfg.theme === undefined) state.theme = localStorage.getItem("theme") || "light";

  camera.yaw = state.yaw;
  camera.pitch = state.pitch;
  camera.dist = state.dist;
  applyStateToControls();

  applyTheme(state.theme);
  await setupCanvas();
  applyTheme(state.theme);
  makeGrid(state.grid);
  wireControls();
  resizeCanvas();

  lastStats = moments(buildState());

  if (!cfg.grid && state.mode === "gpu") await autoTuneGrid();

  window.__app = { state, buildState, density, qNorm: () => qNorm, checkerAngle: () => 0, readback: () => bench.readback(), bench: () => bench, tables, wignerClenshaw, qfunc, makeTables, frames: () => __frames, peaks: () => peaks, peakScreen: () => peakScreen, dist: () => camera.dist };

  hashState.sync(state, { force: true });
  requestAnimationFrame(loop);
  setTimeout(parityCheck, 3500);
  setTimeout(checkVersion, 1200);
}

boot();
