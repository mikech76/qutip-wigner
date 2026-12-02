import { initGPU, makeBench } from "./lib/gpu.js";
import { makeTables, wignerClenshaw } from "./lib/wigner.js";
import { coherent, cat, fock, kerr, density, moments } from "./lib/physics.js";
import { strings, detectLang } from "./lib/i18n.js";
import { parseHash, demoConfig, buildHash, DEFAULTS } from "./lib/urlparams.js";
import { download, wignerCSV, wignerJSON, canvasToPNG, contourSVG } from "./lib/export.js";

const N = 40;
const LIM = 5.5;
const SPEED = (2 * Math.PI) / 26; // one Kerr period in 26 seconds

const state = {
  kind: "coherent",
  alpha: 2.5,
  n: 1,
  t: 0,
  view: "3d",
  mode: "gpu",
  grid: 256,
  playing: true,
  speed: 1,
  lang: "en",
};

const el = (id) => document.getElementById(id);
const t = (key) => strings[state.lang][key] ?? key;

let gpu = null;
let bench = null;
let canvas = null;
let ctx2d = null;
let tables = makeTables(N);
let xs = null, ys = null;
let dx = 0, dy = 0;

let camera = { yaw: -55, pitch: 32, dist: 2.3 };
let dragging = null;
let lastInteraction = 0;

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

// ---------------------------------------------------------------- language

function applyLang(lang) {
  state.lang = lang;
  localStorage.setItem("lang", lang);
  document.documentElement.lang = lang;
  for (const node of document.querySelectorAll("[data-i18n]")) {
    node.textContent = t(node.dataset.i18n);
  }
  for (const node of document.querySelectorAll("[data-i18n-aria-label]")) {
    node.setAttribute("aria-label", t(node.dataset.i18nAriaLabel));
  }
  for (const b of document.querySelectorAll(".langs button")) b.classList.toggle("on", b.dataset.lang === lang);
  updatePlayButton();
  renderStats();
  renderProfiler();
}

// ------------------------------------------------------------------ state

function buildState() {
  const base = state.kind === "cat" ? cat(N, state.alpha)
    : state.kind === "fock" ? fock(N, state.n)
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
    document.querySelectorAll("#modeSeg button").forEach((b) => b.classList.toggle("on", b.dataset.mode === "cpu"));
    document.querySelectorAll("#viewSeg button").forEach((b) => b.classList.toggle("on", b.dataset.view === "2d"));
    el("badge").textContent = t("noWebgpu");
    return;
  }
  buildBench();
}

function buildBench() {
  makeGrid(state.grid);
  bench = makeBench(gpu, canvas, { nx: state.grid, ny: state.grid, M: N });
  bench.setTables(tables);
  bench.setGrid(-LIM, dx, -LIM, dy);
  resizeCanvas();
}

function resizeCanvas() {
  if (!canvas) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (bench) bench.resize(w, h);
  else if (ctx2d) { canvas.width = w; canvas.height = h; }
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

function render(now) {
  const psi = buildState();
  lastStats = moments(psi);

  const t0 = performance.now();
  const rho = density(psi);

  if (state.mode === "gpu" && bench) {
    bench.setState(Float32Array.from(rho.re), Float32Array.from(rho.im));
    if (state.view === "3d") {
      bench.setCamera({ eye: cameraEye(), target: [0, 0, 0], fov: 0.85, zScale: 1.75, extent: 1 });
    } else {
      bench.setCamera({ eye: [0, 0, 3], target: [0, 0, 0], fov: 0.85, zScale: 2.1, extent: 1 });
    }
    bench.frame(state.view);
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
          negativity: (r.abs * dx * dy - 1) / 2,
        };
        reduceBusy = false;
      }).catch(() => { reduceBusy = false; });
    }
  } else {
    const W = wignerClenshaw(rho.re, rho.im, N, xs, ys, tables);
    let mn = Infinity, mx = -Infinity, sum = 0, abs = 0;
    for (let i = 0; i < W.length; i++) {
      const v = W[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      sum += v; abs += Math.abs(v);
    }
    live = { min: mn, max: mx, integral: sum * dx * dy, negativity: (abs * dx * dy - 1) / 2 };
    if (bench) { bench.uploadW(Float32Array.from(W)); bench.frame(state.view); }
    else drawFlat2D(W, state.grid, state.grid);
  }
  stateMs = performance.now() - t0;

  renderStats();
  renderFockChart(psi);
  renderProfiler();
}

const COLORS = { pos: [255, 148, 41], neg: [46, 140, 255], zero: [15, 18, 26] };
function colorFor(w) {
  const v = Math.max(-1, Math.min(1, w / 0.32));
  const a = Math.pow(Math.abs(v), 0.55);
  const c = v >= 0 ? COLORS.pos : COLORS.neg;
  return COLORS.zero.map((z, i) => Math.round(z + (c[i] - z) * a));
}

let off = null;
function drawFlat2D(W, nx, ny) {
  if (!off) off = document.createElement("canvas");
  off.width = nx; off.height = ny;
  const octx = off.getContext("2d");
  const img = octx.createImageData(nx, ny);
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const [r, g, b] = colorFor(W[iy * nx + ix]);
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

function renderStats() {
  const box = el("stats");
  box.innerHTML = "";
  const rows = [
    [t("statMean"), lastStats.mean.toFixed(3)],
    [t("statVar"), lastStats.variance.toFixed(3)],
    [t("statMin"), live.min.toFixed(4)],
    [t("statMax"), live.max.toFixed(4)],
    [t("statNeg"), live.negativity.toFixed(4)],
    [t("statIntegral"), live.integral.toFixed(4)],
  ];
  for (const [k, v] of rows) {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    box.append(dt, dd);
  }
}

function renderProfiler() {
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

function updatePlayButton() {
  const b = el("play");
  b.classList.toggle("on", state.playing);
  b.innerHTML = state.playing ? "&#10074;&#10074;" : "&#9654;";
  b.setAttribute("aria-label", state.playing ? t("pause") : t("play"));
}

function updateBadge() {
  el("badge").textContent = `${state.mode === "gpu" ? t("badgeGpu") : t("badgeCpu")} · ${(1000 / Math.max(1, frameMs)).toFixed(0)} fps`;
}

// ------------------------------------------------------------------ loop

let __frames = 0;
function loop(now) {
  __frames++;
  const delta = lastFrame ? now - lastFrame : 16;
  const dt = Math.min(0.06, delta / 1000);
  frameMs = frameMs * 0.9 + delta * 0.1;
  lastFrame = now;

  if (state.playing) {
    state.t = (state.t + dt * SPEED * state.speed) % (2 * Math.PI);
    if (!dragging) el("time").value = state.t.toFixed(3);
    el("timeOut").textContent = state.t.toFixed(2);
  }
  if (state.view === "3d" && !dragging) camera.yaw += dt * 5;

  render(now);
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
  for (const b of document.querySelectorAll(".langs button")) {
    b.onclick = () => applyLang(b.dataset.lang);
  }

  for (const b of document.querySelectorAll("#kindSeg button")) {
    b.onclick = () => {
      state.kind = b.dataset.kind;
      setSeg(el("kindSeg"), "kind", state.kind);
      el("alphaRow").hidden = state.kind === "fock";
      el("fockRow").hidden = state.kind !== "fock";
    };
  }

  el("alpha").oninput = (e) => {
    state.alpha = Number(e.target.value);
    el("alphaOut").textContent = state.alpha.toFixed(2);
  };
  el("fockN").oninput = (e) => {
    state.n = Number(e.target.value);
    el("fockOut").textContent = String(state.n);
  };

  el("play").onclick = () => { state.playing = !state.playing; updatePlayButton(); };
  el("time").oninput = (e) => {
    state.t = Number(e.target.value);
    el("timeOut").textContent = state.t.toFixed(2);
  };

  for (const b of document.querySelectorAll("#speedSeg button")) {
    b.onclick = () => { state.speed = Number(b.dataset.speed); setSeg(el("speedSeg"), "speed", b.dataset.speed); };
  }

  for (const b of document.querySelectorAll("#viewSeg button")) {
    b.onclick = () => { state.view = b.dataset.view; setSeg(el("viewSeg"), "view", state.view); };
  }
  for (const b of document.querySelectorAll("#modeSeg button")) {
    b.onclick = () => {
      state.mode = b.dataset.mode;
      setSeg(el("modeSeg"), "mode", state.mode);
      if (state.mode === "cpu" && state.grid > 192) { state.grid = 128; el("grid").value = "128"; rebuild(); }
    };
  }
  el("grid").onchange = (e) => { state.grid = Number(e.target.value); rebuild(); };

  el("csv").onclick = exportCSV;
  el("json").onclick = exportJSON;
  el("png").onclick = () => canvasToPNG(canvas, `wigner_${state.kind}_${state.t.toFixed(2)}.png`);
  el("share").onclick = share;

  // drag to orbit, wheel to zoom
  canvas.addEventListener("pointerdown", (e) => {
    dragging = { x: e.clientX, y: e.clientY, yaw: camera.yaw, pitch: camera.pitch };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (dragging) {
      camera.yaw = dragging.yaw + (e.clientX - dragging.x) * 0.35;
      camera.pitch = Math.max(-85, Math.min(85, dragging.pitch + (e.clientY - dragging.y) * 0.3));
    } else if (state.view === "2d") {
      hoverReadout(e);
    }
  });
  canvas.addEventListener("pointerup", () => { dragging = null; lastInteraction = performance.now(); });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camera.dist = Math.max(1.5, Math.min(8, camera.dist * (1 + Math.sign(e.deltaY) * 0.08)));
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
  const w = wignerClenshaw(rho.re, rho.im, N, [x], [y], tables)[0];
  el("readout").textContent = `x=${x.toFixed(2)}  p=${y.toFixed(2)}  W=${w.toFixed(4)}`;
}

function rebuild() {
  if (gpu && bench) {
    makeGrid(state.grid);
    bench = makeBench(gpu, canvas, { nx: state.grid, ny: state.grid, M: N });
    bench.setTables(tables);
    bench.setGrid(-LIM, dx, -LIM, dy);
    resizeCanvas();
  }
}

// ---------------------------------------------------------------- exports

function currentW() {
  // CPU path already has it; for the GPU path ask for a copy once
  const psi = buildState();
  const rho = density(psi);
  if (state.mode === "cpu" || !bench) {
    return { W: wignerClenshaw(rho.re, rho.im, N, xs, ys, tables), nx: state.grid, ny: state.grid };
  }
  return { promise: bench.readback().then((W) => ({ W, nx: state.grid, ny: state.grid })) };
}

async function exportCSV() {
  const got = currentW();
  const { W, nx, ny } = got.promise ? await got.promise : got;
  const blob = wignerCSV({
    W, nx, ny, x0: -LIM, dx, y0: -LIM, dy,
    meta: { kind: state.kind, alpha: state.alpha, N, chiT: state.t },
  });
  download(`wigner_${state.kind}_${state.t.toFixed(2)}.csv`, blob);
}

async function exportJSON() {
  const got = currentW();
  const { W, nx, ny } = got.promise ? await got.promise : got;
  const blob = wignerJSON({
    W, nx, ny, x0: -LIM, dx, y0: -LIM, dy,
    meta: { kind: state.kind, alpha: state.alpha, N, chiT: state.t },
    moments: lastStats, integral: live.integral, negativity: live.negativity,
  });
  download(`wigner_${state.kind}_${state.t.toFixed(2)}.json`, blob);
}

async function share() {
  const url = location.href.split("#")[0] + buildHash(state);
  let copied = false;
  try { await navigator.clipboard.writeText(url); copied = true; } catch { /* blocked */ }
  if (typeof navigator.share === "function") {
    try { await navigator.share({ title: document.title, url }); } catch { /* cancelled */ }
  }
  if (!copied) window.prompt("URL", url);
}

// ------------------------------------------------------------- parity

let parityCanvas = null, parityBench = null;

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
  const tbl = makeTables(ref.N);

  const sample = ref.sample; // stride
  const idx = [];
  for (let i = 0; i < G; i += sample) idx.push(i);

  for (const c of cases) {
    const base = c.kind === "cat" ? cat(ref.N, ref.alpha)
      : c.kind === "fock" ? fock(ref.N, c.n)
      : coherent(ref.N, ref.alpha);
    const psi = kerr(base, c.phase);
    const rho = density(psi);

    const t0 = performance.now();
    const Wc = wignerClenshaw(rho.re, rho.im, ref.N, xr, yr, tbl);
    const cpuMs = performance.now() - t0;
    let maxCpu = 0;
    for (let j = 0; j < idx.length; j++) {
      for (let i = 0; i < idx.length; i++) {
        const a = Wc[idx[j] * G + idx[i]];
        const b = c.w[j][i];
        maxCpu = Math.max(maxCpu, Math.abs(a - b));
      }
    }

    let maxGpu = null;
    if (gpu) {
      if (!parityCanvas) {
        parityCanvas = document.createElement("canvas");
        parityCanvas.width = parityCanvas.height = 64;
        parityBench = makeBench(gpu, parityCanvas, { nx: G, ny: G, M: ref.N });
        parityBench.resize(64, 64);
        parityBench.setTables(tbl);
        parityBench.setGrid(-LIMR, dr, -LIMR, dr);
      }
      parityBench.setState(Float32Array.from(rho.re), Float32Array.from(rho.im));
      parityBench.frame("2d");
      const Wg = await parityBench.readback();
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
    // one case per idle slot: each CPU pass is ~80 ms and would otherwise
    // freeze the animation while the table is being filled
    await new Promise((r) => (window.requestIdleCallback ? requestIdleCallback(r, { timeout: 800 }) : setTimeout(r, 30)));
  }
}

// ------------------------------------------------------------------ boot

async function boot() {
  const cfg = demoConfig(parseHash());
  const { play, ...rest } = cfg;
  Object.assign(state, rest);
  if (play !== undefined) state.playing = play;
  if (!cfg.lang) state.lang = detectLang();

  applyLang(state.lang);
  el("alpha").value = state.alpha;
  el("alphaOut").textContent = state.alpha.toFixed(2);
  el("fockN").value = state.n;
  el("fockOut").textContent = String(state.n);
  el("time").value = state.t;
  el("timeOut").textContent = state.t.toFixed(2);
  el("grid").value = String(state.grid);
  setSeg(el("kindSeg"), "kind", state.kind);
  setSeg(el("viewSeg"), "view", state.view);
  setSeg(el("speedSeg"), "speed", String(state.speed));
  setSeg(el("modeSeg"), "mode", state.mode);
  el("alphaRow").hidden = state.kind === "fock";
  el("fockRow").hidden = state.kind !== "fock";
  updatePlayButton();

  await setupCanvas();
  makeGrid(state.grid);
  wireControls();
  resizeCanvas();

  window.__app = { state, buildState, density, readback: () => bench.readback(), bench: () => bench, tables, wignerClenshaw, makeTables, frames: () => __frames };

  requestAnimationFrame(loop);
  setTimeout(parityCheck, 3500);
}

boot();
