#!/usr/bin/env node

// docs/tools/wigner_cli.mjs
import { writeFile } from "node:fs/promises";

// docs/lib/physics.js
function coherent(N2, alpha2) {
  const re = new Float64Array(N2), im = new Float64Array(N2);
  let mag = Math.exp(-(alpha2 * alpha2) / 2);
  for (let n2 = 0; n2 < N2; n2++) {
    re[n2] = mag;
    mag *= alpha2 / Math.sqrt(n2 + 1);
  }
  return { re, im };
}
function fock(N2, k) {
  const re = new Float64Array(N2), im = new Float64Array(N2);
  if (k >= 0 && k < N2) re[k] = 1;
  return { re, im };
}
function cat(N2, alpha2) {
  const a = coherent(N2, alpha2);
  const b = coherent(N2, -alpha2);
  const s = Math.SQRT1_2;
  for (let n2 = 0; n2 < N2; n2++) {
    a.re[n2] = (a.re[n2] + b.re[n2]) * s;
    a.im[n2] = (a.im[n2] + b.im[n2]) * s;
  }
  return normalize(a);
}
function squeezed(N2, r, theta = 0) {
  const M = Math.ceil(N2 / 2);
  const v = squeezeEven(N2, M, r);
  const re = new Float64Array(N2), im = new Float64Array(N2);
  for (let m2 = 0; m2 < M; m2++) {
    const n2 = 2 * m2;
    const phase = theta * m2;
    re[n2] = v[m2] * Math.cos(phase);
    im[n2] = v[m2] * Math.sin(phase);
  }
  return { re, im };
}
function squeezeEven(N2, M, r) {
  const A = new Float64Array(M * M);
  for (let m2 = 0; m2 + 1 < M; m2++) {
    const v = 0.5 * r * Math.sqrt((2 * m2 + 1) * (2 * m2 + 2));
    A[m2 * M + m2 + 1] = v;
    A[(m2 + 1) * M + m2] = -v;
  }
  let norm = 0;
  for (let i = 0; i < M; i++) {
    let sum2 = 0;
    for (let j = 0; j < M; j++) sum2 += Math.abs(A[i * M + j]);
    norm = Math.max(norm, sum2);
  }
  let squarings = 0;
  for (let scaled = norm; scaled > 0.5; scaled /= 2) squarings++;
  const inv = 2 ** -squarings;
  let E = new Float64Array(M * M);
  let term = new Float64Array(M * M);
  for (let i = 0; i < M; i++) {
    E[i * M + i] = 1;
    term[i * M + i] = 1;
  }
  const B = new Float64Array(M * M);
  for (let i = 0; i < M * M; i++) B[i] = A[i] * inv;
  for (let k = 1; k <= 18; k++) {
    term = matmul(term, B, M);
    const f2 = 1 / k;
    for (let i = 0; i < M * M; i++) {
      term[i] *= f2;
      E[i] += term[i];
    }
  }
  for (let s = 0; s < squarings; s++) E = matmul(E, E, M);
  const out = new Float64Array(M);
  for (let i = 0; i < M; i++) out[i] = E[i * M];
  return out;
}
function matmul(a, b, n2) {
  const out = new Float64Array(n2 * n2);
  for (let i = 0; i < n2; i++) {
    const row = i * n2;
    for (let k = 0; k < n2; k++) {
      const aik = a[row + k];
      if (aik === 0) continue;
      const brow = k * n2;
      for (let j = 0; j < n2; j++) out[row + j] += aik * b[brow + j];
    }
  }
  return out;
}
function normalize(state) {
  let norm = 0;
  for (let n2 = 0; n2 < state.re.length; n2++) norm += state.re[n2] ** 2 + state.im[n2] ** 2;
  norm = Math.sqrt(norm);
  if (norm > 0) for (let n2 = 0; n2 < state.re.length; n2++) {
    state.re[n2] /= norm;
    state.im[n2] /= norm;
  }
  return state;
}
function kerr(state, chiT2) {
  const N2 = state.re.length;
  const re = new Float64Array(N2), im = new Float64Array(N2);
  for (let n2 = 0; n2 < N2; n2++) {
    const phase = -chiT2 * n2 * n2;
    const c = Math.cos(phase), s = Math.sin(phase);
    re[n2] = state.re[n2] * c - state.im[n2] * s;
    im[n2] = state.re[n2] * s + state.im[n2] * c;
  }
  return { re, im };
}
function density(state) {
  const N2 = state.re.length;
  const re = new Float64Array(N2 * N2), im = new Float64Array(N2 * N2);
  for (let n2 = 0; n2 < N2; n2++) {
    const rn = state.re[n2], inn = state.im[n2];
    for (let m2 = 0; m2 < N2; m2++) {
      const i = n2 * N2 + m2;
      re[i] = rn * state.re[m2] + inn * state.im[m2];
      im[i] = inn * state.re[m2] - rn * state.im[m2];
    }
  }
  return { re, im };
}
function moments(state) {
  let n1 = 0, n2 = 0, norm = 0;
  for (let n3 = 0; n3 < state.re.length; n3++) {
    const p = state.re[n3] ** 2 + state.im[n3] ** 2;
    norm += p;
    n1 += n3 * p;
    n2 += n3 * n3 * p;
  }
  const mean = n1 / norm;
  return { mean, variance: n2 / norm - mean * mean, norm };
}

// docs/lib/wigner.js
var G = Math.SQRT2;
function makeTables(M) {
  const a = new Float64Array(M * M);
  const b = new Float64Array(M * M);
  const s = new Float64Array(M);
  for (let L = 0; L < M; L++) {
    s[L] = 1 / Math.sqrt(L + 1);
    for (let k = 1; k < M; k++) {
      a[L * M + k] = Math.sqrt((k - 1) * (L + k - 1) / ((L + k) * k));
      b[L * M + k] = 1 / Math.sqrt((L + k) * k);
    }
  }
  return { a, b, s };
}
function wignerClenshaw(rhoRe, rhoIm, M, xvec, yvec, tables = makeTables(M), g = G) {
  const nx = xvec.length, ny = yvec.length;
  const out = new Float64Array(nx * ny);
  const { a, b, s } = tables;
  const pref = g * g * 0.5 / Math.PI;
  for (let iy = 0; iy < ny; iy++) {
    const y = yvec[iy];
    const a2i = g * y;
    const row = iy * nx;
    for (let ix = 0; ix < nx; ix++) {
      const a2r = g * xvec[ix];
      const B = a2r * a2r + a2i * a2i;
      let w0r = 2 * rhoRe[M - 1];
      let w0i = 2 * rhoIm[M - 1];
      for (let L = M - 2; L >= 0; L--) {
        const len = M - L;
        const scale = L === 0 ? 1 : 2;
        let y0r, y0i, y1r, y1i;
        if (len === 1) {
          y0r = scale * rhoRe[L];
          y0i = scale * rhoIm[L];
          y1r = 0;
          y1i = 0;
        } else if (len === 2) {
          y0r = scale * rhoRe[L];
          y0i = scale * rhoIm[L];
          const j = M + 1 + L;
          y1r = scale * rhoRe[j];
          y1i = scale * rhoIm[j];
        } else {
          let j = len - 2;
          y0r = scale * rhoRe[j * M + j + L];
          y0i = scale * rhoIm[j * M + j + L];
          j = len - 1;
          y1r = scale * rhoRe[j * M + j + L];
          y1i = scale * rhoIm[j * M + j + L];
          let k = len;
          for (let i = 3; i <= len; i++) {
            k -= 1;
            const ta = a[L * M + k];
            const tb = b[L * M + k];
            const t2 = (L + 2 * k - 1 - B) * tb;
            const jj = len - i;
            const cr = scale * rhoRe[jj * M + jj + L];
            const ci = scale * rhoIm[jj * M + jj + L];
            const n0r = cr - y1r * ta;
            const n0i = ci - y1i * ta;
            const n1r = y0r - y1r * t2;
            const n1i = y0i - y1i * t2;
            y0r = n0r;
            y0i = n0i;
            y1r = n1r;
            y1i = n1i;
          }
        }
        const t = (L + 1 - B) * s[L];
        y0r -= y1r * t;
        y0i -= y1i * t;
        const p0r = w0r, p0i = w0i;
        w0r = y0r + (p0r * a2r - p0i * a2i) * s[L];
        w0i = y0i + (p0r * a2i + p0i * a2r) * s[L];
      }
      out[row + ix] = w0r * Math.exp(-B * 0.5) * pref;
    }
  }
  return out;
}

// docs/lib/export.js
var f = (v) => Math.abs(v) < 1e-12 ? "0" : v.toPrecision(9);
function wignerCSV({ W: W2, nx, ny, x0, dx: dx2, y0, dy, meta: meta2 }) {
  const lines = [
    "# Wigner function W(x,y), computed in the browser with a port of",
    "# qutip.wigner(..., method='clenshaw'). Rows are y, columns are x.",
    `# state: ${meta2.kind}, ${meta2.param}, N=${meta2.N}`,
    `# chi*t: ${meta2.chiT.toFixed(6)}`,
    `# x: ${nx} points, ${x0} .. ${(x0 + (nx - 1) * dx2).toFixed(6)}`,
    `# y: ${ny} points, ${y0} .. ${(y0 + (ny - 1) * dy).toFixed(6)}`
  ];
  const head = ["y\\x"];
  for (let ix = 0; ix < nx; ix++) head.push((x0 + ix * dx2).toFixed(6));
  lines.push(head.join(","));
  for (let iy = 0; iy < ny; iy++) {
    const row = [(y0 + iy * dy).toFixed(6)];
    for (let ix = 0; ix < nx; ix++) row.push(f(W2[iy * nx + ix]));
    lines.push(row.join(","));
  }
  return new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
}
function wignerJSON({ W: W2, nx, ny, x0, dx: dx2, y0, dy, meta: meta2, moments: moments2, integral: integral2, negativity: negativity2 }) {
  const rows = [];
  for (let iy = 0; iy < ny; iy++) {
    const row = new Array(nx);
    for (let ix = 0; ix < nx; ix++) row[ix] = Number(W2[iy * nx + ix].toPrecision(9));
    rows.push(row);
  }
  const doc = {
    tool: "wigner-bench",
    algorithm: "port of qutip.wigner(..., method='clenshaw')",
    state: { kind: meta2.kind, param: meta2.param, N: meta2.N, chiT: meta2.chiT },
    grid: { nx, ny, x0, dx: dx2, y0, dy },
    moments: { mean_n: moments2.mean, var_n: moments2.variance, norm: moments2.norm },
    integral: integral2,
    negativity: negativity2,
    wigner: rows
  };
  return new Blob([JSON.stringify(doc)], { type: "application/json" });
}
function contourSVG({ W: W2, nx, ny, x0, dx: dx2, y0, dy, meta: meta2, levels = 7, size = 620 }) {
  const pad = 54;
  const inner = size - pad * 2;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < W2.length; i++) {
    if (W2[i] < lo) lo = W2[i];
    if (W2[i] > hi) hi = W2[i];
  }
  const step = Math.max(Math.abs(lo), Math.abs(hi)) / levels;
  const at = (ix, iy) => W2[iy * nx + ix];
  const sx = (ix) => pad + ix / (nx - 1) * inner;
  const sy = (iy) => pad + (1 - iy / (ny - 1)) * inner;
  const parts = [];
  for (let k = -levels; k <= levels; k++) {
    if (Math.abs(k) <= 1) continue;
    const level = k * step;
    const d = [];
    for (let iy = 0; iy < ny - 1; iy++) {
      for (let ix = 0; ix < nx - 1; ix++) {
        const a = at(ix, iy), b = at(ix + 1, iy), c = at(ix + 1, iy + 1), e = at(ix, iy + 1);
        let idx = 0;
        if (a > level) idx |= 1;
        if (b > level) idx |= 2;
        if (c > level) idx |= 4;
        if (e > level) idx |= 8;
        if (idx === 0 || idx === 15) continue;
        const lerp = (v1, v2) => (level - v1) / (v2 - v1);
        const bottom = [sx(ix) + lerp(a, b) * (inner / (nx - 1)), sy(iy)];
        const right = [sx(ix + 1), sy(iy) + lerp(b, c) * (inner / (ny - 1))];
        const top = [sx(ix) + lerp(e, c) * (inner / (nx - 1)), sy(iy + 1)];
        const left = [sx(ix), sy(iy) + lerp(a, e) * (inner / (ny - 1))];
        const seg = (p, q) => d.push(`M${p[0].toFixed(1)} ${p[1].toFixed(1)}L${q[0].toFixed(1)} ${q[1].toFixed(1)}`);
        switch (idx) {
          case 1:
          case 14:
            seg(left, bottom);
            break;
          case 2:
          case 13:
            seg(bottom, right);
            break;
          case 3:
          case 12:
            seg(left, right);
            break;
          case 4:
          case 11:
            seg(right, top);
            break;
          case 5:
            seg(left, top);
            seg(bottom, right);
            break;
          case 6:
          case 9:
            seg(bottom, top);
            break;
          case 7:
          case 8:
            seg(left, top);
            break;
          case 10:
            seg(left, bottom);
            seg(right, top);
            break;
        }
      }
    }
    if (!d.length) continue;
    const color = level < 0 ? "#3f8cff" : "#ff8a3d";
    const width = Math.abs(k) <= 1 ? 1.6 : 0.9;
    parts.push(`<path d="${d.join("")}" fill="none" stroke="${color}" stroke-width="${width}" stroke-opacity="0.9" stroke-linejoin="round"/>`);
  }
  const title = `W(x,y)  ${meta2.kind}  alpha=${meta2.alpha.toFixed(2)}  chi*t=${meta2.chiT.toFixed(2)}`;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
<rect width="100%" height="100%" fill="#0b0e14"/>
<g>${parts.join("\n")}</g>
<rect x="${pad}" y="${pad}" width="${inner}" height="${inner}" fill="none" stroke="#2a3244"/>
<text x="${pad}" y="${pad - 18}" fill="#c9d2e4" font-family="Segoe UI, sans-serif" font-size="13">${title}</text>
<text x="${size / 2}" y="${size - 20}" fill="#7d879c" font-family="Segoe UI, sans-serif" font-size="12" text-anchor="middle">x</text>
<text x="18" y="${size / 2}" fill="#7d879c" font-family="Segoe UI, sans-serif" font-size="12" text-anchor="middle" transform="rotate(-90 18 ${size / 2})">p</text>
</svg>`;
  return new Blob([svg], { type: "image/svg+xml" });
}

// docs/tools/wigner_cli.mjs
function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return fallback;
  const v = process.argv[i + 1];
  return v === void 0 ? true : v;
}
var kind = String(arg("kind", "coherent"));
var alpha = Number(arg("alpha", 2.5));
var n = Number(arg("n", 1));
var rSq = Number(arg("r", 1));
var thetaSq = Number(arg("theta", 0));
var chiT = Number(arg("t", 0));
var grid = Number(arg("grid", 256));
var N = Number(arg("N", kind === "squeezed" ? 120 : 40));
var lim = Number(arg("lim", 5.5));
var device = String(arg("device", "cpu"));
var csvPath = arg("csv", null);
var jsonPath = arg("json", null);
var svgPath = arg("svg", null);
if (!["coherent", "cat", "fock", "squeezed"].includes(kind)) {
  console.error("--kind must be coherent, cat, fock or squeezed");
  process.exit(2);
}
if (!(grid >= 32 && grid <= 2048)) {
  console.error("--grid must be between 32 and 2048");
  process.exit(2);
}
var base = kind === "cat" ? cat(N, alpha) : kind === "fock" ? fock(N, n) : kind === "squeezed" ? squeezed(N, rSq, thetaSq) : coherent(N, alpha);
var psi = kerr(base, chiT);
var rho = density(psi);
var m = moments(psi);
var xs = new Float64Array(grid);
var dx = 2 * lim / (grid - 1);
for (let i = 0; i < grid; i++) xs[i] = -lim + i * dx;
var W;
var t0 = performance.now();
if (device === "gpu") {
  W = await runGPU(rho, N, grid, lim, dx);
  if (!W) {
    console.error("GPU path needs playwright and a Chromium-based browser; falling back to the CPU");
    W = wignerClenshaw(rho.re, rho.im, N, xs, xs, makeTables(N));
  }
} else {
  W = wignerClenshaw(rho.re, rho.im, N, xs, xs, makeTables(N));
}
var ms = performance.now() - t0;
var mn = Infinity;
var mx = -Infinity;
var sum = 0;
var abs = 0;
for (let i = 0; i < W.length; i++) {
  const v = W[i];
  if (v < mn) mn = v;
  if (v > mx) mx = v;
  sum += v;
  abs += Math.abs(v);
}
var integral = sum * dx * dx;
var negativity = (abs * dx * dx - integral) / 2;
var param = kind === "fock" ? `n = ${n}` : kind === "squeezed" ? `r = ${rSq}, theta = ${thetaSq}` : `alpha = ${alpha}`;
var meta = { kind, param, N, chiT };
console.log(`state      ${kind}, ${param}, N=${N}, chi*t=${chiT}`);
console.log(`grid       ${grid} x ${grid} over [-${lim}, ${lim}]`);
console.log(`device     ${device}`);
console.log(`mean n     ${m.mean.toFixed(6)}   var ${m.variance.toFixed(6)}`);
console.log(`min/max W  ${mn.toFixed(6)} / ${mx.toFixed(6)}`);
console.log(`integral   ${integral.toFixed(6)}   negativity ${negativity.toFixed(6)}`);
console.log(`time       ${ms.toFixed(1)} ms`);
var save = async (blob, path) => {
  await writeFile(path, Buffer.from(await blob.arrayBuffer()));
  console.log(`wrote      ${path}`);
};
if (csvPath) await save(wignerCSV({ W, nx: grid, ny: grid, x0: -lim, dx, y0: -lim, dy: dx, meta }), csvPath);
if (jsonPath) await save(wignerJSON({
  W,
  nx: grid,
  ny: grid,
  x0: -lim,
  dx,
  y0: -lim,
  dy: dx,
  meta,
  moments: m,
  integral,
  negativity
}), jsonPath);
if (svgPath) await save(contourSVG({ W, nx: grid, ny: grid, x0: -lim, dx, y0: -lim, dy: dx, meta }), svgPath);
if (!csvPath && !jsonPath && !svgPath) console.log("(no output file requested; use --csv, --json or --svg)");
async function runGPU(rho2, N2, grid2, lim2, dx2) {
  let chromium;
  try {
    ({ chromium } = await import("playwright"));
  } catch {
    return null;
  }
  const http = await import("node:http");
  const { readFile } = await import("node:fs/promises");
  const { fileURLToPath } = await import("node:url");
  const path = await import("node:path");
  const root = fileURLToPath(new URL("../", import.meta.url));
  const server = http.createServer(async (req, res) => {
    if (req.url === "/" || req.url.startsWith("/?")) {
      res.writeHead(200, { "content-type": "text/html" });
      res.end("<!doctype html><html><body></body></html>");
      return;
    }
    try {
      const body = await readFile(path.join(root, decodeURIComponent(req.url.split("?")[0])));
      res.writeHead(200, { "content-type": "text/javascript" });
      res.end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  const page = await browser.newPage();
  await page.goto(`${baseUrl}/`);
  const out = await page.evaluate(async ({ re, im, N: N3, grid: grid3, lim: lim3, dx: dx3 }) => {
    const { initGPU, makeBench } = await import("/lib/gpu.js");
    const { makeTables: makeTables2 } = await import("/lib/wigner.js");
    const gpu = await initGPU();
    if (!gpu) return null;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 64;
    const bench = makeBench(gpu, canvas, { nx: grid3, ny: grid3, M: N3 });
    bench.resize(64, 64);
    bench.setTables(makeTables2(N3));
    bench.setGrid(-lim3, dx3, -lim3, dx3);
    bench.setState(new Float32Array(re), new Float32Array(im));
    bench.frame("2d");
    const W2 = await bench.readback();
    return Array.from(W2);
  }, { re: Array.from(rho2.re), im: Array.from(rho2.im), N: N2, grid: grid2, lim: lim2, dx: dx2 });
  await browser.close();
  server.close();
  return out ? Float64Array.from(out) : null;
}
