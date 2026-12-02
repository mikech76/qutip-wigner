#!/usr/bin/env node
// Command-line version of the Wigner bench: same modules, same numbers, no
// browser. Writes the files a QuTiP user would otherwise get from
// qutip.wigner + numpy.savetxt, and prints the same summary the page shows.
//
//   node wigner_cli.mjs --kind coherent --alpha 2.5 --t 1.5708 --grid 256 --csv w.csv
//   node wigner_cli.mjs --kind cat --alpha 2 --grid 384 --json w.json --svg w.svg
//   node wigner_cli.mjs --kind squeezed --r 1.5 --theta 0.8 --grid 256 --csv w.csv
//   node wigner_cli.mjs --kind coherent --t 1.5708 --device gpu

import { writeFile } from "node:fs/promises";
import { coherent, cat, fock, squeezed, kerr, density, moments } from "../lib/physics.js";
import { makeTables, wignerClenshaw } from "../lib/wigner.js";
import { wignerCSV, wignerJSON, contourSVG } from "../lib/export.js";

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return fallback;
  const v = process.argv[i + 1];
  return v === undefined ? true : v;
}

const kind = String(arg("kind", "coherent"));
const alpha = Number(arg("alpha", 2.5));
const n = Number(arg("n", 1));
const rSq = Number(arg("r", 1));
const thetaSq = Number(arg("theta", 0));
const chiT = Number(arg("t", 0));
const grid = Number(arg("grid", 256));
// squeezing needs a larger cutoff, so the default follows the state
const N = Number(arg("N", kind === "squeezed" ? 120 : 40));
const lim = Number(arg("lim", 5.5));
const device = String(arg("device", "cpu"));
const csvPath = arg("csv", null);
const jsonPath = arg("json", null);
const svgPath = arg("svg", null);

if (!["coherent", "cat", "fock", "squeezed"].includes(kind)) {
  console.error("--kind must be coherent, cat, fock or squeezed");
  process.exit(2);
}
if (!(grid >= 32 && grid <= 2048)) {
  console.error("--grid must be between 32 and 2048");
  process.exit(2);
}

const base = kind === "cat" ? cat(N, alpha)
  : kind === "fock" ? fock(N, n)
  : kind === "squeezed" ? squeezed(N, rSq, thetaSq)
  : coherent(N, alpha);
const psi = kerr(base, chiT);
const rho = density(psi);
const m = moments(psi);

const xs = new Float64Array(grid);
const dx = (2 * lim) / (grid - 1);
for (let i = 0; i < grid; i++) xs[i] = -lim + i * dx;

let W;
const t0 = performance.now();
if (device === "gpu") {
  W = await runGPU(rho, N, grid, lim, dx);
  if (!W) {
    console.error("GPU path needs playwright and a Chromium-based browser; falling back to the CPU");
    W = wignerClenshaw(rho.re, rho.im, N, xs, xs, makeTables(N));
  }
} else {
  W = wignerClenshaw(rho.re, rho.im, N, xs, xs, makeTables(N));
}
const ms = performance.now() - t0;

let mn = Infinity, mx = -Infinity, sum = 0, abs = 0;
for (let i = 0; i < W.length; i++) {
  const v = W[i];
  if (v < mn) mn = v;
  if (v > mx) mx = v;
  sum += v; abs += Math.abs(v);
}
const integral = sum * dx * dx;
const negativity = (abs * dx * dx - integral) / 2;

const param = kind === "fock" ? `n = ${n}`
  : kind === "squeezed" ? `r = ${rSq}, theta = ${thetaSq}`
  : `alpha = ${alpha}`;
const meta = { kind, param, N, chiT };
console.log(`state      ${kind}, ${param}, N=${N}, chi*t=${chiT}`);
console.log(`grid       ${grid} x ${grid} over [-${lim}, ${lim}]`);
console.log(`device     ${device}`);
console.log(`mean n     ${m.mean.toFixed(6)}   var ${m.variance.toFixed(6)}`);
console.log(`min/max W  ${mn.toFixed(6)} / ${mx.toFixed(6)}`);
console.log(`integral   ${integral.toFixed(6)}   negativity ${negativity.toFixed(6)}`);
console.log(`time       ${ms.toFixed(1)} ms`);

const save = async (blob, path) => {
  await writeFile(path, Buffer.from(await blob.arrayBuffer()));
  console.log(`wrote      ${path}`);
};

if (csvPath) await save(wignerCSV({ W, nx: grid, ny: grid, x0: -lim, dx, y0: -lim, dy: dx, meta }), csvPath);
if (jsonPath) await save(wignerJSON({
  W, nx: grid, ny: grid, x0: -lim, dx, y0: -lim, dy: dx, meta,
  moments: m, integral, negativity,
}), jsonPath);
if (svgPath) await save(contourSVG({ W, nx: grid, ny: grid, x0: -lim, dx, y0: -lim, dy: dx, meta }), svgPath);
if (!csvPath && !jsonPath && !svgPath) console.log("(no output file requested; use --csv, --json or --svg)");

// ------------------------------------------------------------------- gpu

async function runGPU(rho, N, grid, lim, dx) {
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
    } catch { res.writeHead(404).end(); }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  const page = await browser.newPage();
  await page.goto(`${baseUrl}/`);
  const out = await page.evaluate(async ({ re, im, N, grid, lim, dx }) => {
    const { initGPU, makeBench } = await import("/lib/gpu.js");
    const { makeTables } = await import("/lib/wigner.js");
    const gpu = await initGPU();
    if (!gpu) return null;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 64;
    const bench = makeBench(gpu, canvas, { nx: grid, ny: grid, M: N });
    bench.resize(64, 64);
    bench.setTables(makeTables(N));
    bench.setGrid(-lim, dx, -lim, dx);
    bench.setState(new Float32Array(re), new Float32Array(im));
    bench.frame("2d");
    const W = await bench.readback();
    return Array.from(W);
  }, { re: Array.from(rho.re), im: Array.from(rho.im), N, grid, lim, dx });
  await browser.close();
  server.close();
  return out ? Float64Array.from(out) : null;
}
