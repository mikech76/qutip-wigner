// CPU path, off the main thread: the page keeps animating while this computes.
// Imports carry the same revision as the worker URL so a new release cannot be
// mixed with old modules in the browser cache.
//
// The handler is installed before the modules load: a message can arrive while
// the top-level await is still running, and would otherwise be dropped.

const queue = [];
let handle = null;

self.onmessage = (event) => {
  if (handle) handle(event.data);
  else queue.push(event.data);
};

let mods;
try {
  const rev = new URL(self.location.href).searchParams.get("v");
  const suffix = rev ? `?v=${rev}` : "";
  const physics = await import(`./physics.js${suffix}`);
  const wigner = await import(`./wigner.js${suffix}`);
  mods = { physics, wigner };
} catch (error) {
  self.postMessage({ error: String(error) });
  throw error;
}

const { coherent, cat, fock, squeezed, kerr, density } = mods.physics;
const { makeTables, wignerClenshaw, qfunc } = mods.wigner;

let tables = null;
let tableN = 0;

handle = ({ id, kind, alpha, n, r, theta, t, N, grid, lim, parity, mode = "wigner" }) => {
  if (tableN !== N) {
    tables = makeTables(N);
    tableN = N;
  }

  const base = kind === "cat" ? cat(N, alpha)
  : kind === "fock" ? fock(N, n)
  : kind === "squeezed" ? squeezed(N, r, theta)
  : coherent(N, alpha);
  const psi = kerr(base, t);
  const rho = mode === "q" ? null : density(psi);

  const xs = new Float64Array(grid);
  const dx = (2 * lim) / (grid - 1);
  for (let i = 0; i < grid; i++) xs[i] = -lim + i * dx;

  const t0 = performance.now();
  const W = mode === "q"
    ? qfunc(psi.re, psi.im, N, xs, xs)
    : wignerClenshaw(rho.re, rho.im, N, xs, xs, tables);
  const ms = performance.now() - t0;

  // the parity table only needs the difference against qutip, and rounding the
  // matrix to f32 first would cap it at 1e-8 instead of the real 1e-13
  if (parity && mode !== "q") {
    const { w, side, step } = parity;
    let maxDiff = 0;
    for (let j = 0; j < side; j++) {
      for (let i = 0; i < side; i++) {
        const a = W[(j * step) * grid + (i * step)];
        const b = w[j * side + i];
        const d = Math.abs(a - b);
        if (d > maxDiff) maxDiff = d;
      }
    }
    self.postMessage({ id, cpu: maxDiff, ms });
    return;
  }

  let mn = Infinity, mx = -Infinity, sum = 0, abs = 0;
  const f32 = new Float32Array(W.length);
  for (let i = 0; i < W.length; i++) {
    const v = W[i];
    f32[i] = v;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
    sum += v;
    abs += Math.abs(v);
  }

  self.postMessage({ id, grid, mode, W: f32.buffer, ms, min: mn, max: mx, sum, abs }, [f32.buffer]);
};

for (const message of queue) handle(message);
queue.length = 0;
