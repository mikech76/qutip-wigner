// Hash parameters for the Wigner bench.
//
//   #kind=cat&alpha=2.5&n=1&t=1.57&view=3d&mode=gpu&grid=256&lang=ru&play=1
//
// The hash never reaches the server, so a shared link does not show up in any
// access log. Only values that differ from the defaults are written out.

export const DEFAULTS = {
  kind: "coherent",
  alpha: 2.5,
  n: 1,
  t: 0,
  view: "3d",
  mode: "gpu",
  grid: 256,
  play: true,
};

export function parseHash(hash = location.hash) {
  const params = new URLSearchParams(String(hash || "").replace(/^#/, ""));
  const out = {};
  for (const [k, v] of params) out[k.toLowerCase()] = v;
  return out;
}

export function demoConfig(params) {
  const cfg = {};
  if (["coherent", "cat", "fock"].includes(params.kind)) cfg.kind = params.kind;

  const alpha = Number(params.alpha);
  if (Number.isFinite(alpha) && alpha >= 0.5 && alpha <= 5) cfg.alpha = alpha;

  const n = Math.round(Number(params.n));
  if (Number.isFinite(n) && n >= 0 && n < 40) cfg.n = n;

  const t = Number(params.t);
  if (Number.isFinite(t)) cfg.t = ((t % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);

  if (["3d", "2d"].includes(params.view)) cfg.view = params.view;
  if (["gpu", "cpu"].includes(params.mode)) cfg.mode = params.mode;

  const grid = Math.round(Number(params.grid));
  if ([128, 192, 256, 384].includes(grid)) cfg.grid = grid;

  if (["ru", "en"].includes(params.lang)) cfg.lang = params.lang;
  if (params.play === "1" || params.play === "true") cfg.play = true;
  if (params.play === "0") cfg.play = false;

  return cfg;
}

export function buildHash(state) {
  const p = new URLSearchParams();
  if (state.kind !== DEFAULTS.kind) p.set("kind", state.kind);
  if (Math.abs(state.alpha - DEFAULTS.alpha) > 1e-9) p.set("alpha", state.alpha.toFixed(2));
  if (state.n !== DEFAULTS.n) p.set("n", String(state.n));
  if (Math.abs(state.t) > 1e-6) p.set("t", state.t.toFixed(3));
  if (state.view !== DEFAULTS.view) p.set("view", state.view);
  if (state.mode !== DEFAULTS.mode) p.set("mode", state.mode);
  if (state.grid !== DEFAULTS.grid) p.set("grid", String(state.grid));
  if (state.lang !== "en") p.set("lang", state.lang);
  if (!state.playing) p.set("play", "0");
  return `#${p.toString()}`;
}
