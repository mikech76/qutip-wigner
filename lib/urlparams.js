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
  r: 1,
  theta: 0,
  t: 0,
  view: "3d",
  mode: "gpu",
  grid: 256,
  tab: "wigner",
  play: true,
  rate: 10,
  loop: true,
  light: 46,
  gridon: false,
};

export function parseHash(hash = location.hash) {
  const params = new URLSearchParams(String(hash || "").replace(/^#/, ""));
  const out = {};
  for (const [k, v] of params) out[k.toLowerCase()] = v;
  return out;
}

export function demoConfig(params) {
  const cfg = {};
  if (["coherent", "cat", "fock", "squeezed"].includes(params.kind)) cfg.kind = params.kind;

  const alpha = Number(params.alpha);
  if (Number.isFinite(alpha) && alpha >= 0.5 && alpha <= 5) cfg.alpha = alpha;

  const n = Math.round(Number(params.n));
  if (Number.isFinite(n) && n >= 0 && n < 40) cfg.n = n;

  const r = Number(params.r);
  if (Number.isFinite(r) && r >= 0 && r <= 2) cfg.r = r;

  const th = Number(params.th);
  if (Number.isFinite(th)) cfg.theta = ((th % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);

  const t = Number(params.t);
  if (Number.isFinite(t)) cfg.t = ((t % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);

  if (["3d", "2d"].includes(params.view)) cfg.view = params.view;
  if (["gpu", "cpu"].includes(params.mode)) cfg.mode = params.mode;

  const grid = Math.round(Number(params.grid));
  if ([128, 192, 256, 384].includes(grid)) cfg.grid = grid;

  if (["ru", "en"].includes(params.lang)) cfg.lang = params.lang;
  if (["dark", "light"].includes(params.theme)) cfg.theme = params.theme;
  if (params.play === "1" || params.play === "true") cfg.play = true;
  if (params.play === "0") cfg.play = false;

  const rate = Number(params.rate);
  if (Number.isFinite(rate) && rate >= 2 && rate <= 50) cfg.rate = rate;
  if (params.loop === "0") cfg.loop = false;
  if (params.loop === "1") cfg.loop = true;
  const light = Number(params.light);
  if (Number.isFinite(light) && light >= 0 && light <= 360) cfg.lightDeg = light;
  if (params.gridon === "1") cfg.gridOn = true;
  if (params.peaks === "1") cfg.peaks = true;
  const opacity = Number(params.opacity);
  if (Number.isFinite(opacity) && opacity >= 0.15 && opacity <= 1) cfg.opacity = opacity;
  if (params.tab === "wigner" || params.tab === "q") cfg.tab = params.tab;

  return cfg;
}

export function buildHash(state) {
  const p = new URLSearchParams();
  if (state.kind !== DEFAULTS.kind) p.set("kind", state.kind);
  if (Math.abs(state.alpha - DEFAULTS.alpha) > 1e-9) p.set("alpha", state.alpha.toFixed(2));
  if (state.n !== DEFAULTS.n) p.set("n", String(state.n));
  if (Math.abs(state.r - DEFAULTS.r) > 1e-9) p.set("r", state.r.toFixed(2));
  if (state.theta > 1e-9) p.set("th", state.theta.toFixed(3));
  if (Math.abs(state.t) > 1e-6) p.set("t", state.t.toFixed(3));
  if (state.view !== DEFAULTS.view) p.set("view", state.view);
  if (state.mode !== DEFAULTS.mode) p.set("mode", state.mode);
  if (state.tab !== DEFAULTS.tab) p.set("tab", state.tab);
  if (state.grid !== DEFAULTS.grid) p.set("grid", String(state.grid));
  if (state.lang !== "en") p.set("lang", state.lang);
  if (state.theme === "light") p.set("theme", "light");
  if (!state.playing) p.set("play", "0");
  if (state.rate !== DEFAULTS.rate) p.set("rate", String(state.rate));
  if (!state.loop) p.set("loop", "0");
  if (state.lightDeg !== DEFAULTS.light) p.set("light", String(state.lightDeg));
  if (state.gridOn) p.set("gridon", "1");
  if (state.peaks) p.set("peaks", "1");
  if (state.opacity !== 1) p.set("opacity", state.opacity.toFixed(2));
  return `#${p.toString()}`;
}
