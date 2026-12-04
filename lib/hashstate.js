// One place that knows how to turn the app state into the URL hash and back.
//
// The app only calls `read()` once (or on a pasted hash) and `sync(state)` on
// changes. Everything about key names, validation and formatting lives here;
// the page code never builds a query string by hand.
//
// The hash is written with history.replaceState, so copying the address always
// gives the current state without adding entries to the browser history.

export const DEFAULTS = {
  kind: "coherent",
  alpha: 2.5,
  n: 1,
  r: 1,
  theta: 0,
  t: 0,
  view: "3d",
  mode: "gpu",
  tab: "wigner",
  grid: 256,
  lang: "en",
  theme: "dark",
  playing: true,
  rate: 10,
  loop: true,
  lightDeg: 46,
  gridOn: false,
  peaks: true,
  caption: true,
  opacity: 1,
  checkerCells: 7,
  lightAuto: false,
  iso: 0,
  isoOn: false,
  yaw: -55,
  pitch: 32,
  dist: 2.3,
};

const wrapTau = (v) => {
  const n = Number(v);
  if (!Number.isFinite(n)) return undefined;
  return ((n % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
};

const bounded = (min, max) => (v) => {
  const n = Number(v);
  return Number.isFinite(n) && n >= min && n <= max ? n : undefined;
};

const oneOf = (...values) => (v) => (values.includes(v) ? v : undefined);

const bool = (v) => {
  if (v === "1" || v === "true") return true;
  if (v === "0" || v === "false") return false;
  return undefined;
};

const intIn = (min, max) => (v) => {
  const n = Math.round(Number(v));
  return Number.isFinite(n) && n >= min && n <= max ? n : undefined;
};

const FIELDS = [
  { key: "kind", param: "kind", parse: oneOf("coherent", "cat", "fock", "squeezed"), format: String },
  { key: "alpha", param: "alpha", parse: bounded(0.5, 5), format: (v) => v.toFixed(2) },
  { key: "n", param: "n", parse: intIn(0, 39), format: String },
  { key: "r", param: "r", parse: bounded(0, 2), format: (v) => v.toFixed(2) },
  { key: "theta", param: "th", parse: wrapTau, format: (v) => v.toFixed(3) },
  { key: "t", param: "t", parse: wrapTau, format: (v) => v.toFixed(3) },
  { key: "view", param: "view", parse: oneOf("3d", "2d"), format: String },
  { key: "mode", param: "mode", parse: oneOf("gpu", "cpu"), format: String },
  { key: "tab", param: "tab", parse: oneOf("wigner", "q"), format: String },
  {
    key: "grid",
    param: "grid",
    parse: (v) => {
      const n = Math.round(Number(v));
      return [128, 192, 256, 384].includes(n) ? n : undefined;
    },
    format: String,
  },
  { key: "lang", param: "lang", parse: oneOf("ru", "en"), format: String },
  { key: "theme", param: "theme", parse: oneOf("dark", "light"), format: String },
  { key: "playing", param: "play", parse: bool, format: (v) => (v ? "1" : "0") },
  { key: "rate", param: "rate", parse: bounded(2, 50), format: String },
  { key: "loop", param: "loop", parse: bool, format: (v) => (v ? "1" : "0") },
  { key: "lightDeg", param: "light", parse: bounded(0, 360), format: (v) => v.toFixed(0) },
  { key: "gridOn", param: "gridon", parse: bool, format: (v) => (v ? "1" : "0") },
  { key: "peaks", param: "peaks", parse: bool, format: (v) => (v ? "1" : "0") },
  { key: "caption", param: "caption", parse: bool, format: (v) => (v ? "1" : "0") },
  { key: "opacity", param: "opacity", parse: bounded(0.15, 1), format: (v) => v.toFixed(2) },
  { key: "checkerCells", param: "checker", parse: intIn(3, 16), format: String },
  { key: "lightAuto", param: "lightauto", parse: bool, format: (v) => (v ? "1" : "0") },
  {
    key: "iso",
    param: "iso",
    parse: (v) => {
      const n = Number(v);
      return Number.isFinite(n) ? n : undefined;
    },
    format: (v) => (Number.isFinite(v) ? v.toFixed(3) : "0"),
  },
  { key: "isoOn", param: "isoon", parse: bool, format: (v) => (v ? "1" : "0") },
  { key: "yaw", param: "yaw", parse: (v) => bounded(-360, 360)(v), format: (v) => v.toFixed(1) },
  { key: "pitch", param: "pitch", parse: (v) => bounded(-85, 85)(v), format: (v) => v.toFixed(1) },
  { key: "dist", param: "dist", parse: (v) => bounded(0.35, 8)(v), format: (v) => v.toFixed(2) },
];

export class HashState {
  constructor(fields = FIELDS) {
    this.fields = fields;
    this.last = "";
    this.lastWrite = 0;
    this.pending = null;
  }

  read(hash = location.hash) {
    const params = new URLSearchParams(String(hash || "").replace(/^#/, ""));
    const out = {};
    for (const field of this.fields) {
      const raw = params.get(field.param);
      if (raw === null) continue;
      const value = field.parse(raw);
      if (value !== undefined) out[field.key] = value;
    }
    return out;
  }

  serialize(state) {
    const params = new URLSearchParams();
    for (const field of this.fields) {
      const value = state[field.key];
      params.set(field.param, field.format(value));
    }
    return `#${params.toString()}`;
  }

  // Called from the render loop. Throttled so animation does not rewrite the
  // address every frame, while settings changes are still effectively instant.
  sync(state, { force = false } = {}) {
    const next = this.serialize(state);
    if (next === this.last) return next;
    const now = performance.now();
    if (!force && now - this.lastWrite < 80) {
      this.pending = next;
      return this.pending;
    }
    this.write(next);
    return next;
  }

  flush(state) {
    this.sync(state, { force: true });
  }

  write(hash) {
    this.last = hash;
    this.lastWrite = performance.now();
    this.pending = null;
    if (location.hash === hash) return;
    try {
      // replaceState, not pushState: no history entries, just the current URL.
      history.replaceState(null, "", hash);
    } catch {
      // file:// and some embedded browsers refuse replaceState; leave the URL.
    }
  }
}
