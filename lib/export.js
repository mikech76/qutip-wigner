// File output: the numbers a QuTiP user would otherwise get from
// qutip.wigner + numpy.savetxt, plus a vector contour figure.

export function download(name, blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

const f = (v) => (Math.abs(v) < 1e-12 ? "0" : v.toPrecision(9));

export function wignerCSV({ W, nx, ny, x0, dx, y0, dy, meta, field = "W" }) {
  const isQ = field === "Q";
  const lines = [
    isQ
      ? "# Husimi Q(x,y), computed in the browser with a port of qutip.qfunc."
      : "# Wigner function W(x,y), computed in the browser with a port of",
    isQ
      ? "# Q is non-negative and integrates to 1 over the phase-space grid."
      : "# qutip.wigner(..., method='clenshaw'). Rows are y, columns are x.",
    `# state: ${meta.kind}, ${meta.param}, N=${meta.N}`,
    `# chi*t: ${meta.chiT.toFixed(6)}`,
    `# x: ${nx} points, ${x0} .. ${(x0 + (nx - 1) * dx).toFixed(6)}`,
    `# y: ${ny} points, ${y0} .. ${(y0 + (ny - 1) * dy).toFixed(6)}`,
  ];
  const head = ["y\\x"];
  for (let ix = 0; ix < nx; ix++) head.push((x0 + ix * dx).toFixed(6));
  lines.push(head.join(","));
  for (let iy = 0; iy < ny; iy++) {
    const row = [(y0 + iy * dy).toFixed(6)];
    for (let ix = 0; ix < nx; ix++) row.push(f(W[iy * nx + ix]));
    lines.push(row.join(","));
  }
  return new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
}

export function wignerJSON({ W, nx, ny, x0, dx, y0, dy, meta, moments, integral, negativity, field = "W" }) {
  const isQ = field === "Q";
  const rows = [];
  for (let iy = 0; iy < ny; iy++) {
    const row = new Array(nx);
    for (let ix = 0; ix < nx; ix++) row[ix] = Number(W[iy * nx + ix].toPrecision(9));
    rows.push(row);
  }
  const doc = {
    tool: "wigner-bench",
    field,
    algorithm: isQ
      ? "port of qutip.qfunc (Husimi Q, pure state)"
      : "port of qutip.wigner(..., method='clenshaw')",
    state: { kind: meta.kind, param: meta.param, N: meta.N, chiT: meta.chiT },
    grid: { nx, ny, x0, dx, y0, dy },
    moments: { mean_n: moments.mean, var_n: moments.variance, norm: moments.norm },
    integral,
    negativity,
    [isQ ? "q" : "wigner"]: rows,
  };
  return new Blob([JSON.stringify(doc)], { type: "application/json" });
}

// Draws the canvas into an offscreen 2D canvas and stamps the same caption the
// page shows, so the exported file says what it is and at what phase.
//
// The WebGPU canvas is first snapshotted with toBlob: drawImage() on a
// WebGPU-backed canvas returns an empty image in Chromium.
const CARD_DARK = { card: "rgba(10,13,20,0.72)", border: "rgba(35,42,58,1)", head: "#e8ecf6", body: "#8a93a8" };
const CARD_LIGHT = { card: "rgba(255,255,255,0.84)", border: "rgba(211,219,232,1)", head: "#101722", body: "#5a6578" };

export async function canvasToPNG(canvas, name, lines = [], theme = "dark") {
  const raw = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!raw) return;
  const bitmap = await createImageBitmap(raw);

  const out = document.createElement("canvas");
  out.width = bitmap.width;
  out.height = bitmap.height;
  const g = out.getContext("2d");
  g.drawImage(bitmap, 0, 0);

  drawCaption(g, out.width, out.height, lines, theme);

  out.toBlob((blob) => { if (blob) download(name, blob); }, "image/png");
}

// The caption box shared by the PNG export and the video recorder, so the file
// and the screen agree.
export function drawCaption(g, width, height, lines, theme = "dark") {
  if (!lines || !lines.length) return;
  const k = width / 900;
  const pad = 8 * k;
  const margin = 12 * k;
  const lineH = 16.5 * k;
  g.font = `${Math.round(11.5 * k)}px "Segoe UI", system-ui, sans-serif`;
  const w = Math.max(...lines.map((l) => g.measureText(l).width)) + pad * 2;
  const h = lines.length * lineH + pad * 2;
  const x = width - margin - w;
  const y = height - margin - h;
  g.beginPath();
  g.roundRect(x, y, w, h, 8 * k);
  const pal = theme === "light" ? CARD_LIGHT : CARD_DARK;
  g.fillStyle = pal.card;
  g.fill();
  g.strokeStyle = pal.border;
  g.stroke();
  g.textBaseline = "top";
  lines.forEach((line, i) => {
    g.fillStyle = i === 0 ? pal.head : pal.body;
    g.fillText(line, x + pad, y + pad + i * lineH);
  });
}

// Marching squares over the W grid; the result is a small vector file that
// opens in Inkscape or Illustrator the way a matplotlib contour figure does.
export function contourSVG({ W, nx, ny, x0, dx, y0, dy, meta, levels = 7, size = 620 }) {
  const pad = 54;
  const inner = size - pad * 2;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < W.length; i++) { if (W[i] < lo) lo = W[i]; if (W[i] > hi) hi = W[i]; }
  const step = Math.max(Math.abs(lo), Math.abs(hi)) / levels;
  const at = (ix, iy) => W[iy * nx + ix];
  const sx = (ix) => pad + (ix / (nx - 1)) * inner;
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
          case 1: case 14: seg(left, bottom); break;
          case 2: case 13: seg(bottom, right); break;
          case 3: case 12: seg(left, right); break;
          case 4: case 11: seg(right, top); break;
          case 5: seg(left, top); seg(bottom, right); break;
          case 6: case 9: seg(bottom, top); break;
          case 7: case 8: seg(left, top); break;
          case 10: seg(left, bottom); seg(right, top); break;
        }
      }
    }
    if (!d.length) continue;
    const color = level < 0 ? "#3f8cff" : "#ff8a3d";
    const width = Math.abs(k) <= 1 ? 1.6 : 0.9;
    parts.push(`<path d="${d.join("")}" fill="none" stroke="${color}" stroke-width="${width}" stroke-opacity="0.9" stroke-linejoin="round"/>`);
  }

  const title = `W(x,y)  ${meta.kind}  alpha=${meta.alpha.toFixed(2)}  chi*t=${meta.chiT.toFixed(2)}`;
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
