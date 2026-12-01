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

export function wignerCSV({ W, nx, ny, x0, dx, y0, dy, meta }) {
  const lines = [
    "# Wigner function W(x,y), computed in the browser with a port of",
    "# qutip.wigner(..., method='clenshaw'). Rows are y, columns are x.",
    `# state: ${meta.kind}, alpha=${meta.alpha.toFixed(4)}, N=${meta.N}`,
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

export function wignerJSON({ W, nx, ny, x0, dx, y0, dy, meta, moments, integral, negativity }) {
  const rows = [];
  for (let iy = 0; iy < ny; iy++) {
    const row = new Array(nx);
    for (let ix = 0; ix < nx; ix++) row[ix] = Number(W[iy * nx + ix].toPrecision(9));
    rows.push(row);
  }
  const doc = {
    tool: "wigner-bench",
    algorithm: "port of qutip.wigner(..., method='clenshaw')",
    state: { kind: meta.kind, alpha: meta.alpha, N: meta.N, chiT: meta.chiT },
    grid: { nx, ny, x0, dx, y0, dy },
    moments: { mean_n: moments.mean, var_n: moments.variance, norm: moments.norm },
    integral,
    negativity,
    wigner: rows,
  };
  return new Blob([JSON.stringify(doc)], { type: "application/json" });
}

export function canvasToPNG(canvas, name) {
  canvas.toBlob((blob) => { if (blob) download(name, blob); }, "image/png");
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
