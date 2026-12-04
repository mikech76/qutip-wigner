// Port of qutip.wigner(..., method="clenshaw") from qutip/wigner.py.
//
// The layout matches QuTiP: the result is indexed [iy * nx + ix], with
// x = xvec[ix] and y = yvec[iy]. Coefficient tables are built once, in f64,
// so the inner loop is a pair of multiply-adds and one table lookup.

export const G = Math.SQRT2;

export function makeTables(M) {
  const a = new Float64Array(M * M);
  const b = new Float64Array(M * M);
  const s = new Float64Array(M);
  for (let L = 0; L < M; L++) {
    s[L] = 1 / Math.sqrt(L + 1);
    for (let k = 1; k < M; k++) {
      a[L * M + k] = Math.sqrt(((k - 1) * (L + k - 1)) / ((L + k) * k));
      b[L * M + k] = 1 / Math.sqrt((L + k) * k);
    }
  }
  return { a, b, s };
}

export function wignerClenshaw(rhoRe, rhoIm, M, xvec, yvec, tables = makeTables(M), g = G) {
  const nx = xvec.length, ny = yvec.length;
  const out = new Float64Array(nx * ny);
  const { a, b, s } = tables;
  const pref = (g * g * 0.5) / Math.PI;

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
          y0r = scale * rhoRe[L]; y0i = scale * rhoIm[L];
          y1r = 0; y1i = 0;
        } else if (len === 2) {
          y0r = scale * rhoRe[L]; y0i = scale * rhoIm[L];
          const j = M + 1 + L;
          y1r = scale * rhoRe[j]; y1i = scale * rhoIm[j];
        } else {
          let j = len - 2;
          y0r = scale * rhoRe[j * M + j + L]; y0i = scale * rhoIm[j * M + j + L];
          j = len - 1;
          y1r = scale * rhoRe[j * M + j + L]; y1i = scale * rhoIm[j * M + j + L];
          let k = len;
          for (let i = 3; i <= len; i++) {
            k -= 1;
            const ta = a[L * M + k];
            const tb = b[L * M + k];
            const t = (L + 2 * k - 1 - B) * tb;
            const jj = len - i;
            const cr = scale * rhoRe[jj * M + jj + L];
            const ci = scale * rhoIm[jj * M + jj + L];
            const n0r = cr - y1r * ta;
            const n0i = ci - y1i * ta;
            const n1r = y0r - y1r * t;
            const n1i = y0i - y1i * t;
            y0r = n0r; y0i = n0i; y1r = n1r; y1i = n1i;
          }
        }
        const t = (L + 1 - B) * s[L];
        y0r -= y1r * t; y0i -= y1i * t;
        const p0r = w0r, p0i = w0i;
        w0r = y0r + (p0r * a2r - p0i * a2i) * s[L];
        w0i = y0i + (p0r * a2i + p0i * a2r) * s[L];
      }
      out[row + ix] = w0r * Math.exp(-B * 0.5) * pref;
    }
  }
  return out;
}

// Port of qutip.qfunc (Husimi Q) for a pure state in the Fock basis.
//
// Q(x,y) = (1 / 2*pi) * |<alpha|psi>|^2, with alpha = 0.5 * g * (x + i*y)
// and g = sqrt(2), the same phase-space convention as qutip.wigner above.
// The coherent-state coefficients are built by recurrence, so no factorials
// or large powers are ever formed.
export function qfunc(psiRe, psiIm, N, xvec, yvec, g = G) {
  const nx = xvec.length, ny = yvec.length;
  const out = new Float64Array(nx * ny);
  const pref = 1 / (2 * Math.PI);

  for (let iy = 0; iy < ny; iy++) {
    const ai = 0.5 * g * yvec[iy];
    const row = iy * nx;
    for (let ix = 0; ix < nx; ix++) {
      const ar = 0.5 * g * xvec[ix];
      const norm2 = ar * ar + ai * ai;

      // c_n = exp(-|alpha|^2/2) alpha^n / sqrt(n!)
      let cr = Math.exp(-0.5 * norm2), ci = 0;
      let sr = 0, si = 0;
      for (let n = 0; n < N; n++) {
        const pr = psiRe[n], pi = psiIm[n];
        // sum += psi_n * conj(c_n)
        sr += pr * cr + pi * ci;
        si += pi * cr - pr * ci;
        if (n + 1 < N) {
          const inv = 1 / Math.sqrt(n + 1);
          const nr = (cr * ar - ci * ai) * inv;
          const ni = (cr * ai + ci * ar) * inv;
          cr = nr; ci = ni;
        }
      }
      out[row + ix] = (sr * sr + si * si) * pref;
    }
  }
  return out;
}

// Small helper used by the parity test and by the "negativity" readout.
export function integrate(W, nx, ny, dx, dy) {
  let sum = 0, abs = 0;
  for (let i = 0; i < W.length; i++) { sum += W[i]; abs += Math.abs(W[i]); }
  return { integral: sum * dx * dy, negativity: (abs * dx * dy - 1) / 2 };
}
