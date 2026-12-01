// States and evolution for the Wigner bench.
//
// A state is a pair of Float64Arrays (real and imaginary amplitudes) in the
// Fock basis, truncated at N levels. Everything here is plain f64 on the CPU:
// it is cheap (N is 40) and it keeps the state exact, while the expensive part
// (the Wigner transform) goes to the GPU.

export function coherent(N, alpha) {
  const re = new Float64Array(N), im = new Float64Array(N);
  // c_n = exp(-|alpha|^2/2) alpha^n / sqrt(n!), built by recurrence so that
  // large alpha does not overflow the intermediate powers
  let mag = Math.exp(-(alpha * alpha) / 2);
  for (let n = 0; n < N; n++) {
    re[n] = mag;
    mag *= alpha / Math.sqrt(n + 1);
  }
  return { re, im };
}

export function fock(N, k) {
  const re = new Float64Array(N), im = new Float64Array(N);
  if (k >= 0 && k < N) re[k] = 1;
  return { re, im };
}

// (|alpha> + |-alpha>) / sqrt(2)
export function cat(N, alpha) {
  const a = coherent(N, alpha);
  const b = coherent(N, -alpha);
  const s = Math.SQRT1_2;
  for (let n = 0; n < N; n++) { a.re[n] = (a.re[n] + b.re[n]) * s; a.im[n] = (a.im[n] + b.im[n]) * s; }
  // <alpha|-alpha> is not zero, so the sum is not exactly normalised
  return normalize(a);
}

export function normalize(state) {
  let norm = 0;
  for (let n = 0; n < state.re.length; n++) norm += state.re[n] ** 2 + state.im[n] ** 2;
  norm = Math.sqrt(norm);
  if (norm > 0) for (let n = 0; n < state.re.length; n++) { state.re[n] /= norm; state.im[n] /= norm; }
  return state;
}

// H = chi * n^2, so each Fock level only picks up a phase.
export function kerr(state, chiT) {
  const N = state.re.length;
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    const phase = -chiT * n * n;
    const c = Math.cos(phase), s = Math.sin(phase);
    re[n] = state.re[n] * c - state.im[n] * s;
    im[n] = state.re[n] * s + state.im[n] * c;
  }
  return { re, im };
}

export function density(state) {
  const N = state.re.length;
  const re = new Float64Array(N * N), im = new Float64Array(N * N);
  for (let n = 0; n < N; n++) {
    const rn = state.re[n], inn = state.im[n];
    for (let m = 0; m < N; m++) {
      const i = n * N + m;
      re[i] = rn * state.re[m] + inn * state.im[m];
      im[i] = inn * state.re[m] - rn * state.im[m];
    }
  }
  return { re, im };
}

export function moments(state) {
  let n1 = 0, n2 = 0, norm = 0;
  for (let n = 0; n < state.re.length; n++) {
    const p = state.re[n] ** 2 + state.im[n] ** 2;
    norm += p; n1 += n * p; n2 += n * n * p;
  }
  const mean = n1 / norm;
  return { mean, variance: n2 / norm - mean * mean, norm };
}

export const MODELS = {
  kerr: { label: "Kerr", hamiltonian: "H = chi * n^2" },
};
