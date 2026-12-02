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

// Squeezed vacuum, defined exactly the way qutip defines it:
//
//   qt.squeeze(N, z) * qt.basis(N, 0),  z = r e^{i theta}
//
// which is exp(0.5 z* a^2 - 0.5 z a^dag^2) |0> with a^2 and a^dag^2 *truncated*
// at N levels. That is not the same as the textbook closed form
// (1/sqrt(cosh r)) sum (-e^{i theta} tanh r)^m sqrt((2m)!)/(2^m m!) |2m>:
// truncating the exact state loses its tail (norm 0.955 at N=40, r=2), while
// the exponential of the truncated generator stays unitary, and at N=40, r=2
// the two differ by 0.09 in amplitude. The demo quotes parity against qutip,
// so the truncated generator it is.
//
// The generator only couples even levels, so it is exponentiated on the
// N/2-dimensional even subspace. For a real r that subspace is real and
// antisymmetric; a complex z is just the theta rotation
//
//   psi(theta)_n = e^{i theta n / 2} psi(0)_n
//
// which follows from R(theta) a R(theta)^dag = e^{i theta} a with
// R = exp(-i theta n). Verified against qutip to 2e-15.
export function squeezed(N, r, theta = 0) {
  const M = Math.ceil(N / 2);
  const v = squeezeEven(N, M, r);
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let m = 0; m < M; m++) {
    const n = 2 * m;
    const phase = theta * m;
    re[n] = v[m] * Math.cos(phase);
    im[n] = v[m] * Math.sin(phase);
  }
  return { re, im };
}

// exp(A) e_0 for the real antisymmetric A with A[m][m+1] = r/2 sqrt((2m+1)(2m+2)).
// Scaling and squaring: ||A/2^s|| <= 1/2, 18 Taylor terms (error < 1e-20), then
// s squarings. The matrix is 40x40 for N=80, so this is a few milliseconds.
function squeezeEven(N, M, r) {
  const A = new Float64Array(M * M);
  for (let m = 0; m + 1 < M; m++) {
    const v = 0.5 * r * Math.sqrt((2 * m + 1) * (2 * m + 2));
    A[m * M + m + 1] = v;
    A[(m + 1) * M + m] = -v;
  }

  let norm = 0;
  for (let i = 0; i < M; i++) {
    let sum = 0;
    for (let j = 0; j < M; j++) sum += Math.abs(A[i * M + j]);
    norm = Math.max(norm, sum);
  }
  let squarings = 0;
  for (let scaled = norm; scaled > 0.5; scaled /= 2) squarings++;
  const inv = 2 ** -squarings;

  // E = sum_k (A/2^s)^k / k!
  let E = new Float64Array(M * M);
  let term = new Float64Array(M * M);
  for (let i = 0; i < M; i++) { E[i * M + i] = 1; term[i * M + i] = 1; }
  const B = new Float64Array(M * M);
  for (let i = 0; i < M * M; i++) B[i] = A[i] * inv;
  for (let k = 1; k <= 18; k++) {
    term = matmul(term, B, M);
    const f = 1 / k;
    for (let i = 0; i < M * M; i++) { term[i] *= f; E[i] += term[i]; }
  }
  for (let s = 0; s < squarings; s++) E = matmul(E, E, M);

  const out = new Float64Array(M);
  for (let i = 0; i < M; i++) out[i] = E[i * M];
  return out;
}

function matmul(a, b, n) {
  const out = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const row = i * n;
    for (let k = 0; k < n; k++) {
      const aik = a[row + k];
      if (aik === 0) continue;
      const brow = k * n;
      for (let j = 0; j < n; j++) out[row + j] += aik * b[brow + j];
    }
  }
  return out;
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
