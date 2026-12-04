// WGSL sources for the Wigner bench.
//
// The compute shader is a line-by-line port of qutip.wigner's clenshaw
// recursion (qutip/wigner.py, _wigner_clenshaw + _wig_laguerre_val). The
// coefficient tables are built on the CPU in f64 and passed in as f32, so the
// shader does no square roots in its inner loop.

export const COMPUTE = /* wgsl */ `
struct Params {
  M: u32,
  nx: u32,
  ny: u32,
  _pad: u32,
  x0: f32,
  dx: f32,
  y0: f32,
  dy: f32,
  g: f32,
  pref: f32,
  _pad2: f32,
  _pad3: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rhoRe: array<f32>;
@group(0) @binding(2) var<storage, read> rhoIm: array<f32>;
@group(0) @binding(3) var<storage, read> tabA: array<f32>;
@group(0) @binding(4) var<storage, read> tabB: array<f32>;
@group(0) @binding(5) var<storage, read> tabS: array<f32>;
@group(0) @binding(6) var<storage, read_write> outW: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= P.nx || gid.y >= P.ny) { return; }
  let M = P.M;
  let x = P.x0 + f32(gid.x) * P.dx;
  let y = P.y0 + f32(gid.y) * P.dy;
  let a2r = P.g * x;
  let a2i = P.g * y;
  let B = a2r * a2r + a2i * a2i;

  var w0r = 2.0 * rhoRe[M - 1u];
  var w0i = 2.0 * rhoIm[M - 1u];

  var L: u32 = M - 2u;
  loop {
    let len = M - L;
    let scale = select(2.0, 1.0, L == 0u);

    var y0r: f32;
    var y0i: f32;
    var y1r: f32 = 0.0;
    var y1i: f32 = 0.0;

    if (len == 1u) {
      y0r = scale * rhoRe[L];
      y0i = scale * rhoIm[L];
    } else if (len == 2u) {
      y0r = scale * rhoRe[L];
      y0i = scale * rhoIm[L];
      let j = M + 1u + L;
      y1r = scale * rhoRe[j];
      y1i = scale * rhoIm[j];
    } else {
      var j = len - 2u;
      y0r = scale * rhoRe[j * M + j + L];
      y0i = scale * rhoIm[j * M + j + L];
      j = len - 1u;
      y1r = scale * rhoRe[j * M + j + L];
      y1i = scale * rhoIm[j * M + j + L];

      var k = len;
      for (var i: u32 = 3u; i <= len; i = i + 1u) {
        k = k - 1u;
        let ta = tabA[L * M + k];
        let tb = tabB[L * M + k];
        let t = (f32(L) + 2.0 * f32(k) - 1.0 - B) * tb;
        let jj = len - i;
        let cr = scale * rhoRe[jj * M + jj + L];
        let ci = scale * rhoIm[jj * M + jj + L];
        let n0r = cr - y1r * ta;
        let n0i = ci - y1i * ta;
        let n1r = y0r - y1r * t;
        let n1i = y0i - y1i * t;
        y0r = n0r;
        y0i = n0i;
        y1r = n1r;
        y1i = n1i;
      }
    }

    let s = tabS[L];
    let tf = (f32(L) + 1.0 - B) * s;
    y0r = y0r - y1r * tf;
    y0i = y0i - y1i * tf;

    let p0r = w0r;
    let p0i = w0i;
    w0r = y0r + (p0r * a2r - p0i * a2i) * s;
    w0i = y0i + (p0r * a2i + p0i * a2r) * s;

    if (L == 0u) { break; }
    L = L - 1u;
  }

  outW[gid.y * P.nx + gid.x] = w0r * exp(-B * 0.5) * P.pref;
}
`;

// The surface mesh is independent of the physics grid: it is sampled from the
// W buffer with a Catmull-Rom cubic, so a 128x128 computation still renders as
// a smooth surface instead of 128 facets.
export const COMPUTE_Q = /* wgsl */ `
// Husimi Q on the same grid and with the same convention as qutip.qfunc:
// Q(x,y) = (1 / 2*pi) |<alpha|psi>|^2, alpha = 0.5 * g * (x + i*y).
struct Params {
  M: u32,
  nx: u32,
  ny: u32,
  _pad: u32,
  x0: f32,
  dx: f32,
  y0: f32,
  dy: f32,
  g: f32,
  prefW: f32,
  prefQ: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> psiRe: array<f32>;
@group(0) @binding(2) var<storage, read> psiIm: array<f32>;
@group(0) @binding(3) var<storage, read_write> outQ: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= P.nx || gid.y >= P.ny) { return; }
  let x = P.x0 + f32(gid.x) * P.dx;
  let y = P.y0 + f32(gid.y) * P.dy;
  let ar = 0.5 * P.g * x;
  let ai = 0.5 * P.g * y;
  let norm2 = ar * ar + ai * ai;

  // c_n = exp(-|alpha|^2/2) alpha^n / sqrt(n!)
  var cr = exp(-0.5 * norm2);
  var ci = 0.0;
  var sr = 0.0;
  var si = 0.0;
  for (var n: u32 = 0u; n < P.M; n = n + 1u) {
    let pr = psiRe[n];
    let pi = psiIm[n];
    // sum += psi_n * conj(c_n)
    sr += pr * cr + pi * ci;
    si += pi * cr - pr * ci;
    if (n + 1u < P.M) {
      let inv = 1.0 / sqrt(f32(n + 1u));
      let nr = (cr * ar - ci * ai) * inv;
      let ni = (cr * ai + ci * ar) * inv;
      cr = nr;
      ci = ni;
    }
  }
  outQ[gid.y * P.nx + gid.x] = (sr * sr + si * si) * P.prefQ;
}
`;

export const SURFACE = /* wgsl */ `
struct Cam {
  viewProj: mat4x4<f32>,
  eye: vec4<f32>,
  light: vec4<f32>,
  params: vec4<f32>,   // zScale, nx, ny, extent
  misc: vec4<f32>,     // aspect, light azimuth, checkerboard, unused
  mesh: vec4<f32>,     // mesh resolution, opacity, checker angle, unused
  extra: vec4<f32>,    // iso value, iso on, unused, unused
};

@group(0) @binding(0) var<uniform> C: Cam;
@group(0) @binding(1) var<storage, read> W: array<f32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) value: f32,
};

fn tap(x: i32, y: i32) -> f32 {
  let nx = i32(C.params.y);
  let ny = i32(C.params.z);
  let cx = clamp(x, 0, nx - 1);
  let cy = clamp(y, 0, ny - 1);
  return W[u32(cy * nx + cx)];
}

fn cr(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
  let t2 = t * t;
  let t3 = t2 * t;
  return 0.5 * (2.0 * p1 + (-p0 + p2) * t
    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
}

fn sampleCubic(x: f32, y: f32) -> f32 {
  let x0 = i32(floor(x));
  let y0 = i32(floor(y));
  let tx = x - f32(x0);
  let ty = y - f32(y0);
  var rows: array<f32, 4>;
  for (var j: i32 = 0; j < 4; j = j + 1) {
    rows[j] = cr(
      tap(x0 - 1, y0 + j - 1), tap(x0, y0 + j - 1),
      tap(x0 + 1, y0 + j - 1), tap(x0 + 2, y0 + j - 1), tx);
  }
  return cr(rows[0], rows[1], rows[2], rows[3], ty);
}

fn colorFor(w: f32, light: f32) -> vec3<f32> {
  // Q is a non-negative probability density: use a separate teal-to-gold
  // palette and a scale supplied by the app instead of the signed W map.
  if (C.extra.z > 0.5) {
    let t = clamp(w / max(C.extra.w, 1e-6), 0.0, 1.0);
    let a = pow(t, 0.72);
    let high = mix(vec3<f32>(0.10, 0.55, 0.95), vec3<f32>(1.00, 0.86, 0.40), a);
    let zero = mix(vec3<f32>(0.06, 0.07, 0.10), vec3<f32>(0.97, 0.975, 0.985), light);
    return mix(zero, high, a);
  }
  let t = clamp(w / 0.32, -1.0, 1.0);
  // the light theme needs more saturation at small |W|, otherwise the fringes
  // wash out against a pale background
  let a = pow(abs(t), mix(0.85, 0.6, light));
  let pos = mix(vec3<f32>(1.00, 0.58, 0.16), vec3<f32>(0.87, 0.34, 0.06), light);
  let neg = mix(vec3<f32>(0.18, 0.55, 1.00), vec3<f32>(0.10, 0.36, 0.80), light);
  let zero = mix(vec3<f32>(0.06, 0.07, 0.10), vec3<f32>(0.97, 0.975, 0.985), light);
  return mix(zero, select(neg, pos, t >= 0.0), a);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VSOut {
  let mesh = u32(C.mesh.x);
  let nx = i32(C.params.y);
  let ext = C.params.w;
  let zScale = C.params.x;

  let ix = vi % mesh;
  let iy = vi / mesh;
  let u = f32(ix) / f32(mesh - 1u);
  let v = f32(iy) / f32(mesh - 1u);
  let gx = u * f32(nx - 1);
  let gy = v * f32(nx - 1);

  let w = sampleCubic(gx, gy);
  let e = 0.7;
  let wx = sampleCubic(gx + e, gy);
  let wy = sampleCubic(gx, gy + e);
  let step = 2.0 * ext / f32(nx - 1);
  let dzdx = (wx - w) * zScale / (e * step);
  let dzdy = (wy - w) * zScale / (e * step);
  let n = normalize(vec3<f32>(-dzdx, -dzdy, 1.0));

  var o: VSOut;
  o.pos = C.viewProj * vec4<f32>((u - 0.5) * 2.0 * ext, (v - 0.5) * 2.0 * ext, w * zScale, 1.0);
  o.world = vec3<f32>((u - 0.5) * 2.0 * ext, (v - 0.5) * 2.0 * ext, w * zScale);
  o.normal = n;
  o.value = w;
  return o;
}

fn shade(i: VSOut) -> vec3<f32> {
  let n = normalize(i.normal);
  let az = C.misc.y;
  let el = 0.72;
  let l = normalize(vec3<f32>(cos(az) * cos(el), sin(az) * cos(el), sin(el)));
  let v = normalize(C.eye.xyz - i.world);
  let diff = max(dot(n, l), 0.0);
  let h = normalize(l + v);
  let spec = pow(max(dot(n, h), 0.0), 18.0);
  let base = colorFor(i.value, C.misc.w);
  let fill = max(dot(n, normalize(vec3<f32>(-l.x, -l.y, 0.5))), 0.0) * 0.18;
  let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
  var c = base * (0.22 + 0.78 * diff + fill) + vec3<f32>(spec * 0.26) + base * rim * 0.35;

  // checkerboard painted on the surface: it deforms with the plate, so it is a
  // grid in phase space rather than one on the screen
  if (C.misc.z > 0.5) {
    // fixed: under H = chi*n^2 the figures shear (each photon number turns at
    // 2*chi*n), they do not rotate rigidly, so a turning grid would lie. The
    // angle stays in the uniform for experiments and is 0 from the app.
    let a = C.mesh.z;
    let ca = cos(a);
    let sa = sin(a);
    let pr = vec2<f32>(ca * i.world.x - sa * i.world.y, sa * i.world.x + ca * i.world.y);
    let p = pr * C.misc.z;
    let cell = floor(p);
    let parity = select(0.0, 1.0, (i32(cell.x) + i32(cell.y)) % 2 == 0);
    let f = fract(p);
    let wd = max(fwidth(p.x), fwidth(p.y));
    let edge = 1.0 - smoothstep(0.0, wd * 1.5, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
    let mixv = mix(parity, 0.5, edge);
    c = mix(c, c * 0.55 + vec3<f32>(0.05, 0.07, 0.10), mixv * 0.45);
  }

  // iso line at the height the cursor points at
  if (C.extra.y > 0.5) {
    let dv = abs(i.value - C.extra.x) / max(fwidth(i.value), 1e-6);
    let line = 1.0 - smoothstep(0.0, 1.6, dv);
    c = mix(c, vec3<f32>(1.0, 0.96, 0.8), line * 0.5);
  }

  return c;
}

@fragment
fn fs(i: VSOut) -> @location(0) vec4<f32> {
  return vec4<f32>(shade(i), C.mesh.y);
}

struct OitOut {
  @location(0) accum: vec4<f32>,
  @location(1) reveal: vec4<f32>,
};

// weighted blended OIT: order independent, so the humps never pop in front
@fragment
fn fsOit(i: VSOut) -> OitOut {
  let c = shade(i);
  let alpha = C.mesh.y;
  let dist = length(C.eye.xyz - i.world);
  let w = alpha * exp(-2.5 * dist);
  var o: OitOut;
  o.accum = vec4<f32>(c * alpha * w, alpha * w);
  o.reveal = vec4<f32>(alpha, alpha, alpha, alpha);
  return o;
}
`;

export const POST = /* wgsl */ `
struct PostCam { bg: vec4<f32> };
@group(0) @binding(0) var<uniform> P: PostCam;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var accumTex: texture_2d<f32>;
@group(0) @binding(3) var revealTex: texture_2d<f32>;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var o: VOut;
  o.pos = vec4<f32>(p[vi], 0.0, 1.0);
  o.uv = (p[vi] + vec2<f32>(1.0, 1.0)) * 0.5;
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
  let a = textureSample(accumTex, samp, i.uv);
  let r = textureSample(revealTex, samp, i.uv).r;
  let col = a.rgb / max(a.a, 1e-4);
  let alpha = clamp(1.0 - r, 0.0, 1.0);
  return vec4<f32>(mix(P.bg.rgb, col, alpha), 1.0);
}
`;

export const FLAT = /* wgsl */ `
struct Cam {
  viewProj: mat4x4<f32>,
  eye: vec4<f32>,
  light: vec4<f32>,
  params: vec4<f32>,   // zScale, nx, ny, extent
  misc: vec4<f32>,     // aspect, light azimuth, checkerboard, unused
  mesh: vec4<f32>,     // mesh resolution, opacity, checker angle, unused
  extra: vec4<f32>,    // iso value, iso on, unused, unused
};

@group(0) @binding(0) var<uniform> C: Cam;
@group(0) @binding(1) var<storage, read> W: array<f32>;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var o: VOut;
  o.pos = vec4<f32>(p[vi], 0.0, 1.0);
  o.uv = (p[vi] + vec2<f32>(1.0, 1.0)) * 0.5;
  return o;
}

fn sampleW(uv: vec2<f32>) -> f32 {
  let nx = u32(C.params.y);
  let ny = u32(C.params.z);
  let fx = clamp(uv.x, 0.0, 1.0) * f32(nx - 1u);
  let fy = clamp(uv.y, 0.0, 1.0) * f32(ny - 1u);
  let x0 = u32(floor(fx));
  let y0 = u32(floor(fy));
  let x1 = min(x0 + 1u, nx - 1u);
  let y1 = min(y0 + 1u, ny - 1u);
  let tx = fx - f32(x0);
  let ty = fy - f32(y0);
  let a = W[y0 * nx + x0];
  let b = W[y0 * nx + x1];
  let c = W[y1 * nx + x0];
  let d = W[y1 * nx + x1];
  return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

fn colorFor(w: f32, light: f32) -> vec3<f32> {
  // Q is a non-negative probability density: use a separate teal-to-gold
  // palette and a scale supplied by the app instead of the signed W map.
  if (C.extra.z > 0.5) {
    let t = clamp(w / max(C.extra.w, 1e-6), 0.0, 1.0);
    let a = pow(t, 0.72);
    let high = mix(vec3<f32>(0.10, 0.55, 0.95), vec3<f32>(1.00, 0.86, 0.40), a);
    let zero = mix(vec3<f32>(0.06, 0.07, 0.10), vec3<f32>(0.97, 0.975, 0.985), light);
    return mix(zero, high, a);
  }
  let t = clamp(w / 0.32, -1.0, 1.0);
  // the light theme needs more saturation at small |W|, otherwise the fringes
  // wash out against a pale background
  let a = pow(abs(t), mix(0.85, 0.6, light));
  let pos = mix(vec3<f32>(1.00, 0.58, 0.16), vec3<f32>(0.87, 0.34, 0.06), light);
  let neg = mix(vec3<f32>(0.18, 0.55, 1.00), vec3<f32>(0.10, 0.36, 0.80), light);
  let zero = mix(vec3<f32>(0.06, 0.07, 0.10), vec3<f32>(0.97, 0.975, 0.985), light);
  return mix(zero, select(neg, pos, t >= 0.0), a);
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
  var uv = i.uv;
  if (C.misc.x > 1.0) { uv.x = (uv.x - 0.5) * C.misc.x + 0.5; }
  else { uv.y = (uv.y - 0.5) / max(C.misc.x, 1e-4) + 0.5; }

  let inside = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
  let w = sampleW(clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)));

  // thin isolines every 0.05, the way a paper figure is usually drawn;
  // skipped where the field is flat, otherwise the whole zero region is a line
  let level = w / 0.05;
  let grad = fwidth(level);
  let d = abs(fract(level + 0.5) - 0.5) / max(grad, 1e-5);
  let line = clamp(1.0 - d, 0.0, 1.0) * 0.13 * smoothstep(0.02, 0.15, grad);

  var c = colorFor(w, C.misc.w) + vec3<f32>(line);
  if (!inside) { c = mix(vec3<f32>(0.043, 0.055, 0.078), vec3<f32>(0.86, 0.89, 0.94), C.misc.w); }
  return vec4<f32>(c, 1.0);
}
`;

export const REDUCE = /* wgsl */ `
struct RP { n: u32, pad0: u32, pad1: u32, pad2: u32 };

@group(0) @binding(0) var<uniform> P: RP;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

var<workgroup> shMin: array<f32, 256>;
var<workgroup> shMax: array<f32, 256>;
var<workgroup> shSum: array<f32, 256>;
var<workgroup> shAbs: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var mn: f32 = 1e30;
  var mx: f32 = -1e30;
  var sum: f32 = 0.0;
  var ab: f32 = 0.0;
  var i: u32 = li;
  loop {
    if (i >= P.n) { break; }
    let v = W[i];
    mn = min(mn, v);
    mx = max(mx, v);
    sum = sum + v;
    ab = ab + abs(v);
    i = i + 256u;
  }
  shMin[li] = mn;
  shMax[li] = mx;
  shSum[li] = sum;
  shAbs[li] = ab;
  workgroupBarrier();

  for (var s: u32 = 128u; s > 0u; s = s / 2u) {
    if (li < s) {
      shMin[li] = min(shMin[li], shMin[li + s]);
      shMax[li] = max(shMax[li], shMax[li + s]);
      shSum[li] = shSum[li] + shSum[li + s];
      shAbs[li] = shAbs[li] + shAbs[li + s];
    }
    workgroupBarrier();
  }

  if (li == 0u) {
    out[0] = shMin[0];
    out[1] = shMax[0];
    out[2] = shSum[0];
    out[3] = shAbs[0];
  }
}
`;
