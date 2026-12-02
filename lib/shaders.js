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

export const SURFACE = /* wgsl */ `
struct Cam {
  viewProj: mat4x4<f32>,
  eye: vec4<f32>,
  light: vec4<f32>,
  params: vec4<f32>,   // zScale, nx, ny, extent
  misc: vec4<f32>,     // aspect, light azimuth, grid overlay, unused
};

@group(0) @binding(0) var<uniform> C: Cam;
@group(0) @binding(1) var<storage, read> W: array<f32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) value: f32,
};

fn colorFor(w: f32) -> vec3<f32> {
  let t = clamp(w / 0.32, -1.0, 1.0);
  let a = pow(abs(t), 0.85);
  let pos = vec3<f32>(1.00, 0.58, 0.16);
  let neg = vec3<f32>(0.18, 0.55, 1.00);
  let zero = vec3<f32>(0.06, 0.07, 0.10);
  return mix(zero, select(neg, pos, t >= 0.0), a);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VSOut {
  let nx = u32(C.params.y);
  let ny = u32(C.params.z);
  let ix = vi % nx;
  let iy = vi / nx;
  let ext = C.params.w;
  let u = f32(ix) / f32(nx - 1u);
  let v = f32(iy) / f32(ny - 1u);

  let w = W[vi];
  let z = w * C.params.x;
  let x = (u - 0.5) * 2.0 * ext;
  let y = (v - 0.5) * 2.0 * ext;

  let ixm = max(i32(ix) - 1, 0);
  let ixp = min(i32(ix) + 1, i32(nx) - 1);
  let iym = max(i32(iy) - 1, 0);
  let iyp = min(i32(iy) + 1, i32(ny) - 1);
  let wl = W[iy * nx + u32(ixm)];
  let wr = W[iy * nx + u32(ixp)];
  let wd = W[u32(iym) * nx + ix];
  let wu = W[u32(iyp) * nx + ix];

  let step = 2.0 * ext / f32(nx - 1u);
  let dzdx = (wr - wl) * C.params.x / (2.0 * step);
  let dzdy = (wu - wd) * C.params.x / (2.0 * step);
  let n = normalize(vec3<f32>(-dzdx, -dzdy, 1.0));

  var o: VSOut;
  o.pos = C.viewProj * vec4<f32>(x, y, z, 1.0);
  o.world = vec3<f32>(x, y, z);
  o.normal = n;
  o.value = w;
  return o;
}

@fragment
fn fs(i: VSOut) -> @location(0) vec4<f32> {
  let n = normalize(i.normal);
  let az = C.misc.y;
  let el = 0.72;
  let l = normalize(vec3<f32>(cos(az) * cos(el), sin(az) * cos(el), sin(el)));
  let v = normalize(C.eye.xyz - i.world);
  let diff = max(dot(n, l), 0.0);
  let h = normalize(l + v);
  let spec = pow(max(dot(n, h), 0.0), 56.0);
  let base = colorFor(i.value);
  let fill = max(dot(n, normalize(vec3<f32>(-l.x, -l.y, 0.5))), 0.0) * 0.18;
  let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
  var c = base * (0.22 + 0.78 * diff + fill) + vec3<f32>(spec * 0.7) + base * rim * 0.35;

  // optional grid laid over the surface: thin lines every 1/7 of the plate
  if (C.misc.z > 0.5) {
    let p = i.world.xy * 7.0;
    let f = abs(fract(p) - 0.5);
    let d = min(f.x, f.y);
    let wd = max(fwidth(p.x), fwidth(p.y));
    let line = 1.0 - smoothstep(0.0, max(wd * 1.6, 0.02), d);
    c = mix(c, vec3<f32>(0.62, 0.68, 0.8) * (0.35 + 0.45 * diff), line * 0.55);
  }

  return vec4<f32>(c, 1.0);
}
`;

export const FLAT = /* wgsl */ `
struct Cam {
  viewProj: mat4x4<f32>,
  eye: vec4<f32>,
  light: vec4<f32>,
  params: vec4<f32>,   // zScale, nx, ny, extent
  misc: vec4<f32>,     // aspect, light azimuth, grid overlay, unused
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

fn colorFor(w: f32) -> vec3<f32> {
  let t = clamp(w / 0.32, -1.0, 1.0);
  let a = pow(abs(t), 0.85);
  let pos = vec3<f32>(1.00, 0.58, 0.16);
  let neg = vec3<f32>(0.18, 0.55, 1.00);
  let zero = vec3<f32>(0.06, 0.07, 0.10);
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

  var c = colorFor(w) + vec3<f32>(line);
  if (!inside) { c = vec3<f32>(0.043, 0.055, 0.078); }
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
