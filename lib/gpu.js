// WebGPU side of the Wigner bench.
//
// One compute pass writes the Wigner grid into a storage buffer; the render
// pass reads that same buffer for the surface height and colour, so the data
// never makes a round trip through JavaScript.

import { COMPUTE, COMPUTE_Q, SURFACE, FLAT, REDUCE, POST } from "./shaders.js?v=1.9.13";

export async function initGPU() {
  if (!navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return null;
  const device = await adapter.requestDevice();
  const info = adapter.info || {};
  return { device, adapter: info.description || info.vendor || "GPU" };
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

export function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, far * near * nf, 0,
  ]);
}

export function lookAt(eye, target, up) {
  const z = norm(sub(eye, target));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}

export function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
  }
  return o;
}

export function makeBench(gpu, canvas, { nx, ny, M, mesh = nx }) {
  const { device } = gpu;
  const format = navigator.gpu.getPreferredCanvasFormat();
  const context = canvas.getContext("webgpu");
  context.configure({ device, format, alphaMode: "opaque" });

  const uniform = (bytes) => device.createBuffer({
    size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const storage = (bytes, extra = 0) => device.createBuffer({
    size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extra,
  });

  const params = uniform(48);
  const cam = uniform(160);
  const rhoRe = storage(M * M * 4);
  const rhoIm = storage(M * M * 4);
  const tabA = storage(M * M * 4);
  const tabB = storage(M * M * 4);
  const tabS = storage(M * 4);
  const outW = device.createBuffer({
    size: nx * ny * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });

  const computePipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: COMPUTE }), entryPoint: "main" },
  });
  const reducePipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: REDUCE }), entryPoint: "main" },
  });
  const reduceParams = uniform(16);
  const reduceOut = device.createBuffer({
    size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const reduceRead = device.createBuffer({
    size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  device.queue.writeBuffer(reduceParams, 0, new Uint32Array([nx * ny, 0, 0, 0]));
  const reduceBind = device.createBindGroup({
    layout: reducePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: reduceParams } },
      { binding: 1, resource: { buffer: outW } },
      { binding: 2, resource: { buffer: reduceOut } },
    ],
  });
  const surfaceModule = device.createShaderModule({ code: SURFACE });
  const flatModule = device.createShaderModule({ code: FLAT });

  const depthFormat = "depth24plus";
  const sampleCount = 4;
  const surfacePipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: surfaceModule, entryPoint: "vs" },
    fragment: {
      module: surfaceModule,
      entryPoint: "fs",
      targets: [{
        format,
        blend: {
          color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
          alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
        },
      }],
    },
    primitive: { topology: "triangle-list", cullMode: "none", frontFace: "cw" },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: "less" },
    multisample: { count: sampleCount },
  });
  // same surface, but blended and without depth writes: the humps behind show
  // through instead of the whole thing just getting darker
  // Two-pass glass: back faces first, then front faces, both blended and
  // without depth writes. A height field has at most one fragment of each kind
  // per pixel, so this order is exact and nothing pops in front.
  const glassTargets = [{
    format,
    blend: {
      color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    },
  }];
  const glassBackPipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: surfaceModule, entryPoint: "vs" },
    fragment: { module: surfaceModule, entryPoint: "fs", targets: glassTargets },
    primitive: { topology: "triangle-list", cullMode: "front", frontFace: "cw" },
    multisample: { count: sampleCount },
  });
  // the front pass writes depth, so only the nearest front fragment blends:
  // that keeps near humps in front of far ones instead of smearing them
  const glassFrontPipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: surfaceModule, entryPoint: "vs" },
    fragment: { module: surfaceModule, entryPoint: "fs", targets: glassTargets },
    primitive: { topology: "triangle-list", cullMode: "back", frontFace: "cw" },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: "less" },
    multisample: { count: sampleCount },
  });

  const flatPipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: flatModule, entryPoint: "vs" },
    fragment: { module: flatModule, entryPoint: "fs", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
    multisample: { count: sampleCount },
  });

  const computeBind = device.createBindGroup({
    layout: computePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: params } },
      { binding: 1, resource: { buffer: rhoRe } },
      { binding: 2, resource: { buffer: rhoIm } },
      { binding: 3, resource: { buffer: tabA } },
      { binding: 4, resource: { buffer: tabB } },
      { binding: 5, resource: { buffer: tabS } },
      { binding: 6, resource: { buffer: outW } },
    ],
  });
  const computeQPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: COMPUTE_Q }), entryPoint: "main" },
  });
  const computeQBind = device.createBindGroup({
    layout: computeQPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: params } },
      { binding: 1, resource: { buffer: rhoRe } },
      { binding: 2, resource: { buffer: rhoIm } },
      { binding: 3, resource: { buffer: outW } },
    ],
  });
  const surfaceBind = device.createBindGroup({
    layout: surfacePipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: cam } }, { binding: 1, resource: { buffer: outW } }],
  });
  const glassBackBind = device.createBindGroup({
    layout: glassBackPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: cam } }, { binding: 1, resource: { buffer: outW } }],
  });
  const glassFrontBind = device.createBindGroup({
    layout: glassFrontPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: cam } }, { binding: 1, resource: { buffer: outW } }],
  });
  const flatBind = device.createBindGroup({
    layout: flatPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: cam } }, { binding: 1, resource: { buffer: outW } }],
  });

  // index buffer for the surface mesh; the mesh can be finer than the grid
  const quadsX = mesh - 1, quadsY = mesh - 1;
  const indices = new Uint32Array(quadsX * quadsY * 6);
  let p = 0;
  for (let y = 0; y < quadsY; y++) {
    for (let x = 0; x < quadsX; x++) {
      const a = y * mesh + x, b = a + 1, c = a + mesh, d = c + 1;
      indices[p++] = a; indices[p++] = c; indices[p++] = b;
      indices[p++] = b; indices[p++] = c; indices[p++] = d;
    }
  }
  const indexBuffer = device.createBuffer({
    size: indices.byteLength,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(indexBuffer, 0, indices);

  let depthTexture = null;
  let msaaTexture = null;
  let width = 0, height = 0;

  function resize(w, h) {
    if (w === width && h === height) return;
    width = w; height = h;
    canvas.width = w; canvas.height = h;
    if (depthTexture) depthTexture.destroy();
    if (msaaTexture) msaaTexture.destroy();
    depthTexture = device.createTexture({
      size: [w, h], format: depthFormat, sampleCount,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    msaaTexture = device.createTexture({
      size: [w, h], format, sampleCount,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  const paramData = new ArrayBuffer(48);
  const pU32 = new Uint32Array(paramData);
  const pF32 = new Float32Array(paramData);
  pU32[0] = M; pU32[1] = nx; pU32[2] = ny;
  pF32[8] = Math.SQRT2;
  pF32[9] = 1 / Math.PI;
  pF32[10] = 1 / (2 * Math.PI);

  const camData = new Float32Array(40);
  const light = norm([0.45, -0.35, 0.82]);

  function setTables(tables) {
    device.queue.writeBuffer(tabA, 0, Float32Array.from(tables.a));
    device.queue.writeBuffer(tabB, 0, Float32Array.from(tables.b));
    device.queue.writeBuffer(tabS, 0, Float32Array.from(tables.s));
  }

  function setState(re, im) {
    device.queue.writeBuffer(rhoRe, 0, re);
    device.queue.writeBuffer(rhoIm, 0, im);
  }

  function setGrid(x0, dx, y0, dy) {
    pF32[4] = x0; pF32[5] = dx; pF32[6] = y0; pF32[7] = dy;
    device.queue.writeBuffer(params, 0, paramData);
  }

  let lastLightAz = 0.8;
  let lastGrid = 0;
  let lightTheme = 0;
  let lastOpacity = 1;
  let clearColor = { r: 0.043, g: 0.055, b: 0.078, a: 1 };

  function setTheme(light) {
    lightTheme = light ? 1 : 0;
    clearColor = light
      ? { r: 0.86, g: 0.89, b: 0.94, a: 1 }
      : { r: 0.043, g: 0.055, b: 0.078, a: 1 };
  }
  function setCamera({ eye, target, fov, zScale, extent, lightAz = lastLightAz, gridOn = lastGrid, opacity = 1, checkerAngle = 0, checkerCells = 7, iso = 0, isoOn = 0, qMode = 0, qScale = 0.32 }) {
    lastLightAz = lightAz;
    lastGrid = gridOn;
    const aspect = width / Math.max(1, height);
    const view = lookAt(eye, target, [0, 0, 1]);
    const proj = perspective(fov, aspect, 0.05, 60);
    const vp = mul(proj, view);
    camData.set(vp, 0);
    camData.set([eye[0], eye[1], eye[2], 1], 16);
    camData.set([light[0], light[1], light[2], 0], 20);
    camData.set([zScale, nx, ny, extent], 24);
    camData.set([aspect, lightAz, gridOn ? checkerCells : 0, lightTheme], 28);
    lastOpacity = opacity;
    camData.set([mesh, opacity, checkerAngle, 0], 32);
    camData.set([iso, isoOn, qMode, qScale], 36);
    device.queue.writeBuffer(cam, 0, camData);
  }

  function frame(view, { compute = true, mode = "wigner" } = {}) {
    const encoder = device.createCommandEncoder();
    if (compute) {
      const pass0 = encoder.beginComputePass();
      pass0.setPipeline(mode === "q" ? computeQPipeline : computePipeline);
      pass0.setBindGroup(0, mode === "q" ? computeQBind : computeBind);
      pass0.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8));
      pass0.end();
    }

    const glass = view === "3d" && lastOpacity < 1;
    if (glass) {
      const msaaView = msaaTexture.createView();
      const p1 = encoder.beginRenderPass({
        colorAttachments: [{
          view: msaaView,
          clearValue: clearColor,
          loadOp: "clear", storeOp: "store",
        }],
      });
      p1.setIndexBuffer(indexBuffer, "uint32");
      p1.setPipeline(glassBackPipeline);
      p1.setBindGroup(0, glassBackBind);
      p1.drawIndexed(indices.length);
      p1.end();

      const p2 = encoder.beginRenderPass({
        colorAttachments: [{
          view: msaaView,
          resolveTarget: context.getCurrentTexture().createView(),
          clearValue: clearColor,
          loadOp: "load", storeOp: "store",
        }],
        depthStencilAttachment: {
          view: depthTexture.createView(),
          depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store",
        },
      });
      p2.setIndexBuffer(indexBuffer, "uint32");
      p2.setPipeline(glassFrontPipeline);
      p2.setBindGroup(0, glassFrontBind);
      p2.drawIndexed(indices.length);
      p2.end();
      device.queue.submit([encoder.finish()]);
      return;
    }

    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: msaaTexture.createView(),
        resolveTarget: context.getCurrentTexture().createView(),
        clearValue: clearColor,
        loadOp: "clear", storeOp: "store",
      }],
      depthStencilAttachment: view === "3d" ? {
        view: depthTexture.createView(),
        depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store",
      } : undefined,
    });
    pass.setBindGroup(0, view === "3d" ? surfaceBind : flatBind);
    pass.setPipeline(view === "3d" ? surfacePipeline : flatPipeline);
    if (view === "3d") {
      pass.setIndexBuffer(indexBuffer, "uint32");
      pass.drawIndexed(indices.length);
    } else {
      pass.draw(3);
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  async function readback() {
    const read = device.createBuffer({
      size: nx * ny * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outW, 0, read, 0, nx * ny * 4);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    read.destroy();
    return out;
  }

  async function reduce() {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(reducePipeline);
    pass.setBindGroup(0, reduceBind);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(reduceOut, 0, reduceRead, 0, 16);
    device.queue.submit([encoder.finish()]);
    await reduceRead.mapAsync(GPUMapMode.READ);
    const v = new Float32Array(reduceRead.getMappedRange().slice(0));
    reduceRead.unmap();
    return { min: v[0], max: v[1], sum: v[2], abs: v[3] };
  }

  function uploadW(values) {
    device.queue.writeBuffer(outW, 0, values);
  }

  return { device, context, resize, setTables, setState, setGrid, setCamera, setTheme, frame, readback, reduce, uploadW, nx, ny, M, mesh };
}
