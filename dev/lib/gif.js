// Minimal GIF89a writer for the recorder.
//
// One global 256-colour palette built from the first captured frame (median
// cut), a 32x32x32 lookup table for nearest colour, ordered 4x4 dithering, and
// LZW. Enough for a screen recording of this scene; no transparency, no local
// palettes, no interlace.
//
// The encoder is incremental: addFrame() quantises and compresses one frame and
// keeps only the compressed bytes, so a 150-frame 480x360 clip costs a couple of
// megabytes instead of a hundred.

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
const clamp255 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);

function medianCut(samples, maxColors) {
  const boxes = [samples];
  const score = (box) => {
    let rmin = 255, rmax = 0, gmin = 255, gmax = 0, bmin = 255, bmax = 0;
    for (const p of box) {
      if (p[0] < rmin) rmin = p[0];
      if (p[0] > rmax) rmax = p[0];
      if (p[1] < gmin) gmin = p[1];
      if (p[1] > gmax) gmax = p[1];
      if (p[2] < bmin) bmin = p[2];
      if (p[2] > bmax) bmax = p[2];
    }
    const dr = rmax - rmin, dg = gmax - gmin, db = bmax - bmin;
    // weight green a little more: the eye is most sensitive there
    const spread = Math.max(dr, dg * 1.2, db);
    const axis = spread === dr ? 0 : spread === dg * 1.2 ? 1 : 2;
    return { spread, axis };
  };
  while (boxes.length < maxColors) {
    let pick = -1, best = 0;
    for (let i = 0; i < boxes.length; i++) {
      if (boxes[i].length < 2) continue;
      const { spread } = score(boxes[i]);
      const s = spread * boxes[i].length;
      if (s > best) { best = s; pick = i; }
    }
    if (pick < 0) break;
    const box = boxes[pick];
    const { axis } = score(box);
    box.sort((a, b) => a[axis] - b[axis]);
    const mid = box.length >> 1;
    boxes.splice(pick, 1, box.slice(0, mid), box.slice(mid));
  }
  return boxes.map((box) => {
    let r = 0, g = 0, b = 0;
    for (const p of box) { r += p[0]; g += p[1]; b += p[2]; }
    const n = box.length || 1;
    return [Math.round(r / n), Math.round(g / n), Math.round(b / n)];
  });
}

function lzw(indices, minCodeSize) {
  const clear = 1 << minCodeSize;
  const end = clear + 1;
  const out = [];
  let bitBuf = 0, bitCount = 0;
  const emit = (code, size) => {
    bitBuf |= code << bitCount;
    bitCount += size;
    while (bitCount >= 8) {
      out.push(bitBuf & 0xff);
      bitBuf >>>= 8;
      bitCount -= 8;
    }
  };

  let dict = new Map();
  let next = end + 1;
  let size = minCodeSize + 1;
  emit(clear, size);
  let prefix = indices[0];
  for (let i = 1; i < indices.length; i++) {
    const k = indices[i];
    const key = (prefix << 8) | k;
    const found = dict.get(key);
    if (found !== undefined) {
      prefix = found;
      continue;
    }
    emit(prefix, size);
    if (next < 4096) {
      dict.set(key, next++);
      if (next > (1 << size) && size < 12) size++;
    } else {
      emit(clear, size);
      dict = new Map();
      next = end + 1;
      size = minCodeSize + 1;
    }
    prefix = k;
  }
  emit(prefix, size);
  emit(end, size);
  if (bitCount > 0) out.push(bitBuf & 0xff);
  return out;
}

export class GifWriter {
  constructor(width, height, delayCs = 8) {
    this.w = Math.max(1, Math.round(width));
    this.h = Math.max(1, Math.round(height));
    this.delay = Math.max(2, Math.round(delayCs));
    this.palette = null;
    this.lut = null;
    this.frames = [];
  }

  get frameCount() {
    return this.frames.length;
  }

  // Build the palette from one RGBA frame. Called once, on the first frame.
  setPalette(rgba, maxColors = 256) {
    const step = Math.max(1, Math.floor((this.w * this.h) / 12000));
    const samples = [];
    for (let i = 0, p = 0; i < this.w * this.h; i += step, p += 4 * step) {
      samples.push([rgba[p], rgba[p + 1], rgba[p + 2]]);
    }
    this.palette = medianCut(samples, maxColors);
    while (this.palette.length < maxColors) this.palette.push([0, 0, 0]);

    // 32^3 nearest-colour table, built once: 8.4M comparisons, a few ms
    const pal = this.palette;
    this.lut = new Uint8Array(32768);
    for (let r = 0; r < 32; r++) {
      const rr = (r << 3) | 4;
      for (let g = 0; g < 32; g++) {
        const gg = (g << 3) | 4;
        for (let b = 0; b < 32; b++) {
          const bb = (b << 3) | 4;
          let best = 0, bestD = Infinity;
          for (let k = 0; k < pal.length; k++) {
            const dr = rr - pal[k][0], dg = gg - pal[k][1], db = bb - pal[k][2];
            const d = dr * dr + dg * dg * 1.4 + db * db * 0.8;
            if (d < bestD) { bestD = d; best = k; }
          }
          this.lut[(r << 10) | (g << 5) | b] = best;
        }
      }
    }
  }

  addFrame(rgba, dither = 8) {
    if (!this.palette) this.setPalette(rgba);
    const { w, h, lut } = this;
    const n = w * h;
    const idx = new Uint8Array(n);
    for (let y = 0, i = 0, p = 0; y < h; y++) {
      for (let x = 0; x < w; x++, i++, p += 4) {
        const d = dither ? (BAYER[((y & 3) << 2) | (x & 3)] / 16 - 0.5) * dither : 0;
        const r = clamp255(rgba[p] + d);
        const g = clamp255(rgba[p + 1] + d);
        const b = clamp255(rgba[p + 2] + d);
        idx[i] = lut[((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)];
      }
    }
    this.frames.push(lzw(idx, 8));
  }

  finish() {
    const parts = [];
    const head = new Uint8Array(13 + 768);
    head.set([0x47, 0x49, 0x46, 0x38, 0x39, 0x61], 0); // GIF89a
    head[6] = this.w & 0xff;
    head[7] = (this.w >> 8) & 0xff;
    head[8] = this.h & 0xff;
    head[9] = (this.h >> 8) & 0xff;
    head[10] = 0xf7; // global colour table, 8 bits per channel
    head[11] = 0;
    head[12] = 0;
    for (let i = 0; i < 256; i++) {
      const c = this.palette[i] || [0, 0, 0];
      head[13 + i * 3] = c[0];
      head[14 + i * 3] = c[1];
      head[15 + i * 3] = c[2];
    }
    parts.push(head);

    const name = "NETSCAPE2.0";
    const loop = new Uint8Array(3 + name.length + 5);
    loop[0] = 0x21; loop[1] = 0xff; loop[2] = name.length;
    for (let i = 0; i < name.length; i++) loop[3 + i] = name.charCodeAt(i);
    loop[3 + name.length] = 0x03;
    loop[4 + name.length] = 0x01;
    loop[5 + name.length] = 0;
    loop[6 + name.length] = 0;
    loop[7 + name.length] = 0;
    parts.push(loop);

    for (const data of this.frames) {
      parts.push(new Uint8Array([
        0x21, 0xf9, 0x04, 0x00, this.delay & 0xff, (this.delay >> 8) & 0xff, 0x00, 0x00,
        0x2c, 0x00, 0x00, 0x00, 0x00,
        this.w & 0xff, (this.w >> 8) & 0xff,
        this.h & 0xff, (this.h >> 8) & 0xff,
        0x00, 8,
      ]));
      for (let i = 0; i < data.length; i += 255) {
        const chunk = data.slice(i, i + 255);
        parts.push(new Uint8Array([chunk.length]));
        parts.push(Uint8Array.from(chunk));
      }
      parts.push(new Uint8Array([0]));
    }
    parts.push(new Uint8Array([0x3b]));

    let total = 0;
    for (const p of parts) total += p.length;
    const out = new Uint8Array(total);
    let at = 0;
    for (const p of parts) { out.set(p, at); at += p.length; }
    return out;
  }
}
