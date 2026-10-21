// Vision II (package k-vis2): tiny, self-contained vision models for the L13/L15 lessons
// feature-visualization, object-detection, segmentation, adversarial-examples and self-supervised.
// Everything is plain Float32Array code with hand-written backward passes so the browser can run
// the real algorithms live (gradient ascent, FGSM/PGD, sliding-window detection + NMS, U-Net
// inference, masked-patch reconstruction, SimCLR training).
//
// Self-contained on purpose (no imports): scripts/ml/train-vision2.mjs imports this file directly
// with Node's type stripping, so it must not use extension-less relative imports.
//
// Contents
//  1. RNG, shape renderer (signed-distance strokes) and procedural datasets
//  2. Layers: 3×3 same conv, 1×1 conv, ReLU, 2×2 max-pool, nearest upsample, dense (+ backward)
//  3. Parameter layouts (one flat Float32Array per model) + Adam + float16 (de)serialisation
//  4. ShapeNet classifier (20×20 → 5 classes) with input gradients: feature viz, FGSM, PGD
//  5. Detection: IoU, greedy NMS trace, sliding-window detector, anchors, average precision
//  6. Tiny U-Net (32×32 → 5 classes per pixel), with and without skip connections
//  7. Masked-patch autoencoder (MAE-style objective, MLP body)
//  8. SimCLR: augmented views, NT-Xent loss and gradient, a 2-D encoder trained live

// ============================================================ 1. RNG, shapes, datasets

export type Rng = () => number;

/** mulberry32 seeded PRNG in [0, 1). */
export function rng32(seed: number): Rng {
  let a = seed >>> 0 || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function gauss(r: Rng): number {
  const u = Math.max(r(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}
const uni = (r: Rng, a: number, b: number) => a + (b - a) * r();
const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);

/** Shape kinds 0–3; class 4 of the classifier is "nothing". */
export const SHAPES = ["ring", "square", "triangle", "plus"] as const;
export const CLASSES = ["ring", "square", "triangle", "plus", "nothing"] as const;
export const NOTHING = 4;
export const N_CLASSES = 5;

/** A stroked shape: centre (cx, cy), radius r, rotation rot (rad), stroke thickness th, ink 0–1. */
export type ShapeSpec = { kind: number; cx: number; cy: number; r: number; rot: number; th: number; ink: number };

function segDist(px: number, py: number, ax: number, ay: number, bx: number, by: number) {
  const vx = bx - ax, vy = by - ay;
  const t = Math.max(0, Math.min(1, ((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy || 1)));
  return Math.hypot(px - ax - t * vx, py - ay - t * vy);
}
function polyDist(px: number, py: number, s: ShapeSpec, n: number, rad: number, start: number) {
  let d = Infinity;
  for (let k = 0; k < n; k++) {
    const a0 = s.rot + start + (2 * Math.PI * k) / n, a1 = s.rot + start + (2 * Math.PI * (k + 1)) / n;
    d = Math.min(d, segDist(px, py, s.cx + rad * Math.cos(a0), s.cy + rad * Math.sin(a0), s.cx + rad * Math.cos(a1), s.cy + rad * Math.sin(a1)));
  }
  return d;
}
/** Distance from (px, py) to the shape's centre line. */
export function shapeDist(s: ShapeSpec, px: number, py: number): number {
  switch (s.kind) {
    case 0: return Math.abs(Math.hypot(px - s.cx, py - s.cy) - s.r);
    case 1: return polyDist(px, py, s, 4, s.r * 0.82 * Math.SQRT2, Math.PI / 4);
    case 2: return polyDist(px, py, s, 3, s.r * 1.08, -Math.PI / 2);
    default: {
      const c = Math.cos(s.rot) * s.r, si = Math.sin(s.rot) * s.r;
      return Math.min(segDist(px, py, s.cx - c, s.cy - si, s.cx + c, s.cy + si), segDist(px, py, s.cx + si, s.cy - c, s.cx - si, s.cy + c));
    }
  }
}
/** Axis-aligned bounding box of the drawn stroke [x0, y0, x1, y1] (pixel units). */
export function shapeBox(s: ShapeSpec): [number, number, number, number] {
  const pad = s.th / 2;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  const add = (x: number, y: number) => { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); };
  if (s.kind === 0) { add(s.cx - s.r, s.cy - s.r); add(s.cx + s.r, s.cy + s.r); }
  else if (s.kind === 3) {
    const c = Math.cos(s.rot) * s.r, si = Math.sin(s.rot) * s.r;
    add(s.cx - c, s.cy - si); add(s.cx + c, s.cy + si); add(s.cx + si, s.cy - c); add(s.cx - si, s.cy + c);
  } else {
    const n = s.kind === 1 ? 4 : 3, rad = s.kind === 1 ? s.r * 0.82 * Math.SQRT2 : s.r * 1.08, st = s.kind === 1 ? Math.PI / 4 : -Math.PI / 2;
    for (let k = 0; k < n; k++) { const a = s.rot + st + (2 * Math.PI * k) / n; add(s.cx + rad * Math.cos(a), s.cy + rad * Math.sin(a)); }
  }
  return [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
}
/** Draw an anti-aliased stroke into img (W×H, row-major), max-blending. Optionally writes labels. */
export function drawShape(img: Float32Array, W: number, H: number, s: ShapeSpec, labels?: Uint8Array, label = s.kind + 1) {
  const [bx0, by0, bx1, by1] = shapeBox(s);
  const xa = Math.max(0, Math.floor(bx0 - 1)), xb = Math.min(W - 1, Math.ceil(bx1 + 1));
  const ya = Math.max(0, Math.floor(by0 - 1)), yb = Math.min(H - 1, Math.ceil(by1 + 1));
  for (let y = ya; y <= yb; y++)
    for (let x = xa; x <= xb; x++) {
      const d = shapeDist(s, x + 0.5, y + 0.5);
      const v = clamp01(s.th / 2 + 0.5 - d) * s.ink;
      if (v <= 0) continue;
      const i = y * W + x;
      if (v > img[i]) img[i] = v;
      if (labels && v > 0.35) labels[i] = label;
    }
}
export function addNoise(img: Float32Array, r: Rng, sigma: number) {
  for (let i = 0; i < img.length; i++) img[i] = clamp01(img[i] + sigma * gauss(r));
}

/** Classifier image side (pixels). */
export const IMG = 20;

/** A random shape roughly centred in an S×S image (classifier-style framing). */
export function randomShape(r: Rng, kind: number, S = IMG, jitter = 2.2): ShapeSpec {
  const rr = uni(r, 0.27, 0.4) * S;
  const rotRange = kind === 0 ? Math.PI : kind === 3 ? 0.35 : 0.3;
  return { kind, cx: S / 2 + uni(r, -jitter, jitter), cy: S / 2 + uni(r, -jitter, jitter), r: rr, rot: uni(r, -rotRange, rotRange), th: uni(r, 1.3, 2.3), ink: uni(r, 0.75, 1) };
}

/** One labelled classifier sample (20×20, values in [0, 1]). Class 4 = nothing (clutter, fragments, empty). */
export function makeSample(r: Rng, cls: number, noise = 0.05): Float32Array {
  const img = new Float32Array(IMG * IMG);
  if (cls < NOTHING) drawShape(img, IMG, IMG, randomShape(r, cls));
  else {
    const mode = Math.floor(r() * 6);
    if (mode === 1 || mode === 3 || mode === 4) {
      // a shape off-centre: mostly outside the frame (1, 3) or half in (4) — what a badly placed window sees
      const s = randomShape(r, Math.floor(r() * 4));
      const a = r() * 2 * Math.PI, d = (mode === 4 ? uni(r, 0.32, 0.55) : uni(r, 0.62, 0.95)) * IMG;
      s.cx += Math.cos(a) * d; s.cy += Math.sin(a) * d;
      drawShape(img, IMG, IMG, s);
    }
    if (mode === 5) {
      // the wrong size for this window: far too big (cropped) or far too small
      const s = randomShape(r, Math.floor(r() * 4));
      s.r *= r() < 0.5 ? uni(r, 1.6, 2.1) : uni(r, 0.35, 0.5);
      drawShape(img, IMG, IMG, s);
    }
    if (mode === 2 || mode === 3) {
      // a short random stroke
      const x = uni(r, 2, IMG - 2), y = uni(r, 2, IMG - 2), a = r() * Math.PI, L = uni(r, 2, 6);
      const th = uni(r, 1.2, 2.2);
      for (let yy = 0; yy < IMG; yy++)
        for (let xx = 0; xx < IMG; xx++) {
          const d = segDist(xx + 0.5, yy + 0.5, x - L * Math.cos(a), y - L * Math.sin(a), x + L * Math.cos(a), y + L * Math.sin(a));
          img[yy * IMG + xx] = Math.max(img[yy * IMG + xx], clamp01(th / 2 + 0.5 - d) * 0.9);
        }
    }
    if (mode === 0 && r() < 0.5) {
      // a tiny shape far too small to count
      const s = randomShape(r, Math.floor(r() * 4));
      s.r *= 0.3; s.th = 1.2;
      s.cx = uni(r, 3, IMG - 3); s.cy = uni(r, 3, IMG - 3);
      drawShape(img, IMG, IMG, s);
    }
  }
  addNoise(img, r, noise);
  return img;
}
/** n samples with balanced labels. */
export function makeSet(n: number, seed: number, shapesOnly = false): { X: Float32Array[]; Y: number[] } {
  const r = rng32(seed);
  const X: Float32Array[] = [], Y: number[] = [];
  const k = shapesOnly ? 4 : N_CLASSES;
  for (let i = 0; i < n; i++) { const c = i % k; X.push(makeSample(r, c)); Y.push(c); }
  return { X, Y };
}

// ============================================================ 2. layers

/** 3×3 convolution with zero "same" padding. x: cin×H×W, w: cout×cin×3×3. */
export function conv3(x: Float32Array, cin: number, H: number, W: number, w: Float32Array, b: Float32Array, cout: number): Float32Array {
  const HW = H * W;
  const y = new Float32Array(cout * HW);
  for (let o = 0; o < cout; o++) {
    const yo = o * HW;
    y.fill(b[o], yo, yo + HW);
    for (let i = 0; i < cin; i++) {
      const xi = i * HW, wo = (o * cin + i) * 9;
      for (let ky = 0; ky < 3; ky++)
        for (let kx = 0; kx < 3; kx++) {
          const wv = w[wo + ky * 3 + kx];
          const dy = ky - 1, dx = kx - 1;
          const y0 = Math.max(0, -dy), y1 = Math.min(H, H - dy), x0 = Math.max(0, -dx), x1 = Math.min(W, W - dx);
          for (let yy = y0; yy < y1; yy++) {
            const row = yo + yy * W, src = xi + (yy + dy) * W + dx;
            for (let xx = x0; xx < x1; xx++) y[row + xx] += wv * x[src + xx];
          }
        }
    }
  }
  return y;
}
/** Backward of conv3: accumulates dw, db (if given) and returns dx (if wantDx). */
export function conv3Back(x: Float32Array, cin: number, H: number, W: number, w: Float32Array, cout: number, dy: Float32Array, dw: Float32Array | null, db: Float32Array | null, wantDx: boolean): Float32Array | null {
  const HW = H * W;
  const dx = wantDx ? new Float32Array(cin * HW) : null;
  for (let o = 0; o < cout; o++) {
    const yo = o * HW;
    if (db) { let s = 0; for (let p = 0; p < HW; p++) s += dy[yo + p]; db[o] += s; }
    for (let i = 0; i < cin; i++) {
      const xi = i * HW, wo = (o * cin + i) * 9;
      for (let ky = 0; ky < 3; ky++)
        for (let kx = 0; kx < 3; kx++) {
          const dyy = ky - 1, dxx = kx - 1;
          const y0 = Math.max(0, -dyy), y1 = Math.min(H, H - dyy), x0 = Math.max(0, -dxx), x1 = Math.min(W, W - dxx);
          const wv = w[wo + ky * 3 + kx];
          let s = 0;
          for (let yy = y0; yy < y1; yy++) {
            const row = yo + yy * W, src = xi + (yy + dyy) * W + dxx;
            if (dx) for (let xx = x0; xx < x1; xx++) { const g = dy[row + xx]; s += g * x[src + xx]; dx[src + xx] += wv * g; }
            else for (let xx = x0; xx < x1; xx++) s += dy[row + xx] * x[src + xx];
          }
          if (dw) dw[wo + ky * 3 + kx] += s;
        }
    }
  }
  return dx;
}
/** 1×1 convolution (a dense layer applied at every pixel). w: cout×cin. */
export function conv1(x: Float32Array, cin: number, HW: number, w: Float32Array, b: Float32Array, cout: number): Float32Array {
  const y = new Float32Array(cout * HW);
  for (let o = 0; o < cout; o++) {
    const yo = o * HW;
    y.fill(b[o], yo, yo + HW);
    for (let i = 0; i < cin; i++) { const wv = w[o * cin + i], xi = i * HW; for (let p = 0; p < HW; p++) y[yo + p] += wv * x[xi + p]; }
  }
  return y;
}
export function conv1Back(x: Float32Array, cin: number, HW: number, w: Float32Array, cout: number, dy: Float32Array, dw: Float32Array | null, db: Float32Array | null, wantDx: boolean): Float32Array | null {
  const dx = wantDx ? new Float32Array(cin * HW) : null;
  for (let o = 0; o < cout; o++) {
    const yo = o * HW;
    if (db) { let s = 0; for (let p = 0; p < HW; p++) s += dy[yo + p]; db[o] += s; }
    for (let i = 0; i < cin; i++) {
      const xi = i * HW, wv = w[o * cin + i];
      let s = 0;
      for (let p = 0; p < HW; p++) { s += dy[yo + p] * x[xi + p]; if (dx) dx[xi + p] += wv * dy[yo + p]; }
      if (dw) dw[o * cin + i] += s;
    }
  }
  return dx;
}
export function relu(z: Float32Array): Float32Array {
  const a = new Float32Array(z.length);
  for (let i = 0; i < z.length; i++) a[i] = z[i] > 0 ? z[i] : 0;
  return a;
}
/** dz = da ⊙ [z > 0] (new array). */
export function reluBack(z: Float32Array, da: Float32Array): Float32Array {
  const d = new Float32Array(z.length);
  for (let i = 0; i < z.length; i++) d[i] = z[i] > 0 ? da[i] : 0;
  return d;
}
/** 2×2 max-pool, stride 2 (H, W even). idx = flat source index of each max. */
export function maxpool2(x: Float32Array, c: number, H: number, W: number): { y: Float32Array; idx: Int32Array } {
  const h = H >> 1, w = W >> 1;
  const y = new Float32Array(c * h * w), idx = new Int32Array(c * h * w);
  for (let k = 0; k < c; k++)
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        const base = k * H * W + 2 * j * W + 2 * i;
        let bi = base, bv = x[base];
        for (const o of [1, W, W + 1]) if (x[base + o] > bv) { bv = x[base + o]; bi = base + o; }
        const q = k * h * w + j * w + i;
        y[q] = bv; idx[q] = bi;
      }
  return { y, idx };
}
export function maxpool2Back(dy: Float32Array, idx: Int32Array, size: number): Float32Array {
  const dx = new Float32Array(size);
  for (let q = 0; q < dy.length; q++) dx[idx[q]] += dy[q];
  return dx;
}
/** Nearest-neighbour 2× upsampling. */
export function upsample2(x: Float32Array, c: number, h: number, w: number): Float32Array {
  const H = 2 * h, W = 2 * w;
  const y = new Float32Array(c * H * W);
  for (let k = 0; k < c; k++)
    for (let j = 0; j < H; j++)
      for (let i = 0; i < W; i++) y[k * H * W + j * W + i] = x[k * h * w + (j >> 1) * w + (i >> 1)];
  return y;
}
export function upsample2Back(dy: Float32Array, c: number, h: number, w: number): Float32Array {
  const H = 2 * h, W = 2 * w;
  const dx = new Float32Array(c * h * w);
  for (let k = 0; k < c; k++)
    for (let j = 0; j < H; j++)
      for (let i = 0; i < W; i++) dx[k * h * w + (j >> 1) * w + (i >> 1)] += dy[k * H * W + j * W + i];
  return dx;
}
/** y = W x + b, W: nout×nin. */
export function dense(x: Float32Array, nin: number, w: Float32Array, b: Float32Array, nout: number): Float32Array {
  const y = new Float32Array(nout);
  for (let o = 0; o < nout; o++) {
    let s = b[o];
    const wo = o * nin;
    for (let i = 0; i < nin; i++) s += w[wo + i] * x[i];
    y[o] = s;
  }
  return y;
}
export function denseBack(x: Float32Array, nin: number, w: Float32Array, nout: number, dy: Float32Array, dw: Float32Array | null, db: Float32Array | null, wantDx: boolean): Float32Array | null {
  const dx = wantDx ? new Float32Array(nin) : null;
  for (let o = 0; o < nout; o++) {
    const g = dy[o];
    if (g === 0) continue;
    if (db) db[o] += g;
    const wo = o * nin;
    if (dw) for (let i = 0; i < nin; i++) dw[wo + i] += g * x[i];
    if (dx) for (let i = 0; i < nin; i++) dx[i] += g * w[wo + i];
  }
  return dx;
}
export function softmax(z: ArrayLike<number>): Float32Array {
  let m = -Infinity;
  for (let i = 0; i < z.length; i++) m = Math.max(m, z[i]);
  const p = new Float32Array(z.length);
  let s = 0;
  for (let i = 0; i < z.length; i++) { p[i] = Math.exp(z[i] - m); s += p[i]; }
  for (let i = 0; i < z.length; i++) p[i] /= s;
  return p;
}
const argmax = (a: ArrayLike<number>) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
export { argmax };

// ============================================================ 3. parameters, Adam, float16

export type Layout = readonly (readonly [string, number])[];
export type Params = { flat: Float32Array; v: Record<string, Float32Array>; layout: Layout };

export const layoutSize = (L: Layout) => L.reduce((s, [, n]) => s + n, 0);
/** Wrap a flat vector with named views following layout L. */
export function viewParams(L: Layout, flat: Float32Array = new Float32Array(layoutSize(L))): Params {
  if (flat.length !== layoutSize(L)) throw new Error(`params: expected ${layoutSize(L)} numbers, got ${flat.length}`);
  const v: Record<string, Float32Array> = {};
  let o = 0;
  for (const [k, n] of L) { v[k] = flat.subarray(o, o + n); o += n; }
  return { flat, v, layout: L };
}
/** He-normal init for weights (fan-in from the given map), zeros for biases (names ending in "b"). */
export function initParams(L: Layout, fanIn: Record<string, number>, seed: number): Params {
  const p = viewParams(L);
  const r = rng32(seed);
  for (const [k] of L) if (fanIn[k]) { const s = Math.sqrt(2 / fanIn[k]); const a = p.v[k]; for (let i = 0; i < a.length; i++) a[i] = s * gauss(r); }
  return p;
}
export type Adam = { m: Float32Array; s: Float32Array; t: number; lr: number; b1: number; b2: number; eps: number };
export const makeAdam = (n: number, lr = 1e-3): Adam => ({ m: new Float32Array(n), s: new Float32Array(n), t: 0, lr, b1: 0.9, b2: 0.999, eps: 1e-8 });
/** One Adam step on flat params with flat gradient g (already averaged). */
export function adamStep(p: Float32Array, g: Float32Array, o: Adam) {
  o.t++;
  const c1 = 1 - o.b1 ** o.t, c2 = 1 - o.b2 ** o.t;
  for (let i = 0; i < p.length; i++) {
    o.m[i] = o.b1 * o.m[i] + (1 - o.b1) * g[i];
    o.s[i] = o.b2 * o.s[i] + (1 - o.b2) * g[i] * g[i];
    p[i] -= (o.lr * (o.m[i] / c1)) / (Math.sqrt(o.s[i] / c2) + o.eps);
  }
}

/** IEEE 754 binary16 encode (round to nearest). */
export function toHalf(v: number): number {
  const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  f[0] = v;
  const x = u[0];
  const sign = (x >>> 16) & 0x8000;
  const e = ((x >>> 23) & 0xff) - 127 + 15;
  let m = x & 0x7fffff;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    m = (m | 0x800000) >> (1 - e);
    return sign | ((m + 0x1000) >> 13);
  }
  const h = sign | (e << 10) | (m >> 13);
  return m & 0x1000 ? h + 1 : h;
}
export function fromHalf(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}
export function encodeHalf(a: Float32Array): Uint8Array {
  const out = new Uint8Array(a.length * 2);
  for (let i = 0; i < a.length; i++) { const h = toHalf(a[i]); out[2 * i] = h & 0xff; out[2 * i + 1] = h >> 8; }
  return out;
}
export function decodeHalf(bytes: Uint8Array): Float32Array {
  const out = new Float32Array(bytes.length >> 1);
  for (let i = 0; i < out.length; i++) out[i] = fromHalf(bytes[2 * i] | (bytes[2 * i + 1] << 8));
  return out;
}

// ============================================================ 4. ShapeNet classifier

/** Channels of the two conv layers. */
export const C1 = 8, C2 = 12;
const P2 = C2 * 5 * 5;
export const CLS_LAYOUT: Layout = [["c1w", C1 * 9], ["c1b", C1], ["c2w", C2 * C1 * 9], ["c2b", C2], ["fw", N_CLASSES * P2], ["fb", N_CLASSES]];
export const CLS_FANIN = { c1w: 9, c2w: C1 * 9, fw: P2 };
export const initClassifier = (seed = 1) => initParams(CLS_LAYOUT, CLS_FANIN, seed);

export type ClsCache = { x: Float32Array; z1: Float32Array; a1: Float32Array; p1: Float32Array; i1: Int32Array; z2: Float32Array; a2: Float32Array; p2: Float32Array; i2: Int32Array; logits: Float32Array; probs: Float32Array };

/** conv3(1→8) · ReLU · pool → conv3(8→12) · ReLU · pool → dense(300→5). */
export function clsForward(p: Params, x: Float32Array): ClsCache {
  const v = p.v;
  const z1 = conv3(x, 1, IMG, IMG, v.c1w, v.c1b, C1);
  const a1 = relu(z1);
  const { y: p1, idx: i1 } = maxpool2(a1, C1, IMG, IMG);
  const z2 = conv3(p1, C1, 10, 10, v.c2w, v.c2b, C2);
  const a2 = relu(z2);
  const { y: p2, idx: i2 } = maxpool2(a2, C2, 10, 10);
  const logits = dense(p2, P2, v.fw, v.fb, N_CLASSES);
  return { x, z1, a1, p1, i1, z2, a2, p2, i2, logits, probs: softmax(logits) };
}
export const classify = (p: Params, x: Float32Array) => clsForward(p, x).probs;

/** Seeds for the backward pass: gradients of the objective w.r.t. logits and/or post-ReLU maps a1, a2. */
export type ClsSeeds = { logits?: Float32Array; a1?: Float32Array; a2?: Float32Array };
/** Backward from seeds. g (flat, same layout) accumulates parameter gradients if given; returns dObjective/dx. */
export function clsBackward(p: Params, c: ClsCache, seeds: ClsSeeds, g: Params | null): Float32Array {
  const v = p.v, gv = g?.v;
  const dA2 = seeds.a2 ? Float32Array.from(seeds.a2) : new Float32Array(C2 * 100);
  if (seeds.logits) {
    const dp2 = denseBack(c.p2, P2, v.fw, N_CLASSES, seeds.logits, gv?.fw ?? null, gv?.fb ?? null, true)!;
    const back = maxpool2Back(dp2, c.i2, C2 * 100);
    for (let i = 0; i < back.length; i++) dA2[i] += back[i];
  }
  const dz2 = reluBack(c.z2, dA2);
  const dp1 = conv3Back(c.p1, C1, 10, 10, v.c2w, C2, dz2, gv?.c2w ?? null, gv?.c2b ?? null, true)!;
  const dA1 = maxpool2Back(dp1, c.i1, C1 * IMG * IMG);
  if (seeds.a1) for (let i = 0; i < dA1.length; i++) dA1[i] += seeds.a1[i];
  const dz1 = reluBack(c.z1, dA1);
  return conv3Back(c.x, 1, IMG, IMG, v.c1w, C1, dz1, gv?.c1w ?? null, gv?.c1b ?? null, true)!;
}
/** Cross-entropy loss and (optionally) parameter grads for one sample; returns { loss, dx }. */
export function clsLossGrad(p: Params, x: Float32Array, y: number, g: Params | null) {
  const c = clsForward(p, x);
  const d = Float32Array.from(c.probs);
  d[y] -= 1;
  const dx = clsBackward(p, c, { logits: d }, g);
  return { loss: -Math.log(Math.max(c.probs[y], 1e-12)), dx, probs: c.probs };
}
export function clsAccuracy(p: Params, X: Float32Array[], Y: number[]) {
  let ok = 0;
  for (let i = 0; i < X.length; i++) if (argmax(classify(p, X[i])) === Y[i]) ok++;
  return ok / X.length;
}

// ---- adversarial examples (L∞ ball, pixels clipped to [0, 1])

/** FGSM (Goodfellow et al. 2015): x' = clip(x + ε·sign(∇ₓ L)). target ≥ 0 → targeted (descend the target's loss). */
export function fgsm(p: Params, x: Float32Array, label: number, eps: number, target = -1): { adv: Float32Array; sign: Float32Array } {
  const { dx } = clsLossGrad(p, x, target >= 0 ? target : label, null);
  const dir = target >= 0 ? -1 : 1;
  const sign = new Float32Array(x.length), adv = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) { sign[i] = dir * Math.sign(dx[i]); adv[i] = clamp01(x[i] + eps * sign[i]); }
  return { adv, sign };
}
/** PGD (Madry et al. 2018): `steps` signed steps of size α, projected back into the ε-ball each time. */
export function pgd(p: Params, x: Float32Array, label: number, eps: number, steps = 10, alpha = eps / 4, target = -1, startNoise = 0, r?: Rng): Float32Array {
  const adv = Float32Array.from(x);
  if (startNoise && r) for (let i = 0; i < adv.length; i++) adv[i] = clamp01(x[i] + startNoise * eps * (2 * r() - 1));
  const dir = target >= 0 ? -1 : 1;
  for (let s = 0; s < steps; s++) {
    const { dx } = clsLossGrad(p, adv, target >= 0 ? target : label, null);
    for (let i = 0; i < x.length; i++) {
      const v = adv[i] + dir * alpha * Math.sign(dx[i]);
      adv[i] = clamp01(Math.min(x[i] + eps, Math.max(x[i] - eps, v)));
    }
  }
  return adv;
}
/** Random ±ε sign noise (the control: same size, random direction). */
export function signNoise(x: Float32Array, eps: number, r: Rng): Float32Array {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = clamp01(x[i] + eps * (r() < 0.5 ? -1 : 1));
  return out;
}
/** Smallest ε on a grid (step) at which FGSM changes the prediction away from `label`; Infinity if none ≤ max. */
export function flipEpsilon(p: Params, x: Float32Array, label: number, max = 0.4, step = 0.005): number {
  const { dx } = clsLossGrad(p, x, label, null);
  const adv = new Float32Array(x.length);
  for (let e = step; e <= max + 1e-9; e += step) {
    for (let i = 0; i < x.length; i++) adv[i] = clamp01(x[i] + e * Math.sign(dx[i]));
    if (argmax(classify(p, adv)) !== label) return Math.round(e / step) * step;
  }
  return Infinity;
}

// ---- feature visualization (Erhan 2009; Olah et al. 2017)

export type UnitRef = { layer: "conv1" | "conv2" | "class"; index: number };
/** Spatial position (row = col) of the neuron used for a conv channel: the centre of its feature map. */
export const UNIT_POS = { conv1: 10, conv2: 5 } as const;
/** Receptive field [x0, x1) (same for y) in input pixels of the centre neuron: 3 px for conv1, 8 px for conv2. */
export const UNIT_RF = { conv1: [9, 12], conv2: [6, 14] } as const;
/** Activation of a unit: the class logit, or the post-ReLU activation of the channel's centre neuron. */
export function unitActivation(c: ClsCache, u: UnitRef): number {
  if (u.layer === "class") return c.logits[u.index];
  const n = u.layer === "conv1" ? IMG : 10, q = UNIT_POS[u.layer];
  return (u.layer === "conv1" ? c.a1 : c.a2)[u.index * n * n + q * n + q];
}
/** Gradient of unitActivation w.r.t. the input image. */
export function unitGradient(p: Params, x: Float32Array, u: UnitRef): { act: number; dx: Float32Array; cache: ClsCache } {
  const c = clsForward(p, x);
  const seeds: ClsSeeds = {};
  if (u.layer === "class") { seeds.logits = new Float32Array(N_CLASSES); seeds.logits[u.index] = 1; }
  else {
    const n = u.layer === "conv1" ? IMG : 10, C = u.layer === "conv1" ? C1 : C2, q = UNIT_POS[u.layer];
    const s = new Float32Array(C * n * n);
    s[u.index * n * n + q * n + q] = 1;
    // a dead (ReLU-off) neuron has zero gradient: use the pre-activation's gradient so the dream can wake it up
    const z = u.layer === "conv1" ? c.z1 : c.z2;
    if (z[u.index * n * n + q * n + q] <= 0) {
      const zc = Float32Array.from(z);
      zc[u.index * n * n + q * n + q] = 1e-6;
      const c2 = { ...c, [u.layer === "conv1" ? "z1" : "z2"]: zc };
      if (u.layer === "conv1") seeds.a1 = s; else seeds.a2 = s;
      return { act: unitActivation(c, u), dx: clsBackward(p, c2 as ClsCache, seeds, null), cache: c };
    }
    if (u.layer === "conv1") seeds.a1 = s; else seeds.a2 = s;
  }
  return { act: unitActivation(c, u), dx: clsBackward(p, c, seeds, null), cache: c };
}
/** Crop the receptive field (plus `margin` px) of a conv unit's centre neuron out of a 20×20 image. */
export function cropRF(x: Float32Array, layer: "conv1" | "conv2", margin = 1): { img: Float32Array; size: number } {
  const [a, b] = UNIT_RF[layer];
  const lo = Math.max(0, a - margin), hi = Math.min(IMG, b + margin), n = hi - lo;
  const img = new Float32Array(n * n);
  for (let y = 0; y < n; y++) for (let xx = 0; xx < n; xx++) img[y * n + xx] = x[(lo + y) * IMG + lo + xx];
  return { img, size: n };
}
/** lr: step size; contrast: max RMS contrast around grey level `grey` (0 = off, use decay instead); decay: L2 pull to 0. */
export type DreamOpts = { lr?: number; decay?: number; blurEvery?: number; jitter?: number; contrast?: number; grey?: number };
/** 3×3 box-ish blur (weights 1-2-1), in place. A frequency penalty / "transformation robustness" stand-in. */
export function blur3(img: Float32Array, W = IMG, H = IMG, amount = 1) {
  const src = Float32Array.from(img);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      let s = 0, ws = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy, xx = x + dx;
          if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
          const w = (2 - Math.abs(dx)) * (2 - Math.abs(dy));
          s += w * src[yy * W + xx]; ws += w;
        }
      img[y * W + x] = (1 - amount) * src[y * W + x] + (amount * s) / ws;
    }
}
function shiftImg(img: Float32Array, dx: number, dy: number): Float32Array {
  const out = new Float32Array(img.length);
  for (let y = 0; y < IMG; y++)
    for (let x = 0; x < IMG; x++) {
      const sx = x - dx, sy = y - dy;
      out[y * IMG + x] = sx >= 0 && sx < IMG && sy >= 0 && sy < IMG ? img[sy * IMG + sx] : 0;
    }
  return out;
}
/**
 * One step of regularised gradient ascent on the input (in place): x ← x + lr·∇/rms(∇), then optionally a blur, then
 * either a contrast budget (re-centre on `grey`, shrink the RMS contrast to ≤ `contrast`) or L2 decay, then clip to
 * [0, 1]. Jitter takes the gradient on a randomly shifted copy. Returns the activation before the step.
 */
export function dreamStep(p: Params, x: Float32Array, u: UnitRef, step: number, o: DreamOpts = {}, r: Rng = Math.random): number {
  const lr = o.lr ?? 0.08, decay = o.decay ?? 0, jit = o.jitter ?? 0;
  let jx = 0, jy = 0;
  if (jit > 0) { jx = Math.round((r() * 2 - 1) * jit); jy = Math.round((r() * 2 - 1) * jit); }
  const xin = jit > 0 ? shiftImg(x, jx, jy) : x;
  const { act, dx } = unitGradient(p, xin, u);
  const g = jit > 0 ? shiftImg(dx, -jx, -jy) : dx;
  let ss = 0;
  for (let i = 0; i < g.length; i++) ss += g[i] * g[i];
  const rms = Math.sqrt(ss / g.length) || 1;
  for (let i = 0; i < x.length; i++) x[i] += (lr * g[i]) / rms;
  if (o.blurEvery && step % o.blurEvery === 0) blur3(x, IMG, IMG, 0.5);
  if (o.contrast) {
    const m = x.reduce((a, b) => a + b, 0) / x.length;
    let v = 0;
    for (let i = 0; i < x.length; i++) v += (x[i] - m) ** 2;
    const sd = Math.sqrt(v / x.length), k = sd > o.contrast ? o.contrast / sd : 1, grey = o.grey ?? 0.3;
    for (let i = 0; i < x.length; i++) x[i] = clamp01(grey + (x[i] - m) * k);
  } else for (let i = 0; i < x.length; i++) x[i] = clamp01(x[i] - decay * x[i]);
  return act;
}
/** Run `steps` dream steps from a seeded noise start. */
export function dream(p: Params, u: UnitRef, steps = 120, o: DreamOpts = {}, seed = 1): { img: Float32Array; act: number } {
  const r = rng32(seed);
  const x = new Float32Array(IMG * IMG);
  for (let i = 0; i < x.length; i++) x[i] = 0.15 + 0.1 * r();
  let act = 0;
  for (let s = 1; s <= steps; s++) act = dreamStep(p, x, u, s, o, r);
  return { img: x, act: unitActivation(clsForward(p, x), u) || act };
}
/** Indices of the k pool images that most activate unit u (dataset examples). */
export function topActivating(p: Params, pool: Float32Array[], u: UnitRef, k = 4): number[] {
  const acts = pool.map((x, i) => [unitActivation(clsForward(p, x), u), i] as const);
  return acts.sort((a, b) => b[0] - a[0]).slice(0, k).map((a) => a[1]);
}

// ============================================================ 5. detection

/** Box [x0, y0, x1, y1] with x0 < x1, y0 < y1. */
export type Box = { x0: number; y0: number; x1: number; y1: number };
export type Det = Box & { score: number; cls: number };
export const area = (b: Box) => Math.max(0, b.x1 - b.x0) * Math.max(0, b.y1 - b.y0);
export function intersection(a: Box, b: Box): number {
  return Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0)) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
}
/** Intersection over union (Jaccard index); 0 if both boxes are empty. */
export function iou(a: Box, b: Box): number {
  const i = intersection(a, b);
  const u = area(a) + area(b) - i;
  return u > 0 ? i / u : 0;
}
export type NmsStep = { keep: number; suppressed: number[] };
/**
 * Greedy non-maximum suppression. Repeatedly keeps the highest-scoring remaining box and removes every
 * remaining box (of the same class unless classAgnostic) with IoU > thr against it. Returns the full trace.
 */
export function nmsTrace(dets: readonly Det[], thr: number, classAgnostic = false): { order: number[]; steps: NmsStep[]; kept: number[] } {
  const order = dets.map((_, i) => i).sort((a, b) => dets[b].score - dets[a].score || a - b);
  const alive = new Set(order);
  const steps: NmsStep[] = [];
  for (const i of order) {
    if (!alive.has(i)) continue;
    alive.delete(i);
    const suppressed: number[] = [];
    for (const j of order)
      if (alive.has(j) && (classAgnostic || dets[j].cls === dets[i].cls) && iou(dets[i], dets[j]) > thr) { alive.delete(j); suppressed.push(j); }
    steps.push({ keep: i, suppressed });
  }
  return { order, steps, kept: steps.map((s) => s.keep) };
}
/** Bilinear resample of a w×h window at (x0, y0) of a W×H scene into an S×S image. */
export function cropResize(scene: Float32Array, W: number, H: number, x0: number, y0: number, w: number, h: number, S = IMG): Float32Array {
  const out = new Float32Array(S * S);
  for (let j = 0; j < S; j++)
    for (let i = 0; i < S; i++) {
      const sx = x0 + ((i + 0.5) * w) / S - 0.5, sy = y0 + ((j + 0.5) * h) / S - 0.5;
      const ix = Math.floor(sx), iy = Math.floor(sy), fx = sx - ix, fy = sy - iy;
      const at = (x: number, y: number) => (x >= 0 && x < W && y >= 0 && y < H ? scene[y * W + x] : 0);
      out[j * S + i] = (1 - fy) * ((1 - fx) * at(ix, iy) + fx * at(ix + 1, iy)) + fy * ((1 - fx) * at(ix, iy + 1) + fx * at(ix + 1, iy + 1));
    }
  return out;
}
export type Scene = { W: number; H: number; img: Float32Array; shapes: ShapeSpec[]; boxes: (Box & { cls: number })[]; labels: Uint8Array };
/** A scene with n non-overlapping shapes of radius rMin..rMax (pixels); labels: 0 background, kind+1 on strokes. */
export function makeScene(seed: number, W: number, H: number, n: number, rMin: number, rMax: number, noise = 0.04, kinds: readonly number[] = [0, 1, 2, 3]): Scene {
  const r = rng32(seed);
  const img = new Float32Array(W * H), labels = new Uint8Array(W * H);
  const shapes: ShapeSpec[] = [];
  for (let tries = 0; shapes.length < n && tries < 400; tries++) {
    const rad = uni(r, rMin, rMax), m = rad * 1.2 + 1.5;
    const kind = kinds[Math.floor(r() * kinds.length)];
    const s: ShapeSpec = { kind, cx: uni(r, m, W - m), cy: uni(r, m, H - m), r: rad, rot: uni(r, -0.3, 0.3) + (kind === 0 ? 0 : 0), th: uni(r, 1.4, 2.2), ink: uni(r, 0.8, 1) };
    if (shapes.some((o) => Math.hypot(o.cx - s.cx, o.cy - s.cy) < (o.r + s.r) * 1.25 + 2)) continue;
    shapes.push(s);
  }
  for (const s of shapes) drawShape(img, W, H, s, labels);
  addNoise(img, r, noise);
  const boxes = shapes.map((s) => { const [x0, y0, x1, y1] = shapeBox(s); return { x0, y0, x1, y1, cls: s.kind }; });
  return { W, H, img, shapes, boxes, labels };
}
/**
 * Sliding-window detector (the pre-deep-learning recipe, and the idea behind OverFeat/R-CNN proposals): crop every
 * window of each size at the given stride, resize to 20×20, classify with ShapeNet. Each window whose best
 * non-"nothing" class scores ≥ minScore becomes a detection; its box is the central `fill` fraction of the window
 * (the framing the classifier was trained on).
 */
export function slidingWindow(p: Params, sc: { W: number; H: number; img: Float32Array }, sizes: readonly number[], stride: number, minScore = 0.3, fill = 0.78): Det[] {
  const out: Det[] = [];
  for (const w of sizes)
    for (let y = 0; y + w <= sc.H + 1e-9; y += stride)
      for (let x = 0; x + w <= sc.W + 1e-9; x += stride) {
        const pr = classify(p, cropResize(sc.img, sc.W, sc.H, x, y, w, w));
        let k = 0;
        for (let c = 1; c < NOTHING; c++) if (pr[c] > pr[k]) k = c;
        if (pr[k] < minScore) continue;
        const m = (w * (1 - fill)) / 2;
        out.push({ x0: x + m, y0: y + m, x1: x + w - m, y1: y + w - m, score: pr[k], cls: k });
      }
  return out;
}
/** Anchor boxes centred on one feature-map cell: every scale × aspect ratio (w/h = ratio, area = scale²). */
export function anchorsAt(cx: number, cy: number, scales: readonly number[], ratios: readonly number[]): Box[] {
  const out: Box[] = [];
  for (const s of scales)
    for (const a of ratios) {
      const w = s * Math.sqrt(a), h = s / Math.sqrt(a);
      out.push({ x0: cx - w / 2, y0: cy - h / 2, x1: cx + w / 2, y1: cy + h / 2 });
    }
  return out;
}
/** Anchor labels for one ground-truth box: 1 positive (IoU ≥ pos, or the best anchor), 0 negative (< neg), −1 ignored. */
export function labelAnchors(anchors: readonly Box[], gt: Box, pos = 0.5, neg = 0.4): number[] {
  const ious = anchors.map((a) => iou(a, gt));
  const best = argmax(ious);
  return ious.map((v, i) => (v >= pos || (i === best && v > 0) ? 1 : v < neg ? 0 : -1));
}
/** Faster R-CNN box-regression targets (tx, ty, tw, th) of gt relative to anchor a. */
export function boxDeltas(a: Box, gt: Box): [number, number, number, number] {
  const aw = a.x1 - a.x0, ah = a.y1 - a.y0, gw = gt.x1 - gt.x0, gh = gt.y1 - gt.y0;
  return [((gt.x0 + gt.x1) / 2 - (a.x0 + a.x1) / 2) / aw, ((gt.y0 + gt.y1) / 2 - (a.y0 + a.y1) / 2) / ah, Math.log(gw / aw), Math.log(gh / ah)];
}
/**
 * Match detections (sorted by score) to ground truth at IoU ≥ thr, greedily (PASCAL VOC rule): each GT can be
 * matched once; a second hit on it is a false positive. Returns per-detection TP flags in score order and AP
 * (area under the precision envelope, all-points interpolation).
 */
export function evaluate(dets: readonly Det[], gts: readonly (Box & { cls: number })[], thr = 0.5): { tp: boolean[]; order: number[]; ap: number; precision: number; recall: number } {
  const order = dets.map((_, i) => i).sort((a, b) => dets[b].score - dets[a].score);
  const used = new Set<number>();
  const tp = order.map((i) => {
    let best = -1, bv = thr;
    gts.forEach((g, j) => { if (!used.has(j) && g.cls === dets[i].cls) { const v = iou(dets[i], g); if (v >= bv) { bv = v; best = j; } } });
    if (best >= 0) used.add(best);
    return best >= 0;
  });
  let ctp = 0;
  const P: number[] = [], R: number[] = [];
  tp.forEach((t, k) => { if (t) ctp++; P.push(ctp / (k + 1)); R.push(gts.length ? ctp / gts.length : 0); });
  let ap = 0, prevR = 0;
  for (let k = 0; k < P.length; k++) {
    let pmax = 0;
    for (let q = k; q < P.length; q++) pmax = Math.max(pmax, P[q]);
    ap += (R[k] - prevR) * pmax;
    prevR = R[k];
  }
  return { tp, order, ap, precision: dets.length ? ctp / dets.length : 1, recall: gts.length ? ctp / gts.length : 1 };
}

// ============================================================ 6. tiny U-Net

export const SEG = 32;
export const SEG_CLASSES = 5; // 0 background, 1 ring, 2 square, 3 triangle, 4 plus
/** Encoder 32→16→8 (8, 16, 16 channels), decoder back to 32 with optional skip concatenations. */
export function unetLayout(skips: boolean): Layout {
  return [
    ["e1w", 8 * 1 * 9], ["e1b", 8],
    ["e2w", 16 * 8 * 9], ["e2b", 16],
    ["m1w", 16 * 16 * 9], ["m1b", 16],
    ["m2w", 16 * 16 * 9], ["m2b", 16],
    ["d2w", 8 * (skips ? 32 : 16) * 9], ["d2b", 8],
    ["d1w", 8 * (skips ? 16 : 8) * 9], ["d1b", 8],
    ["ow", SEG_CLASSES * 8], ["ob", SEG_CLASSES],
  ];
}
export const unetFanIn = (skips: boolean) => ({ e1w: 9, e2w: 72, m1w: 144, m2w: 144, d2w: (skips ? 32 : 16) * 9, d1w: (skips ? 16 : 8) * 9, ow: 8 });
export const initUNet = (skips: boolean, seed = 1) => initParams(unetLayout(skips), unetFanIn(skips), seed);
const cat = (a: Float32Array, b: Float32Array) => { const o = new Float32Array(a.length + b.length); o.set(a); o.set(b, a.length); return o; };

export type UNetCache = {
  skips: boolean; x: Float32Array;
  z1: Float32Array; e1: Float32Array; q1: Float32Array; j1: Int32Array;
  z2: Float32Array; e2: Float32Array; q2: Float32Array; j2: Int32Array;
  zm1: Float32Array; m1: Float32Array; zm2: Float32Array; m2: Float32Array;
  u2: Float32Array; c2: Float32Array; zd2: Float32Array; d2: Float32Array;
  u1: Float32Array; c1: Float32Array; zd1: Float32Array; d1: Float32Array;
  logits: Float32Array;
};
/** Forward pass. logits: SEG_CLASSES × 32 × 32. Intermediate maps are kept for the schematic. */
export function unetForward(p: Params, x: Float32Array, skips: boolean): UNetCache {
  const v = p.v, S = SEG, h = S / 2, q = S / 4;
  const z1 = conv3(x, 1, S, S, v.e1w, v.e1b, 8), e1 = relu(z1);
  const { y: q1, idx: j1 } = maxpool2(e1, 8, S, S);
  const z2 = conv3(q1, 8, h, h, v.e2w, v.e2b, 16), e2 = relu(z2);
  const { y: q2, idx: j2 } = maxpool2(e2, 16, h, h);
  const zm1 = conv3(q2, 16, q, q, v.m1w, v.m1b, 16), m1 = relu(zm1);
  const zm2 = conv3(m1, 16, q, q, v.m2w, v.m2b, 16), m2 = relu(zm2);
  const u2 = upsample2(m2, 16, q, q);
  const c2 = skips ? cat(u2, e2) : u2;
  const zd2 = conv3(c2, skips ? 32 : 16, h, h, v.d2w, v.d2b, 8), d2 = relu(zd2);
  const u1 = upsample2(d2, 8, h, h);
  const c1 = skips ? cat(u1, e1) : u1;
  const zd1 = conv3(c1, skips ? 16 : 8, S, S, v.d1w, v.d1b, 8), d1 = relu(zd1);
  const logits = conv1(d1, 8, S * S, v.ow, v.ob, SEG_CLASSES);
  return { skips, x, z1, e1, q1, j1, z2, e2, q2, j2, zm1, m1, zm2, m2, u2, c2, zd2, d2, u1, c1, zd1, d1, logits };
}
/** Per-pixel argmax labels and confidence. */
export function segLabels(logits: Float32Array, HW = SEG * SEG): { lab: Uint8Array; conf: Float32Array } {
  const lab = new Uint8Array(HW), conf = new Float32Array(HW);
  const z = new Float32Array(SEG_CLASSES);
  for (let p = 0; p < HW; p++) {
    for (let k = 0; k < SEG_CLASSES; k++) z[k] = logits[k * HW + p];
    const pr = softmax(z);
    const k = argmax(pr);
    lab[p] = k; conf[p] = pr[k];
  }
  return { lab, conf };
}
/** Weighted per-pixel cross-entropy (foreground ×fgWeight); accumulates grads into g; returns mean loss. */
export function unetLossGrad(p: Params, x: Float32Array, labels: Uint8Array, g: Params | null, fgWeight = 3): number {
  const c = unetForward(p, x, isSkipUNet(p));
  const S = SEG, HW = S * S, h = S / 2, q = S / 4, v = p.v, gv = g?.v ?? null;
  const sk = c.skips;
  const dl = new Float32Array(SEG_CLASSES * HW);
  const z = new Float32Array(SEG_CLASSES);
  let loss = 0, wsum = 0;
  for (let px = 0; px < HW; px++) {
    for (let k = 0; k < SEG_CLASSES; k++) z[k] = c.logits[k * HW + px];
    const pr = softmax(z);
    const y = labels[px], w = y ? fgWeight : 1;
    loss -= w * Math.log(Math.max(pr[y], 1e-12));
    wsum += w;
    for (let k = 0; k < SEG_CLASSES; k++) dl[k * HW + px] = w * (pr[k] - (k === y ? 1 : 0));
  }
  if (!g) return loss / wsum;
  for (let i = 0; i < dl.length; i++) dl[i] /= wsum;
  const dd1 = conv1Back(c.d1, 8, HW, v.ow, SEG_CLASSES, dl, gv!.ow, gv!.ob, true)!;
  const dc1 = conv3Back(c.c1, sk ? 16 : 8, S, S, v.d1w, 8, reluBack(c.zd1, dd1), gv!.d1w, gv!.d1b, true)!;
  const dd2 = upsample2Back(dc1.subarray(0, 8 * HW), 8, h, h);
  const dc2 = conv3Back(c.c2, sk ? 32 : 16, h, h, v.d2w, 8, reluBack(c.zd2, dd2), gv!.d2w, gv!.d2b, true)!;
  const dm2 = upsample2Back(dc2.subarray(0, 16 * h * h), 16, q, q);
  const dm1 = conv3Back(c.m1, 16, q, q, v.m2w, 16, reluBack(c.zm2, dm2), gv!.m2w, gv!.m2b, true)!;
  const dq2 = conv3Back(c.q2, 16, q, q, v.m1w, 16, reluBack(c.zm1, dm1), gv!.m1w, gv!.m1b, true)!;
  const de2 = maxpool2Back(dq2, c.j2, 16 * h * h);
  if (sk) { const s = dc2.subarray(16 * h * h); for (let i = 0; i < de2.length; i++) de2[i] += s[i]; }
  const dq1 = conv3Back(c.q1, 8, h, h, v.e2w, 16, reluBack(c.z2, de2), gv!.e2w, gv!.e2b, true)!;
  const de1 = maxpool2Back(dq1, c.j1, 8 * HW);
  if (sk) { const s = dc1.subarray(8 * HW); for (let i = 0; i < de1.length; i++) de1[i] += s[i]; }
  conv3Back(c.x, 1, S, S, v.e1w, 8, reluBack(c.z1, de1), gv!.e1w, gv!.e1b, false);
  return loss / wsum;
}
export const isSkipUNet = (p: Params) => p.layout.find((l) => l[0] === "d2w")![1] === 8 * 32 * 9;
/** Segmentation scene for the U-Net: 1–3 shapes on a 32×32 canvas. */
export const segScene = (seed: number) => makeScene(seed, SEG, SEG, 1 + (seed % 3), 4.5, 8.5, 0.04);
/** Pixel accuracy and mean IoU over classes present in truth or prediction. */
export function segScores(pred: Uint8Array, truth: Uint8Array): { pixelAcc: number; mIoU: number; perClass: number[] } {
  let ok = 0;
  const I = new Array(SEG_CLASSES).fill(0), U = new Array(SEG_CLASSES).fill(0);
  for (let i = 0; i < pred.length; i++) {
    if (pred[i] === truth[i]) { ok++; I[pred[i]]++; U[pred[i]]++; }
    else { U[pred[i]]++; U[truth[i]]++; }
  }
  const perClass = I.map((v, k) => (U[k] ? v / U[k] : NaN));
  const present = perClass.filter((v) => !Number.isNaN(v));
  return { pixelAcc: ok / pred.length, mIoU: present.reduce((s, v) => s + v, 0) / Math.max(1, present.length), perClass };
}

// ============================================================ 7. masked-patch autoencoder

export const PATCH = 4, GRID = IMG / PATCH, N_PATCH = GRID * GRID; // 5×5 patches of 4×4 px
export const MAE_H = 160;
export const MAE_LAYOUT: Layout = [["w1", MAE_H * (IMG * IMG + N_PATCH)], ["b1", MAE_H], ["w2", MAE_H * MAE_H], ["b2", MAE_H], ["w3", IMG * IMG * MAE_H], ["b3", IMG * IMG]];
export const MAE_FANIN = { w1: IMG * IMG + N_PATCH, w2: MAE_H, w3: MAE_H };
export const initMAE = (seed = 1) => initParams(MAE_LAYOUT, MAE_FANIN, seed);
/** Which patch a pixel belongs to. */
export const patchOf = (px: number) => Math.floor(Math.floor(px / IMG) / PATCH) * GRID + Math.floor((px % IMG) / PATCH);
/** Network input: visible pixels (masked ones set to 0) followed by the 25 mask bits. */
export function maeInput(x: Float32Array, mask: ArrayLike<number>): Float32Array {
  const inp = new Float32Array(IMG * IMG + N_PATCH);
  for (let i = 0; i < IMG * IMG; i++) inp[i] = mask[patchOf(i)] ? 0 : x[i];
  for (let k = 0; k < N_PATCH; k++) inp[IMG * IMG + k] = mask[k] ? 1 : 0;
  return inp;
}
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
/** Reconstruct the full image from the visible patches (MLP 425 → 160 → 160 → 400, sigmoid output). */
export function maeForward(p: Params, x: Float32Array, mask: ArrayLike<number>) {
  const v = p.v, nin = IMG * IMG + N_PATCH;
  const inp = maeInput(x, mask);
  const z1 = dense(inp, nin, v.w1, v.b1, MAE_H), h1 = relu(z1);
  const z2 = dense(h1, MAE_H, v.w2, v.b2, MAE_H), h2 = relu(z2);
  const z3 = dense(h2, MAE_H, v.w3, v.b3, IMG * IMG);
  const out = new Float32Array(IMG * IMG);
  for (let i = 0; i < out.length; i++) out[i] = sigmoid(z3[i]);
  return { inp, z1, h1, z2, h2, out };
}
/** MAE loss: mean squared error on masked pixels only (He et al. 2022). Accumulates grads if g is given. */
export function maeLossGrad(p: Params, x: Float32Array, mask: ArrayLike<number>, g: Params | null): number {
  const v = p.v, nin = IMG * IMG + N_PATCH, f = maeForward(p, x, mask);
  let n = 0;
  for (let k = 0; k < N_PATCH; k++) if (mask[k]) n += PATCH * PATCH;
  if (!n) return 0;
  const d3 = new Float32Array(IMG * IMG);
  let loss = 0;
  for (let i = 0; i < IMG * IMG; i++) {
    if (!mask[patchOf(i)]) continue;
    const e = f.out[i] - x[i];
    loss += e * e;
    d3[i] = ((2 * e) / n) * f.out[i] * (1 - f.out[i]);
  }
  if (g) {
    const dh2 = denseBack(f.h2, MAE_H, v.w3, IMG * IMG, d3, g.v.w3, g.v.b3, true)!;
    const dh1 = denseBack(f.h1, MAE_H, v.w2, MAE_H, reluBack(f.z2, dh2), g.v.w2, g.v.b2, true)!;
    denseBack(f.inp, nin, v.w1, MAE_H, reluBack(f.z1, dh1), g.v.w1, g.v.b1, false);
  }
  return loss / n;
}
/** A random mask hiding round(ratio·25) patches. */
export function randomMask(r: Rng, ratio: number): Uint8Array {
  const m = new Uint8Array(N_PATCH);
  const k = Math.round(ratio * N_PATCH);
  const idx = Array.from({ length: N_PATCH }, (_, i) => i);
  for (let i = 0; i < k; i++) { const j = i + Math.floor(r() * (N_PATCH - i)); [idx[i], idx[j]] = [idx[j], idx[i]]; m[idx[i]] = 1; }
  return m;
}
/** Mean-image baseline error on masked pixels (what you get by guessing the average). */
export function maskedMSE(pred: Float32Array, x: Float32Array, mask: ArrayLike<number>): number {
  let s = 0, n = 0;
  for (let i = 0; i < x.length; i++) if (mask[patchOf(i)]) { const e = pred[i] - x[i]; s += e * e; n++; }
  return n ? s / n : 0;
}

// ============================================================ 8. SimCLR

/** A "view" of a base shape: random shift, scale, rotation, stroke and noise (SimCLR's augmentations, in shape space). */
export function augmentView(base: ShapeSpec, r: Rng, strength = 1): Float32Array {
  const img = new Float32Array(IMG * IMG);
  const s: ShapeSpec = {
    ...base,
    cx: base.cx + strength * uni(r, -2.5, 2.5),
    cy: base.cy + strength * uni(r, -2.5, 2.5),
    r: base.r * (1 + strength * uni(r, -0.15, 0.15)),
    rot: base.rot + strength * uni(r, -0.35, 0.35),
    th: Math.max(1.1, base.th + strength * uni(r, -0.4, 0.4)),
    ink: clamp01(base.ink * (1 + strength * uni(r, -0.2, 0.1))),
  };
  drawShape(img, IMG, IMG, s);
  addNoise(img, r, 0.03 + 0.04 * strength);
  return img;
}
export const ENC_H = 48, ENC_D = 2;
export const ENC_LAYOUT: Layout = [["w1", ENC_H * IMG * IMG], ["b1", ENC_H], ["w2", ENC_D * ENC_H], ["b2", ENC_D]];
export const initEncoder = (seed = 1) => initParams(ENC_LAYOUT, { w1: IMG * IMG, w2: ENC_H }, seed);
/** Encoder 400 → 48 (ReLU) → 2, then L2-normalised onto the unit circle. */
export function encode(p: Params, x: Float32Array) {
  const z1 = dense(x, IMG * IMG, p.v.w1, p.v.b1, ENC_H), h = relu(z1);
  const e = dense(h, ENC_H, p.v.w2, p.v.b2, ENC_D);
  const n = Math.hypot(...e) || 1e-9;
  return { z1, h, e, n, z: Float32Array.from(e, (t) => t / n) };
}
/**
 * NT-Xent (normalised-temperature cross-entropy, Chen et al. 2020) over 2N unit vectors where z[2k], z[2k+1] are a
 * positive pair. ℓᵢ = −sᵢ,pos/τ + log Σ_{j≠i} exp(sᵢⱼ/τ); loss = mean ℓᵢ. With negatives=false only the alignment
 * term −sᵢ,pos/τ remains (the collapse demo). Returns the loss and dLoss/dzᵢ.
 */
export function ntXent(z: readonly Float32Array[], tau: number, negatives = true): { loss: number; dz: Float32Array[] } {
  const n = z.length, d = z[0].length;
  const dot = (a: Float32Array, b: Float32Array) => { let s = 0; for (let k = 0; k < d; k++) s += a[k] * b[k]; return s; };
  const S = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => dot(z[i], z[j]) / tau));
  const P = S.map((row, i) => {
    if (!negatives) return row.map(() => 0);
    let m = -Infinity;
    row.forEach((v, j) => { if (j !== i) m = Math.max(m, v); });
    const e = row.map((v, j) => (j === i ? 0 : Math.exp(v - m)));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  });
  let loss = 0;
  const dz = z.map(() => new Float32Array(d));
  for (let i = 0; i < n; i++) {
    const pos = i ^ 1;
    if (negatives) {
      let m = -Infinity;
      for (let j = 0; j < n; j++) if (j !== i) m = Math.max(m, S[i][j]);
      let s = 0;
      for (let j = 0; j < n; j++) if (j !== i) s += Math.exp(S[i][j] - m);
      loss += -S[i][pos] + m + Math.log(s);
    } else loss += -S[i][pos];
    // dℓᵢ/dzᵢ = (−z_pos + Σⱼ Pᵢⱼ zⱼ)/τ ; dℓᵢ/dzⱼ = (Pᵢⱼ − [j = pos]) zᵢ/τ
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const c = (P[i][j] - (j === pos ? 1 : 0)) / tau;
      if (c === 0) continue;
      for (let k = 0; k < d; k++) { dz[i][k] += c * z[j][k]; dz[j][k] += c * z[i][k]; }
    }
  }
  for (const g of dz) for (let k = 0; k < d; k++) g[k] /= n;
  return { loss: loss / n, dz };
}
/** Backprop dL/dz through normalisation and the encoder into g. */
export function encodeBack(p: Params, x: Float32Array, f: ReturnType<typeof encode>, dz: Float32Array, g: Params) {
  let zd = 0;
  for (let k = 0; k < ENC_D; k++) zd += f.z[k] * dz[k];
  const de = Float32Array.from(dz, (v, k) => (v - f.z[k] * zd) / f.n);
  const dh = denseBack(f.h, ENC_H, p.v.w2, ENC_D, de, g.v.w2, g.v.b2, true)!;
  denseBack(x, IMG * IMG, p.v.w1, ENC_H, reluBack(f.z1, dh), g.v.w1, g.v.b1, false);
}
export type SimclrState = { enc: Params; opt: Adam; pool: ShapeSpec[]; labels: number[]; rng: Rng; steps: number; losses: number[] };
/** An unlabelled pool of `n` base shapes (labels kept only for evaluation) and a fresh encoder. */
export function makeSimclr(n = 160, seed = 3, lr = 0.004): SimclrState {
  const r = rng32(seed);
  const pool: ShapeSpec[] = [], labels: number[] = [];
  for (let i = 0; i < n; i++) { const k = i % 4; pool.push(randomShape(r, k, IMG, 1.5)); labels.push(k); }
  const enc = initEncoder(seed + 1);
  return { enc, opt: makeAdam(enc.flat.length, lr), pool, labels, rng: r, steps: 0, losses: [] };
}
/** One SimCLR step on a batch of `batch` base shapes (2·batch views). */
export function simclrStep(st: SimclrState, batch = 24, tau = 0.3, negatives = true, strength = 1): number {
  const xs: Float32Array[] = [];
  for (let b = 0; b < batch; b++) {
    const base = st.pool[Math.floor(st.rng() * st.pool.length)];
    xs.push(augmentView(base, st.rng, strength), augmentView(base, st.rng, strength));
  }
  const fs = xs.map((x) => encode(st.enc, x));
  const { loss, dz } = ntXent(fs.map((f) => f.z), tau, negatives);
  const g = viewParams(ENC_LAYOUT);
  xs.forEach((x, i) => encodeBack(st.enc, x, fs[i], dz[i], g));
  adamStep(st.enc.flat, g.flat, st.opt);
  st.steps++;
  st.losses.push(loss);
  return loss;
}
/** Angle on the circle for each pool shape (a clean, centred rendering). */
export function embedPool(st: SimclrState, seed = 99): number[] {
  const r = rng32(seed);
  return st.pool.map((s) => { const z = encode(st.enc, augmentView(s, r, 0)).z; return Math.atan2(z[1], z[0]); });
}
/** Leave-one-out k-NN accuracy of the hidden labels using circle angles (a cheap "linear probe"). */
export function knnAngleAccuracy(angles: readonly number[], labels: readonly number[], k = 5): number {
  let ok = 0;
  for (let i = 0; i < angles.length; i++) {
    const d = angles.map((a, j) => [j === i ? Infinity : 1 - Math.cos(a - angles[i]), j] as const).sort((a, b) => a[0] - b[0]).slice(0, k);
    const votes = [0, 0, 0, 0];
    d.forEach(([, j]) => votes[labels[j]]++);
    if (argmax(votes) === labels[i]) ok++;
  }
  return ok / angles.length;
}
/** Spread of the embedding: mean resultant length of the angles (1 = all in one point, 0 = spread out). */
export function collapseScore(angles: readonly number[]): number {
  const c = angles.reduce((s, a) => s + Math.cos(a), 0), s = angles.reduce((t, a) => t + Math.sin(a), 0);
  return Math.hypot(c, s) / Math.max(1, angles.length);
}
