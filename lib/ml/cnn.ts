// lib/ml/cnn.ts — a tiny, dependency-free convolutional network for the L13 vision lessons.
//
// Forward and backward passes for conv2d (stride, zero padding), ReLU, max/average pooling and a dense
// (fully connected) layer, a generic sequential model, softmax cross-entropy, Adam, a float16 codec and
// a small binary weight format, plus convolution arithmetic (output sizes, receptive fields, path counts,
// parameter counts) used by the visuals.
//
// The TinyVGG layout (conv-ReLU-conv-ReLU-pool twice, then dense) follows CNN Explainer
// (Z. J. Wang et al., "CNN Explainer", IEEE VIS 2020, https://github.com/poloclub/cnn-explainer, MIT
// licence). This file is written from scratch; no code is copied.
//
// This file must stay import-free: scripts/ml/train-cnn.mjs imports it directly with Node's type stripping.
//
// Conventions
// - A tensor is channel-major: value (c, y, x) lives at d[(c * h + y) * w + x].
// - Conv weights W[co][ci][ky][kx] are flattened row-major; this computes cross-correlation (no kernel
//   flip), as every deep-learning library does.

// ---------------------------------------------------------------- tensors & random numbers

export type Shape = [c: number, h: number, w: number];
export type Rng = () => number;

/** mulberry32: small seeded PRNG in [0, 1). */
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
  return Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
}
export const size = (s: Shape) => s[0] * s[1] * s[2];

// ---------------------------------------------------------------- convolution arithmetic

/** Output length of a convolution or pooling window: ⌊(n + 2p − d(k − 1) − 1)/s⌋ + 1 (0 if the window does not fit). */
export function convOut(n: number, k: number, s = 1, p = 0, d = 1): number {
  const span = d * (k - 1) + 1;
  if (n + 2 * p < span) return 0;
  return Math.floor((n + 2 * p - span) / s) + 1;
}

export type WindowSpec = { k: number; s?: number; p?: number; d?: number };
export type RFInfo = { r: number; jump: number; start: number; n: number };
/**
 * Receptive field after each layer, for an input of length n. r = field size, jump = distance in input pixels between
 * neighbouring units, start = input coordinate of the centre of the first unit. Recurrences (Dumoulin & Visin 2016):
 * r ← r + d(k − 1)·jump, start ← start + ((d(k − 1))/2 − p)·jump, jump ← jump·s. Index 0 is the input itself.
 */
export function receptiveFields(layers: WindowSpec[], n: number): RFInfo[] {
  const out: RFInfo[] = [{ r: 1, jump: 1, start: 0, n }];
  for (const L of layers) {
    const prev = out[out.length - 1];
    const s = L.s ?? 1;
    const p = L.p ?? 0;
    const d = L.d ?? 1;
    out.push({
      r: prev.r + d * (L.k - 1) * prev.jump,
      jump: prev.jump * s,
      start: prev.start + ((d * (L.k - 1)) / 2 - p) * prev.jump,
      n: convOut(prev.n, L.k, s, p, d),
    });
  }
  return out;
}

/**
 * Number of paths from each input position (within the receptive field) to one output unit, in 1D: the weight pattern
 * a stack of all-ones kernels would give. Its 2D version is the outer product with itself. It is a discrete version of
 * the "effective receptive field" of Luo et al. (2016): centre pixels reach the output along many more paths.
 */
export function pathCounts(layers: WindowSpec[]): number[] {
  let cur = [1];
  for (let l = layers.length - 1; l >= 0; l--) {
    const { k } = layers[l];
    const s = layers[l].s ?? 1;
    const d = layers[l].d ?? 1;
    const next = new Array((cur.length - 1) * s + d * (k - 1) + 1).fill(0);
    for (let i = 0; i < cur.length; i++) for (let t = 0; t < k; t++) next[i * s + t * d] += cur[i];
    cur = next;
  }
  return cur;
}

/** Learned parameters of a conv layer: k·k·cin weights per filter plus one bias. */
export const convParams = (cin: number, cout: number, k: number, bias = true) => cout * (k * k * cin + (bias ? 1 : 0));
export const denseParams = (nin: number, nout: number, bias = true) => nout * (nin + (bias ? 1 : 0));

// ---------------------------------------------------------------- layer primitives

/** y = W ⋆ x + b (cross-correlation), zero padding p, stride s. */
export function conv2d(x: Float32Array, xs: Shape, W: Float32Array, b: Float32Array, cout: number, k: number, s = 1, p = 0): { y: Float32Array; ys: Shape } {
  const [cin, H, Wd] = xs;
  const oh = convOut(H, k, s, p);
  const ow = convOut(Wd, k, s, p);
  const y = new Float32Array(cout * oh * ow);
  for (let co = 0; co < cout; co++) {
    const ob = co * oh * ow;
    y.fill(b[co], ob, ob + oh * ow);
    for (let ci = 0; ci < cin; ci++) {
      const ib = ci * H * Wd;
      for (let ky = 0; ky < k; ky++)
        for (let kx = 0; kx < k; kx++) {
          const w = W[((co * cin + ci) * k + ky) * k + kx];
          if (w === 0) continue;
          for (let oy = 0; oy < oh; oy++) {
            const iy = oy * s - p + ky;
            if (iy < 0 || iy >= H) continue;
            const ir = ib + iy * Wd;
            const orow = ob + oy * ow;
            for (let ox = 0; ox < ow; ox++) {
              const ix = ox * s - p + kx;
              if (ix >= 0 && ix < Wd) y[orow + ox] += w * x[ir + ix];
            }
          }
        }
    }
  }
  return { y, ys: [cout, oh, ow] };
}

/** Gradients of conv2d: given dL/dy, return dL/dx and accumulate dL/dW, dL/db into dW, db. */
export function conv2dBackward(x: Float32Array, xs: Shape, W: Float32Array, cout: number, k: number, s: number, p: number, dy: Float32Array, dW: Float32Array, db: Float32Array, needDx = true): Float32Array | null {
  const [cin, H, Wd] = xs;
  const oh = convOut(H, k, s, p);
  const ow = convOut(Wd, k, s, p);
  const dx = needDx ? new Float32Array(x.length) : null;
  for (let co = 0; co < cout; co++) {
    const ob = co * oh * ow;
    let sb = 0;
    for (let i = 0; i < oh * ow; i++) sb += dy[ob + i];
    db[co] += sb;
    for (let ci = 0; ci < cin; ci++) {
      const ib = ci * H * Wd;
      for (let ky = 0; ky < k; ky++)
        for (let kx = 0; kx < k; kx++) {
          const wi = ((co * cin + ci) * k + ky) * k + kx;
          const w = W[wi];
          let g = 0;
          for (let oy = 0; oy < oh; oy++) {
            const iy = oy * s - p + ky;
            if (iy < 0 || iy >= H) continue;
            const ir = ib + iy * Wd;
            const orow = ob + oy * ow;
            for (let ox = 0; ox < ow; ox++) {
              const ix = ox * s - p + kx;
              if (ix < 0 || ix >= Wd) continue;
              const d = dy[orow + ox];
              g += d * x[ir + ix];
              if (dx) dx[ir + ix] += w * d;
            }
          }
          dW[wi] += g;
        }
    }
  }
  return dx;
}

export function relu(x: Float32Array): Float32Array {
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] > 0 ? x[i] : 0;
  return y;
}

/** Max pooling (no padding). `arg` holds the flat input index of each window's maximum (for backprop and the visual). */
export function maxPool(x: Float32Array, xs: Shape, k = 2, s = k): { y: Float32Array; ys: Shape; arg: Int32Array } {
  const [c, H, W] = xs;
  const oh = convOut(H, k, s);
  const ow = convOut(W, k, s);
  const y = new Float32Array(c * oh * ow);
  const arg = new Int32Array(y.length);
  for (let ch = 0; ch < c; ch++)
    for (let oy = 0; oy < oh; oy++)
      for (let ox = 0; ox < ow; ox++) {
        let best = -Infinity;
        let bi = -1;
        for (let ky = 0; ky < k; ky++)
          for (let kx = 0; kx < k; kx++) {
            const i = (ch * H + oy * s + ky) * W + ox * s + kx;
            if (x[i] > best) {
              best = x[i];
              bi = i;
            }
          }
        const o = (ch * oh + oy) * ow + ox;
        y[o] = best;
        arg[o] = bi;
      }
  return { y, ys: [c, oh, ow], arg };
}

/** Average pooling (no padding). */
export function avgPool(x: Float32Array, xs: Shape, k = 2, s = k): { y: Float32Array; ys: Shape } {
  const [c, H, W] = xs;
  const oh = convOut(H, k, s);
  const ow = convOut(W, k, s);
  const y = new Float32Array(c * oh * ow);
  for (let ch = 0; ch < c; ch++)
    for (let oy = 0; oy < oh; oy++)
      for (let ox = 0; ox < ow; ox++) {
        let t = 0;
        for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) t += x[(ch * H + oy * s + ky) * W + ox * s + kx];
        y[(ch * oh + oy) * ow + ox] = t / (k * k);
      }
  return { y, ys: [c, oh, ow] };
}

/** Dense layer on a flattened input: y = W x + b, W is (out × in) row-major. */
export function dense(x: Float32Array, W: Float32Array, b: Float32Array, out: number): Float32Array {
  const n = x.length;
  const y = new Float32Array(out);
  for (let o = 0; o < out; o++) {
    let t = b[o];
    const r = o * n;
    for (let i = 0; i < n; i++) t += W[r + i] * x[i];
    y[o] = t;
  }
  return y;
}

export function softmax(z: ArrayLike<number>, temperature = 1): Float32Array {
  let m = -Infinity;
  for (let i = 0; i < z.length; i++) m = Math.max(m, z[i] / temperature);
  const p = new Float32Array(z.length);
  let s = 0;
  for (let i = 0; i < z.length; i++) s += p[i] = Math.exp(z[i] / temperature - m);
  for (let i = 0; i < z.length; i++) p[i] /= s;
  return p;
}

// ---------------------------------------------------------------- sequential model

export type LayerSpec =
  | { type: "conv"; out: number; k: number; s?: number; p?: number; name?: string }
  | { type: "relu"; name?: string }
  | { type: "maxpool"; k: number; s?: number; name?: string }
  | { type: "avgpool"; k: number; s?: number; name?: string }
  | { type: "dense"; out: number; name?: string };

export type Layer = { spec: LayerSpec; name: string; inShape: Shape; outShape: Shape; W: Float32Array | null; b: Float32Array | null };
export type Model = { input: Shape; layers: Layer[] };

/** TinyVGG (CNN Explainer layout): [conv-ReLU-conv-ReLU-maxpool] × 2 → dense. Valid (unpadded) 3×3 convolutions. */
export function tinyVGG(filters = 10, classes = 10): LayerSpec[] {
  return [
    { type: "conv", out: filters, k: 3, name: "conv_1_1" },
    { type: "relu", name: "relu_1_1" },
    { type: "conv", out: filters, k: 3, name: "conv_1_2" },
    { type: "relu", name: "relu_1_2" },
    { type: "maxpool", k: 2, name: "max_pool_1" },
    { type: "conv", out: filters, k: 3, name: "conv_2_1" },
    { type: "relu", name: "relu_2_1" },
    { type: "conv", out: filters, k: 3, name: "conv_2_2" },
    { type: "relu", name: "relu_2_2" },
    { type: "maxpool", k: 2, name: "max_pool_2" },
    { type: "dense", out: classes, name: "output" },
  ];
}

/** Build a model and initialise weights with He-normal init (biases 0). Without `seed`, weights are zero. */
export function buildModel(input: Shape, specs: LayerSpec[], seed?: number): Model {
  const r = seed === undefined ? null : rng32(seed);
  let shape = input;
  const layers: Layer[] = specs.map((spec, i) => {
    const inShape = shape;
    let outShape: Shape;
    let W: Float32Array | null = null;
    let b: Float32Array | null = null;
    if (spec.type === "conv") {
      const s = spec.s ?? 1;
      const p = spec.p ?? 0;
      outShape = [spec.out, convOut(inShape[1], spec.k, s, p), convOut(inShape[2], spec.k, s, p)];
      const fanIn = inShape[0] * spec.k * spec.k;
      W = new Float32Array(spec.out * fanIn);
      b = new Float32Array(spec.out);
      if (r) for (let j = 0; j < W.length; j++) W[j] = gauss(r) * Math.sqrt(2 / fanIn);
    } else if (spec.type === "maxpool" || spec.type === "avgpool") {
      const s = spec.s ?? spec.k;
      outShape = [inShape[0], convOut(inShape[1], spec.k, s), convOut(inShape[2], spec.k, s)];
    } else if (spec.type === "dense") {
      const n = size(inShape);
      outShape = [spec.out, 1, 1];
      W = new Float32Array(spec.out * n);
      b = new Float32Array(spec.out);
      if (r) for (let j = 0; j < W.length; j++) W[j] = gauss(r) * Math.sqrt(1 / n);
    } else outShape = inShape;
    shape = outShape;
    return { spec, name: spec.name ?? `${spec.type}_${i}`, inShape, outShape, W, b };
  });
  return { input, layers };
}

export const paramCount = (m: Model) => m.layers.reduce((t, L) => t + (L.W?.length ?? 0) + (L.b?.length ?? 0), 0);

export type Cache = { acts: Float32Array[]; args: (Int32Array | null)[] };

/**
 * Forward pass. acts[0] is the input, acts[i + 1] the output of layer i (the last one holds the logits).
 * `mask` (optional): per layer, a list of channels forced to zero after that layer ("knock out a filter").
 */
export function forward(m: Model, x: Float32Array, mask?: Record<number, number[]>): Cache {
  const acts: Float32Array[] = [x];
  const args: (Int32Array | null)[] = [];
  let a = x;
  m.layers.forEach((L, i) => {
    const sp = L.spec;
    let arg: Int32Array | null = null;
    if (sp.type === "conv") a = conv2d(a, L.inShape, L.W!, L.b!, sp.out, sp.k, sp.s ?? 1, sp.p ?? 0).y;
    else if (sp.type === "relu") a = relu(a);
    else if (sp.type === "maxpool") {
      const r = maxPool(a, L.inShape, sp.k, sp.s ?? sp.k);
      a = r.y;
      arg = r.arg;
    } else if (sp.type === "avgpool") a = avgPool(a, L.inShape, sp.k, sp.s ?? sp.k).y;
    else a = dense(a, L.W!, L.b!, sp.out);
    const off = mask?.[i];
    if (off?.length) {
      a = a.slice();
      const hw = L.outShape[1] * L.outShape[2];
      for (const c of off) a.fill(0, c * hw, (c + 1) * hw);
    }
    acts.push(a);
    args.push(arg);
  });
  return { acts, args };
}

export const logits = (m: Model, x: Float32Array) => forward(m, x).acts[m.layers.length];
export const predictProbs = (m: Model, x: Float32Array) => softmax(logits(m, x));

export type Grads = { W: (Float32Array | null)[]; b: (Float32Array | null)[] };
export const zeroGrads = (m: Model): Grads => ({ W: m.layers.map((L) => (L.W ? new Float32Array(L.W.length) : null)), b: m.layers.map((L) => (L.b ? new Float32Array(L.b.length) : null)) });

/** Softmax cross-entropy: loss and dL/dlogits = p − onehot(y). */
export function softmaxCE(z: Float32Array, y: number): { loss: number; dz: Float32Array; p: Float32Array } {
  const p = softmax(z);
  const dz = p.slice();
  dz[y] -= 1;
  return { loss: -Math.log(Math.max(p[y], 1e-12)), dz, p };
}

/** Backprop dL/d(output) through the model, accumulating into g. Returns dL/d(input). */
export function backward(m: Model, c: Cache, dOut: Float32Array, g: Grads): Float32Array {
  let d = dOut;
  for (let i = m.layers.length - 1; i >= 0; i--) {
    const L = m.layers[i];
    const sp = L.spec;
    const x = c.acts[i];
    if (sp.type === "dense") {
      const n = x.length;
      const gW = g.W[i]!;
      const gb = g.b[i]!;
      const dx = new Float32Array(n);
      for (let o = 0; o < sp.out; o++) {
        const v = d[o];
        gb[o] += v;
        const r = o * n;
        for (let j = 0; j < n; j++) {
          gW[r + j] += v * x[j];
          dx[j] += L.W![r + j] * v;
        }
      }
      d = dx;
    } else if (sp.type === "relu") {
      const dx = new Float32Array(x.length);
      for (let j = 0; j < x.length; j++) dx[j] = x[j] > 0 ? d[j] : 0;
      d = dx;
    } else if (sp.type === "maxpool") {
      const dx = new Float32Array(x.length);
      const arg = c.args[i]!;
      for (let j = 0; j < arg.length; j++) dx[arg[j]] += d[j];
      d = dx;
    } else if (sp.type === "avgpool") {
      const [ch, H, W] = L.inShape;
      const [, oh, ow] = L.outShape;
      const k = sp.k;
      const s = sp.s ?? k;
      const dx = new Float32Array(x.length);
      for (let q = 0; q < ch; q++)
        for (let oy = 0; oy < oh; oy++)
          for (let ox = 0; ox < ow; ox++) {
            const v = d[(q * oh + oy) * ow + ox] / (k * k);
            for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) dx[(q * H + oy * s + ky) * W + ox * s + kx] += v;
          }
      d = dx;
    } else {
      d = conv2dBackward(x, L.inShape, L.W!, sp.out, sp.k, sp.s ?? 1, sp.p ?? 0, d, g.W[i]!, g.b[i]!)!;
    }
  }
  return d;
}

/** One example: forward + softmax CE + backward into g. Returns { loss, correct }. */
export function trainExample(m: Model, x: Float32Array, y: number, g: Grads): { loss: number; correct: boolean } {
  const c = forward(m, x);
  const z = c.acts[m.layers.length];
  const { loss, dz, p } = softmaxCE(z, y);
  backward(m, c, dz, g);
  return { loss, correct: argmax(p) === y };
}

export function argmax(v: ArrayLike<number>): number {
  let b = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[b]) b = i;
  return b;
}

// ---------------------------------------------------------------- Adam

export type Adam = { lr: number; b1: number; b2: number; eps: number; t: number; m: Grads; v: Grads };
export const makeAdam = (model: Model, lr = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8): Adam => ({ lr, b1, b2, eps, t: 0, m: zeroGrads(model), v: zeroGrads(model) });

/** Adam step with gradient g divided by `scale` (e.g. the batch size). */
export function adamStep(model: Model, g: Grads, opt: Adam, scale = 1) {
  opt.t++;
  const c1 = 1 - opt.b1 ** opt.t;
  const c2 = 1 - opt.b2 ** opt.t;
  const upd = (p: Float32Array, gr: Float32Array, m: Float32Array, v: Float32Array) => {
    for (let j = 0; j < p.length; j++) {
      const gj = gr[j] / scale;
      m[j] = opt.b1 * m[j] + (1 - opt.b1) * gj;
      v[j] = opt.b2 * v[j] + (1 - opt.b2) * gj * gj;
      p[j] -= (opt.lr * (m[j] / c1)) / (Math.sqrt(v[j] / c2) + opt.eps);
    }
  };
  model.layers.forEach((L, i) => {
    if (L.W) upd(L.W, g.W[i]!, opt.m.W[i]!, opt.v.W[i]!);
    if (L.b) upd(L.b, g.b[i]!, opt.m.b[i]!, opt.v.b[i]!);
  });
}

// ---------------------------------------------------------------- parameters, float16, file format

/** All parameters as one flat array (layer order, W then b). */
export function flatParams(m: Model): Float32Array {
  const out = new Float32Array(paramCount(m));
  let o = 0;
  for (const L of m.layers)
    for (const a of [L.W, L.b])
      if (a) {
        out.set(a, o);
        o += a.length;
      }
  return out;
}
export function setParams(m: Model, flat: ArrayLike<number>) {
  let o = 0;
  for (const L of m.layers)
    for (const a of [L.W, L.b])
      if (a) {
        for (let j = 0; j < a.length; j++) a[j] = flat[o + j];
        o += a.length;
      }
  if (o !== flat.length) throw new Error(`parameter count mismatch: model ${o}, data ${flat.length}`);
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);
/** IEEE 754 binary16 encoding (round to nearest even), as a uint16. */
export function toHalf(v: number): number {
  f32[0] = v;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let man = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (man ? 0x200 : 0);
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    man |= 0x800000;
    const shift = 14 - e;
    let h = man >>> shift;
    const rem = man & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    if (rem > half || (rem === half && h & 1)) h++;
    return sign | h;
  }
  let h = (e << 10) | (man >>> 13);
  const rem = man & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && h & 1)) h++;
  return sign | h;
}
export function fromHalf(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 0x1f) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

export type ModelMeta = { input: Shape; layers: LayerSpec[]; classes: string[]; [k: string]: unknown };
const MAGIC = 0x314e4d4d; // "MMN1" little-endian

/** File: "MMN1" | uint32 header bytes | UTF-8 JSON header (padded to 2 bytes) | float16 params, little-endian. */
export function encodeModel(m: Model, meta: Omit<ModelMeta, "input" | "layers">): Uint8Array {
  const head = new TextEncoder().encode(JSON.stringify({ ...meta, input: m.input, layers: m.layers.map((L) => L.spec) }));
  const hl = head.length + (head.length % 2);
  const flat = flatParams(m);
  const buf = new Uint8Array(8 + hl + 2 * flat.length);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, MAGIC, true);
  dv.setUint32(4, hl, true);
  buf.set(head, 8);
  if (hl > head.length) buf[8 + head.length] = 0x20;
  for (let j = 0; j < flat.length; j++) dv.setUint16(8 + hl + 2 * j, toHalf(flat[j]), true);
  return buf;
}
export function decodeModel(bytes: ArrayBuffer | Uint8Array): { model: Model; meta: ModelMeta } {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (dv.getUint32(0, true) !== MAGIC) throw new Error("not a MathMotion model file");
  const hl = dv.getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(u8.subarray(8, 8 + hl))) as ModelMeta;
  const model = buildModel(meta.input, meta.layers);
  const n = (u8.byteLength - 8 - hl) / 2;
  const flat = new Float32Array(n);
  for (let j = 0; j < n; j++) flat[j] = fromHalf(dv.getUint16(8 + hl + 2 * j, true));
  setParams(model, flat);
  return { model, meta };
}

const loading = new Map<string, Promise<{ model: Model; meta: ModelMeta }>>();
/** Fetch and decode a model file once per URL (browser). The service worker precaches /ml/*, so it works offline. */
export function loadModel(url: string): Promise<{ model: Model; meta: ModelMeta }> {
  let p = loading.get(url);
  if (!p) {
    p = fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
        return r.arrayBuffer();
      })
      .then(decodeModel);
    p.catch(() => loading.delete(url));
    loading.set(url, p);
  }
  return p;
}
