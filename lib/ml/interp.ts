// Math core for the vision-transformer, CLIP, multimodal and interpretability lessons
// (package g-vit). Pure, dependency-free, Vitest-covered (tests/unit/interp.test.ts).
//
// 1. Procedural pictures: 24×24 pixel-art scenes (shape × colour × size × side), drawn from
//    implicit shapes with 3×3 supersampling. Every picture is invented here; no image data ships.
// 2. Patches: patchify / unpatchify, 2-D sinusoidal position codes.
// 3. TinyTx: a one-block, multi-head transformer over a token sequence (image-patch tokens
//    projected by a linear layer, then optional text tokens), read out at the last token
//    (a [CLS] token for the ViT, the question word for the VQA toy). Hand-derived backprop
//    (gradient-checked), Adam. Used as the ViT classifier, the CLIP image tower and the toy
//    multimodal model.
// 4. CLIP: bag-of-words text tower, symmetric InfoNCE with exact gradients.
// 5. Elhage et al. (2022) toy model of superposition: x' = ReLU(WᵀWx + b), importance-weighted MSE.
// 6. Sparse autoencoder (Bricken et al. 2023 / Cunningham et al. 2023 recipe): ReLU encoder,
//    unit-norm decoder rows, L1 penalty.
// 7. Circuit tools for TinyGPT (lib/ml/gpt.ts): secret-code prompts, copy accuracy under head
//    ablation, induction targets, and path ablation (remove heads from the keys or the queries
//    of one later head only).

import { argmax, causalMask, createCache, encodeChars, forward, layerNorm, linear, softmax as gptSoftmax, step, type GPT, type Trace } from "./gpt";
import { makeRng, randn, type Rng } from "./nn";

export type F32 = Float32Array;

// =============================================================================================
// 1. Procedural pictures

export const SHAPES = ["sun", "fish", "tree", "house", "boat", "heart"] as const;
export const COLOURS = ["red", "orange", "yellow", "green", "blue", "purple"] as const;
export type Shape = (typeof SHAPES)[number];
export type Colour = (typeof COLOURS)[number];

export const COLOUR_RGB: Record<Colour, [number, number, number]> = {
  red: [0.93, 0.22, 0.2],
  orange: [1, 0.55, 0.08],
  yellow: [0.97, 0.87, 0.18],
  green: [0.22, 0.78, 0.32],
  blue: [0.24, 0.52, 1],
  purple: [0.68, 0.36, 0.95],
};

export type Scene = {
  shape: Shape;
  colour: Colour;
  big: boolean;
  /** Centre in [0, 1]² (x right, y down). */
  x: number;
  y: number;
  /** Background tint index 0–3 and noise seed. */
  bg?: number;
  seed?: number;
};

export const SIZE = 24;
const BG: [number, number, number][] = [
  [0.07, 0.09, 0.15],
  [0.1, 0.08, 0.13],
  [0.06, 0.11, 0.12],
  [0.11, 0.1, 0.09],
];
const BROWN: [number, number, number] = [0.55, 0.35, 0.2];

/**
 * Which part of the shape covers local point (u, v) (v up, unit = shape radius):
 * 0 = none, 1 = body (scene colour), 2 = detail (brown trunk / mast), 3 = hole (eye, door).
 */
export function shapePart(shape: Shape, u: number, v: number): 0 | 1 | 2 | 3 {
  const r = Math.hypot(u, v);
  switch (shape) {
    case "sun": {
      if (r < 0.52) return 1;
      if (r > 0.68 && r < 1 && Math.cos(8 * Math.atan2(v, u)) > 0.55) return 1;
      return 0;
    }
    case "fish": {
      if ((u + 0.42) ** 2 + (v - 0.1) ** 2 < 0.012) return 3;
      if (((u + 0.12) / 0.68) ** 2 + (v / 0.42) ** 2 < 1) return 1;
      if (u > 0.42 && u < 0.98 && Math.abs(v) < (u - 0.4) * 0.85) return 1;
      return 0;
    }
    case "tree": {
      if (v > -0.25 && v < 1 && Math.abs(u) < (1 - v) * 0.6) return 1;
      if (Math.abs(u) < 0.15 && v <= -0.25 && v > -1) return 2;
      return 0;
    }
    case "house": {
      if (Math.abs(u) < 0.15 && v < -0.45 && v > -0.95) return 3;
      if (Math.abs(u) < 0.62 && v > -0.95 && v <= 0.15) return 1;
      if (v > 0.15 && v < 0.95 && Math.abs(u) < ((0.95 - v) / 0.8) * 0.85) return 1;
      return 0;
    }
    case "boat": {
      if (v > -0.8 && v < -0.35 && Math.abs(u) < 0.55 + (v + 0.8) * 0.9) return 1;
      if (Math.abs(u + 0.02) < 0.06 && v >= -0.35 && v < 0.95) return 2;
      if (u > 0.06 && v > -0.25 && v < 0.95 && u < 0.7 * (1 - (v + 0.25) / 1.2)) return 1;
      return 0;
    }
    case "heart": {
      const x = u * 1.25, y = v * 1.25 + 0.2;
      const a = x * x + y * y - 1;
      return a * a * a - x * x * y * y * y < 0 ? 1 : 0;
    }
  }
}

/** Render a scene to an RGB image (Float32, length size²·3, row-major, values in [0, 1]). */
export function renderScene(s: Scene, size = SIZE): F32 {
  const img = new Float32Array(size * size * 3);
  const rad = s.big ? 0.33 : 0.2;
  const bg = BG[(s.bg ?? 0) % BG.length];
  const col = COLOUR_RGB[s.colour];
  const rng = makeRng((s.seed ?? 1) * 7919 + 13);
  const SS = 3;
  for (let py = 0; py < size; py++)
    for (let px = 0; px < size; px++) {
      let r = 0, g = 0, b = 0;
      for (let sy = 0; sy < SS; sy++)
        for (let sx = 0; sx < SS; sx++) {
          const X = (px + (sx + 0.5) / SS) / size, Y = (py + (sy + 0.5) / SS) / size;
          const part = shapePart(s.shape, (X - s.x) / rad, -(Y - s.y) / rad);
          const c = part === 1 ? col : part === 2 ? BROWN : bg;
          r += c[0]; g += c[1]; b += c[2];
        }
      const n = (rng() - 0.5) * 0.05;
      const o = (py * size + px) * 3;
      img[o] = clamp01(r / (SS * SS) + n);
      img[o + 1] = clamp01(g / (SS * SS) + n);
      img[o + 2] = clamp01(b / (SS * SS) + n);
    }
  return img;
}
const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);

/** A random scene. `side` forces left (0) / right (1). `allow` filters (shape, colour) pairs. */
export function randomScene(rng: Rng, opts: { side?: 0 | 1; allow?: (shape: Shape, colour: Colour) => boolean } = {}): Scene {
  for (;;) {
    const shape = SHAPES[Math.floor(rng() * SHAPES.length)];
    const colour = COLOURS[Math.floor(rng() * COLOURS.length)];
    if (opts.allow && !opts.allow(shape, colour)) continue;
    const big = rng() < 0.5;
    const side = opts.side ?? (rng() < 0.5 ? 0 : 1);
    const m = big ? 0.06 : 0.1;
    const x = side === 0 ? 0.3 + rng() * m : 0.7 - rng() * m;
    const y = 0.38 + rng() * 0.24;
    return { shape, colour, big, x, y, bg: Math.floor(rng() * 4), seed: Math.floor(rng() * 1e6) };
  }
}

export const sideOf = (s: Scene): 0 | 1 => (s.x < 0.5 ? 0 : 1);
export const captionOf = (s: Scene) => `a ${s.big ? "big" : "small"} ${s.colour} ${s.shape}`;

// =============================================================================================
// 2. Patches and positions

/** Split a size×size RGB image into (size/p)² patches in raster order; each is p·p·3 values. */
export function patchify(img: ArrayLike<number>, size: number, p: number): F32[] {
  if (size % p) throw new Error(`patch ${p} does not divide ${size}`);
  const g = size / p, out: F32[] = [];
  for (let gy = 0; gy < g; gy++)
    for (let gx = 0; gx < g; gx++) {
      const v = new Float32Array(p * p * 3);
      let k = 0;
      for (let y = 0; y < p; y++)
        for (let x = 0; x < p; x++) {
          const o = ((gy * p + y) * size + gx * p + x) * 3;
          v[k++] = img[o]; v[k++] = img[o + 1]; v[k++] = img[o + 2];
        }
      out.push(v);
    }
  return out;
}

/** Inverse of patchify. */
export function unpatchify(patches: ArrayLike<number>[], size: number, p: number): F32 {
  const g = size / p, img = new Float32Array(size * size * 3);
  patches.forEach((v, i) => {
    const gy = Math.floor(i / g), gx = i % g;
    let k = 0;
    for (let y = 0; y < p; y++)
      for (let x = 0; x < p; x++) {
        const o = ((gy * p + y) * size + gx * p + x) * 3;
        img[o] = v[k++]; img[o + 1] = v[k++]; img[o + 2] = v[k++];
      }
  });
  return img;
}

/** Number of patch tokens and attention pairs (with one extra [CLS] token) for an image. */
export function tokenCost(size: number, p: number, cls = true) {
  const n = (size / p) ** 2 + (cls ? 1 : 0);
  return { tokens: n, pairs: n * n, patchDim: p * p * 3 };
}

/** 2-D sinusoidal position code for grid cell (row, col): half the dims encode row, half col. */
export function posCode2D(row: number, col: number, d: number): F32 {
  const v = new Float32Array(d), h = d / 2;
  for (let i = 0; i < h / 2; i++) {
    const w = 1 / 10000 ** ((2 * i) / h);
    v[2 * i] = Math.sin(row * w); v[2 * i + 1] = Math.cos(row * w);
    v[h + 2 * i] = Math.sin(col * w); v[h + 2 * i + 1] = Math.cos(col * w);
  }
  return v;
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>) {
  let s = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return na && nb ? s / Math.sqrt(na * nb) : 0;
}

// =============================================================================================
// 3. TinyTx: one transformer block read out at the last token

export type TxConfig = {
  /** Values per image patch. */
  din: number;
  /** Image-patch tokens at the start of the sequence. */
  nPatch: number;
  /** Text vocabulary size (0 = none) and text tokens after the patches (the last one is read out). */
  vocab: number;
  nText: number;
  d: number;
  heads: number;
  hidden: number;
  out: number;
  /** Learned position embeddings on (false = a "bag of patches": permutation-invariant). */
  usePos: boolean;
};

export type TxParams = Record<"We" | "be" | "tok" | "pos" | "Wq" | "Wk" | "Wv" | "Wo" | "W1" | "b1" | "W2" | "b2", F32>;
export type TxModel = { cfg: TxConfig; p: TxParams };

export function createTx(cfg: TxConfig, seed = 1): TxModel {
  const rng = makeRng(seed);
  const T = cfg.nPatch + cfg.nText;
  const g = (n: number, s: number) => Float32Array.from({ length: n }, () => randn(rng) * s);
  const d = cfg.d;
  return {
    cfg,
    p: {
      We: g(cfg.din * d, 1 / Math.sqrt(cfg.din)),
      be: new Float32Array(d),
      tok: g(Math.max(1, cfg.vocab) * d, 0.5),
      pos: g(T * d, cfg.usePos ? 0.3 : 0),
      Wq: g(d * d, 1 / Math.sqrt(d)),
      Wk: g(d * d, 1 / Math.sqrt(d)),
      Wv: g(d * d, 1 / Math.sqrt(d)),
      Wo: g(d * d, 0.5 / Math.sqrt(d)),
      W1: g(d * cfg.hidden, Math.sqrt(2 / d)),
      b1: new Float32Array(cfg.hidden),
      W2: g(cfg.hidden * cfg.out, 1 / Math.sqrt(cfg.hidden)),
      b2: new Float32Array(cfg.out),
    },
  };
}

export const txParamCount = (m: TxModel) => Object.values(m.p).reduce((s, a) => s + a.length, 0);

export type TxInput = { patches: ArrayLike<number>[]; text: number[]; /** zero the patch tokens (blindfold) */ blind?: boolean };

export type TxCache = {
  input: TxInput;
  x0: F32[];
  K: F32[];
  V: F32[];
  q: F32;
  /** Attention of the read-out token over all T tokens, per head: [H][T]. */
  attn: F32[];
  o: F32;
  x1: F32;
  hpre: F32;
  h: F32;
  out: F32;
};

/** x·W for one vector; W is [x.length][n]. */
function mv(x: ArrayLike<number>, W: F32, n: number, out?: F32): F32 {
  const y = out ?? new Float32Array(n);
  for (let i = 0; i < x.length; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const r = i * n;
    for (let j = 0; j < n; j++) y[j] += xi * W[r + j];
  }
  return y;
}
/** W·g (backprop of x·W): result[i] = Σ_j W[i][j] g[j]. */
function mtv(W: F32, g: ArrayLike<number>, rows: number, n: number, out?: F32): F32 {
  const y = out ?? new Float32Array(rows);
  for (let i = 0; i < rows; i++) {
    let s = 0;
    const r = i * n;
    for (let j = 0; j < n; j++) s += W[r + j] * g[j];
    y[i] += s;
  }
  return y;
}
/** G += x ⊗ g. */
function outer(G: F32, x: ArrayLike<number>, g: ArrayLike<number>, n: number) {
  for (let i = 0; i < x.length; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const r = i * n;
    for (let j = 0; j < n; j++) G[r + j] += xi * g[j];
  }
}

/** Patch pixels are centred before projection. */
export const PIX_MEAN = 0.3;

export function txForward(m: TxModel, input: TxInput): TxCache {
  const { cfg, p } = m;
  const d = cfg.d, H = cfg.heads, dh = d / H, N = cfg.nPatch, T = N + cfg.nText;
  const x0: F32[] = [];
  for (let t = 0; t < T; t++) {
    const x = new Float32Array(d);
    if (t < N) {
      if (!input.blind) {
        const pt = input.patches[t];
        const c = new Float32Array(cfg.din);
        for (let i = 0; i < cfg.din; i++) c[i] = pt[i] - PIX_MEAN;
        mv(c, p.We, d, x);
        for (let j = 0; j < d; j++) x[j] += p.be[j];
      }
    } else {
      const id = input.text[t - N];
      for (let j = 0; j < d; j++) x[j] = p.tok[id * d + j];
    }
    if (cfg.usePos) for (let j = 0; j < d; j++) x[j] += p.pos[t * d + j];
    x0.push(x);
  }
  const r = T - 1;
  const q = mv(x0[r], p.Wq, d);
  const K = x0.map((x) => mv(x, p.Wk, d));
  const V = x0.map((x) => mv(x, p.Wv, d));
  const attn: F32[] = [];
  const o = new Float32Array(d);
  const sc = 1 / Math.sqrt(dh);
  for (let h = 0; h < H; h++) {
    const s = new Float32Array(T);
    let mx = -Infinity;
    for (let j = 0; j < T; j++) {
      let v = 0;
      for (let e = h * dh; e < (h + 1) * dh; e++) v += q[e] * K[j][e];
      s[j] = v * sc;
      if (s[j] > mx) mx = s[j];
    }
    let z = 0;
    for (let j = 0; j < T; j++) z += s[j] = Math.exp(s[j] - mx);
    for (let j = 0; j < T; j++) s[j] /= z;
    for (let j = 0; j < T; j++) for (let e = h * dh; e < (h + 1) * dh; e++) o[e] += s[j] * V[j][e];
    attn.push(s);
  }
  const x1 = mv(o, p.Wo, d);
  for (let j = 0; j < d; j++) x1[j] += x0[r][j];
  const hpre = mv(x1, p.W1, cfg.hidden);
  for (let j = 0; j < cfg.hidden; j++) hpre[j] += p.b1[j];
  const hh = hpre.map((v) => (v > 0 ? v : 0));
  const out = mv(hh, p.W2, cfg.out);
  for (let j = 0; j < cfg.out; j++) out[j] += p.b2[j];
  return { input, x0, K, V, q, attn, o, x1, hpre, h: hh, out };
}

export const zerosLike = (p: TxParams): TxParams =>
  Object.fromEntries(Object.entries(p).map(([k, v]) => [k, new Float32Array(v.length)])) as TxParams;

/** Accumulate dLoss/dparams into `g`, given dLoss/dout. */
export function txBackward(m: TxModel, c: TxCache, dOut: ArrayLike<number>, g: TxParams) {
  const { cfg, p } = m;
  const d = cfg.d, H = cfg.heads, dh = d / H, N = cfg.nPatch, T = N + cfg.nText, F = cfg.hidden, r = T - 1;
  outer(g.W2, c.h, dOut, cfg.out);
  for (let j = 0; j < cfg.out; j++) g.b2[j] += dOut[j];
  const dhh = mtv(p.W2, dOut, F, cfg.out);
  for (let j = 0; j < F; j++) if (c.hpre[j] <= 0) dhh[j] = 0;
  outer(g.W1, c.x1, dhh, F);
  for (let j = 0; j < F; j++) g.b1[j] += dhh[j];
  const dx1 = mtv(p.W1, dhh, d, F);
  const dx0 = c.x0.map(() => new Float32Array(d));
  for (let j = 0; j < d; j++) dx0[r][j] += dx1[j];
  outer(g.Wo, c.o, dx1, d);
  const dO = mtv(p.Wo, dx1, d, d);
  const dq = new Float32Array(d);
  const dK = c.x0.map(() => new Float32Array(d));
  const dV = c.x0.map(() => new Float32Array(d));
  const sc = 1 / Math.sqrt(dh);
  for (let h = 0; h < H; h++) {
    const A = c.attn[h];
    const dA = new Float32Array(T);
    let dot = 0;
    for (let j = 0; j < T; j++) {
      let s = 0;
      for (let e = h * dh; e < (h + 1) * dh; e++) {
        s += dO[e] * c.V[j][e];
        dV[j][e] += A[j] * dO[e];
      }
      dA[j] = s;
      dot += A[j] * s;
    }
    for (let j = 0; j < T; j++) {
      const ds = A[j] * (dA[j] - dot) * sc;
      if (ds === 0) continue;
      for (let e = h * dh; e < (h + 1) * dh; e++) {
        dq[e] += ds * c.K[j][e];
        dK[j][e] += ds * c.q[e];
      }
    }
  }
  outer(g.Wq, c.x0[r], dq, d);
  mtv(p.Wq, dq, d, d, dx0[r]);
  for (let j = 0; j < T; j++) {
    outer(g.Wk, c.x0[j], dK[j], d);
    outer(g.Wv, c.x0[j], dV[j], d);
    mtv(p.Wk, dK[j], d, d, dx0[j]);
    mtv(p.Wv, dV[j], d, d, dx0[j]);
  }
  for (let t = 0; t < T; t++) {
    const gx = dx0[t];
    if (cfg.usePos) for (let j = 0; j < d; j++) g.pos[t * d + j] += gx[j];
    if (t < N) {
      if (c.input.blind) continue;
      const pt = c.input.patches[t];
      const cen = new Float32Array(cfg.din);
      for (let i = 0; i < cfg.din; i++) cen[i] = pt[i] - PIX_MEAN;
      outer(g.We, cen, gx, d);
      for (let j = 0; j < d; j++) g.be[j] += gx[j];
    } else {
      const id = c.input.text[t - N];
      for (let j = 0; j < d; j++) g.tok[id * d + j] += gx[j];
    }
  }
}

/** Softmax cross-entropy: returns the loss and dLoss/dlogits. */
export function crossEntropy(logits: ArrayLike<number>, y: number) {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) mx = Math.max(mx, logits[i]);
  let z = 0;
  const pr = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) z += pr[i] = Math.exp(logits[i] - mx);
  for (let i = 0; i < pr.length; i++) pr[i] /= z;
  const grad = pr.slice();
  grad[y] -= 1;
  return { loss: -Math.log(Math.max(pr[y], 1e-12)), probs: pr, grad };
}

export function softmaxArr(x: ArrayLike<number>): F32 {
  let mx = -Infinity;
  for (let i = 0; i < x.length; i++) mx = Math.max(mx, x[i]);
  const out = new Float32Array(x.length);
  let z = 0;
  for (let i = 0; i < x.length; i++) z += out[i] = Math.exp(x[i] - mx);
  for (let i = 0; i < x.length; i++) out[i] /= z;
  return out;
}

// ---- Adam over a record of Float32Arrays

export type Adam<P extends Record<string, F32>> = { m: P; v: P; t: number; lr: number; b1: number; b2: number; eps: number };
export function createAdam<P extends Record<string, F32>>(p: P, lr = 3e-3): Adam<P> {
  const z = () => Object.fromEntries(Object.entries(p).map(([k, v]) => [k, new Float32Array(v.length)])) as P;
  return { m: z(), v: z(), t: 0, lr, b1: 0.9, b2: 0.999, eps: 1e-8 };
}
/** One Adam update; `scale` multiplies the gradients first (e.g. 1 / batch). Gradients are zeroed. */
export function adamStep<P extends Record<string, F32>>(p: P, g: P, a: Adam<P>, scale = 1, skip: (keyof P)[] = []) {
  a.t++;
  const c1 = 1 - a.b1 ** a.t, c2 = 1 - a.b2 ** a.t;
  for (const k of Object.keys(p) as (keyof P)[]) {
    const P_ = p[k], G = g[k], M = a.m[k], V = a.v[k];
    if (skip.includes(k)) { G.fill(0); continue; }
    for (let i = 0; i < P_.length; i++) {
      const gi = G[i] * scale;
      M[i] = a.b1 * M[i] + (1 - a.b1) * gi;
      V[i] = a.b2 * V[i] + (1 - a.b2) * gi * gi;
      P_[i] -= (a.lr * (M[i] / c1)) / (Math.sqrt(V[i] / c2) + a.eps);
      G[i] = 0;
    }
  }
}

// ---- ViT task: classify the shape

export const VIT_CLS = 0;

export function vitConfig(p: number, usePos = true, size = SIZE): TxConfig {
  return { din: p * p * 3, nPatch: (size / p) ** 2, vocab: 1, nText: 1, d: 24, heads: 2, hidden: 32, out: SHAPES.length, usePos };
}

export type Example = { scene: Scene; img: F32; patches: F32[]; text: number[]; y: number };

export function vitExample(rng: Rng, p: number): Example {
  const scene = randomScene(rng);
  const img = renderScene(scene);
  return { scene, img, patches: patchify(img, SIZE, p), text: [VIT_CLS], y: SHAPES.indexOf(scene.shape) };
}

export type Trainer = { model: TxModel; adam: Adam<TxParams>; grads: TxParams; steps: number; loss: number; acc: number };
export function createTrainer(cfg: TxConfig, seed = 1, lr = 4e-3): Trainer {
  const model = createTx(cfg, seed);
  return { model, adam: createAdam(model.p, lr), grads: zerosLike(model.p), steps: 0, loss: Math.log(cfg.out), acc: 1 / cfg.out };
}

/** One minibatch step on classification examples; returns mean loss and batch accuracy. */
export function trainStep(tr: Trainer, batch: { patches: ArrayLike<number>[]; text: number[]; y: number; blind?: boolean }[]) {
  let L = 0, hit = 0;
  for (const ex of batch) {
    const c = txForward(tr.model, ex);
    const ce = crossEntropy(c.out, ex.y);
    L += ce.loss;
    if (argmax(c.out) === ex.y) hit++;
    txBackward(tr.model, c, ce.grad, tr.grads);
  }
  adamStep(tr.model.p, tr.grads, tr.adam, 1 / batch.length, tr.model.cfg.usePos ? [] : ["pos"]);
  tr.steps++;
  const l = L / batch.length, a = hit / batch.length;
  tr.loss = tr.steps === 1 ? l : 0.95 * tr.loss + 0.05 * l;
  tr.acc = tr.steps === 1 ? a : 0.95 * tr.acc + 0.05 * a;
  return { loss: l, acc: a };
}

/** Accuracy on a fixed held-out set. */
export function evalAccuracy(m: TxModel, set: { patches: ArrayLike<number>[]; text: number[]; y: number; blind?: boolean }[]) {
  let hit = 0;
  for (const ex of set) if (argmax(txForward(m, ex).out) === ex.y) hit++;
  return set.length ? hit / set.length : 0;
}

// ---- Toy VQA (multimodal): patch tokens + "what <question>" → answer word

export const QUESTIONS = ["colour", "shape", "side", "size"] as const;
export type Question = (typeof QUESTIONS)[number];
/** Text vocabulary of the toy multimodal model: "what" then the four question words. */
export const VQA_TEXT = ["what", ...QUESTIONS] as const;
export const ANSWERS = [...COLOURS, ...SHAPES, "left", "right", "big", "small"] as const;
export type Answer = (typeof ANSWERS)[number];

export function vqaAnswer(s: Scene, q: Question): number {
  const a = q === "colour" ? s.colour : q === "shape" ? s.shape : q === "side" ? (sideOf(s) ? "right" : "left") : s.big ? "big" : "small";
  return (ANSWERS as readonly string[]).indexOf(a);
}
/** Which answers make sense for a question (indices into ANSWERS). */
export function answersFor(q: Question): number[] {
  const a = q === "colour" ? COLOURS : q === "shape" ? SHAPES : q === "side" ? ["left", "right"] : ["big", "small"];
  return a.map((w) => (ANSWERS as readonly string[]).indexOf(w));
}

export function vqaConfig(p = 8): TxConfig {
  return { din: p * p * 3, nPatch: (SIZE / p) ** 2, vocab: VQA_TEXT.length, nText: 2, d: 48, heads: 4, hidden: 64, out: ANSWERS.length, usePos: true };
}

export function vqaExample(rng: Rng, p = 8, q?: Question, scene?: Scene): Example & { q: Question } {
  const s = scene ?? randomScene(rng);
  const qq = q ?? QUESTIONS[Math.floor(rng() * QUESTIONS.length)];
  const img = renderScene(s);
  return { scene: s, img, patches: patchify(img, SIZE, p), text: [0, 1 + QUESTIONS.indexOf(qq)], y: vqaAnswer(s, qq), q: qq };
}

// =============================================================================================
// 4. CLIP: tiny ViT image tower + bag-of-words text tower, symmetric InfoNCE

export const CLIP_WORDS = ["a", "big", "small", ...COLOURS, ...SHAPES] as const;
export const EMB = 16;

/** Word ids of a caption ("a big red fish"); unknown words are dropped. */
export function captionIds(caption: string): number[] {
  return caption.toLowerCase().split(/\s+/).map((w) => (CLIP_WORDS as readonly string[]).indexOf(w)).filter((i) => i >= 0);
}

export type ClipModel = { img: TxModel; txt: { E: F32 } };
export type Clip = {
  model: ClipModel;
  adamI: Adam<TxParams>;
  adamT: Adam<{ E: F32 }>;
  gI: TxParams;
  gT: { E: F32 };
  steps: number;
  loss: number;
};

export const CLIP_PATCH = 6;

export function createClip(seed = 3, lr = 3e-3): Clip {
  const img = createTx({ din: CLIP_PATCH * CLIP_PATCH * 3, nPatch: (SIZE / CLIP_PATCH) ** 2, vocab: 1, nText: 1, d: 24, heads: 2, hidden: 32, out: EMB, usePos: true }, seed);
  const rng = makeRng(seed + 99);
  const E = Float32Array.from({ length: CLIP_WORDS.length * EMB }, () => randn(rng) * 0.5);
  const model = { img, txt: { E } };
  return { model, adamI: createAdam(img.p, lr), adamT: createAdam(model.txt, lr), gI: zerosLike(img.p), gT: { E: new Float32Array(E.length) }, steps: 0, loss: 0 };
}

const normalize = (v: ArrayLike<number>) => {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  return { u: Float32Array.from(v, (x) => x / n), n };
};

/** Raw (unnormalised) text vector: mean of word embeddings. */
export function textRaw(E: F32, ids: number[]): F32 {
  const e = new Float32Array(EMB);
  for (const id of ids) for (let j = 0; j < EMB; j++) e[j] += E[id * EMB + j] / ids.length;
  return e;
}
export function embedText(m: ClipModel, caption: string): F32 {
  return normalize(textRaw(m.txt.E, captionIds(caption))).u;
}
export function embedImage(m: ClipModel, img: F32): F32 {
  return normalize(txForward(m.img, { patches: patchify(img, SIZE, CLIP_PATCH), text: [0] }).out).u;
}

/**
 * Symmetric InfoNCE for an N×N logit matrix S (row i = image i, column j = caption j, positives on
 * the diagonal): L = ½(CE over rows + CE over columns), averaged over i. Returns L and dL/dS.
 */
export function infoNCE(S: number[][]) {
  const N = S.length;
  let L = 0;
  const dS = S.map(() => new Array<number>(N).fill(0));
  for (let i = 0; i < N; i++) {
    const p = softmaxArr(S[i]);
    L += -Math.log(Math.max(p[i], 1e-12)) / (2 * N);
    for (let j = 0; j < N; j++) dS[i][j] += (p[j] - (i === j ? 1 : 0)) / (2 * N);
  }
  for (let j = 0; j < N; j++) {
    const col = S.map((r) => r[j]);
    const p = softmaxArr(col);
    L += -Math.log(Math.max(p[j], 1e-12)) / (2 * N);
    for (let i = 0; i < N; i++) dS[i][j] += (p[i] - (i === j ? 1 : 0)) / (2 * N);
  }
  return { loss: L, dS };
}

/** Similarity matrix (cosines) for images × captions. */
export function simMatrix(m: ClipModel, imgs: F32[], caps: string[]) {
  const U = imgs.map((im) => embedImage(m, im));
  const Vt = caps.map((c) => embedText(m, c));
  return U.map((u) => Vt.map((v) => u.reduce((s, x, k) => s + x * v[k], 0)));
}

/** One InfoNCE step on a batch of (image, caption) pairs at temperature tau. */
export function clipStep(c: Clip, imgs: F32[], caps: string[], tau = 0.1) {
  const N = imgs.length;
  const caches = imgs.map((im) => txForward(c.model.img, { patches: patchify(im, SIZE, CLIP_PATCH), text: [0] }));
  const ui = caches.map((k) => normalize(k.out));
  const ids = caps.map(captionIds);
  const vt = ids.map((w) => normalize(textRaw(c.model.txt.E, w)));
  const S = ui.map((a) => vt.map((b) => a.u.reduce((s, x, k) => s + x * b.u[k], 0) / tau));
  const { loss, dS } = infoNCE(S);
  for (let i = 0; i < N; i++) {
    // d/du_i = Σ_j dS_ij v_j / τ, then through the normalisation: (g − u(u·g)) / n
    const g = new Float32Array(EMB);
    for (let j = 0; j < N; j++) for (let k = 0; k < EMB; k++) g[k] += (dS[i][j] * vt[j].u[k]) / tau;
    txBackward(c.model.img, caches[i], unnormGrad(g, ui[i]), c.gI);
  }
  for (let j = 0; j < N; j++) {
    const g = new Float32Array(EMB);
    for (let i = 0; i < N; i++) for (let k = 0; k < EMB; k++) g[k] += (dS[i][j] * ui[i].u[k]) / tau;
    const ge = unnormGrad(g, vt[j]);
    for (const id of ids[j]) for (let k = 0; k < EMB; k++) c.gT.E[id * EMB + k] += ge[k] / ids[j].length;
  }
  adamStep(c.model.img.p, c.gI, c.adamI);
  adamStep(c.model.txt, c.gT, c.adamT);
  c.steps++;
  c.loss = c.steps === 1 ? loss : 0.95 * c.loss + 0.05 * loss;
  return loss;
}
function unnormGrad(g: F32, nv: { u: F32; n: number }) {
  let d = 0;
  for (let k = 0; k < g.length; k++) d += g[k] * nv.u[k];
  return Float32Array.from(g, (x, k) => (x - nv.u[k] * d) / nv.n);
}

/** (shape, colour) pairs never shown during CLIP training: the zero-shot test. */
export const HELD_OUT: [Shape, Colour][] = [
  ["fish", "green"], ["tree", "purple"], ["sun", "blue"], ["house", "yellow"], ["boat", "red"], ["heart", "orange"],
];
export const isHeldOut = (s: Shape, c: Colour) => HELD_OUT.some(([a, b]) => a === s && b === c);

/** A batch of distinct-caption training pairs (never a held-out pair). */
export function clipBatch(rng: Rng, n: number) {
  const scenes: Scene[] = [];
  const seen = new Set<string>();
  while (scenes.length < n) {
    const s = randomScene(rng, { allow: (a, b) => !isHeldOut(a, b) });
    const cap = captionOf(s);
    if (seen.has(cap)) continue;
    seen.add(cap);
    scenes.push(s);
  }
  return { scenes, imgs: scenes.map((s) => renderScene(s)), caps: scenes.map(captionOf) };
}

/** Every caption the zero-shot classifier can choose from (2 sizes × 6 colours × 6 shapes). */
export const ALL_CAPTIONS = (["big", "small"] as const).flatMap((z) => COLOURS.flatMap((c) => SHAPES.map((s) => `a ${z} ${c} ${s}`)));

/** Rank every caption for an image; returns [{caption, sim}] best first. */
export function zeroShot(m: ClipModel, img: F32, captions: readonly string[] = ALL_CAPTIONS) {
  const u = embedImage(m, img);
  return captions.map((caption) => {
    const v = embedText(m, caption);
    return { caption, sim: u.reduce((s, x, k) => s + x * v[k], 0) };
  }).sort((a, b) => b.sim - a.sim);
}

// =============================================================================================
// 5. Toy model of superposition (Elhage et al. 2022)

export type Toy = { n: number; m: number; W: F32; b: F32 };
export type ToyRun = { toy: Toy; adam: Adam<{ W: F32; b: F32 }>; g: { W: F32; b: F32 }; steps: number; loss: number };

/** W is [m][n] row-major: column i (W[·][i]) is feature i's direction in the hidden space. */
export function createToy(n: number, m: number, seed = 1, lr = 0.01): ToyRun {
  const rng = makeRng(seed);
  const W = Float32Array.from({ length: m * n }, () => randn(rng) * Math.sqrt(2 / (n + m)));
  const toy = { n, m, W, b: new Float32Array(n) };
  return { toy, adam: createAdam({ W: toy.W, b: toy.b }, lr), g: { W: new Float32Array(m * n), b: new Float32Array(n) }, steps: 0, loss: 0 };
}

/** Feature i is non-zero with probability 1 − S, then uniform on [0, 1]. */
export function sparseInput(rng: Rng, n: number, S: number): F32 {
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) if (rng() >= S) x[i] = rng();
  return x;
}

export function toyHidden(t: Toy, x: ArrayLike<number>): F32 {
  const h = new Float32Array(t.m);
  for (let k = 0; k < t.m; k++) for (let j = 0; j < t.n; j++) h[k] += t.W[k * t.n + j] * x[j];
  return h;
}
export function toyForward(t: Toy, x: ArrayLike<number>) {
  const h = toyHidden(t, x);
  const pre = new Float32Array(t.n);
  for (let i = 0; i < t.n; i++) {
    let s = t.b[i];
    for (let k = 0; k < t.m; k++) s += t.W[k * t.n + i] * h[k];
    pre[i] = s;
  }
  return { h, pre, out: pre.map((v) => (v > 0 ? v : 0)) };
}

export const importance = (n: number, decay: number) => Float32Array.from({ length: n }, (_, i) => decay ** i);

/** Importance-weighted reconstruction loss Σᵢ Iᵢ (xᵢ − x'ᵢ)², averaged over a batch. Accumulates grads. */
export function toyLossGrad(t: Toy, X: F32[], I: ArrayLike<number>, g?: { W: F32; b: F32 }) {
  let L = 0;
  for (const x of X) {
    const f = toyForward(t, x);
    const dpre = new Float32Array(t.n);
    for (let i = 0; i < t.n; i++) {
      const e = f.out[i] - x[i];
      L += I[i] * e * e;
      if (f.pre[i] > 0) dpre[i] = (2 * I[i] * e) / X.length;
    }
    if (!g) continue;
    for (let i = 0; i < t.n; i++) g.b[i] += dpre[i];
    for (let k = 0; k < t.m; k++) {
      let s = 0; // Σᵢ W_ki dpre_i  (through h_k)
      for (let i = 0; i < t.n; i++) {
        s += t.W[k * t.n + i] * dpre[i];
        g.W[k * t.n + i] += dpre[i] * f.h[k]; // direct (decoder) term
      }
      for (let j = 0; j < t.n; j++) g.W[k * t.n + j] += x[j] * s; // encoder term
    }
  }
  return L / X.length;
}

export function toyStep(r: ToyRun, rng: Rng, S: number, I: ArrayLike<number>, batch = 256) {
  const X = Array.from({ length: batch }, () => sparseInput(rng, r.toy.n, S));
  const L = toyLossGrad(r.toy, X, I, r.g);
  adamStep({ W: r.toy.W, b: r.toy.b }, r.g, r.adam);
  r.steps++;
  r.loss = r.steps === 1 ? L : 0.98 * r.loss + 0.02 * L;
  return L;
}

/** Feature i's direction Wᵢ (column i), its length, and Elhage's metrics. */
export function toyColumn(t: Toy, i: number): F32 {
  return Float32Array.from({ length: t.m }, (_, k) => t.W[k * t.n + i]);
}
export function toyStats(t: Toy) {
  const cols = Array.from({ length: t.n }, (_, i) => toyColumn(t, i));
  const norms = cols.map((c) => Math.hypot(...c));
  // superposition of i: Σ_{j≠i} (Ŵᵢ·Wⱼ)²; feature dimensionality Dᵢ = ‖Wᵢ‖² / Σⱼ (Ŵᵢ·Wⱼ)²
  const interference = cols.map((ci, i) => {
    let s = 0;
    for (let j = 0; j < t.n; j++) if (j !== i) s += (ci.reduce((a, v, k) => a + v * cols[j][k], 0) / (norms[i] || 1)) ** 2;
    return s;
  });
  const dims = cols.map((_, i) => (norms[i] ** 2 > 1e-6 ? norms[i] ** 2 / (norms[i] ** 2 + interference[i]) : 0));
  const frob = cols.reduce((s, c) => s + c.reduce((a, v) => a + v * v, 0), 0);
  const represented = norms.filter((v) => v > 0.5).length;
  return { norms, interference, dims, represented, dimsPerFeature: frob > 1e-9 ? t.m / frob : 0, gram: cols.map((a) => cols.map((b) => a.reduce((s, v, k) => s + v * b[k], 0))) };
}

// =============================================================================================
// 6. Sparse autoencoder

export type SAE = { d: number; k: number; p: { We: F32; be: F32; Wd: F32; bd: F32 } };
export type SAERun = { sae: SAE; adam: Adam<SAE["p"]>; g: SAE["p"]; steps: number; mse: number; l0: number; fired: Float32Array };

/** Wd is [k][d] (row i = latent i's dictionary direction, kept unit-norm); We is [d][k]. */
export function createSAE(d: number, k: number, seed = 1, lr = 3e-3, mean?: ArrayLike<number>): SAERun {
  const rng = makeRng(seed);
  const Wd = Float32Array.from({ length: k * d }, () => randn(rng));
  const sae: SAE = { d, k, p: { We: new Float32Array(d * k), be: new Float32Array(k), Wd, bd: mean ? Float32Array.from(mean) : new Float32Array(d) } };
  normalizeDecoder(sae);
  for (let i = 0; i < k; i++) for (let j = 0; j < d; j++) sae.p.We[j * k + i] = sae.p.Wd[i * d + j]; // We = Wdᵀ
  const g = { We: new Float32Array(d * k), be: new Float32Array(k), Wd: new Float32Array(k * d), bd: new Float32Array(d) };
  return { sae, adam: createAdam(sae.p, lr), g, steps: 0, mse: 0, l0: 0, fired: new Float32Array(k) };
}

export function normalizeDecoder(s: SAE) {
  for (let i = 0; i < s.k; i++) {
    let n = 0;
    for (let j = 0; j < s.d; j++) n += s.p.Wd[i * s.d + j] ** 2;
    n = Math.sqrt(n) || 1;
    for (let j = 0; j < s.d; j++) s.p.Wd[i * s.d + j] /= n;
  }
}

export function saeEncode(s: SAE, x: ArrayLike<number>): F32 {
  const { d, k, p } = s;
  const f = new Float32Array(k);
  for (let j = 0; j < d; j++) {
    const xj = x[j] - p.bd[j];
    if (xj === 0) continue;
    for (let i = 0; i < k; i++) f[i] += xj * p.We[j * k + i];
  }
  for (let i = 0; i < k; i++) f[i] = Math.max(0, f[i] + p.be[i]);
  return f;
}
export function saeDecode(s: SAE, f: ArrayLike<number>): F32 {
  const { d, k, p } = s;
  const y = Float32Array.from(p.bd);
  for (let i = 0; i < k; i++) if (f[i]) for (let j = 0; j < d; j++) y[j] += f[i] * p.Wd[i * d + j];
  return y;
}

/** Loss ‖x − x̂‖² + λ Σ fᵢ averaged over the batch; accumulates gradients when g is given. */
export function saeLossGrad(s: SAE, X: ArrayLike<number>[], lambda: number, g?: SAE["p"]) {
  const { d, k, p } = s;
  let mse = 0, l1 = 0, l0 = 0;
  const B = X.length;
  const fired = new Uint8Array(k);
  for (const x of X) {
    const f = saeEncode(s, x);
    const y = saeDecode(s, f);
    const e = new Float32Array(d);
    for (let j = 0; j < d; j++) { e[j] = y[j] - x[j]; mse += e[j] * e[j]; }
    for (let i = 0; i < k; i++) if (f[i] > 0) { l1 += f[i]; l0++; fired[i] = 1; }
    if (!g) continue;
    // x̂ = f·Wd + bd → dbd = 2e, dWd_i = 2 f_i e, df_i = 2 Wd_i·e + λ
    const df = new Float32Array(k);
    for (let j = 0; j < d; j++) g.bd[j] += (2 * e[j]) / B;
    for (let i = 0; i < k; i++) {
      if (f[i] <= 0) continue;
      let s2 = 0;
      for (let j = 0; j < d; j++) {
        s2 += p.Wd[i * d + j] * e[j];
        g.Wd[i * d + j] += (2 * f[i] * e[j]) / B;
      }
      df[i] = (2 * s2 + lambda) / B;
      g.be[i] += df[i];
    }
    // f = ReLU((x − bd)·We + be): dWe += (x − bd) ⊗ df, dbd −= We·df
    for (let j = 0; j < d; j++) {
      const xj = x[j] - p.bd[j];
      let s3 = 0;
      for (let i = 0; i < k; i++) {
        if (!df[i]) continue;
        g.We[j * k + i] += xj * df[i];
        s3 += p.We[j * k + i] * df[i];
      }
      g.bd[j] -= s3;
    }
  }
  return { mse: mse / B, l1: l1 / B, l0: l0 / B, loss: (mse + lambda * l1) / B, fired };
}

/** One SAE step: Adam, then re-normalise decoder rows. Tracks which latents fired recently. */
export function saeStep(r: SAERun, X: ArrayLike<number>[], lambda: number) {
  const o = saeLossGrad(r.sae, X, lambda, r.g);
  adamStep(r.sae.p, r.g, r.adam);
  normalizeDecoder(r.sae);
  r.steps++;
  const a = r.steps === 1 ? 1 : 0.05;
  r.mse = (1 - a) * r.mse + a * o.mse;
  r.l0 = (1 - a) * r.l0 + a * o.l0;
  for (let i = 0; i < r.sae.k; i++) r.fired[i] = 0.98 * r.fired[i] + 0.02 * o.fired[i];
  return o;
}

/** Fraction of variance unexplained on a dataset (0 = perfect). */
export function saeFVU(s: SAE, X: ArrayLike<number>[]) {
  const d = s.d, mean = new Float64Array(d);
  for (const x of X) for (let j = 0; j < d; j++) mean[j] += x[j] / X.length;
  let num = 0, den = 0;
  for (const x of X) {
    const y = saeDecode(s, saeEncode(s, x));
    for (let j = 0; j < d; j++) { num += (x[j] - y[j]) ** 2; den += (x[j] - mean[j]) ** 2; }
  }
  return den ? num / den : 0;
}

/** For each true direction (columns of a toy W), the best |cos| with any SAE decoder row. */
export function dictionaryMatch(s: SAE, truth: ArrayLike<number>[]): number[] {
  return truth.map((t) => {
    let best = 0;
    for (let i = 0; i < s.k; i++) best = Math.max(best, cosine(t, s.p.Wd.subarray(i * s.d, (i + 1) * s.d)));
    return best;
  });
}

// =============================================================================================
// 7. Circuits in TinyGPT

/** The secret-code game the TinyGPT copy circuit was measured on (trainer's held-out template). */
export function secretCodeText(code: string, a = "pim", b = "tavi") {
  return `${a} made up a secret code: "${code}." ${b} said it back: "${code}."`;
}

/** Invented word: 2–3 consonant–vowel syllables (seeded). */
export function inventWord(rng: Rng) {
  const C = "bdfgklmnprstvz", V = "aeiou";
  return Array.from({ length: 2 + Math.floor(rng() * 2) }, () => C[Math.floor(rng() * C.length)] + V[Math.floor(rng() * 5)]).join("");
}

/** Token ids of the game (last 64 chars) and where the second copy of the code starts. */
export function codeGame(vocab: string[], code: string, a?: string, b?: string, ctx = 64) {
  const text = secretCodeText(code, a, b);
  const all = encodeChars(vocab, text);
  const ids = all.slice(-ctx);
  const cut = all.length - ids.length;
  const second = ids.length - code.length - 2; // first char of the repeated code
  const first = text.indexOf(`"${code}`) + 1 - cut;
  return { text: text.slice(cut), ids, first, second, len: code.length, cut };
}

/**
 * Copy report on the second copy: at each position t ∈ [second, second+len−1) the model predicts
 * ids[t+1]. Returns per-position argmax / probability of the right char, accuracy and mean loss.
 */
export function copyReport(model: GPT, ids: number[], second: number, len: number, ablate: string[] = [], trace?: Trace) {
  const tr = trace ?? forward(model, ids, { ablate });
  const rows: { t: number; target: number; guess: number; p: number; ok: boolean }[] = [];
  let lp = 0;
  for (let t = second; t < second + len - 1; t++) {
    const pr = tr.probs[t];
    const target = ids[t + 1], guess = argmax(pr);
    rows.push({ t, target, guess, p: pr[target], ok: guess === target });
    lp += -Math.log(Math.max(pr[target], 1e-9));
  }
  const acc = rows.length ? rows.filter((r) => r.ok).length / rows.length : 0;
  return { rows, acc, loss: rows.length ? lp / rows.length : 0, trace: tr };
}

/**
 * Induction target of each position: the j+1 after the most recent earlier occurrence j of the
 * same bigram (ids[t−1], ids[t]), or −1 when the bigram is new (Olsson et al. 2022 definition).
 */
export function inductionTargets(ids: number[]): number[] {
  return ids.map((_, t) => {
    if (t < 2) return -1;
    for (let k = t - 1; k >= 1; k--) if (ids[k] === ids[t] && ids[k - 1] === ids[t - 1] && k + 1 < t) return k + 1;
    return -1;
  });
}

/** Mean attention of a weight matrix to the induction targets (positions with a target only). */
export function inductionAttention(weights: ArrayLike<number>[], targets: number[], from = 0) {
  let s = 0, n = 0;
  for (let t = from; t < targets.length; t++) if (targets[t] >= 0) { s += weights[t][targets[t]]; n++; }
  return n ? s / n : 0;
}

/**
 * Path ablation: recompute one head's attention with its queries read from trace `qTr` and its
 * keys from trace `kTr` (e.g. keys from a run with earlier heads knocked out). Exact for
 * learned-position models; returns weights [T][T] (causal).
 */
export function headWeightsMixed(model: GPT, qTr: Trace, kTr: Trace, layer: number, head: number): F32[] {
  const c = model.config, L = model.weights.layers[layer];
  const d = c.dModel, dh = d / c.nHead, T = qTr.tokens.length;
  const lnq = qTr.layers[layer].residIn.map((r) => layerNorm(r, L.ln1g, L.ln1b));
  const lnk = kTr.layers[layer].residIn.map((r) => layerNorm(r, L.ln1g, L.ln1b));
  const q = lnq.map((r) => linear(r, L.wq, L.bq, d).subarray(head * dh, (head + 1) * dh));
  const k = lnk.map((r) => linear(r, L.wk, L.bk, d).subarray(head * dh, (head + 1) * dh));
  const mask = causalMask(T);
  const sc = 1 / Math.sqrt(dh);
  return q.map((qi, i) =>
    gptSoftmax(k.map((kj, j) => {
      if (!mask[i][j]) return -Infinity;
      let s = 0;
      for (let e = 0; e < dh; e++) s += qi[e] * kj[e];
      return s * sc;
    })),
  );
}

/** Mean attention a head pays to offsets 0…maxOff back (offset 1 = previous token). */
export function offsetProfile(weights: ArrayLike<number>[], maxOff = 4, from = maxOff) {
  const out = new Array<number>(maxOff + 1).fill(0);
  let n = 0;
  for (let t = from; t < weights.length; t++) {
    n++;
    for (let o = 0; o <= maxOff; o++) out[o] += weights[t][t - o];
  }
  return out.map((v) => (n ? v / n : 0));
}

// ---- SAE on TinyGPT: activations from generated text, feature summaries

/** Story starters (invented here) for sampling text from TinyGPT. */
export const SAE_PROMPTS = [
  "once there was a ", "the little ", "\"hello,\" said ", "one, two, ", "a blue ", "in the morning ", "the fox ",
  "he made up a secret code: \"", "she sang: \"la ", "three red ", "they went to the ", "what is it? ",
];

export type ActSample = { text: string; pos: number; act: F32 };

/**
 * Sample one sequence from TinyGPT (temperature T, seeded) and return the residual stream entering
 * layer 2 at every position, with the text. Positions inside the prompt are included.
 */
export function sampleActivations(model: GPT, prompt: string, rng: Rng, len = 64, T = 0.9): ActSample[] {
  const v = model.config.vocab;
  const toks = encodeChars(v, prompt).slice(0, len);
  const cache = createCache(model);
  const acts: F32[] = [];
  let last = null as ReturnType<typeof step> | null;
  for (const t of toks) {
    last = step(model, t, cache);
    acts.push(last.layers[1].residIn);
  }
  while (toks.length < len && last) {
    const p = gptSoftmax(last.logits, T);
    let u = rng(), k = 0;
    for (; k < p.length - 1; k++) if ((u -= p[k]) <= 0) break;
    toks.push(k);
    last = step(model, k, cache);
    acts.push(last.layers[1].residIn);
  }
  const text = toks.map((t) => v[t]).join("");
  return acts.map((act, pos) => ({ text, pos, act }));
}

/** Scale so the mean ‖x‖ = √d (Anthropic's convention), and return the data mean. */
export function normalizeActs(X: ArrayLike<number>[]) {
  const d = X[0]?.length ?? 0;
  let s = 0;
  for (const x of X) s += Math.hypot(...Array.from(x));
  const scale = X.length ? Math.sqrt(d) / (s / X.length) : 1;
  const Y = X.map((x) => Float32Array.from(x, (v) => v * scale));
  const mean = new Float32Array(d);
  for (const y of Y) for (let j = 0; j < d; j++) mean[j] += y[j] / Y.length;
  return { Y, scale, mean };
}

export type FeatureCard = {
  index: number;
  /** Share of samples where it is active (> 0). */
  freq: number;
  max: number;
  /** Most common current character among the top contexts, and its share (purity). */
  label: string;
  purity: number;
  top: { text: string; pos: number; a: number }[];
};

/**
 * Summarise one latent (or neuron) from its activation on every sample: top-k distinct contexts
 * (12 characters ending at the token) and purity = share of those whose current character is the
 * most common one.
 */
export function featureCard(index: number, acts: ArrayLike<number>, samples: { text: string; pos: number }[], k = 12): FeatureCard {
  const order = Array.from(acts, (a, i) => [a, i] as [number, number]).filter(([a]) => a > 0).sort((a, b) => b[0] - a[0]);
  const seen = new Set<string>();
  const top: FeatureCard["top"] = [];
  for (const [a, i] of order) {
    const s = samples[i];
    const key = s.text.slice(Math.max(0, s.pos - 6), s.pos + 1);
    if (seen.has(key)) continue;
    seen.add(key);
    top.push({ text: s.text, pos: s.pos, a });
    if (top.length >= k) break;
  }
  const counts = new Map<string, number>();
  for (const t of top) counts.set(t.text[t.pos], (counts.get(t.text[t.pos]) ?? 0) + 1);
  let label = "", best = 0;
  for (const [c, n] of counts) if (n > best) { best = n; label = c; }
  let active = 0;
  for (let i = 0; i < acts.length; i++) if (acts[i] > 0) active++;
  return { index, freq: acts.length ? active / acts.length : 0, max: order[0]?.[0] ?? 0, label, purity: top.length ? best / top.length : 0, top };
}
