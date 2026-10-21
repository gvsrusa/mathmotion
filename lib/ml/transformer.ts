// Transformer maths for the L13 attention lessons (package g-attn). Pure, dependency-free, tested in
// tests/unit/transformer.test.ts. Visuals in components/visuals/ai/transformer/ call these.
//
// - Toy attention on plain number[] vectors: attend (one query), selfAttention (Q = XW_Q …).
// - Positions: sinusoidal encodings (Vaswani et al. 2017) and rotary embeddings (Su et al. 2021),
//   with the relative-position property RoPE is built on.
// - Efficient attention: exact full attention, online softmax (Milakov & Gimelshein 2018), tiled
//   "FlashAttention-style" forward (Dao et al. 2022) with memory / traffic counters, sliding-window,
//   strided and global sparse masks (Child et al. 2019, Beltagy et al. 2020, Zaheer et al. 2020),
//   causal linear attention (Katharopoulos et al. 2020).
// - The residual stream of TinyGPT with sublayers switched off, plus the "logit lens" (decode the
//   stream at any depth through the final LayerNorm and unembedding; nostalgebraist 2020).
// - A count-based word model for the BERT-vs-GPT fill-in-the-blank game.

import { gelu, layerNorm, linear, softmax, type GPT } from "./gpt";

export type Vec = number[];

export const dotv = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

/** Plain softmax on number[] (stable; −Infinity → 0). */
export function softmaxv(x: number[], temperature = 1): number[] {
  const m = Math.max(...x);
  if (m === -Infinity) return x.map(() => 0);
  const e = x.map((v) => (v === -Infinity ? 0 : Math.exp((v - m) / temperature)));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

export type AttendResult = { scores: number[]; weights: number[]; out: Vec };

/**
 * One query attending over keys: scores sᵢ = scale·q·kᵢ, weights = softmax(s) over the allowed
 * keys (mask[i] false → weight 0), out = Σ wᵢ vᵢ. Default scale 1/√d.
 */
export function attend(q: Vec, keys: Vec[], values: Vec[], opts: { scale?: number; mask?: boolean[] } = {}): AttendResult {
  const scale = opts.scale ?? 1 / Math.sqrt(q.length || 1);
  const scores = keys.map((k) => scale * dotv(q, k));
  const weights = softmaxv(scores.map((s, i) => (opts.mask && !opts.mask[i] ? -Infinity : s)));
  const dv = values[0]?.length ?? 0;
  const out = new Array(dv).fill(0);
  weights.forEach((w, i) => {
    for (let e = 0; e < dv; e++) out[e] += w * values[i][e];
  });
  return { scores, weights, out };
}

/** x·W for a row vector x and W shaped [x.length][out] (same convention as lib/ml/gpt.ts). */
export const matvec = (x: Vec, W: number[][]): Vec => W[0].map((_, j) => x.reduce((s, xi, i) => s + xi * W[i][j], 0));

/** 2×2 matrix that rotates by `angle` and scales by `scale` (row-vector convention: x·R). */
export const rotScale = (angle: number, scale = 1): number[][] => [
  [scale * Math.cos(angle), scale * Math.sin(angle)],
  [-scale * Math.sin(angle), scale * Math.cos(angle)],
];

/** Shannon entropy (nats) of a probability vector. */
export const entropy = (p: ArrayLike<number>) => {
  let h = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) h -= p[i] * Math.log(p[i]);
  return h;
};

export type SelfAttention = { Q: Vec[]; K: Vec[]; V: Vec[]; scores: number[][]; weights: number[][]; out: Vec[] };

/** Single-head self-attention on rows of X: Q = XW_Q, K = XW_K, V = XW_V, softmax(QKᵀ·scale)V. */
export function selfAttention(X: Vec[], Wq: number[][], Wk: number[][], Wv: number[][], opts: { causal?: boolean; scale?: number } = {}): SelfAttention {
  const Q = X.map((x) => matvec(x, Wq));
  const K = X.map((x) => matvec(x, Wk));
  const V = X.map((x) => matvec(x, Wv));
  const rows = Q.map((q, i) => attend(q, K, V, { scale: opts.scale, mask: opts.causal ? K.map((_, j) => j <= i) : undefined }));
  return { Q, K, V, scores: rows.map((r) => r.scores), weights: rows.map((r) => r.weights), out: rows.map((r) => r.out) };
}

// ---------------------------------------------------------------------------------------------
// Positions

/** Angular frequency of pair i (dimensions 2i, 2i+1): ωᵢ = base^(−2i/d). */
export const pairFreq = (i: number, d: number, base = 10000) => Math.pow(base, (-2 * i) / d);

/** Sinusoidal position encoding (Vaswani et al. 2017): PE[2i] = sin(pos·ωᵢ), PE[2i+1] = cos(pos·ωᵢ). */
export function sinusoidal(pos: number, d: number, base = 10000): Vec {
  const pe = new Array(d).fill(0);
  for (let i = 0; i < d / 2; i++) {
    const a = pos * pairFreq(i, d, base);
    pe[2 * i] = Math.sin(a);
    pe[2 * i + 1] = Math.cos(a);
  }
  return pe;
}

/**
 * The linear map that shifts a sinusoidal encoding by k positions, PE(p + k) = PE(p)·M_k: block
 * diagonal, one 2×2 rotation by k·ωᵢ per pair. It does not depend on p (the "relative offsets are
 * linear" remark in Vaswani et al. §3.5).
 */
export function shiftPE(pe: Vec, k: number, base = 10000): Vec {
  const d = pe.length, y = new Array(d).fill(0);
  for (let i = 0; i < d / 2; i++) {
    const a = k * pairFreq(i, d, base), c = Math.cos(a), s = Math.sin(a);
    const sn = pe[2 * i], cs = pe[2 * i + 1];
    y[2 * i] = sn * c + cs * s; // sin(x + a)
    y[2 * i + 1] = cs * c - sn * s; // cos(x + a)
  }
  return y;
}

/** RoPE (Su et al. 2021) on number[]: rotate pair (2i, 2i+1) by pos·ωᵢ. Matches gpt.ts `rope`. */
export function ropeRotate(x: Vec, pos: number, base = 10000): Vec {
  const d = x.length, y = new Array(d).fill(0);
  for (let i = 0; i < d / 2; i++) {
    const a = pos * pairFreq(i, d, base), c = Math.cos(a), s = Math.sin(a);
    y[2 * i] = x[2 * i] * c - x[2 * i + 1] * s;
    y[2 * i + 1] = x[2 * i] * s + x[2 * i + 1] * c;
  }
  return y;
}

/** RoPE attention score between a query at position m and a key at position n (unscaled). */
export const ropeScore = (q: Vec, k: Vec, m: number, n: number, base = 10000) => dotv(ropeRotate(q, m, base), ropeRotate(k, n, base));

/**
 * The same score written as a function of the offset m − n only (Su et al. eq. 16 in real form):
 * Σᵢ (q₂ᵢk₂ᵢ + q₂ᵢ₊₁k₂ᵢ₊₁)·cos((m−n)ωᵢ) − (q₂ᵢ₊₁k₂ᵢ − q₂ᵢk₂ᵢ₊₁)·sin((m−n)ωᵢ).
 */
export function ropeScoreRelative(q: Vec, k: Vec, offset: number, base = 10000): number {
  const d = q.length;
  let s = 0;
  for (let i = 0; i < d / 2; i++) {
    const a = offset * pairFreq(i, d, base);
    const re = q[2 * i] * k[2 * i] + q[2 * i + 1] * k[2 * i + 1];
    const im = q[2 * i + 1] * k[2 * i] - q[2 * i] * k[2 * i + 1];
    s += re * Math.cos(a) - im * Math.sin(a);
  }
  return s;
}

/** Wavelength (in positions) of pair i: 2π/ωᵢ. */
export const wavelength = (i: number, d: number, base = 10000) => (2 * Math.PI) / pairFreq(i, d, base);

// ---------------------------------------------------------------------------------------------
// Exact, tiled and sparse attention

export type Mat = number[][];

/** Full attention, materialising the T×T weights: softmax(QKᵀ·scale + mask)V. */
export function fullAttention(Q: Mat, K: Mat, V: Mat, opts: { causal?: boolean; scale?: number; mask?: boolean[][] } = {}) {
  const scale = opts.scale ?? 1 / Math.sqrt(Q[0].length);
  const allowed = (i: number, j: number) => (opts.mask ? opts.mask[i][j] : !opts.causal || j <= i);
  const weights = Q.map((q, i) => softmaxv(K.map((k, j) => (allowed(i, j) ? scale * dotv(q, k) : -Infinity))));
  const out = weights.map((w) => {
    const o = new Array(V[0].length).fill(0);
    w.forEach((wj, j) => {
      if (wj) for (let e = 0; e < o.length; e++) o[e] += wj * V[j][e];
    });
    return o;
  });
  return { weights, out };
}

export type OnlineStep = { block: number; m: number; l: number; out: Vec };

/**
 * Online softmax attention for ONE query, reading keys/values in blocks of `block`. Keeps a running
 * max m, running denominator l = Σ exp(s − m) and an unnormalised accumulator; each block rescales
 * the old state by exp(m_old − m_new). Returns the exact softmax-weighted sum and the state after
 * each block (out = acc / l so far).
 */
export function onlineAttention(q: Vec, K: Mat, V: Mat, block: number, opts: { scale?: number; limit?: number } = {}) {
  const scale = opts.scale ?? 1 / Math.sqrt(q.length);
  const T = Math.min(K.length, opts.limit ?? K.length);
  const dv = V[0].length;
  let m = -Infinity, l = 0;
  let acc = new Array(dv).fill(0);
  const steps: OnlineStep[] = [];
  for (let b0 = 0, bi = 0; b0 < T; b0 += block, bi++) {
    const b1 = Math.min(T, b0 + block);
    let bm = -Infinity;
    const s: number[] = [];
    for (let j = b0; j < b1; j++) {
      s.push(scale * dotv(q, K[j]));
      bm = Math.max(bm, s[s.length - 1]);
    }
    const mNew = Math.max(m, bm);
    const corr = m === -Infinity ? 0 : Math.exp(m - mNew);
    acc = acc.map((a) => a * corr);
    l *= corr;
    for (let j = b0; j < b1; j++) {
      const p = Math.exp(s[j - b0] - mNew);
      l += p;
      for (let e = 0; e < dv; e++) acc[e] += p * V[j][e];
    }
    m = mNew;
    steps.push({ block: bi, m, l, out: acc.map((a) => a / l) });
  }
  return { out: acc.map((a) => a / l), m, l, steps };
}

export type TileInfo = { qi: number; kj: number; skipped: boolean };

/**
 * Tiled exact attention in the style of FlashAttention's forward pass: query blocks of Bq rows and
 * key/value blocks of Bk rows; for every (query block, key block) tile only a Bq×Bk score tile and
 * per-row running (m, l, acc) live in fast memory. Tiles entirely above the causal diagonal are
 * skipped. Counters: `peakTile` floats of scores alive at once (Bq·Bk), `hbmFloats` floats read and
 * written in slow memory (Q, K, V blocks loaded per tile + O written once), vs `naiveFloats` for the
 * standard algorithm that writes and re-reads the T×T matrix.
 */
export function tiledAttention(Q: Mat, K: Mat, V: Mat, opts: { Bq: number; Bk: number; causal?: boolean; scale?: number }) {
  const { Bq, Bk } = opts;
  const T = Q.length, d = Q[0].length, dv = V[0].length;
  const scale = opts.scale ?? 1 / Math.sqrt(d);
  const out: Mat = Array.from({ length: T }, () => new Array(dv).fill(0));
  const tiles: TileInfo[] = [];
  let hbm = 0;
  for (let q0 = 0, qi = 0; q0 < T; q0 += Bq, qi++) {
    const q1 = Math.min(T, q0 + Bq);
    hbm += (q1 - q0) * d; // load Q block
    const m = new Array(q1 - q0).fill(-Infinity), l = new Array(q1 - q0).fill(0);
    const acc: Mat = Array.from({ length: q1 - q0 }, () => new Array(dv).fill(0));
    for (let k0 = 0, kj = 0; k0 < T; k0 += Bk, kj++) {
      const k1 = Math.min(T, k0 + Bk);
      const skipped = !!opts.causal && k0 > q1 - 1;
      tiles.push({ qi, kj, skipped });
      if (skipped) continue;
      hbm += (k1 - k0) * (d + dv); // load K and V blocks
      for (let r = q0; r < q1; r++) {
        const ri = r - q0;
        const s: number[] = [];
        let bm = -Infinity;
        for (let j = k0; j < k1; j++) {
          const v = opts.causal && j > r ? -Infinity : scale * dotv(Q[r], K[j]);
          s.push(v);
          bm = Math.max(bm, v);
        }
        if (bm === -Infinity) continue;
        const mNew = Math.max(m[ri], bm);
        const corr = m[ri] === -Infinity ? 0 : Math.exp(m[ri] - mNew);
        l[ri] *= corr;
        for (let e = 0; e < dv; e++) acc[ri][e] *= corr;
        for (let j = k0; j < k1; j++) {
          const sv = s[j - k0];
          if (sv === -Infinity) continue;
          const p = Math.exp(sv - mNew);
          l[ri] += p;
          for (let e = 0; e < dv; e++) acc[ri][e] += p * V[j][e];
        }
        m[ri] = mNew;
      }
    }
    for (let r = q0; r < q1; r++) out[r] = acc[r - q0].map((a) => a / l[r - q0]);
    hbm += (q1 - q0) * dv; // write O block
  }
  const naiveFloats = T * d * 2 + T * dv + 4 * T * T + T * dv; // read Q,K,V; write S, read S, write P, read P; write O
  return { out, tiles, peakTile: Bq * Bk, hbmFloats: hbm, naiveFloats };
}

/** Largest absolute difference between two matrices. */
export const maxDiff = (A: Mat, B: Mat) => A.reduce((m, r, i) => r.reduce((mm, v, j) => Math.max(mm, Math.abs(v - B[i][j])), m), 0);

export type SparseKind = "full" | "causal" | "window" | "strided" | "global" | "linear";

/**
 * Attention patterns (mask[q][k] true = computed). "window": causal sliding window of w keys
 * (Longformer / Mistral style); "strided": Sparse Transformer (Child et al. 2019): the last `w` keys
 * plus every key at a multiple-of-w distance; "global": window plus `g` global tokens that see and
 * are seen by everyone (Longformer / BigBird); "full" and "causal" are dense. "linear" has no
 * matrix at all; its mask is reported as causal for drawing.
 */
export function sparseMask(kind: SparseKind, T: number, w = 4, g = 1): boolean[][] {
  return Array.from({ length: T }, (_, q) =>
    Array.from({ length: T }, (_, k) => {
      if (kind === "full") return true;
      if (k > q && kind !== "global") return false;
      if (kind === "causal" || kind === "linear") return true;
      const near = q - k < w && k <= q;
      if (kind === "window") return near;
      if (kind === "strided") return near || (q - k) % w === 0;
      return near || k < g || q < g; // global
    }),
  );
}

export const maskCount = (mask: boolean[][]) => mask.reduce((s, r) => s + r.filter(Boolean).length, 0);

/** Every query can still reach every earlier key through at most `hops` layers of this mask? */
export function reachable(mask: boolean[][], hops: number): number {
  const T = mask.length;
  let R = mask.map((r) => r.slice());
  for (let h = 1; h < hops; h++) R = R.map((row, q) => row.map((_, k) => R[q].some((on, j) => on && mask[j][k]) || R[q][k]));
  let ok = 0, all = 0;
  for (let q = 0; q < T; q++) for (let k = 0; k <= q; k++) {
    all++;
    if (R[q][k]) ok++;
  }
  return ok / all;
}

/** φ(x) = elu(x) + 1, the positive feature map of Katharopoulos et al. 2020. */
export const eluPlus1 = (x: number) => (x > 0 ? x + 1 : Math.exp(x));

/**
 * Causal linear attention: outᵢ = φ(qᵢ)ᵀSᵢ / φ(qᵢ)ᵀzᵢ with running Sᵢ = Σ_{j≤i} φ(kⱼ)vⱼᵀ (d×dv) and
 * zᵢ = Σ_{j≤i} φ(kⱼ). O(T·d·dv) time and O(d·dv) state instead of a T×T matrix.
 */
export function linearAttention(Q: Mat, K: Mat, V: Mat) {
  const d = Q[0].length, dv = V[0].length;
  const S = Array.from({ length: d }, () => new Array(dv).fill(0));
  const z = new Array(d).fill(0);
  return Q.map((q, i) => {
    const fk = K[i].map(eluPlus1);
    for (let a = 0; a < d; a++) {
      z[a] += fk[a];
      for (let e = 0; e < dv; e++) S[a][e] += fk[a] * V[i][e];
    }
    const fq = q.map(eluPlus1);
    const den = dotv(fq, z);
    return Array.from({ length: dv }, (_, e) => fq.reduce((s, f, a) => s + f * S[a][e], 0) / den);
  });
}

/** The same thing written the slow way, weights wᵢⱼ ∝ φ(qᵢ)·φ(kⱼ) for j ≤ i (for tests and drawing). */
export function linearAttentionWeights(Q: Mat, K: Mat): Mat {
  return Q.map((q, i) => {
    const fq = q.map(eluPlus1);
    const raw = K.map((k, j) => (j <= i ? dotv(fq, k.map(eluPlus1)) : 0));
    const s = raw.reduce((a, b) => a + b, 0);
    return raw.map((r) => r / s);
  });
}

/**
 * Rough memory for one head's attention at sequence length T (floats held for the score / state):
 * dense = T², flash = Bq·Bk tile + 2T running stats, window = T·w, strided ≈ T·(w + T/w),
 * global ≈ T·(w + 2g), linear = d·d state.
 */
export function attentionFloats(kind: SparseKind | "flash", T: number, opts: { w?: number; g?: number; d?: number; B?: number } = {}) {
  const w = Math.min(opts.w ?? 256, T), g = opts.g ?? 1, d = opts.d ?? 64, B = opts.B ?? 64;
  switch (kind) {
    case "full":
    case "causal":
      return T * T;
    case "flash":
      return B * B + 2 * T;
    case "window":
      return T * w;
    case "strided":
      return T * Math.min(T, w + Math.ceil(T / w));
    case "global":
      return T * Math.min(T, w + 2 * g);
    case "linear":
      return d * d;
  }
}

/** Seeded matrix of standard normals (for demos and tests). */
export function randMat(rows: number, cols: number, seed: number, scale = 1): Mat {
  let a = seed >>> 0;
  const r = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => scale * Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r())),
  );
}

// ---------------------------------------------------------------------------------------------
// Residual stream of a GPT with sublayers switched off, and the logit lens

export type StreamSkip = { attn?: boolean[]; mlp?: boolean[] };

export type StreamTrace = {
  /** Residual stream at every position after each stage: [stage][T][d]; stage 0 = embedding,
   * then (attention, MLP) per layer. */
  stages: Float32Array[][];
  /** What each sublayer wrote into the stream: [stage − 1][T][d] (zeros when switched off). */
  writes: Float32Array[][];
  /** Attention weights [layer][head][query][key]. */
  attn: Float32Array[][][];
};

/**
 * Forward pass that keeps the residual stream after every sublayer and can switch sublayers off
 * (an "off" sublayer writes nothing: the stream passes it unchanged). With nothing skipped this is
 * the same computation as gpt.ts `forward` (tested). Learned positions only use `wpe`; for RoPE
 * models the rotation is applied to q and k.
 */
export function residualStream(model: GPT, tokens: number[], skip: StreamSkip = {}): StreamTrace {
  const { config: c, weights: w } = model;
  const T = tokens.length, d = c.dModel, H = c.nHead, dh = d / H, scale = 1 / Math.sqrt(dh);
  let x = tokens.map((t, p) => {
    const e = w.wte.slice(t * d, (t + 1) * d);
    if (c.pos === "learned") for (let i = 0; i < d; i++) e[i] += w.wpe[p * d + i];
    return e;
  });
  const stages: Float32Array[][] = [x];
  const writes: Float32Array[][] = [];
  const attn: Float32Array[][][] = [];
  const rot = (v: Float32Array, p: number) => (c.pos === "rope" ? Float32Array.from(ropeRotate(Array.from(v), p, c.ropeBase)) : v);
  for (let l = 0; l < c.nLayer; l++) {
    const L = w.layers[l];
    const ln1 = x.map((r) => layerNorm(r, L.ln1g, L.ln1b));
    const Q = ln1.map((r) => linear(r, L.wq, L.bq, d)), K = ln1.map((r) => linear(r, L.wk, L.bk, d)), Vv = ln1.map((r) => linear(r, L.wv, L.bv, d));
    const concat = Array.from({ length: T }, () => new Float32Array(d));
    const heads: Float32Array[][] = [];
    for (let h = 0; h < H; h++) {
      const q = Q.map((r, t) => rot(r.subarray(h * dh, (h + 1) * dh), t));
      const k = K.map((r, t) => rot(r.subarray(h * dh, (h + 1) * dh), t));
      const W = q.map((qi, i) => softmax(k.map((kj, j) => (j <= i ? dotv(qi, kj) * scale : -Infinity))));
      heads.push(W);
      W.forEach((wr, i) => {
        for (let j = 0; j <= i; j++) if (wr[j]) for (let e = 0; e < dh; e++) concat[i][h * dh + e] += wr[j] * Vv[j][h * dh + e];
      });
    }
    attn.push(heads);
    const aOut = skip.attn?.[l] ? x.map(() => new Float32Array(d)) : concat.map((r) => linear(r, L.wo, L.bo, d));
    x = x.map((r, t) => r.map((v, i) => v + aOut[t][i]));
    writes.push(aOut);
    stages.push(x);
    const mOut = skip.mlp?.[l]
      ? x.map(() => new Float32Array(d))
      : x.map((r) => linear(linear(layerNorm(r, L.ln2g, L.ln2b), L.w1, L.b1, c.dFF).map(gelu), L.w2, L.b2, d));
    x = x.map((r, t) => r.map((v, i) => v + mOut[t][i]));
    writes.push(mOut);
    stages.push(x);
  }
  return { stages, writes, attn };
}

/** Logit lens: decode a residual-stream vector with the final LayerNorm + tied unembedding. */
export function logitLens(model: GPT, x: Float32Array): Float32Array {
  const { config: c, weights: w } = model;
  const d = c.dModel, V = c.vocab.length;
  const f = layerNorm(x, w.lnfg, w.lnfb);
  const logits = new Float32Array(V);
  for (let v = 0; v < V; v++) logits[v] = dotv(f, w.wte.subarray(v * d, (v + 1) * d));
  return softmax(logits);
}

export const norm = (x: ArrayLike<number>) => Math.sqrt(dotv(x, x));

// ---------------------------------------------------------------------------------------------
// Head diagnostics on any prompt (complements gpt.ts prevTokenScore / inductionScore)

export type HeadProfile = { prev: number; copy: number; self: number; gap: number; punct: number; reach: number };

/**
 * Measures one head on one prompt. prev: mean weight on t−1. copy: for positions whose last two
 * characters occurred earlier, mean weight on the character that followed that earlier occurrence
 * (the induction pattern of Olsson et al. 2022). self: weight on itself. gap / punct: weight on
 * spaces / punctuation. reach: mean distance looked back, Σ w·(t − k).
 */
export function headProfile(weights: ArrayLike<number>[], chars: string[]): HeadProfile {
  const T = weights.length;
  let prev = 0, self = 0, gap = 0, punct = 0, reach = 0, copy = 0, nc = 0;
  for (let t = 0; t < T; t++) {
    const W = weights[t];
    if (t > 0) prev += W[t - 1];
    self += W[t];
    let tgt = 0, has = false;
    for (let k = 0; k <= t; k++) {
      const ch = chars[k];
      if (ch === " ") gap += W[k];
      if (/[.,!?:"\n]/.test(ch)) punct += W[k];
      reach += W[k] * (t - k);
      if (t >= 1 && k >= 2 && k <= t - 1 && chars[k - 1] === chars[t] && chars[k - 2] === chars[t - 1]) {
        tgt += W[k];
        has = true;
      }
    }
    if (has) {
      copy += tgt;
      nc++;
    }
  }
  return { prev: T > 1 ? prev / (T - 1) : 0, copy: nc ? copy / nc : 0, self: self / T, gap: gap / T, punct: punct / T, reach: reach / T };
}

/** A one-word nickname for a head from its profile (thresholds tuned on TinyGPT). */
export function headNickname(p: HeadProfile): "copy" | "previous" | "punctuation" | "word gaps" | "mixed" {
  if (p.copy >= 0.25) return "copy";
  if (p.prev >= 0.33) return "previous";
  if (p.punct >= 0.4) return "punctuation";
  if (p.gap >= 0.3) return "word gaps";
  return "mixed";
}

/** Mean probability (and argmax accuracy) of the true next token over positions [from, to). */
export function nextTokenScore(probs: ArrayLike<number>[], tokens: number[], from: number, to = tokens.length - 1) {
  let p = 0, acc = 0, n = 0;
  for (let t = Math.max(0, from); t < Math.min(to, tokens.length - 1); t++) {
    const row = probs[t];
    let am = 0;
    for (let i = 1; i < row.length; i++) if (row[i] > row[am]) am = i;
    p += row[tokens[t + 1]];
    acc += am === tokens[t + 1] ? 1 : 0;
    n++;
  }
  return { p: n ? p / n : 0, acc: n ? acc / n : 0, n };
}

// ---------------------------------------------------------------------------------------------
// Count-based word model for the fill-in-the-blank vs next-word game (BERT vs GPT)

export type WordModel = { vocab: string[]; uni: Map<string, number>; bi: Map<string, Map<string, number>>; total: number };

export function trainWordModel(sentences: string[]): WordModel {
  const uni = new Map<string, number>(), bi = new Map<string, Map<string, number>>();
  let total = 0;
  for (const s of sentences) {
    const w = ["<s>", ...s.toLowerCase().split(/\s+/).filter(Boolean), "</s>"];
    w.forEach((a, i) => {
      uni.set(a, (uni.get(a) ?? 0) + 1);
      total++;
      if (i + 1 < w.length) {
        const m = bi.get(a) ?? new Map<string, number>();
        m.set(w[i + 1], (m.get(w[i + 1]) ?? 0) + 1);
        bi.set(a, m);
      }
    });
  }
  const vocab = [...uni.keys()].filter((v) => v !== "<s>" && v !== "</s>").sort();
  return { vocab, uni, bi, total };
}

/** P(b | a) with add-α smoothing over the vocabulary (+ end marker). */
export function bigramP(m: WordModel, a: string, b: string, alpha = 0.1) {
  const row = m.bi.get(a);
  const n = row ? [...row.values()].reduce((s, v) => s + v, 0) : 0;
  return ((row?.get(b) ?? 0) + alpha) / (n + alpha * (m.vocab.length + 1));
}

/**
 * Distribution over the word at position `i` of `words` (the blank). "causal": only the left
 * neighbour is visible, P(w | left). "bidirectional": both neighbours, P(w | left)·P(right | w),
 * normalised (a two-sided bigram, a toy stand-in for BERT's masked-LM head).
 */
export function guessWord(m: WordModel, words: string[], i: number, mode: "causal" | "bidirectional"): { word: string; p: number }[] {
  const left = i === 0 ? "<s>" : words[i - 1];
  const right = i + 1 < words.length ? words[i + 1] : "</s>";
  const raw = m.vocab.map((w) => bigramP(m, left, w) * (mode === "bidirectional" ? bigramP(m, w, right) : 1));
  const s = raw.reduce((a, b) => a + b, 0);
  return m.vocab.map((word, k) => ({ word, p: raw[k] / s })).sort((a, b) => b.p - a.p);
}

/**
 * Mask patterns for words: "causal" (GPT: each word sees itself and the left), "bidirectional"
 * (BERT: everyone sees everyone), "prefix" (prefix LM / T5 encoder part: the first `prefix` words
 * see each other, the rest are causal).
 */
export function wordMask(T: number, mode: "causal" | "bidirectional" | "prefix", prefix = 0): boolean[][] {
  return Array.from({ length: T }, (_, q) => Array.from({ length: T }, (_, k) => mode === "bidirectional" || k <= q || (mode === "prefix" && k < prefix && q < prefix)));
}
