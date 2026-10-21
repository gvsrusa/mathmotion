// Tiny decoder-only transformer ("TinyGPT"): a readable, dependency-free forward pass that returns
// everything a lesson might want to draw: per-layer/per-head Q, K, V, attention scores before and
// after softmax, the causal mask, residual-stream snapshots, MLP activations, logits and
// probabilities. Also incremental decoding with an exposed KV cache, and sampling utilities
// (temperature, top-k, top-p, greedy, beam search).
//
// The architecture follows GPT-2 / nanoGPT (pre-LayerNorm blocks, GELU MLP, tied unembedding),
// with an optional rotary position embedding (RoPE, Su et al. 2021) instead of learned positions.
// Ideas for what to expose were adapted from Poloclub's Transformer Explainer (MIT) and
// Brendan Bycroft's llm-viz (MIT); the code is written from scratch.
//
// This file uses only erasable TypeScript syntax so the offline trainer
// (scripts/ml/train-gpt.mjs) can import it directly with Node's type stripping.
//
// Conventions: a vector is a Float32Array; a matrix is a row-major Float32Array with a known
// shape [rows, cols]; activations are arrays of per-position vectors so a visual can index
// trace.layers[l].heads[h].weights[query][key] directly. Linear layers compute y = x·W + b with
// W shaped [in, out].

export type PosMode = "learned" | "rope";

export type GPTConfig = {
  /** Token strings; index = token id. For the char-level model each entry is one character. */
  vocab: string[];
  nLayer: number;
  nHead: number;
  dModel: number;
  /** MLP hidden width (usually 4 · dModel). */
  dFF: number;
  /** Maximum context length (positions 0 … ctx−1). */
  ctx: number;
  pos: PosMode;
  /** RoPE frequency base (default 10000). */
  ropeBase?: number;
};

export type LayerWeights = {
  ln1g: Float32Array; ln1b: Float32Array;
  wq: Float32Array; bq: Float32Array;
  wk: Float32Array; bk: Float32Array;
  wv: Float32Array; bv: Float32Array;
  wo: Float32Array; bo: Float32Array;
  ln2g: Float32Array; ln2b: Float32Array;
  w1: Float32Array; b1: Float32Array;
  w2: Float32Array; b2: Float32Array;
};

export type GPTWeights = {
  /** Token embedding [V, d]; also used (transposed) as the unembedding. */
  wte: Float32Array;
  /** Learned position embedding [ctx, d]; empty when pos = "rope". */
  wpe: Float32Array;
  layers: LayerWeights[];
  lnfg: Float32Array; lnfb: Float32Array;
};

export type GPT = { config: GPTConfig; weights: GPTWeights };

/** Every parameter tensor in serialisation order, with its shape. Shared by trainer and loader. */
export function paramSpec(c: GPTConfig): { name: string; shape: number[] }[] {
  const d = c.dModel, V = c.vocab.length, f = c.dFF;
  const spec: { name: string; shape: number[] }[] = [{ name: "wte", shape: [V, d] }];
  if (c.pos === "learned") spec.push({ name: "wpe", shape: [c.ctx, d] });
  for (let l = 0; l < c.nLayer; l++) {
    const p = `layers.${l}.`;
    spec.push(
      { name: p + "ln1g", shape: [d] }, { name: p + "ln1b", shape: [d] },
      { name: p + "wq", shape: [d, d] }, { name: p + "bq", shape: [d] },
      { name: p + "wk", shape: [d, d] }, { name: p + "bk", shape: [d] },
      { name: p + "wv", shape: [d, d] }, { name: p + "bv", shape: [d] },
      { name: p + "wo", shape: [d, d] }, { name: p + "bo", shape: [d] },
      { name: p + "ln2g", shape: [d] }, { name: p + "ln2b", shape: [d] },
      { name: p + "w1", shape: [d, f] }, { name: p + "b1", shape: [f] },
      { name: p + "w2", shape: [f, d] }, { name: p + "b2", shape: [d] },
    );
  }
  spec.push({ name: "lnfg", shape: [d] }, { name: "lnfb", shape: [d] });
  return spec;
}

export const paramCount = (c: GPTConfig) => paramSpec(c).reduce((s, p) => s + p.shape.reduce((a, b) => a * b, 1), 0);

/** Build a GPT from one flat Float32Array laid out in paramSpec order (views, no copies). */
export function fromFlat(config: GPTConfig, flat: Float32Array): GPT {
  let off = 0;
  const get = (n: number) => {
    const v = flat.subarray(off, off + n);
    off += n;
    return v;
  };
  const d = config.dModel, V = config.vocab.length, f = config.dFF;
  const wte = get(V * d);
  const wpe = config.pos === "learned" ? get(config.ctx * d) : new Float32Array(0);
  const layers: LayerWeights[] = [];
  for (let l = 0; l < config.nLayer; l++) {
    layers.push({
      ln1g: get(d), ln1b: get(d), wq: get(d * d), bq: get(d), wk: get(d * d), bk: get(d),
      wv: get(d * d), bv: get(d), wo: get(d * d), bo: get(d), ln2g: get(d), ln2b: get(d),
      w1: get(d * f), b1: get(f), w2: get(f * d), b2: get(d),
    });
  }
  const lnfg = get(d), lnfb = get(d);
  if (off !== flat.length) throw new Error(`weights: expected ${off} floats, got ${flat.length}`);
  return { config, weights: { wte, wpe, layers, lnfg, lnfb } };
}

/** Random GPT (normal(0, 0.02) weights, unit LayerNorm gains): for tests and as a trainer start. */
export function randomGPT(config: GPTConfig, seed = 1): GPT {
  const rng = mulberry32(seed);
  const flat = new Float32Array(paramCount(config));
  let off = 0;
  for (const p of paramSpec(config)) {
    const n = p.shape.reduce((a, b) => a * b, 1);
    const isGain = /ln.?g$/.test(p.name);
    const isBias = p.shape.length === 1 && !isGain;
    for (let i = 0; i < n; i++) flat[off + i] = isGain ? 1 : isBias ? 0 : 0.02 * gaussian(rng);
    off += n;
  }
  return fromFlat(config, flat);
}

// ---------------------------------------------------------------------------------------------
// Small numeric helpers

/** Seeded PRNG (mulberry32): same seed → same sequence, in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rng: () => number) {
  const u = Math.max(rng(), 1e-12), v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** y = x·W + b for one vector; W is [x.length, out]. */
export function linear(x: Float32Array, W: Float32Array, b: Float32Array | null, out: number): Float32Array {
  const y = new Float32Array(out);
  if (b) y.set(b);
  for (let i = 0; i < x.length; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const row = i * out;
    for (let j = 0; j < out; j++) y[j] += xi * W[row + j];
  }
  return y;
}

export function layerNorm(x: Float32Array, g: Float32Array, b: Float32Array, eps = 1e-5): Float32Array {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2;
  const rstd = 1 / Math.sqrt(v / n + eps);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = (x[i] - mean) * rstd * g[i] + b[i];
  return y;
}

/** GELU, tanh approximation (as in GPT-2). */
export const gelu = (x: number) => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

export function add(a: Float32Array, b: Float32Array): Float32Array {
  const y = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) y[i] = a[i] + b[i];
  return y;
}

/** Softmax of `x / temperature` (numerically stable). Entries equal to −Infinity get probability 0. */
export function softmax(x: ArrayLike<number>, temperature = 1): Float32Array {
  const n = x.length;
  let m = -Infinity;
  for (let i = 0; i < n; i++) if (x[i] > m) m = x[i];
  const y = new Float32Array(n);
  if (m === -Infinity) return y;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const e = x[i] === -Infinity ? 0 : Math.exp((x[i] - m) / temperature);
    y[i] = e;
    s += e;
  }
  for (let i = 0; i < n; i++) y[i] /= s;
  return y;
}

export function argmax(x: ArrayLike<number>) {
  let k = 0;
  for (let i = 1; i < x.length; i++) if (x[i] > x[k]) k = i;
  return k;
}

/** Rotate consecutive pairs (2i, 2i+1) of one head's vector by pos · base^(−2i/dh) (RoPE). */
export function rope(x: Float32Array, pos: number, base = 10000): Float32Array {
  const dh = x.length;
  const y = new Float32Array(dh);
  for (let i = 0; i < dh; i += 2) {
    const theta = pos * Math.pow(base, -i / dh);
    const c = Math.cos(theta), s = Math.sin(theta);
    y[i] = x[i] * c - x[i + 1] * s;
    y[i + 1] = x[i] * s + x[i + 1] * c;
  }
  return y;
}

/** mask[q][k] = true when query position q may attend to key position k. */
export function causalMask(T: number, causal = true): boolean[][] {
  return Array.from({ length: T }, (_, q) => Array.from({ length: T }, (_, k) => !causal || k <= q));
}

// ---------------------------------------------------------------------------------------------
// Char-level tokenizer for the trained model (its vocab is single characters)

/** Lower-cases and maps each character to its id; characters not in the vocab are dropped. */
export function encodeChars(vocab: string[], text: string): number[] {
  const idx = new Map(vocab.map((t, i) => [t, i]));
  const ids: number[] = [];
  for (const ch of text.toLowerCase()) {
    const id = idx.get(ch);
    if (id !== undefined) ids.push(id);
  }
  return ids;
}
export const decodeTokens = (vocab: string[], ids: number[]) => ids.map((i) => vocab[i] ?? "").join("");

// ---------------------------------------------------------------------------------------------
// Forward pass (whole sequence, no cache)

export type HeadTrace = {
  /** [T][dh] after RoPE when pos = "rope". */
  q: Float32Array[];
  k: Float32Array[];
  v: Float32Array[];
  /** Scaled dot products q·k/√dh for every (query, key) pair, before masking: [T][T]. */
  scores: Float32Array[];
  /** Attention weights after mask + softmax: [T][T]; each row sums to 1, masked entries are 0. */
  weights: Float32Array[];
  /** Weighted sum of values Σ_k w[q][k]·v[k]: [T][dh]. */
  out: Float32Array[];
};

export type LayerTrace = {
  /** Residual stream entering the block: [T][d]. */
  residIn: Float32Array[];
  ln1: Float32Array[];
  heads: HeadTrace[];
  /** Concatenated heads projected by W_O (what attention writes to the stream): [T][d]. */
  attnOut: Float32Array[];
  /** residIn + attnOut. */
  residMid: Float32Array[];
  ln2: Float32Array[];
  /** MLP hidden pre-activation [T][dFF] and after GELU. */
  mlpPre: Float32Array[];
  mlpAct: Float32Array[];
  /** What the MLP writes to the stream: [T][d]. */
  mlpOut: Float32Array[];
  /** residMid + mlpOut (= next layer's residIn). */
  residOut: Float32Array[];
};

export type Trace = {
  tokens: number[];
  /** Token embedding rows [T][d]. */
  tokEmb: Float32Array[];
  /** Learned position rows [T][d] (zeros for RoPE: positions enter inside attention). */
  posEmb: Float32Array[];
  /** tokEmb + posEmb: residual stream at the start. */
  embed: Float32Array[];
  /** mask[q][k] (true = allowed). */
  mask: boolean[][];
  layers: LayerTrace[];
  /** Final LayerNorm output [T][d]. */
  lnf: Float32Array[];
  /** Next-token logits at every position [T][V], and their softmax. */
  logits: Float32Array[];
  probs: Float32Array[];
};

export type ForwardOptions = {
  /** Causal mask on (default). false = bidirectional (BERT-style) attention, for comparison. */
  causal?: boolean;
  /** Ablate heads: zero the output of these "layer.head" pairs (e.g. ["0.2"]). */
  ablate?: string[];
};

const split = (x: Float32Array, h: number, dh: number) => x.subarray(h * dh, (h + 1) * dh);

function embedAt(model: GPT, token: number, pos: number) {
  const { config: c, weights: w } = model;
  const d = c.dModel;
  if (token < 0 || token >= c.vocab.length) throw new Error(`token id ${token} out of range`);
  if (c.pos === "learned" && pos >= c.ctx) throw new Error(`position ${pos} ≥ context ${c.ctx}`);
  const tok = w.wte.slice(token * d, (token + 1) * d);
  const pe = c.pos === "learned" ? w.wpe.slice(pos * d, (pos + 1) * d) : new Float32Array(d);
  return { tok, pe, x: add(tok, pe) };
}

function unembed(model: GPT, x: Float32Array) {
  const { config: c, weights: w } = model;
  const d = c.dModel, V = c.vocab.length;
  const f = layerNorm(x, w.lnfg, w.lnfb);
  const logits = new Float32Array(V);
  for (let v = 0; v < V; v++) {
    let s = 0;
    const row = v * d;
    for (let i = 0; i < d; i++) s += f[i] * w.wte[row + i];
    logits[v] = s;
  }
  return { lnf: f, logits };
}

function mlp(L: LayerWeights, x: Float32Array, dFF: number, d: number) {
  const pre = linear(x, L.w1, L.b1, dFF);
  const act = pre.map(gelu);
  return { pre, act, out: linear(act, L.w2, L.b2, d) };
}

/** Run the whole sequence through the model and return every intermediate value. */
export function forward(model: GPT, tokens: number[], opts: ForwardOptions = {}): Trace {
  const { config: c, weights: w } = model;
  const T = tokens.length, d = c.dModel, H = c.nHead, dh = d / H;
  const scale = 1 / Math.sqrt(dh);
  const mask = causalMask(T, opts.causal !== false);
  const ablate = new Set(opts.ablate ?? []);
  const emb = tokens.map((t, i) => embedAt(model, t, i));
  let x = emb.map((e) => e.x);
  const layers: LayerTrace[] = [];
  for (let l = 0; l < c.nLayer; l++) {
    const L = w.layers[l];
    const ln1 = x.map((r) => layerNorm(r, L.ln1g, L.ln1b));
    const Q = ln1.map((r) => linear(r, L.wq, L.bq, d));
    const K = ln1.map((r) => linear(r, L.wk, L.bk, d));
    const Vv = ln1.map((r) => linear(r, L.wv, L.bv, d));
    const heads: HeadTrace[] = [];
    const concat = Array.from({ length: T }, () => new Float32Array(d));
    for (let h = 0; h < H; h++) {
      const q = Q.map((r, t) => (c.pos === "rope" ? rope(split(r, h, dh), t, c.ropeBase) : split(r, h, dh).slice()));
      const k = K.map((r, t) => (c.pos === "rope" ? rope(split(r, h, dh), t, c.ropeBase) : split(r, h, dh).slice()));
      const v = Vv.map((r) => split(r, h, dh).slice());
      const scores = q.map((qi) => Float32Array.from(k, (kj) => dot(qi, kj) * scale));
      const weights = scores.map((row, i) => softmax(Array.from(row, (s, j) => (mask[i][j] ? s : -Infinity))));
      const out = weights.map((wr) => {
        const o = new Float32Array(dh);
        for (let j = 0; j < T; j++) if (wr[j]) for (let e = 0; e < dh; e++) o[e] += wr[j] * v[j][e];
        return o;
      });
      if (!ablate.has(`${l}.${h}`)) out.forEach((o, t) => concat[t].set(o, h * dh));
      heads.push({ q, k, v, scores, weights, out });
    }
    const attnOut = concat.map((r) => linear(r, L.wo, L.bo, d));
    const residMid = x.map((r, t) => add(r, attnOut[t]));
    const ln2 = residMid.map((r) => layerNorm(r, L.ln2g, L.ln2b));
    const m = ln2.map((r) => mlp(L, r, c.dFF, d));
    const residOut = residMid.map((r, t) => add(r, m[t].out));
    layers.push({
      residIn: x, ln1, heads, attnOut, residMid, ln2,
      mlpPre: m.map((o) => o.pre), mlpAct: m.map((o) => o.act), mlpOut: m.map((o) => o.out), residOut,
    });
    x = residOut;
  }
  const un = x.map((r) => unembed(model, r));
  const logits = un.map((u) => u.logits);
  return {
    tokens: tokens.slice(),
    tokEmb: emb.map((e) => e.tok),
    posEmb: emb.map((e) => e.pe),
    embed: emb.map((e) => e.x),
    mask,
    layers,
    lnf: un.map((u) => u.lnf),
    logits,
    probs: logits.map((r) => softmax(r)),
  };
}

function dot(a: Float32Array, b: Float32Array) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

// ---------------------------------------------------------------------------------------------
// Incremental decoding with a KV cache

/** Keys and values of every past position: k[layer][head][pos] is one dh-vector (post-RoPE). */
export type KVCache = { k: Float32Array[][][]; v: Float32Array[][][]; length: number };

export function createCache(model: GPT): KVCache {
  const { nLayer, nHead } = model.config;
  const mk = () => Array.from({ length: nLayer }, () => Array.from({ length: nHead }, () => [] as Float32Array[]));
  return { k: mk(), v: mk(), length: 0 };
}

/** Number of floats a cache of `length` positions holds (2 · layers · length · d). */
export const cacheFloats = (c: GPTConfig, length: number) => 2 * c.nLayer * length * c.dModel;

export type StepTrace = {
  token: number;
  pos: number;
  tokEmb: Float32Array;
  posEmb: Float32Array;
  embed: Float32Array;
  layers: {
    residIn: Float32Array; ln1: Float32Array;
    /** For the new query only: q, its own k and v, scores/weights over all cached keys 0…pos. */
    heads: { q: Float32Array; k: Float32Array; v: Float32Array; scores: Float32Array; weights: Float32Array; out: Float32Array }[];
    attnOut: Float32Array; residMid: Float32Array; ln2: Float32Array;
    mlpPre: Float32Array; mlpAct: Float32Array; mlpOut: Float32Array; residOut: Float32Array;
  }[];
  lnf: Float32Array;
  logits: Float32Array;
  probs: Float32Array;
};

/**
 * Feed one token at position cache.length: computes only the new row, reading past keys/values
 * from the cache, then appends this token's keys/values to the cache (mutates `cache`).
 */
export function step(model: GPT, token: number, cache: KVCache, opts: { ablate?: string[] } = {}): StepTrace {
  const { config: c, weights: w } = model;
  const d = c.dModel, H = c.nHead, dh = d / H, pos = cache.length;
  const scale = 1 / Math.sqrt(dh);
  const ablate = new Set(opts.ablate ?? []);
  const e = embedAt(model, token, pos);
  let x = e.x;
  const layers: StepTrace["layers"] = [];
  for (let l = 0; l < c.nLayer; l++) {
    const L = w.layers[l];
    const ln1 = layerNorm(x, L.ln1g, L.ln1b);
    const Q = linear(ln1, L.wq, L.bq, d), K = linear(ln1, L.wk, L.bk, d), Vv = linear(ln1, L.wv, L.bv, d);
    const concat = new Float32Array(d);
    const heads: StepTrace["layers"][number]["heads"] = [];
    for (let h = 0; h < H; h++) {
      const q = c.pos === "rope" ? rope(split(Q, h, dh), pos, c.ropeBase) : split(Q, h, dh).slice();
      const k = c.pos === "rope" ? rope(split(K, h, dh), pos, c.ropeBase) : split(K, h, dh).slice();
      const v = split(Vv, h, dh).slice();
      cache.k[l][h].push(k);
      cache.v[l][h].push(v);
      const keys = cache.k[l][h], vals = cache.v[l][h];
      const scores = Float32Array.from(keys, (kj) => dot(q, kj) * scale);
      const weights = softmax(scores);
      const out = new Float32Array(dh);
      for (let j = 0; j < keys.length; j++) for (let t = 0; t < dh; t++) out[t] += weights[j] * vals[j][t];
      if (!ablate.has(`${l}.${h}`)) concat.set(out, h * dh);
      heads.push({ q, k, v, scores, weights, out });
    }
    const attnOut = linear(concat, L.wo, L.bo, d);
    const residMid = add(x, attnOut);
    const ln2 = layerNorm(residMid, L.ln2g, L.ln2b);
    const m = mlp(L, ln2, c.dFF, d);
    const residOut = add(residMid, m.out);
    layers.push({ residIn: x, ln1, heads, attnOut, residMid, ln2, mlpPre: m.pre, mlpAct: m.act, mlpOut: m.out, residOut });
    x = residOut;
  }
  cache.length = pos + 1;
  const un = unembed(model, x);
  return { token, pos, tokEmb: e.tok, posEmb: e.pe, embed: e.x, layers, lnf: un.lnf, logits: un.logits, probs: softmax(un.logits) };
}

/** Feed a whole prompt token by token; returns the cache and the trace of each step. */
export function prefill(model: GPT, tokens: number[], opts: { ablate?: string[] } = {}) {
  const cache = createCache(model);
  const steps = tokens.map((t) => step(model, t, cache, opts));
  return { cache, steps };
}

// ---------------------------------------------------------------------------------------------
// Sampling

export type SamplerOptions = {
  /** 0 (or below 1e-6) = greedy. Default 1. */
  temperature?: number;
  /** Keep only the k most likely tokens (0 / undefined = all). */
  topK?: number;
  /** Keep the smallest set of top tokens whose probability reaches p (1 / undefined = all). */
  topP?: number;
};

/** Keep the k largest probabilities and renormalise. Ties at the cut are broken by lower id. */
export function applyTopK(p: Float32Array, k: number): Float32Array {
  if (!k || k >= p.length) return p.slice();
  const order = rank(p);
  const out = new Float32Array(p.length);
  for (let i = 0; i < k; i++) out[order[i]] = p[order[i]];
  return normalise(out);
}

/** Nucleus filter: keep the most likely tokens until their total reaches p, then renormalise. */
export function applyTopP(p: Float32Array, topP: number): Float32Array {
  if (topP === undefined || topP >= 1) return p.slice();
  const order = rank(p);
  const out = new Float32Array(p.length);
  let s = 0;
  for (const i of order) {
    out[i] = p[i];
    s += p[i];
    if (s >= topP) break;
  }
  return normalise(out);
}

/** Token ids sorted by probability, most likely first (stable: equal values keep id order). */
export function rank(p: ArrayLike<number>): number[] {
  return Array.from({ length: p.length }, (_, i) => i).sort((a, b) => p[b] - p[a] || a - b);
}

function normalise(p: Float32Array) {
  let s = 0;
  for (let i = 0; i < p.length; i++) s += p[i];
  if (s > 0) for (let i = 0; i < p.length; i++) p[i] /= s;
  return p;
}

/**
 * The distribution actually sampled from: softmax(logits / T), then top-k, then top-p.
 * Returns the raw softmax (T = 1), the tempered one and the final filtered one, and which ids survive.
 */
export function samplingDistribution(logits: ArrayLike<number>, o: SamplerOptions = {}) {
  const t = o.temperature ?? 1;
  const raw = softmax(logits);
  if (t < 1e-6) {
    const g = new Float32Array(logits.length);
    g[argmax(logits)] = 1;
    return { raw, tempered: g, probs: g, kept: Array.from(g, (v) => v > 0) };
  }
  const tempered = softmax(logits, t);
  const probs = applyTopP(applyTopK(tempered, o.topK ?? 0), o.topP ?? 1);
  return { raw, tempered, probs, kept: Array.from(probs, (v) => v > 0) };
}

/** Draw one index from a probability vector using a uniform number u ∈ [0, 1). */
export function sampleIndex(p: ArrayLike<number>, u: number): number {
  let acc = 0;
  let last = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] <= 0) continue;
    last = i;
    acc += p[i];
    if (u < acc) return i;
  }
  return last;
}

export function sample(logits: ArrayLike<number>, o: SamplerOptions, rng: () => number): number {
  return sampleIndex(samplingDistribution(logits, o).probs, rng());
}

export type GenerateOptions = SamplerOptions & {
  seed?: number;
  /** Stop after this token id is produced (e.g. "\n"). */
  stop?: number;
};

/**
 * Generate `n` tokens after `prompt` with the KV cache. When the context fills up, the cache is
 * rebuilt from the last ctx/2 tokens (a sliding window), so generation can go on.
 */
export function generate(model: GPT, prompt: number[], n: number, o: GenerateOptions = {}) {
  if (!prompt.length) throw new Error("generate: empty prompt");
  const rng = mulberry32(o.seed ?? 1);
  const ctx = model.config.ctx;
  let window = prompt.slice(-ctx);
  let { cache, steps } = prefill(model, window);
  let logits = steps[steps.length - 1].logits;
  const tokens: number[] = [];
  const dists: Float32Array[] = [];
  for (let i = 0; i < n; i++) {
    const dist = samplingDistribution(logits, o).probs;
    const t = sampleIndex(dist, rng());
    tokens.push(t);
    dists.push(dist);
    if (t === o.stop) break;
    window.push(t);
    if (cache.length >= ctx) {
      window = window.slice(-Math.floor(ctx / 2));
      ({ cache, steps } = prefill(model, window));
      logits = steps[steps.length - 1].logits;
    } else logits = step(model, t, cache).logits;
  }
  return { tokens, dists };
}

export type Beam = { tokens: number[]; logp: number };

/**
 * Beam search: keep the `width` most likely continuations (by total log-probability) at every
 * step. Returns the final beams (best first) and the beams after each step, for animation.
 * Uses uncached forward passes: fine for the tiny model and short horizons.
 */
export function beamSearch(model: GPT, prompt: number[], width: number, steps: number) {
  const ctx = model.config.ctx;
  let beams: Beam[] = [{ tokens: [], logp: 0 }];
  const history: Beam[][] = [];
  for (let s = 0; s < steps; s++) {
    const cand: Beam[] = [];
    for (const b of beams) {
      const seq = [...prompt, ...b.tokens].slice(-ctx);
      const tr = forward(model, seq);
      const p = tr.probs[seq.length - 1];
      for (const i of rank(p).slice(0, width)) cand.push({ tokens: [...b.tokens, i], logp: b.logp + Math.log(Math.max(p[i], 1e-12)) });
    }
    cand.sort((a, b) => b.logp - a.logp);
    beams = cand.slice(0, width);
    history.push(beams.map((b) => ({ tokens: b.tokens.slice(), logp: b.logp })));
  }
  return { beams, history };
}

// ---------------------------------------------------------------------------------------------
// Head diagnostics (used by the trainer's report and by lessons)

/** Mean attention a head pays to the previous position (t−1), over positions 1…T−1. */
export function prevTokenScore(weights: Float32Array[]): number {
  let s = 0;
  for (let t = 1; t < weights.length; t++) s += weights[t][t - 1];
  return weights.length > 1 ? s / (weights.length - 1) : 0;
}

/**
 * Induction score on a sequence made of a random block repeated twice (length 2n): mean attention
 * from each position in the second copy to the token right after its earlier occurrence (t − n + 1).
 */
export function inductionScore(weights: Float32Array[], n: number): number {
  let s = 0, c = 0;
  for (let t = n; t < 2 * n - 1 && t < weights.length; t++) {
    s += weights[t][t - n + 1];
    c++;
  }
  return c ? s / c : 0;
}

/** Float16 bits → number (IEEE 754 half precision). */
export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

/** number → float16 bits (round to nearest even). */
export function floatToHalf(v: number): number {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = v;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const e = ((x >>> 23) & 0xff) - 127 + 15;
  let m = x & 0x7fffff;
  if (((x >>> 23) & 0xff) === 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    m |= 0x800000;
    const shift = 14 - e;
    let h = m >> shift;
    const rem = m & ((1 << shift) - 1), half = 1 << (shift - 1);
    if (rem > half || (rem === half && h & 1)) h++;
    return sign | h;
  }
  let h = (e << 10) | (m >> 13);
  const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && h & 1)) h++;
  return sign | h;
}

/** Decode a little-endian float16 buffer into Float32. */
export function decodeHalf(buf: ArrayBuffer | Uint16Array): Float32Array {
  const u16 = buf instanceof Uint16Array ? buf : new Uint16Array(buf);
  const table = halfTable();
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = table[u16[i]];
  return out;
}

let _table: Float32Array | null = null;
function halfTable() {
  if (!_table) {
    _table = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) _table[i] = halfToFloat(i);
  }
  return _table;
}
