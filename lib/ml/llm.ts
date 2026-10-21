// Math for the L14 "How LLMs work" lessons (package g-llm1). Pure, dependency-free, Vitest-covered
// (tests/unit/llm.test.ts). Built on the TinyGPT in ./gpt.ts.
//
//  1. Surprise and perplexity: −log p of every actual next character, from the real model.
//  2. KV-cached vs uncached decoding (identical outputs, very different work), cache sizes and a
//     roofline cost model of prefill vs decode (Pope et al. 2022, "Efficiently Scaling Transformer
//     Inference", https://arxiv.org/abs/2211.05102).
//  3. Scaling laws: Kaplan et al. 2020 (https://arxiv.org/abs/2001.08361) and the Chinchilla
//     parametric fit of Hoffmann et al. 2022 (https://arxiv.org/abs/2203.15556), plus the
//     Besiroglu et al. 2024 re-fit (https://arxiv.org/abs/2404.10102); closed-form compute optimum.
//  4. Beam search as a full tree (every candidate, which ones survived), for drawing.
//  5. A toy mixture-of-experts router: softmax gate, top-k, capacity, the Switch Transformer
//     load-balancing loss (Fedus et al. 2022, https://arxiv.org/abs/2101.03961) and the
//     rich-get-richer collapse it prevents (Shazeer et al. 2017, https://arxiv.org/abs/1701.06538).
import { createCache, forward, mulberry32, prefill, rank, sampleIndex, samplingDistribution, step, type GPT, type SamplerOptions } from "./gpt";

// =============================================================================================
// 1. Surprise and perplexity

export type Surprise = {
  /** Position of the predicted token (1 … n−1). */
  pos: number;
  /** The actual token at `pos`. */
  token: number;
  /** Probability the model gave it, having seen tokens 0 … pos−1. */
  p: number;
  /** Surprise −ln p in nats (divide by ln 2 for bits). */
  nats: number;
  /** 1 = it was the model's top guess. */
  rank: number;
  /** The model's top guess for this position. */
  best: number;
};

/**
 * Surprise of every token after the first, using the KV cache. When the context window fills up,
 * the cache is rebuilt from the last ctx/2 tokens (sliding window), so any length works.
 */
export function surprisals(model: GPT, tokens: number[]): Surprise[] {
  const ctx = model.config.ctx;
  if (tokens.length < 2) return [];
  let cache = createCache(model);
  let probs = step(model, tokens[0], cache).probs;
  const out: Surprise[] = [];
  for (let i = 1; i < tokens.length; i++) {
    const t = tokens[i];
    const p = Math.max(probs[t], 1e-12);
    const order = rank(probs);
    out.push({ pos: i, token: t, p, nats: -Math.log(p), rank: order.indexOf(t) + 1, best: order[0] });
    if (i === tokens.length - 1) break;
    if (cache.length >= ctx) {
      const keep = tokens.slice(i + 1 - Math.floor(ctx / 2), i + 1);
      const r = prefill(model, keep);
      cache = r.cache;
      probs = r.steps[r.steps.length - 1].probs;
    } else probs = step(model, t, cache).probs;
  }
  return out;
}

/** Mean surprise (nats per token): the cross-entropy loss the model is trained to minimise. */
export const meanNats = (nats: number[]) => (nats.length ? nats.reduce((s, x) => s + x, 0) / nats.length : 0);
/** Perplexity = exp(mean surprise in nats) = "as unsure as a fair die with this many sides". */
export const perplexity = (nats: number[]) => Math.exp(meanNats(nats));
export const natsToBits = (n: number) => n / Math.LN2;

// =============================================================================================
// 2. Inference: KV cache, prefill and decode

export type Decoded = {
  tokens: number[];
  /** Logits used to pick each generated token. */
  logits: Float32Array[];
  /** Positions pushed through the network at each step (prefill = step 0). */
  rows: number[];
};

/** Generate n tokens with the KV cache: the prompt once (prefill), then one row per new token. */
export function decodeCached(model: GPT, prompt: number[], n: number, o: SamplerOptions & { seed?: number } = {}): Decoded {
  if (prompt.length + n > model.config.ctx) throw new Error("decodeCached: prompt + n exceeds the context");
  const rng = mulberry32(o.seed ?? 1);
  const { cache, steps } = prefill(model, prompt);
  let logits = steps[steps.length - 1].logits;
  const tokens: number[] = [], all: Float32Array[] = [], rows = [prompt.length];
  for (let i = 0; i < n; i++) {
    const t = sampleIndex(samplingDistribution(logits, o).probs, rng());
    tokens.push(t);
    all.push(logits);
    if (i === n - 1) break;
    logits = step(model, t, cache).logits;
    rows.push(1);
  }
  return { tokens, logits: all, rows };
}

/** The same generation without a cache: every step re-runs the whole sequence so far. */
export function decodeUncached(model: GPT, prompt: number[], n: number, o: SamplerOptions & { seed?: number } = {}): Decoded {
  if (prompt.length + n > model.config.ctx) throw new Error("decodeUncached: prompt + n exceeds the context");
  const rng = mulberry32(o.seed ?? 1);
  const seq = prompt.slice();
  const tokens: number[] = [], all: Float32Array[] = [], rows: number[] = [];
  for (let i = 0; i < n; i++) {
    const tr = forward(model, seq);
    rows.push(seq.length);
    const logits = tr.logits[seq.length - 1];
    const t = sampleIndex(samplingDistribution(logits, o).probs, rng());
    tokens.push(t);
    all.push(logits);
    seq.push(t);
  }
  return { tokens, logits: all, rows };
}

/** Architecture numbers that matter for inference. */
export type Arch = {
  name: string;
  /** Total parameters. */
  params: number;
  layers: number;
  dModel: number;
  heads: number;
  /** Key/value heads (= heads for multi-head attention; fewer with grouped-query attention). */
  kvHeads: number;
  headDim: number;
  /** Bytes per stored number (2 = fp16/bf16, 4 = fp32). */
  bytes: number;
  ctx: number;
};

export const ARCHS: Record<"tinygpt" | "llama2_7b" | "llama2_70b", Arch> = {
  // our model: weights decoded to float32 in the browser
  tinygpt: { name: "TinyGPT", params: 106_304, layers: 2, dModel: 64, heads: 4, kvHeads: 4, headDim: 16, bytes: 4, ctx: 64 },
  // Touvron et al. 2023, Llama 2 (https://arxiv.org/abs/2307.09288); counts from the released configs
  llama2_7b: { name: "Llama 2 7B", params: 6_738_415_616, layers: 32, dModel: 4096, heads: 32, kvHeads: 32, headDim: 128, bytes: 2, ctx: 4096 },
  llama2_70b: { name: "Llama 2 70B (GQA)", params: 68_976_648_192, layers: 80, dModel: 8192, heads: 64, kvHeads: 8, headDim: 128, bytes: 2, ctx: 4096 },
};

export type Hardware = { name: string; /** peak FLOP/s */ flops: number; /** bytes/s */ bandwidth: number; /** bytes */ memory: number };
/** NVIDIA A100 80 GB SXM datasheet: 312 TFLOP/s dense bf16, 2,039 GB/s HBM2e. */
export const A100: Hardware = { name: "A100 80GB", flops: 312e12, bandwidth: 2.039e12, memory: 80e9 };

/** Bytes of keys + values one token adds to the cache: 2 · layers · kvHeads · headDim · bytes. */
export const kvBytesPerToken = (a: Arch) => 2 * a.layers * a.kvHeads * a.headDim * a.bytes;
export const kvCacheBytes = (a: Arch, tokens: number, batch = 1) => kvBytesPerToken(a) * tokens * batch;

export type StepCost = {
  /** Floating-point operations (2 per multiply-add). */
  flops: number;
  /** Bytes read from memory: every weight once, plus the cached keys/values. */
  bytes: number;
  /** flops / bytes. */
  intensity: number;
  /** Roofline time: max(compute time, memory time), seconds. */
  time: number;
  bound: "compute" | "memory";
};

/**
 * Roofline cost of one forward pass that pushes `newTokens` positions (per sequence) through the
 * model, when `past` positions are already cached, for `batch` sequences at once.
 * Matmuls: 2·params per position. Attention: 4·layers·dModel per (query, key) pair (QKᵀ and A·V).
 * Memory: weights once per pass + the cache being read. Activations are ignored (small).
 */
export function passCost(a: Arch, hw: Hardware, newTokens: number, past: number, batch = 1): StepCost {
  let pairs = 0;
  for (let i = 1; i <= newTokens; i++) pairs += past + i;
  const flops = batch * (2 * a.params * newTokens + 4 * a.layers * a.dModel * pairs);
  const bytes = a.params * a.bytes + kvCacheBytes(a, past + newTokens, batch);
  const tc = flops / hw.flops, tm = bytes / hw.bandwidth;
  return { flops, bytes, intensity: flops / bytes, time: Math.max(tc, tm), bound: tc >= tm ? "compute" : "memory" };
}

/** Ridge point of the roofline: the arithmetic intensity (FLOP/byte) where compute = memory time. */
export const ridge = (hw: Hardware) => hw.flops / hw.bandwidth;

export type Timeline = { prefill: StepCost; decode: StepCost[]; total: number; cacheBytes: number };

/** A whole request: prefill the prompt, then generate `gen` tokens one at a time. */
export function requestTimeline(a: Arch, hw: Hardware, prompt: number, gen: number, batch = 1, cached = true): Timeline {
  const pre = passCost(a, hw, prompt, 0, batch);
  const decode: StepCost[] = [];
  for (let i = 0; i < gen - 1; i++) {
    const past = prompt + i;
    // without a cache every step is a fresh prefill of the whole sequence
    decode.push(cached ? passCost(a, hw, 1, past, batch) : passCost(a, hw, past + 1, 0, batch));
  }
  const total = pre.time + decode.reduce((s, d) => s + d.time, 0);
  return { prefill: pre, decode, total, cacheBytes: cached ? kvCacheBytes(a, prompt + gen - 1, batch) : 0 };
}

// =============================================================================================
// 3. Scaling laws

/** L(N, D) = E + A / N^α + B / D^β (Hoffmann et al. 2022, eq. 2). N = parameters, D = tokens. */
export type ChinchillaFit = { name: string; E: number; A: number; B: number; alpha: number; beta: number };
/** Hoffmann et al. 2022, Approach 3, as published (eq. 10). */
export const HOFFMANN: ChinchillaFit = { name: "Hoffmann et al. 2022", E: 1.69, A: 406.4, B: 410.7, alpha: 0.34, beta: 0.28 };
/** Besiroglu et al. 2024 re-fit of the same data (eq. 3): agrees with Hoffmann's Approaches 1–2. */
export const EPOCH: ChinchillaFit = { name: "Besiroglu et al. 2024", E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658 };

export const chinchillaLoss = (N: number, D: number, f: ChinchillaFit = HOFFMANN) => f.E + f.A / N ** f.alpha + f.B / D ** f.beta;
/** Training compute ≈ 6 · N · D FLOPs (2 forward + 4 backward per parameter per token). */
export const trainFlops = (N: number, D: number) => 6 * N * D;

/**
 * Compute-optimal split of a budget C = 6ND for a fit (Hoffmann et al. 2022, eq. 4):
 * N* = G (C/6)^(β/(α+β)), D* = G⁻¹ (C/6)^(α/(α+β)), G = (αA / βB)^(1/(α+β)).
 */
export function chinchillaOptimal(C: number, f: ChinchillaFit = HOFFMANN) {
  const s = f.alpha + f.beta;
  const G = ((f.alpha * f.A) / (f.beta * f.B)) ** (1 / s);
  const N = G * (C / 6) ** (f.beta / s);
  const D = (1 / G) * (C / 6) ** (f.alpha / s);
  return { N, D, loss: chinchillaLoss(N, D, f), tokensPerParam: D / N };
}

/** Loss along an iso-FLOP line: model size N, tokens D = C / 6N. */
export const isoFlopLoss = (C: number, N: number, f: ChinchillaFit = HOFFMANN) => chinchillaLoss(N, C / (6 * N), f);

/** Kaplan et al. 2020 constants (non-embedding parameters, tokens, PF-days; WebText2, nats/token). */
export const KAPLAN = { Nc: 8.8e13, alphaN: 0.076, Dc: 5.4e13, alphaD: 0.095, Cc: 3.1e8, alphaC: 0.05 };
export const PF_DAY = 1e15 * 86400;
/** Kaplan eq. 1.5: L(N, D) = [ (Nc/N)^(αN/αD) + Dc/D ]^αD. */
export const kaplanLoss = (N: number, D: number) => ((KAPLAN.Nc / N) ** (KAPLAN.alphaN / KAPLAN.alphaD) + KAPLAN.Dc / D) ** KAPLAN.alphaD;
/** Kaplan's compute-efficient model size: N ≈ 1.3·10⁹ · (C / PF-day)^0.73. */
export const kaplanOptimalN = (C: number) => 1.3e9 * (C / PF_DAY) ** 0.73;

/** Published training runs (parameters, training tokens). */
export const FAMOUS_RUNS: { name: string; N: number; D: number; year: number }[] = [
  { name: "GPT-3", N: 175e9, D: 300e9, year: 2020 },
  { name: "Gopher", N: 280e9, D: 300e9, year: 2021 },
  { name: "Chinchilla", N: 70e9, D: 1.4e12, year: 2022 },
  { name: "LLaMA 65B", N: 65.2e9, D: 1.4e12, year: 2023 },
  { name: "Llama 2 70B", N: 70e9, D: 2e12, year: 2023 },
  { name: "Llama 3 8B", N: 8e9, D: 15e12, year: 2024 },
  { name: "Llama 3 70B", N: 70e9, D: 15e12, year: 2024 },
];
/** Our TinyGPT: 106,304 weights, 14,000 steps × 48 sequences × 64 characters. */
export const TINY_RUN = { name: "TinyGPT", N: 106_304, D: 14_000 * 48 * 64, year: 2026 };

// =============================================================================================
// 4. Beam search, every branch recorded

export type BeamNode = {
  id: number;
  /** −1 for the root (the prompt). */
  parent: number;
  depth: number;
  token: number;
  /** log-probability of this one step. */
  stepLogp: number;
  /** Total log-probability of the path root → this node. */
  logp: number;
  /** Survived the cut at its depth (is one of the `width` best). */
  kept: boolean;
};

/**
 * Beam search that records the whole tree: at each depth every kept beam proposes its `branch`
 * most likely next tokens; the `width` best paths (by total log-probability) are kept.
 * width = 1 is greedy decoding. Returns nodes (root = id 0) and the best final path's tokens.
 */
export function beamTree(model: GPT, prompt: number[], width: number, steps: number, branch = Math.max(2, width)) {
  const ctx = model.config.ctx;
  const nodes: BeamNode[] = [{ id: 0, parent: -1, depth: 0, token: -1, stepLogp: 0, logp: 0, kept: true }];
  const pathOf = (id: number) => {
    const t: number[] = [];
    for (let n = nodes[id]; n.parent >= 0; n = nodes[n.parent]) t.unshift(n.token);
    return t;
  };
  let beams = [0];
  for (let s = 0; s < steps; s++) {
    const cand: BeamNode[] = [];
    for (const b of beams) {
      const seq = [...prompt, ...pathOf(b)].slice(-ctx);
      const p = forward(model, seq).probs[seq.length - 1];
      for (const i of rank(p).slice(0, branch)) {
        const lp = Math.log(Math.max(p[i], 1e-12));
        cand.push({ id: 0, parent: b, depth: s + 1, token: i, stepLogp: lp, logp: nodes[b].logp + lp, kept: false });
      }
    }
    const order = cand.map((_, i) => i).sort((a, b) => cand[b].logp - cand[a].logp || a - b);
    order.slice(0, width).forEach((i) => (cand[i].kept = true));
    beams = [];
    for (const c of cand) {
      c.id = nodes.length;
      nodes.push(c);
      if (c.kept) beams.push(c.id);
    }
  }
  const best = beams.reduce((a, b) => (nodes[b].logp > nodes[a].logp ? b : a), beams[0]);
  return { nodes, best, tokens: pathOf(best), logp: nodes[best].logp };
}

// =============================================================================================
// 5. Mixture of experts: a toy router you can watch train

export type MoEConfig = {
  experts: number;
  /** Experts per token (1 = Switch, 2 = Mixtral / GShard). */
  k: number;
  /** Capacity factor: each expert takes at most ceil(cf · T · k / E) tokens per batch. */
  capacity: number;
  /** Weight α of the load-balancing loss α · E · Σ f_e P_e (Switch uses 0.01; the toy needs more). */
  balance: number;
  /** Router learning rate. */
  lr: number;
  /** Number of token kinds (clusters) in the data. */
  kinds: number;
  /** Tokens per batch. */
  batch: number;
  /** Give expert 0 a head start (router bias) — the "break it" switch. */
  headStart: boolean;
  seed: number;
};

export const MOE_DEFAULTS: MoEConfig = { experts: 4, k: 1, capacity: 1.25, balance: 0.5, lr: 1.5, kinds: 4, batch: 64, headStart: false, seed: 3 };

export type MoEState = {
  cfg: MoEConfig;
  /** Router weights W[e] = [w_x, w_y] and bias b[e]: logit_e(x) = W_e · x + b_e. */
  W: [number, number][];
  b: number[];
  /** Each expert's skill centre in the token plane. */
  mu: [number, number][];
  step: number;
  rng: () => number;
};

/** Centre of token kind c (on a circle) — tokens are 2-D stand-ins for hidden vectors. */
export const kindCentre = (c: number, kinds: number): [number, number] => {
  const a = Math.PI / 2 + (2 * Math.PI * c) / kinds;
  return [0.62 * Math.cos(a), 0.62 * Math.sin(a)];
};

export type Token = { x: number; y: number; kind: number };

export function sampleTokens(n: number, kinds: number, rng: () => number): Token[] {
  const out: Token[] = [];
  for (let i = 0; i < n; i++) {
    const kind = Math.floor(rng() * kinds);
    const [cx, cy] = kindCentre(kind, kinds);
    const r = 0.13 * Math.sqrt(rng()), a = 2 * Math.PI * rng();
    out.push({ x: cx + r * Math.cos(a), y: cy + r * Math.sin(a), kind });
  }
  return out;
}

export function createMoE(cfg: MoEConfig): MoEState {
  const rng = mulberry32(cfg.seed);
  const W: [number, number][] = [], b: number[] = [], mu: [number, number][] = [];
  for (let e = 0; e < cfg.experts; e++) {
    W.push([(rng() - 0.5) * 0.4, (rng() - 0.5) * 0.4]);
    b.push(cfg.headStart && e === 0 ? 2.5 : 0);
    const a = 2 * Math.PI * rng();
    mu.push([0.12 * Math.cos(a), 0.12 * Math.sin(a)]);
  }
  return { cfg, W, b, mu, step: 0, rng };
}

/** How well expert e handles a token: 1 at its skill centre, falling off with distance. */
export const quality = (mu: [number, number], t: { x: number; y: number }) => Math.exp(-((t.x - mu[0]) ** 2 + (t.y - mu[1]) ** 2) / 0.08);

export function routerProbs(s: MoEState, t: { x: number; y: number }): Float64Array {
  const E = s.cfg.experts;
  const z = new Float64Array(E);
  let m = -Infinity;
  for (let e = 0; e < E; e++) {
    z[e] = s.W[e][0] * t.x + s.W[e][1] * t.y + s.b[e];
    m = Math.max(m, z[e]);
  }
  let sum = 0;
  for (let e = 0; e < E; e++) sum += z[e] = Math.exp(z[e] - m);
  for (let e = 0; e < E; e++) z[e] /= sum;
  return z;
}

export type Routed = {
  tokens: Token[];
  /** Router probabilities per token. */
  probs: Float64Array[];
  /** Chosen experts per token (top-k, best first) and whether each slot fit under capacity. */
  chosen: number[][];
  accepted: boolean[][];
  /** Gate weight of each chosen slot (top-1: p; top-k: renormalised over the k). */
  gates: number[][];
  /** Tokens each expert actually processed. */
  load: number[];
  /** Slots dropped because the expert was full. */
  dropped: number;
  cap: number;
  /** f_e: fraction of tokens whose first choice is e; P_e: mean router probability. */
  f: number[];
  P: number[];
  /** Switch auxiliary loss E · Σ f_e P_e (1 = perfectly balanced, E = total collapse). */
  aux: number;
  /** Mean over tokens of Σ gate · quality (dropped slots count 0). */
  quality: number;
};

/** Route a batch: softmax gate → top-k → capacity (first come, first served). */
export function route(s: MoEState, tokens: Token[]): Routed {
  const { experts: E, k, capacity } = s.cfg;
  const T = tokens.length;
  const cap = Math.max(1, Math.ceil((capacity * T * k) / E));
  const load = new Array(E).fill(0), f = new Array(E).fill(0), P = new Array(E).fill(0);
  const probs: Float64Array[] = [], chosen: number[][] = [], accepted: boolean[][] = [], gates: number[][] = [];
  let dropped = 0, q = 0;
  for (const t of tokens) {
    const p = routerProbs(s, t);
    probs.push(p);
    const top = Array.from({ length: E }, (_, i) => i).sort((a, b) => p[b] - p[a] || a - b).slice(0, k);
    const norm = top.reduce((acc, e) => acc + p[e], 0);
    const g = top.map((e) => (k === 1 ? p[e] : p[e] / norm));
    const acc = top.map((e) => {
      if (load[e] >= cap) return (dropped++, false);
      load[e]++;
      return true;
    });
    f[top[0]] += 1 / T;
    for (let e = 0; e < E; e++) P[e] += p[e] / T;
    top.forEach((e, j) => acc[j] && (q += g[j] * quality(s.mu[e], t)));
    chosen.push(top);
    accepted.push(acc);
    gates.push(g);
  }
  const aux = E * f.reduce((acc, fe, e) => acc + fe * P[e], 0);
  return { tokens, probs, chosen, accepted, gates, load, dropped, cap, f, P, aux, quality: q / T };
}

/**
 * One training step on a fresh batch. Router: gradient descent on
 *   −mean Σ gate·quality  +  balance · E · Σ f_e P_e
 * (f is treated as a constant, as in Switch). Experts: each moves its skill centre toward the tokens
 * it actually processed (experts that get no tokens do not learn — the root of collapse).
 */
export function trainStep(s: MoEState): Routed {
  const { experts: E, k, balance, lr, batch, kinds } = s.cfg;
  const tokens = sampleTokens(batch, kinds, s.rng);
  const r = route(s, tokens);
  const T = tokens.length;
  const gW = s.W.map(() => [0, 0]), gb = new Array(E).fill(0);
  const pull = s.mu.map(() => [0, 0, 0]);
  r.tokens.forEach((t, i) => {
    const p = r.probs[i], top = r.chosen[i];
    const dz = new Float64Array(E);
    // task term: L = −Σ_{j∈top, accepted} g_j q_j
    const qs = top.map((e) => quality(s.mu[e], t));
    if (k === 1) {
      const e = top[0];
      if (r.accepted[i][0]) for (let j = 0; j < E; j++) dz[j] += (-qs[0] * p[e] * ((j === e ? 1 : 0) - p[j])) / T;
    } else {
      const g = r.gates[i];
      const mean = top.reduce((acc, e, j) => acc + (r.accepted[i][j] ? g[j] * qs[j] : 0), 0);
      top.forEach((e, j) => {
        const qj = r.accepted[i][j] ? qs[j] : 0;
        dz[e] += (-g[j] * (qj - mean)) / T;
      });
    }
    // balance term: α E Σ_e f_e P_e, ∂/∂z_j = α E / T · p_j (f_j − Σ_e f_e p_e)
    let fp = 0;
    for (let e = 0; e < E; e++) fp += r.f[e] * p[e];
    for (let j = 0; j < E; j++) dz[j] += ((balance * E) / T) * p[j] * (r.f[j] - fp);
    for (let j = 0; j < E; j++) {
      gW[j][0] += dz[j] * t.x;
      gW[j][1] += dz[j] * t.y;
      gb[j] += dz[j];
    }
    top.forEach((e, j) => {
      if (!r.accepted[i][j]) return;
      const w = r.gates[i][j];
      pull[e][0] += w * t.x;
      pull[e][1] += w * t.y;
      pull[e][2] += w;
    });
  });
  for (let e = 0; e < E; e++) {
    s.W[e][0] -= lr * 4 * gW[e][0];
    s.W[e][1] -= lr * 4 * gW[e][1];
    s.b[e] -= lr * gb[e];
    if (pull[e][2] > 0) {
      const tx = pull[e][0] / pull[e][2], ty = pull[e][1] / pull[e][2];
      const rate = Math.min(0.25, 0.04 * pull[e][2]);
      s.mu[e] = [s.mu[e][0] + rate * (tx - s.mu[e][0]), s.mu[e][1] + rate * (ty - s.mu[e][1])];
    }
  }
  s.step++;
  return r;
}

/** Normalised entropy of the load, 0 (one expert does everything) … 1 (perfectly even). */
export function loadBalance(load: number[]): number {
  const tot = load.reduce((a, b) => a + b, 0);
  if (!tot || load.length < 2) return 1;
  let h = 0;
  for (const l of load) if (l > 0) h -= (l / tot) * Math.log(l / tot);
  return h / Math.log(load.length);
}

/** Experts that processed no token in this batch. */
export const deadExperts = (load: number[]) => load.filter((l) => l === 0).length;

/** Active vs total parameters of an MoE layer stack (only k of E expert MLPs run per token). */
export function moeParams(shared: number, perExpert: number, experts: number, k: number) {
  return { total: shared + experts * perExpert, active: shared + k * perExpert };
}
