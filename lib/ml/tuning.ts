// Fine-tuning & alignment maths for the L14 "llm-tuning" lessons (fine-tuning-lora,
// instruction-tuning, rlhf, dpo). Pure and dependency-free; it only uses erasable TypeScript and
// type-only imports, so the offline script scripts/ml/tune-gpt.mjs can import it with Node's type
// stripping, exactly like lib/ml/gpt.ts.
//
// 1. LoRA on TinyGPT (Hu et al. 2021). A frozen weight W gets a trainable low-rank update
//    ΔW = (α/r)·B·A (paper convention, W ∈ R^{out×in}, B ∈ R^{out×r} starts at 0, A ∈ R^{r×in}
//    random). The forward/backward pass below is the matrix form of the trainer's
//    (scripts/ml/train-gpt.mjs) and of lib/ml/gpt.ts forward(), restricted to the gradients the
//    adapters need: dL/dW_eff = Xᵀ·dY for every adapted matrix, then the chain rule onto A and B.
//    Mode "full" trains a dense ΔW instead (ordinary full fine-tuning of those matrices).
//    Losses: supervised fine-tuning (cross-entropy on response tokens only) and DPO.
// 2. Bradley–Terry (1952) reward models: pairwise preferences → scores by maximum likelihood
//    (Newton's method), per item or linear in features (a logistic regression on differences).
// 3. KL-regularised RL (Christiano et al. 2017, Ouyang et al. 2022): the optimum of
//    E_π[r] − β·KL(π‖π_ref) over a finite set is π* ∝ π_ref·exp(r/β); plus the exact policy gradient
//    of that objective for a softmax policy, so a visual can animate the policy moving there.
// 4. DPO (Rafailov et al. 2023): loss, gradient and implicit reward β·log(π/π_ref).
// 5. SVD and best rank-r approximations (Eckart–Young), for the "why low rank?" picture.
//
// Conventions match lib/ml/gpt.ts: linear layers compute y = x·W + b with W stored row-major as
// [in, out]. In that layout the LoRA update is x·(B·A)ᵀ = (x·Aᵀ)·Bᵀ, so A is stored [r, in] and
// B is stored [out, r], both row-major, which keeps the paper's names and shapes.

import type { GPT, GPTConfig, LayerWeights } from "./gpt";

// ---------------------------------------------------------------------------------------------
// Small helpers (self-contained so Node can run this file without a bundler)

/** Seeded PRNG (mulberry32), identical to lib/ml/gpt.ts. */
export function rng32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r: () => number) {
  const u = Math.max(r(), 1e-12), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
export const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
/** log σ(z), stable for large |z|. */
export const logSigmoid = (z: number) => (z >= 0 ? -Math.log1p(Math.exp(-z)) : z - Math.log1p(Math.exp(z)));

// ---------------------------------------------------------------------------------------------
// LoRA bookkeeping

export type LoraMat = "wq" | "wk" | "wv" | "wo" | "w1" | "w2";
export const LORA_MATS: LoraMat[] = ["wq", "wk", "wv", "wo", "w1", "w2"];
export type LoraTarget = { layer: number; mat: LoraMat };

/** [in, out] of a block matrix in the GPT layout. */
export function matShape(c: Pick<GPTConfig, "dModel" | "dFF">, mat: LoraMat): [number, number] {
  if (mat === "w1") return [c.dModel, c.dFF];
  if (mat === "w2") return [c.dFF, c.dModel];
  return [c.dModel, c.dModel];
}

/** Trainable numbers of a rank-r LoRA on an in×out matrix: r·(in + out). Full fine-tune: in·out. */
export const loraParams = (din: number, dout: number, r: number) => r * (din + dout);
export const fullParams = (din: number, dout: number) => din * dout;

/** Trainable parameter count of a LoRA (or full, when rank = "full") over a set of targets. */
export function adapterParamCount(c: Pick<GPTConfig, "dModel" | "dFF">, targets: LoraTarget[], rank: number | "full") {
  return targets.reduce((s, t) => {
    const [i, o] = matShape(c, t.mat);
    return s + (rank === "full" ? fullParams(i, o) : loraParams(i, o, rank));
  }, 0);
}

/** Largest rank at which LoRA still has fewer numbers than the full matrix: r < in·out/(in+out). */
export const loraBreakEven = (din: number, dout: number) => (din * dout) / (din + dout);

export type AdapterSlot = {
  layer: number;
  mat: LoraMat;
  din: number;
  dout: number;
  /** LoRA: A [r, in] (random) and B [out, r] (zeros). Full: D [in, out] dense ΔW in the GPT layout. */
  A?: Float32Array;
  B?: Float32Array;
  D?: Float32Array;
};

export type Adapter = {
  /** LoRA rank, or 0 for a dense ("full") update. */
  rank: number;
  alpha: number;
  slots: AdapterSlot[];
};

export type AdapterOptions = { rank: number | "full"; alpha?: number; targets: LoraTarget[]; seed?: number };

/** New adapter whose update is exactly zero (B = 0 or D = 0), so the tuned model starts equal to the base. */
export function createAdapter(c: Pick<GPTConfig, "dModel" | "dFF">, o: AdapterOptions): Adapter {
  const r = rng32(o.seed ?? 1);
  const full = o.rank === "full";
  const rank = full ? 0 : (o.rank as number);
  const slots = o.targets.map(({ layer, mat }) => {
    const [din, dout] = matShape(c, mat);
    if (full) return { layer, mat, din, dout, D: new Float32Array(din * dout) };
    // Kaiming-style scale for A (as in the reference implementation), B = 0
    const A = new Float32Array(rank * din).map(() => gauss(r) / Math.sqrt(din));
    return { layer, mat, din, dout, A, B: new Float32Array(dout * rank) };
  });
  return { rank, alpha: o.alpha ?? (full ? 1 : 2 * rank), slots };
}

export const adapterScale = (a: Adapter) => (a.rank ? a.alpha / a.rank : 1);

/** All trainable arrays of an adapter in a fixed order (for the optimiser and serialisation). */
export function adapterArrays(a: Adapter): Float32Array[] {
  return a.slots.flatMap((s) => (s.D ? [s.D] : [s.A as Float32Array, s.B as Float32Array]));
}
export const adapterSize = (a: Adapter) => adapterArrays(a).reduce((s, x) => s + x.length, 0);

/** ΔW of one slot in the GPT layout [in, out]: (α/r)·(B·A)ᵀ, or D. */
export function slotDelta(a: Adapter, s: AdapterSlot): Float32Array {
  if (s.D) return s.D.slice();
  const r = a.rank, sc = adapterScale(a), A = s.A as Float32Array, B = s.B as Float32Array;
  const out = new Float32Array(s.din * s.dout);
  for (let i = 0; i < s.din; i++)
    for (let j = 0; j < s.dout; j++) {
      let v = 0;
      for (let k = 0; k < r; k++) v += B[j * r + k] * A[k * s.din + i];
      out[i * s.dout + j] = sc * v;
    }
  return out;
}

/**
 * A copy of the model with every adapter merged in, W ← W + ΔW. Untouched tensors are shared,
 * adapted ones are new arrays. Merging is why LoRA adds no inference latency (Hu et al. 2021).
 */
export function mergeAdapter(model: GPT, a: Adapter | null, weight = 1): GPT {
  if (!a) return model;
  const layers = model.weights.layers.map((L) => ({ ...L }));
  for (const s of a.slots) {
    const L = layers[s.layer] as LayerWeights;
    const W = L[s.mat], d = slotDelta(a, s), out = new Float32Array(W.length);
    for (let i = 0; i < W.length; i++) out[i] = W[i] + weight * d[i];
    L[s.mat] = out;
  }
  return { config: model.config, weights: { ...model.weights, layers } };
}

/** Flat Float32 copy of every model tensor in paramSpec order (the tinygpt.bin layout). */
export function flattenGPT(model: GPT): Float32Array {
  const w = model.weights;
  const parts: Float32Array[] = [w.wte];
  if (model.config.pos === "learned") parts.push(w.wpe);
  for (const L of w.layers) parts.push(L.ln1g, L.ln1b, L.wq, L.bq, L.wk, L.bk, L.wv, L.bv, L.wo, L.bo, L.ln2g, L.ln2b, L.w1, L.b1, L.w2, L.b2);
  parts.push(w.lnfg, w.lnfb);
  const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

/** Serialise an adapter's numbers (flat, adapterArrays order); the shape lives in its JSON header. */
export function adapterToFlat(a: Adapter): Float32Array {
  const out = new Float32Array(adapterSize(a));
  let off = 0;
  for (const x of adapterArrays(a)) {
    out.set(x, off);
    off += x.length;
  }
  return out;
}
export type AdapterHeader = { rank: number; alpha: number; targets: LoraTarget[] };
export function adapterFromFlat(c: Pick<GPTConfig, "dModel" | "dFF">, h: AdapterHeader, flat: Float32Array): Adapter {
  const a = createAdapter(c, { rank: h.rank || "full", alpha: h.alpha, targets: h.targets });
  let off = 0;
  for (const x of adapterArrays(a)) {
    x.set(flat.subarray(off, off + x.length));
    off += x.length;
  }
  if (off !== flat.length) throw new Error(`adapter: expected ${off} numbers, got ${flat.length}`);
  return a;
}

// ---------------------------------------------------------------------------------------------
// Forward + backward through TinyGPT with gradients for chosen block matrices

function mm(A: Float32Array, B: Float32Array, n: number, k: number, m: number) {
  const C = new Float32Array(n * m);
  for (let i = 0; i < n; i++) {
    const ci = i * m, ai = i * k;
    for (let p = 0; p < k; p++) {
      const a = A[ai + p];
      if (a === 0) continue;
      const bp = p * m;
      for (let j = 0; j < m; j++) C[ci + j] += a * B[bp + j];
    }
  }
  return C;
}
/** C[n,k] (+)= A[n,m]·B[k,m]ᵀ */
function mmT(A: Float32Array, B: Float32Array, n: number, m: number, k: number, C = new Float32Array(n * k)) {
  for (let i = 0; i < n; i++) {
    const ai = i * m;
    for (let p = 0; p < k; p++) {
      const bp = p * m;
      let s = 0;
      for (let j = 0; j < m; j++) s += A[ai + j] * B[bp + j];
      C[i * k + p] += s;
    }
  }
  return C;
}
/** C[k,m] += A[n,k]ᵀ·B[n,m] */
function tmm(A: Float32Array, B: Float32Array, n: number, k: number, m: number, C: Float32Array) {
  for (let i = 0; i < n; i++) {
    const ai = i * k, bi = i * m;
    for (let p = 0; p < k; p++) {
      const a = A[ai + p];
      if (a === 0) continue;
      const cp = p * m;
      for (let j = 0; j < m; j++) C[cp + j] += a * B[bi + j];
    }
  }
}
function addBias(X: Float32Array, b: Float32Array, n: number, m: number) {
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) X[i * m + j] += b[j];
}
type LnCache = { Y: Float32Array; xhat: Float32Array; rstd: Float32Array };
function lnF(X: Float32Array, g: Float32Array, b: Float32Array, n: number, d: number): LnCache {
  const Y = new Float32Array(n * d), xhat = new Float32Array(n * d), rstd = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let mean = 0;
    for (let j = 0; j < d; j++) mean += X[i * d + j];
    mean /= d;
    let v = 0;
    for (let j = 0; j < d; j++) v += (X[i * d + j] - mean) ** 2;
    const r = 1 / Math.sqrt(v / d + 1e-5);
    rstd[i] = r;
    for (let j = 0; j < d; j++) {
      const h = (X[i * d + j] - mean) * r;
      xhat[i * d + j] = h;
      Y[i * d + j] = h * g[j] + b[j];
    }
  }
  return { Y, xhat, rstd };
}
/** Adds dL/dX into dX (LayerNorm gains are frozen, so no dg/db). */
function lnB(dY: Float32Array, c: LnCache, g: Float32Array, n: number, d: number, dX: Float32Array) {
  for (let i = 0; i < n; i++) {
    let m1 = 0, m2 = 0;
    for (let j = 0; j < d; j++) {
      const dh = dY[i * d + j] * g[j];
      m1 += dh;
      m2 += dh * c.xhat[i * d + j];
    }
    m1 /= d;
    m2 /= d;
    for (let j = 0; j < d; j++) dX[i * d + j] += c.rstd[i] * (dY[i * d + j] * g[j] - m1 - c.xhat[i * d + j] * m2);
  }
}
const GC = 0.7978845608028654;
const geluF = (x: number) => 0.5 * x * (1 + Math.tanh(GC * (x + 0.044715 * x * x * x)));
function geluG(x: number) {
  const t = Math.tanh(GC * (x + 0.044715 * x * x * x));
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * GC * (1 + 3 * 0.044715 * x * x);
}

const key = (l: number, m: LoraMat) => `${l}.${m}`;

/** One training sequence: predict tokens[from…] from everything before (loss on those only). */
export type TuneExample = { tokens: number[]; from: number };

export type PassResult = {
  /** Σ log p(token) over the scored positions (a sequence log-likelihood log π(y | x)). */
  logp: number;
  /** Number of scored tokens. */
  count: number;
};

/**
 * Forward (and optionally backward) for one sequence on `model` (use a merged model so adapted
 * matrices hold W + ΔW). Scored positions are t with t + 1 ≥ ex.from. When `grads` is given, adds
 * coef · dNLL/dW for every matrix named in `grads` (keys "layer.mat", arrays [in, out]), where
 * NLL = −Σ_scored log p. `coef` may depend on the sequence log-likelihood (DPO needs that).
 * Layers below `startLayer` are skipped by feeding `x0` (their cached output) when given.
 */
export function tunePass(
  model: GPT,
  ex: TuneExample,
  grads: Map<string, Float32Array> | null,
  coef: number | ((logp: number) => number) = 1,
  cache?: { startLayer: number; x0: Float32Array },
): PassResult {
  const c = model.config, P = model.weights;
  const tokens = ex.tokens.slice(0, c.ctx + 1);
  const T = tokens.length - 1, d = c.dModel, H = c.nHead, dh = d / H, f = c.dFF, V = c.vocab.length;
  const scale = 1 / Math.sqrt(dh);
  const L0 = cache?.startLayer ?? 0;
  let x: Float32Array;
  if (cache && L0 > 0) x = cache.x0.slice(0, T * d);
  else {
    x = new Float32Array(T * d);
    for (let t = 0; t < T; t++)
      for (let j = 0; j < d; j++) x[t * d + j] = P.wte[tokens[t] * d + j] + (c.pos === "learned" ? P.wpe[t * d + j] : 0);
  }
  type LC = { ln1: LnCache; q: Float32Array; k: Float32Array; v: Float32Array; att: Float32Array; o: Float32Array; ln2: LnCache; hpre: Float32Array; hact: Float32Array };
  const caches: LC[] = [];
  for (let l = L0; l < c.nLayer; l++) {
    const p = P.layers[l];
    const ln1 = lnF(x, p.ln1g, p.ln1b, T, d);
    const q = mm(ln1.Y, p.wq, T, d, d), k = mm(ln1.Y, p.wk, T, d, d), v = mm(ln1.Y, p.wv, T, d, d);
    addBias(q, p.bq, T, d);
    addBias(k, p.bk, T, d);
    addBias(v, p.bv, T, d);
    const att = new Float32Array(H * T * T), o = new Float32Array(T * d);
    for (let h = 0; h < H; h++) {
      const ho = h * dh;
      for (let i = 0; i < T; i++) {
        const row = h * T * T + i * T;
        let mx = -Infinity;
        for (let j = 0; j <= i; j++) {
          let s = 0;
          for (let e = 0; e < dh; e++) s += q[i * d + ho + e] * k[j * d + ho + e];
          att[row + j] = s * scale;
          if (att[row + j] > mx) mx = att[row + j];
        }
        let z = 0;
        for (let j = 0; j <= i; j++) z += att[row + j] = Math.exp(att[row + j] - mx);
        for (let j = 0; j <= i; j++) {
          const w = (att[row + j] /= z);
          for (let e = 0; e < dh; e++) o[i * d + ho + e] += w * v[j * d + ho + e];
        }
      }
    }
    const a = mm(o, p.wo, T, d, d);
    addBias(a, p.bo, T, d);
    const x2 = new Float32Array(T * d);
    for (let i = 0; i < T * d; i++) x2[i] = x[i] + a[i];
    const ln2 = lnF(x2, p.ln2g, p.ln2b, T, d);
    const hpre = mm(ln2.Y, p.w1, T, d, f);
    addBias(hpre, p.b1, T, f);
    const hact = hpre.map(geluF);
    const m = mm(hact, p.w2, T, f, d);
    addBias(m, p.b2, T, d);
    const x3 = new Float32Array(T * d);
    for (let i = 0; i < T * d; i++) x3[i] = x2[i] + m[i];
    caches.push({ ln1, q, k, v, att, o, ln2, hpre, hact });
    x = x3;
  }
  const lnf = lnF(x, P.lnfg, P.lnfb, T, d);
  const logits = mmT(lnf.Y, P.wte, T, d, V);
  let logp = 0, count = 0;
  const probs = new Float32Array(T * V);
  for (let t = 0; t < T; t++) {
    let mx = -Infinity;
    for (let u = 0; u < V; u++) mx = Math.max(mx, logits[t * V + u]);
    let z = 0;
    for (let u = 0; u < V; u++) z += probs[t * V + u] = Math.exp(logits[t * V + u] - mx);
    for (let u = 0; u < V; u++) probs[t * V + u] /= z;
    if (t + 1 >= ex.from) {
      logp += logits[t * V + tokens[t + 1]] - mx - Math.log(z);
      count++;
    }
  }
  if (!grads) return { logp, count };
  const cf = typeof coef === "function" ? coef(logp) : coef;
  if (cf === 0) return { logp, count };
  const dlogits = new Float32Array(T * V);
  for (let t = 0; t < T; t++) {
    if (t + 1 < ex.from) continue;
    for (let u = 0; u < V; u++) dlogits[t * V + u] = cf * probs[t * V + u];
    dlogits[t * V + tokens[t + 1]] -= cf;
  }
  const dlnf = mm(dlogits, P.wte, T, V, d);
  let dx = new Float32Array(T * d);
  lnB(dlnf, lnf, P.lnfg, T, d, dx);
  for (let l = c.nLayer - 1; l >= L0; l--) {
    const p = P.layers[l], C = caches[l - L0];
    const g = (m: LoraMat) => grads.get(key(l, m));
    // MLP
    const dhact = mmT(dx, p.w2, T, d, f);
    const gw2 = g("w2");
    if (gw2) tmm(C.hact, dx, T, f, d, gw2);
    for (let i = 0; i < T * f; i++) dhact[i] *= geluG(C.hpre[i]);
    const dln2 = mmT(dhact, p.w1, T, f, d);
    const gw1 = g("w1");
    if (gw1) tmm(C.ln2.Y, dhact, T, d, f, gw1);
    const dx2 = dx.slice();
    lnB(dln2, C.ln2, p.ln2g, T, d, dx2);
    // attention
    const dO = mmT(dx2, p.wo, T, d, d);
    const gwo = g("wo");
    if (gwo) tmm(C.o, dx2, T, d, d, gwo);
    const dq = new Float32Array(T * d), dk = new Float32Array(T * d), dv = new Float32Array(T * d);
    const dP = new Float32Array(T);
    for (let h = 0; h < H; h++) {
      const ho = h * dh;
      for (let i = 0; i < T; i++) {
        const row = h * T * T + i * T;
        let dotv = 0;
        for (let j = 0; j <= i; j++) {
          let s = 0;
          for (let e = 0; e < dh; e++) s += dO[i * d + ho + e] * C.v[j * d + ho + e];
          dP[j] = s;
          const w = C.att[row + j];
          dotv += s * w;
          for (let e = 0; e < dh; e++) dv[j * d + ho + e] += w * dO[i * d + ho + e];
        }
        for (let j = 0; j <= i; j++) {
          const ds = C.att[row + j] * (dP[j] - dotv) * scale;
          if (ds === 0) continue;
          for (let e = 0; e < dh; e++) {
            dq[i * d + ho + e] += ds * C.k[j * d + ho + e];
            dk[j * d + ho + e] += ds * C.q[i * d + ho + e];
          }
        }
      }
    }
    const gq = g("wq"), gk = g("wk"), gv = g("wv");
    if (gq) tmm(C.ln1.Y, dq, T, d, d, gq);
    if (gk) tmm(C.ln1.Y, dk, T, d, d, gk);
    if (gv) tmm(C.ln1.Y, dv, T, d, d, gv);
    if (l === L0) break; // nothing below needs a gradient
    const dln1 = mmT(dq, p.wq, T, d, d);
    mmT(dk, p.wk, T, d, d, dln1);
    mmT(dv, p.wv, T, d, d, dln1);
    const dxin = dx2.slice();
    lnB(dln1, C.ln1, p.ln1g, T, d, dxin);
    dx = dxin;
  }
  return { logp, count };
}

/** Residual stream entering `layer` for a sequence (frozen layers below it), for tunePass's cache. */
export function residualAt(model: GPT, ex: TuneExample, layer: number): Float32Array {
  if (layer === 0) return new Float32Array(0);
  const below: GPT = { config: { ...model.config, nLayer: layer }, weights: { ...model.weights, layers: model.weights.layers.slice(0, layer) } };
  const c = below.config, P = below.weights;
  const tokens = ex.tokens.slice(0, c.ctx + 1);
  const T = tokens.length - 1, d = c.dModel, H = c.nHead, dh = d / H, f = c.dFF;
  const scale = 1 / Math.sqrt(dh);
  const x = new Float32Array(T * d);
  for (let t = 0; t < T; t++) for (let j = 0; j < d; j++) x[t * d + j] = P.wte[tokens[t] * d + j] + (c.pos === "learned" ? P.wpe[t * d + j] : 0);
  for (let l = 0; l < layer; l++) {
    const p = P.layers[l];
    const ln1 = lnF(x, p.ln1g, p.ln1b, T, d).Y;
    const q = mm(ln1, p.wq, T, d, d), k = mm(ln1, p.wk, T, d, d), v = mm(ln1, p.wv, T, d, d);
    addBias(q, p.bq, T, d);
    addBias(k, p.bk, T, d);
    addBias(v, p.bv, T, d);
    const o = new Float32Array(T * d), w = new Float32Array(T);
    for (let h = 0; h < H; h++) {
      const ho = h * dh;
      for (let i = 0; i < T; i++) {
        let mx = -Infinity;
        for (let j = 0; j <= i; j++) {
          let s = 0;
          for (let e = 0; e < dh; e++) s += q[i * d + ho + e] * k[j * d + ho + e];
          w[j] = s * scale;
          if (w[j] > mx) mx = w[j];
        }
        let z = 0;
        for (let j = 0; j <= i; j++) z += w[j] = Math.exp(w[j] - mx);
        for (let j = 0; j <= i; j++) for (let e = 0; e < dh; e++) o[i * d + ho + e] += (w[j] / z) * v[j * d + ho + e];
      }
    }
    const a = mm(o, p.wo, T, d, d);
    addBias(a, p.bo, T, d);
    for (let i = 0; i < T * d; i++) x[i] += a[i];
    const ln2 = lnF(x, p.ln2g, p.ln2b, T, d).Y;
    const hp = mm(ln2, p.w1, T, d, f);
    addBias(hp, p.b1, T, f);
    const m = mm(hp.map(geluF), p.w2, T, f, d);
    addBias(m, p.b2, T, d);
    for (let i = 0; i < T * d; i++) x[i] += m[i];
  }
  return x;
}

/** Sequence log-likelihood log π(y | x) of the scored tokens. */
export const seqLogProb = (model: GPT, ex: TuneExample) => tunePass(model, ex, null).logp;

/**
 * Chain rule from dL/dW_eff (G, [in, out]) onto an adapter slot's own numbers, written into
 * gradient arrays of the same shapes: D: G; LoRA: dA = s·Bᵀ·Gᵀ, dB = s·Gᵀ·Aᵀ (paper layout).
 */
export function slotGrads(a: Adapter, s: AdapterSlot, G: Float32Array, out: Float32Array[]) {
  if (s.D) {
    out[0].set(G);
    return;
  }
  const r = a.rank, sc = adapterScale(a), A = s.A as Float32Array, B = s.B as Float32Array;
  const [dA, dB] = out;
  dA.fill(0);
  dB.fill(0);
  for (let i = 0; i < s.din; i++)
    for (let j = 0; j < s.dout; j++) {
      const gij = G[i * s.dout + j] * sc;
      if (gij === 0) continue;
      for (let k = 0; k < r; k++) {
        dA[k * s.din + i] += B[j * r + k] * gij;
        dB[j * r + k] += A[k * s.din + i] * gij;
      }
    }
}

// ---------------------------------------------------------------------------------------------
// The tuner: an adapter + Adam, with SFT and DPO steps

export type TunerOptions = AdapterOptions & {
  lr?: number;
  /** Gradient-norm clip (default 1). */
  clip?: number;
};

export type DpoStats = {
  loss: number;
  /** Mean of log π(y_w) − log π_ref(y_w) (chosen) and of the same for y_l (rejected). */
  chosen: number;
  rejected: number;
  /** Mean margin m = chosen − rejected; implicit reward gap = β·m. */
  margin: number;
  /** Share of pairs with m > 0. */
  accuracy: number;
};

/** Gradient of the mean DPO loss wrt each pair's (log π(y_w), log π(y_l)): ±β·σ(−β·m)/n. */
export function dpoCoefs(beta: number, margin: number, n: number) {
  const g = (beta * sigmoid(-beta * margin)) / n;
  return { chosen: -g, rejected: g };
}

export class Tuner {
  base: GPT;
  adapter: Adapter;
  lr: number;
  clip: number;
  steps = 0;
  private m: Float32Array[];
  private v: Float32Array[];
  private startLayer: number;
  private x0 = new WeakMap<TuneExample, Float32Array>();

  constructor(base: GPT, o: TunerOptions) {
    this.base = base;
    this.adapter = createAdapter(base.config, o);
    this.lr = o.lr ?? 3e-3;
    this.clip = o.clip ?? 1;
    const arr = adapterArrays(this.adapter);
    this.m = arr.map((x) => new Float32Array(x.length));
    this.v = arr.map((x) => new Float32Array(x.length));
    this.startLayer = Math.min(...this.adapter.slots.map((s) => s.layer));
  }

  trainable() {
    return adapterSize(this.adapter);
  }

  merged(): GPT {
    return mergeAdapter(this.base, this.adapter);
  }

  private cacheFor(ex: TuneExample) {
    if (this.startLayer === 0) return undefined;
    let x0 = this.x0.get(ex);
    if (!x0) this.x0.set(ex, (x0 = residualAt(this.base, ex, this.startLayer)));
    return { startLayer: this.startLayer, x0 };
  }

  private gradMap() {
    const g = new Map<string, Float32Array>();
    for (const s of this.adapter.slots) g.set(key(s.layer, s.mat), new Float32Array(s.din * s.dout));
    return g;
  }

  /** Map the dense matrix gradients onto the adapter and take one Adam step; returns |g|. */
  private apply(G: Map<string, Float32Array>) {
    const a = this.adapter;
    const grads: Float32Array[] = [];
    for (const s of a.slots) {
      const out = s.D ? [new Float32Array(s.D.length)] : [new Float32Array((s.A as Float32Array).length), new Float32Array((s.B as Float32Array).length)];
      slotGrads(a, s, G.get(key(s.layer, s.mat)) as Float32Array, out);
      grads.push(...out);
    }
    let n2 = 0;
    for (const g of grads) for (let i = 0; i < g.length; i++) n2 += g[i] * g[i];
    const norm = Math.sqrt(n2), cl = norm > this.clip ? this.clip / norm : 1;
    this.steps++;
    const b1 = 0.9, b2 = 0.999, t = this.steps, bc1 = 1 - b1 ** t, bc2 = 1 - b2 ** t;
    const params = adapterArrays(a);
    params.forEach((p, k) => {
      const g = grads[k], m = this.m[k], v = this.v[k];
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] * cl;
        m[i] = b1 * m[i] + (1 - b1) * gi;
        v[i] = b2 * v[i] + (1 - b2) * gi * gi;
        p[i] -= (this.lr * (m[i] / bc1)) / (Math.sqrt(v[i] / bc2) + 1e-8);
      }
    });
    return norm;
  }

  /** One supervised step: mean cross-entropy per scored token over the batch. Returns that loss. */
  stepSFT(batch: TuneExample[]): number {
    const model = this.merged(), G = this.gradMap();
    const tokens = batch.reduce((s, e) => s + Math.max(0, Math.min(e.tokens.length, model.config.ctx + 1) - Math.max(1, e.from)), 0) || 1;
    let nll = 0;
    for (const ex of batch) nll -= tunePass(model, ex, G, 1 / tokens, this.cacheFor(ex)).logp;
    this.apply(G);
    return nll / tokens;
  }

  /**
   * One DPO step on preference pairs with reference log-likelihoods refW/refL (one per pair, from
   * the frozen starting model). L = −mean log σ(β·[(log π(y_w) − ref_w) − (log π(y_l) − ref_l)]).
   */
  stepDPO(pairs: { chosen: TuneExample; rejected: TuneExample; refChosen: number; refRejected: number }[], beta: number): DpoStats {
    const model = this.merged(), G = this.gradMap();
    const n = pairs.length;
    let loss = 0, ch = 0, rj = 0, mg = 0, acc = 0;
    for (const p of pairs) {
      // forward the rejected answer first (no gradient) to know the margin, then both with grads
      const lpw = tunePass(model, p.chosen, null).logp;
      const lpl = tunePass(model, p.rejected, null).logp;
      const m = lpw - p.refChosen - (lpl - p.refRejected);
      const k = dpoCoefs(beta, m, n);
      // dL/dlogπ = k  →  gradient of k·logπ = −k·NLL, so pass coefficient −k to the NLL gradient
      tunePass(model, p.chosen, G, -k.chosen, this.cacheFor(p.chosen));
      tunePass(model, p.rejected, G, -k.rejected, this.cacheFor(p.rejected));
      loss += -logSigmoid(beta * m);
      ch += lpw - p.refChosen;
      rj += lpl - p.refRejected;
      mg += m;
      acc += m > 0 ? 1 : 0;
    }
    this.apply(G);
    return { loss: loss / n, chosen: ch / n, rejected: rj / n, margin: mg / n, accuracy: acc / n };
  }
}

// ---------------------------------------------------------------------------------------------
// DPO on its own (scalars), for the formula visual and tests

/** DPO loss of one pair: −log σ(β·[(lw − rw) − (ll − rl)]). */
export function dpoLoss(beta: number, lw: number, ll: number, rw: number, rl: number) {
  return -logSigmoid(beta * (lw - rw - (ll - rl)));
}
/** ∂/∂(lw, ll) of dpoLoss: (−β·σ(−β·m), +β·σ(−β·m)). */
export function dpoGrad(beta: number, lw: number, ll: number, rw: number, rl: number): [number, number] {
  const g = beta * sigmoid(-beta * (lw - rw - (ll - rl)));
  return [-g, g];
}
/** DPO's implicit reward of an answer: β·log(π(y)/π_ref(y)), defined up to a prompt-only constant. */
export const implicitReward = (beta: number, logPi: number, logRef: number) => beta * (logPi - logRef);

// ---------------------------------------------------------------------------------------------
// Bradley–Terry reward models

export type Comparison = { winner: number; loser: number };

/** P(i beats j) = σ(s_i − s_j) under Bradley–Terry. */
export const btProb = (si: number, sj: number) => sigmoid(si - sj);

/** Log-likelihood of comparisons under scores s, minus (l2/2)·|s|². */
export function btLogLik(s: ArrayLike<number>, data: Comparison[], l2 = 0) {
  let ll = 0;
  for (const c of data) ll += logSigmoid(s[c.winner] - s[c.loser]);
  for (let i = 0; i < s.length; i++) ll -= 0.5 * l2 * s[i] * s[i];
  return ll;
}

/** Gradient of btLogLik wrt s. */
export function btGrad(s: ArrayLike<number>, data: Comparison[], l2 = 0) {
  const g = Array.from(s, (x) => -l2 * x);
  for (const c of data) {
    const q = sigmoid(-(s[c.winner] - s[c.loser]));
    g[c.winner] += q;
    g[c.loser] -= q;
  }
  return g;
}

/**
 * Linear Bradley–Terry: reward r(y) = w·φ(y). Winner-over-loser is a logistic regression on
 * φ(winner) − φ(loser). Fitted by Newton's method with an L2 penalty (l2 > 0 keeps it finite when
 * the data are separable, and fixes nothing else: scores are only defined up to a constant, and
 * the linear model has no intercept, which is exactly that freedom removed).
 */
export function fitLinearBT(features: number[][], data: Comparison[], l2 = 0.1, iters = 30) {
  const k = features[0]?.length ?? 0;
  let w = new Array(k).fill(0);
  const diffs = data.map((c) => features[c.winner].map((x, j) => x - features[c.loser][j]));
  const objective = (w: number[]) => diffs.reduce((s, d) => s + logSigmoid(d.reduce((a, x, j) => a + x * w[j], 0)), 0) - 0.5 * l2 * w.reduce((s, x) => s + x * x, 0);
  for (let it = 0; it < iters; it++) {
    const g = w.map((x) => -l2 * x);
    const Hm = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => (i === j ? l2 : 0)));
    for (const d of diffs) {
      const z = d.reduce((a, x, j) => a + x * w[j], 0), p = sigmoid(z), q = 1 - p;
      for (let i = 0; i < k; i++) {
        g[i] += q * d[i];
        for (let j = 0; j < k; j++) Hm[i][j] += p * q * d[i] * d[j];
      }
    }
    const step = solveSPD(Hm, g);
    if (!step) break;
    // damped Newton: halve until the objective improves (always does for this concave problem)
    let t = 1;
    const f0 = objective(w);
    let next = w.map((x, i) => x + step[i]);
    while (objective(next) < f0 - 1e-12 && t > 1e-6) {
      t /= 2;
      next = w.map((x, i) => x + t * step[i]);
    }
    const moved = Math.max(...next.map((x, i) => Math.abs(x - w[i])));
    w = next;
    if (moved < 1e-10) break;
  }
  return { w, logLik: objective(w), rewards: features.map((f) => f.reduce((a, x, j) => a + x * w[j], 0)) };
}

/** Per-item Bradley–Terry scores (one-hot features), centred to mean 0. */
export function fitBT(n: number, data: Comparison[], l2 = 0.1, iters = 40) {
  const eye = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  const { w, logLik } = fitLinearBT(eye, data, l2, iters);
  const mean = w.reduce((s, x) => s + x, 0) / (n || 1);
  return { scores: w.map((x) => x - mean), logLik };
}

/** Cholesky solve of H·x = g for symmetric positive-definite H; null when it is not SPD. */
export function solveSPD(H: number[][], g: number[]): number[] | null {
  const n = g.length;
  const L = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = H[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (s <= 0) return null;
        L[i][i] = Math.sqrt(s);
      } else L[i][j] = s / L[j][j];
    }
  const y = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    let s = g[i];
    for (let k = 0; k < i; k++) s -= L[i][k] * y[k];
    y[i] = s / L[i][i];
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k];
    x[i] = s / L[i][i];
  }
  return x;
}

// ---------------------------------------------------------------------------------------------
// KL-regularised policy optimisation over a finite set of answers

/** π*(y) = π_ref(y)·exp(r(y)/β) / Z: the maximiser of E_π[r] − β·KL(π‖π_ref). β → 0 = argmax r. */
export function klOptimalPolicy(ref: ArrayLike<number>, reward: ArrayLike<number>, beta: number): number[] {
  const n = ref.length;
  const logits = Array.from({ length: n }, (_, i) => (ref[i] > 0 ? Math.log(ref[i]) + reward[i] / Math.max(beta, 1e-9) : -Infinity));
  return softmaxArr(logits);
}

export function softmaxArr(z: ArrayLike<number>): number[] {
  let m = -Infinity;
  for (let i = 0; i < z.length; i++) m = Math.max(m, z[i]);
  const e = Array.from(z, (x) => (x === -Infinity ? 0 : Math.exp(x - m)));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

/** KL(p‖q) in nats. */
export function klDiv(p: ArrayLike<number>, q: ArrayLike<number>) {
  let s = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / Math.max(q[i], 1e-300));
  return s;
}

export const expectation = (p: ArrayLike<number>, r: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < p.length; i++) s += p[i] * r[i];
  return s;
};

/** J(θ) = E_π[r] − β·KL(π‖π_ref) for the softmax policy π = softmax(θ). */
export function klObjective(theta: ArrayLike<number>, ref: ArrayLike<number>, reward: ArrayLike<number>, beta: number) {
  const p = softmaxArr(theta);
  return expectation(p, reward) - beta * klDiv(p, ref);
}

/**
 * Exact gradient of J wrt θ: ∂J/∂θ_i = π_i·(A_i − Σ_j π_j A_j), with A = r − β·(log π − log π_ref) the
 * KL-shaped reward (the quantity a PPO-RLHF learner sees per answer, Ouyang et al. 2022).
 */
export function klObjectiveGrad(theta: ArrayLike<number>, ref: ArrayLike<number>, reward: ArrayLike<number>, beta: number) {
  const p = softmaxArr(theta);
  const A = p.map((pi, i) => reward[i] - beta * (Math.log(Math.max(pi, 1e-300)) - Math.log(Math.max(ref[i], 1e-300))));
  const mean = expectation(p, A);
  return p.map((pi, i) => pi * (A[i] - mean));
}

// ---------------------------------------------------------------------------------------------
// SVD and low-rank approximation (for the LowRankDelta picture)

export type SVD = { U: number[][]; S: number[]; V: number[][] };

/**
 * Thin SVD M = U·diag(S)·Vᵀ of an m×n matrix (rows of number[]), by one-sided Jacobi rotations on
 * the columns (accurate for small matrices). U is m×k, V is n×k with k = min(m, n); S descending.
 */
export function svd(M: number[][]): SVD {
  const m = M.length, n = M[0].length;
  const tr = m < n;
  const A0 = tr ? M[0].map((_, j) => M.map((r) => r[j])) : M.map((r) => r.slice());
  const rows = A0.length, cols = A0[0].length;
  const A = A0.map((r) => r.slice());
  const V: number[][] = Array.from({ length: cols }, (_, i) => Array.from({ length: cols }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let rotated = false;
    for (let p = 0; p < cols - 1; p++)
      for (let q = p + 1; q < cols; q++) {
        let a = 0, b = 0, c = 0;
        for (let i = 0; i < rows; i++) {
          a += A[i][p] * A[i][p];
          b += A[i][q] * A[i][q];
          c += A[i][p] * A[i][q];
        }
        if (Math.abs(c) <= 1e-15 * Math.sqrt(a * b) || c === 0) continue;
        rotated = true;
        const zeta = (b - a) / (2 * c);
        const t = Math.sign(zeta || 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const cs = 1 / Math.sqrt(1 + t * t), sn = cs * t;
        for (let i = 0; i < rows; i++) {
          const x = A[i][p], y = A[i][q];
          A[i][p] = cs * x - sn * y;
          A[i][q] = sn * x + cs * y;
        }
        for (let i = 0; i < cols; i++) {
          const x = V[i][p], y = V[i][q];
          V[i][p] = cs * x - sn * y;
          V[i][q] = sn * x + cs * y;
        }
      }
    if (!rotated) break;
  }
  const S = Array.from({ length: cols }, (_, j) => Math.sqrt(A.reduce((s, r) => s + r[j] * r[j], 0)));
  const order = S.map((_, j) => j).sort((i, j) => S[j] - S[i]);
  const Ss = order.map((j) => S[j]);
  const Us = A.map((r) => order.map((j) => (S[j] > 1e-300 ? r[j] / S[j] : 0)));
  const Vs = V.map((r) => order.map((j) => r[j]));
  return tr ? { U: Vs, S: Ss, V: Us } : { U: Us, S: Ss, V: Vs };
}

/** Best rank-r approximation Σ_{k<r} σ_k·u_k·v_kᵀ (Eckart–Young–Mirsky). */
export function lowRank(d: SVD, r: number): number[][] {
  const m = d.U.length, n = d.V.length;
  const out = Array.from({ length: m }, () => new Array(n).fill(0));
  for (let k = 0; k < Math.min(r, d.S.length); k++)
    for (let i = 0; i < m; i++) {
      const a = d.S[k] * d.U[i][k];
      if (a === 0) continue;
      for (let j = 0; j < n; j++) out[i][j] += a * d.V[j][k];
    }
  return out;
}

/** Relative Frobenius error of the best rank-r approximation: √(Σ_{k≥r} σ_k²) / √(Σ σ_k²). */
export function lowRankError(S: number[], r: number) {
  const tot = S.reduce((s, x) => s + x * x, 0);
  const tail = S.slice(r).reduce((s, x) => s + x * x, 0);
  return tot ? Math.sqrt(tail / tot) : 0;
}

/** Share of ‖M‖²_F captured by the top r singular values ("energy"). */
export const energy = (S: number[], r: number) => 1 - lowRankError(S, r) ** 2;

/** Effective rank: smallest r keeping at least `share` of the energy. */
export function effectiveRank(S: number[], share = 0.9) {
  for (let r = 0; r <= S.length; r++) if (energy(S, r) >= share - 1e-12) return r;
  return S.length;
}
