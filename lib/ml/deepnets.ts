// lib/ml/deepnets.ts — the maths behind the L12 "making deep nets work" lessons: vanishing gradients,
// initialization, BatchNorm / LayerNorm, dropout, residual connections, sharp vs flat minima and data
// augmentation. Pure functions, no DOM; built on lib/ml/nn.ts (activations, seeded RNG, datasets, the tiny MLP).
//
// Two engines live here:
// 1. `chainStats` — a plain deep chain a_l = act(a_{l−1} W_l) pushed through real random data, for activation
//    histograms and backward-signal sizes per layer under different initialisations.
// 2. `DeepNet` — a batched deep MLP with optional BatchNorm / LayerNorm and optional identity skips
//    (pre-activation residual blocks, He et al. 2016 "Identity Mappings in Deep Residual Networks"):
//        h_0 = x W_0 + b_0
//        h_l = [skip ? h_{l−1} : 0] + act(N(h_{l−1})) W_l + b_l          l = 1..D
//        p   = σ(act(h_D) W_{D+1} + b_{D+1})
//    with hand-written backprop (checked against finite differences in tests/unit/ml-deepnets.test.ts),
//    per-layer gradient norms, SGD / Adam, BN running statistics and filter-normalised loss slices
//    (Li, Xu, Taylor, Studer & Goldstein 2018, "Visualizing the Loss Landscape of Neural Nets").
import {
  ACTIVATIONS, applyUpdate, backward, cloneNet, forward, lossOf, makeRng, meanLoss, randn, shuffled, zeroGrads,
  type ActName, type Grads, type Net, type OptState, type Pt, type Rng,
} from "./nn";

// ================================================================ initialisation

/** small = N(0, 0.01²), large = N(0, 1), xavier = Glorot normal, he = Kaiming normal, zeros, custom = gain/√fan_in. */
export type InitKind = "small" | "large" | "xavier" | "he" | "zeros" | "custom";

/** Standard deviation of the Gaussian weights for a layer with fan_in inputs and fan_out outputs. */
export function initStd(kind: InitKind, fanIn: number, fanOut: number, gain = 1): number {
  switch (kind) {
    case "small":
      return 0.01;
    case "large":
      return 1;
    case "xavier":
      return Math.sqrt(2 / (fanIn + fanOut));
    case "he":
      return Math.sqrt(2 / fanIn);
    case "zeros":
      return 0;
    case "custom":
      return gain / Math.sqrt(fanIn);
  }
}

/** Mean and (population) standard deviation of an array. */
export function meanStd(xs: ArrayLike<number>): { mean: number; std: number } {
  const n = xs.length;
  if (!n) return { mean: 0, std: 0 };
  let s = 0;
  for (let i = 0; i < n; i++) s += xs[i];
  const m = s / n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (xs[i] - m) ** 2;
  return { mean: m, std: Math.sqrt(v / n) };
}

/** Histogram of xs over [lo, hi] with `bins` equal bins; values outside are clamped into the end bins. Returns fractions (sum 1). */
export function histogram(xs: ArrayLike<number>, lo: number, hi: number, bins: number): number[] {
  const h = new Array(bins).fill(0);
  const n = xs.length;
  if (!n) return h;
  for (let i = 0; i < n; i++) {
    const k = Math.floor(((xs[i] - lo) / (hi - lo)) * bins);
    h[Math.max(0, Math.min(bins - 1, Number.isFinite(k) ? k : 0))]++;
  }
  return h.map((c) => c / n);
}

export type ChainConfig = { depth: number; width: number; act: ActName; init: InitKind; gain?: number; samples?: number; seed?: number };
export type ChainStats = {
  /** activations a_l of every layer (l = 1..depth), each samples × width, row-major */
  acts: Float32Array[];
  /** per-layer mean and std of the activations */
  mean: number[];
  std: number[];
  /** per-layer std of the pre-activations z_l = a_{l−1} W_l (compare with meanFieldStd) */
  zStd: number[];
  /** fraction of activations that are "saturated or dead": |a| > 0.97 for tanh, a ∈ {<0.03, >0.97} for sigmoid, a = 0 for ReLU */
  stuck: number[];
  /** RMS of the backward signal ∂L/∂a_l per layer (l = 1..depth) for a random unit-variance gradient at the top */
  back: number[];
  /** Frobenius norm of ∂L/∂W_l per layer (l = 1..depth), divided by √(number of weights) */
  gradW: number[];
};

/**
 * A plain deep chain a_0 = x ~ N(0, I), a_l = act(a_{l−1} W_l) (no biases), W_l ∈ R^{w×w} with i.i.d. N(0, σ²)
 * entries, σ = initStd(init, w, w, gain). Runs a real forward pass of `samples` inputs and a real backward pass of a
 * random N(0, 1) gradient injected at the top layer, and reports what every layer looks like.
 */
export function chainStats({ depth, width, act, init, gain = 1, samples = 200, seed = 1 }: ChainConfig): ChainStats {
  const rng = makeRng(seed);
  const n = samples;
  const w = width;
  const { f, df } = ACTIVATIONS[act];
  const sd = initStd(init, w, w, gain);
  const Ws: Float32Array[] = [];
  for (let l = 0; l < depth; l++) {
    const W = new Float32Array(w * w);
    for (let i = 0; i < W.length; i++) W[i] = randn(rng) * sd;
    Ws.push(W);
  }
  let a = new Float32Array(n * w);
  for (let i = 0; i < a.length; i++) a[i] = randn(rng);
  const A: Float32Array[] = [a];
  const Z: Float32Array[] = [];
  for (let l = 0; l < depth; l++) {
    const W = Ws[l];
    const z = new Float32Array(n * w);
    const nxt = new Float32Array(n * w);
    for (let s = 0; s < n; s++)
      for (let o = 0; o < w; o++) {
        let t = 0;
        for (let i = 0; i < w; i++) t += a[s * w + i] * W[i * w + o];
        z[s * w + o] = t;
        nxt[s * w + o] = f(t);
      }
    Z.push(z);
    A.push(nxt);
    a = nxt;
  }
  // backward: g = ∂L/∂a_depth ~ N(0, 1)
  let g = new Float32Array(n * w);
  for (let i = 0; i < g.length; i++) g[i] = randn(rng);
  const back = new Array(depth).fill(0);
  const gradW = new Array(depth).fill(0);
  for (let l = depth - 1; l >= 0; l--) {
    back[l] = rms(g);
    const z = Z[l];
    const dz = new Float32Array(n * w);
    for (let i = 0; i < dz.length; i++) dz[i] = g[i] * df(z[i]);
    // ∂L/∂W = a_{l}ᵀ dz (A[l] is the layer input)
    const prev = A[l];
    let s2 = 0;
    for (let i = 0; i < w; i++)
      for (let o = 0; o < w; o++) {
        let t = 0;
        for (let s = 0; s < n; s++) t += prev[s * w + i] * dz[s * w + o];
        s2 += t * t;
      }
    gradW[l] = Math.sqrt(s2 / (w * w));
    const W = Ws[l];
    const ng = new Float32Array(n * w);
    for (let s = 0; s < n; s++)
      for (let i = 0; i < w; i++) {
        let t = 0;
        for (let o = 0; o < w; o++) t += dz[s * w + o] * W[i * w + o];
        ng[s * w + i] = t;
      }
    g = ng;
  }
  const acts = A.slice(1);
  const ms = acts.map(meanStd);
  const stuck = acts.map((x) => {
    let c = 0;
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      if (act === "relu" ? v <= 0 : act === "sigmoid" ? v < 0.03 || v > 0.97 : act === "tanh" ? Math.abs(v) > 0.97 : false) c++;
    }
    return c / Math.max(1, x.length);
  });
  return { acts, mean: ms.map((m) => m.mean), std: ms.map((m) => m.std), zStd: Z.map((z) => meanStd(z).std), stuck, back, gradW };
}

const rms = (x: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / Math.max(1, x.length));
};

/**
 * Mean-field prediction of how the activation variance changes per layer for a wide chain:
 * q_l = σ² · w · E[act(z)²], z ~ N(0, q_{l−1}) (pre-activation variance recursion, Poole et al. 2016).
 * Returns the predicted pre-activation std per layer. Gauss–Hermite-free: uses a fixed 2001-point grid.
 */
export function meanFieldStd(act: ActName, sigma: number, width: number, depth: number, q0 = 1): number[] {
  const f = ACTIVATIONS[act].f;
  const out: number[] = [];
  let q = q0 * sigma * sigma * width; // first pre-activation: Σ x_i W_i with x ~ N(0, 1)
  for (let l = 0; l < depth; l++) {
    out.push(Math.sqrt(q));
    const s = Math.sqrt(q);
    let e = 0;
    let tot = 0;
    for (let k = -1000; k <= 1000; k++) {
      const u = k / 125; // grid on [−8, 8]
      const wgt = Math.exp(-u * u / 2);
      e += wgt * f(s * u) ** 2;
      tot += wgt;
    }
    q = sigma * sigma * width * (e / tot);
  }
  return out;
}

// ================================================================ the deep net engine

export type NormKind = "none" | "batch" | "layer";
export type DeepOpt = "sgd" | "momentum" | "adam";

export type DeepConfig = {
  inputs: number;
  width: number;
  /** number of hidden blocks D */
  depth: number;
  act: ActName;
  /** init of the hidden blocks (default "he" for relu-like, else "xavier"); embed + head always use Xavier */
  init?: InitKind;
  gain?: number;
  norm?: NormKind;
  /** identity skips h_l = h_{l−1} + F(h_{l−1}); block weights are then scaled by 1/√D at init (SkipInit/Fixup idea) */
  residual?: boolean;
  seed?: number;
};

export type DeepNet = {
  cfg: Required<DeepConfig>;
  /** W[0]: inputs×width (embed), W[1..D]: width×width (blocks), W[D+1]: width×1 (head); row-major in×out */
  W: Float32Array[];
  b: Float32Array[];
  /** norm scale γ and shift β per block (index l−1) */
  gamma: Float32Array[];
  beta: Float32Array[];
  /** BatchNorm running mean / variance per block */
  runMean: Float32Array[];
  runVar: Float32Array[];
};

const NORM_EPS = 1e-5;

export function createDeepNet(c: DeepConfig): DeepNet {
  const relu = c.act === "relu" || c.act === "leaky" || c.act === "gelu";
  const cfg: Required<DeepConfig> = {
    init: relu ? "he" : "xavier", gain: 1, norm: "none", residual: false, seed: 1, ...c,
  };
  const rng = makeRng(cfg.seed * 977 + 13);
  const { inputs: d, width: w, depth: D } = cfg;
  const W: Float32Array[] = [];
  const b: Float32Array[] = [];
  const mk = (nin: number, nout: number, sd: number) => {
    const m = new Float32Array(nin * nout);
    for (let i = 0; i < m.length; i++) m[i] = randn(rng) * sd;
    return m;
  };
  W.push(mk(d, w, Math.sqrt(2 / (d + w)) * 2));
  // random embedding biases: without them h_0 = xW_0 is homogeneous in x, and LayerNorm would erase |x| (scale invariance)
  b.push(Float32Array.from({ length: w }, () => randn(rng) * 0.5));
  for (let l = 1; l <= D; l++) {
    const sd = initStd(cfg.init, w, w, cfg.gain) * (cfg.residual ? 1 / Math.sqrt(D) : 1);
    W.push(mk(w, w, sd));
    b.push(new Float32Array(w));
  }
  W.push(mk(w, 1, Math.sqrt(2 / (w + 1))));
  b.push(new Float32Array(1));
  const ones = () => new Float32Array(w).fill(1);
  return {
    cfg, W, b,
    gamma: Array.from({ length: D }, ones),
    beta: Array.from({ length: D }, () => new Float32Array(w)),
    runMean: Array.from({ length: D }, () => new Float32Array(w)),
    runVar: Array.from({ length: D }, ones),
  };
}

export function cloneDeepNet(n: DeepNet): DeepNet {
  const c = (a: Float32Array[]) => a.map((x) => x.slice());
  return { cfg: { ...n.cfg }, W: c(n.W), b: c(n.b), gamma: c(n.gamma), beta: c(n.beta), runMean: c(n.runMean), runVar: c(n.runVar) };
}

export const deepParamCount = (n: DeepNet) =>
  [...n.W, ...n.b, ...(n.cfg.norm === "none" ? [] : [...n.gamma, ...n.beta])].reduce((s, a) => s + a.length, 0);

/** C = A B for A (r×k) and B (k×c), row-major. */
function matmul(A: Float32Array, B: Float32Array, r: number, k: number, c: number, bias?: Float32Array): Float32Array {
  const C = new Float32Array(r * c);
  for (let i = 0; i < r; i++) {
    const ci = i * c;
    if (bias) for (let j = 0; j < c; j++) C[ci + j] = bias[j];
    for (let t = 0; t < k; t++) {
      const a = A[i * k + t];
      if (a === 0) continue;
      const bt = t * c;
      for (let j = 0; j < c; j++) C[ci + j] += a * B[bt + j];
    }
  }
  return C;
}

export type NormStats = { xhat: Float32Array; sd: Float32Array };

/**
 * Normalise a B×w block. "batch": every column (feature) over the B rows; "layer": every row (sample) over its w
 * features. Returns x̂ and the per-group std (√(var + ε)); `run` (BN only) supplies fixed mean/var for inference.
 */
export function normalize(x: Float32Array, B: number, w: number, kind: "batch" | "layer", run?: { mean: Float32Array; v: Float32Array }): NormStats & { mean: Float32Array; v: Float32Array } {
  const xhat = new Float32Array(B * w);
  if (kind === "batch") {
    const mean = new Float32Array(w);
    const v = new Float32Array(w);
    const sd = new Float32Array(w);
    for (let j = 0; j < w; j++) {
      let m = 0;
      let s = 0;
      if (run) {
        m = run.mean[j];
        s = run.v[j];
      } else {
        for (let i = 0; i < B; i++) m += x[i * w + j];
        m /= B;
        for (let i = 0; i < B; i++) s += (x[i * w + j] - m) ** 2;
        s /= B;
      }
      mean[j] = m;
      v[j] = s;
      sd[j] = Math.sqrt(s + NORM_EPS);
      for (let i = 0; i < B; i++) xhat[i * w + j] = (x[i * w + j] - m) / sd[j];
    }
    return { xhat, sd, mean, v };
  }
  const mean = new Float32Array(B);
  const v = new Float32Array(B);
  const sd = new Float32Array(B);
  for (let i = 0; i < B; i++) {
    let m = 0;
    for (let j = 0; j < w; j++) m += x[i * w + j];
    m /= w;
    let s = 0;
    for (let j = 0; j < w; j++) s += (x[i * w + j] - m) ** 2;
    s /= w;
    mean[i] = m;
    v[i] = s;
    sd[i] = Math.sqrt(s + NORM_EPS);
    for (let j = 0; j < w; j++) xhat[i * w + j] = (x[i * w + j] - m) / sd[i];
  }
  return { xhat, sd, mean, v };
}

/** Backward of x̂ = (x − μ)/σ over the groups used by `normalize`: dx = (dx̂ − mean(dx̂) − x̂·mean(dx̂·x̂)) / σ. */
export function normalizeBackward(dxhat: Float32Array, st: NormStats, B: number, w: number, kind: "batch" | "layer"): Float32Array {
  const dx = new Float32Array(B * w);
  const { xhat, sd } = st;
  if (kind === "batch") {
    for (let j = 0; j < w; j++) {
      let m1 = 0;
      let m2 = 0;
      for (let i = 0; i < B; i++) {
        m1 += dxhat[i * w + j];
        m2 += dxhat[i * w + j] * xhat[i * w + j];
      }
      m1 /= B;
      m2 /= B;
      for (let i = 0; i < B; i++) dx[i * w + j] = (dxhat[i * w + j] - m1 - xhat[i * w + j] * m2) / sd[j];
    }
    return dx;
  }
  for (let i = 0; i < B; i++) {
    let m1 = 0;
    let m2 = 0;
    for (let j = 0; j < w; j++) {
      m1 += dxhat[i * w + j];
      m2 += dxhat[i * w + j] * xhat[i * w + j];
    }
    m1 /= w;
    m2 /= w;
    for (let j = 0; j < w; j++) dx[i * w + j] = (dxhat[i * w + j] - m1 - xhat[i * w + j] * m2) / sd[i];
  }
  return dx;
}

export type DeepCache = {
  B: number;
  X: Float32Array;
  /** h[0..D] residual stream / hidden states */
  h: Float32Array[];
  /** per block l = 1..D (index l−1): normalisation stats, normalised input n, activation a */
  st: (NormStats | null)[];
  n: Float32Array[];
  a: Float32Array[];
  /** act(h_D), head input */
  aF: Float32Array;
  logit: Float32Array;
  p: Float32Array;
};

/** Batched forward pass of B inputs X (B×inputs). mode "train" uses batch statistics for BN (and updates running stats if `update`). */
export function deepForward(net: DeepNet, X: Float32Array, B: number, mode: "train" | "eval" = "train", update = false): DeepCache {
  const { width: w, depth: D, inputs: d, norm, residual, act } = net.cfg;
  const { f } = ACTIVATIONS[act];
  const h: Float32Array[] = [matmul(X, net.W[0], B, d, w, net.b[0])];
  const st: (NormStats | null)[] = [];
  const ns: Float32Array[] = [];
  const as: Float32Array[] = [];
  for (let l = 1; l <= D; l++) {
    const u = h[l - 1];
    let nrm: Float32Array;
    if (norm === "none") {
      nrm = u;
      st.push(null);
    } else {
      const useRun = norm === "batch" && mode === "eval";
      const r = normalize(u, B, w, norm, useRun ? { mean: net.runMean[l - 1], v: net.runVar[l - 1] } : undefined);
      if (norm === "batch" && mode === "train" && update) {
        const rm = net.runMean[l - 1];
        const rv = net.runVar[l - 1];
        for (let j = 0; j < w; j++) {
          rm[j] = 0.9 * rm[j] + 0.1 * r.mean[j];
          rv[j] = 0.9 * rv[j] + 0.1 * r.v[j];
        }
      }
      st.push({ xhat: r.xhat, sd: r.sd });
      nrm = new Float32Array(B * w);
      const g = net.gamma[l - 1];
      const be = net.beta[l - 1];
      for (let i = 0; i < B; i++) for (let j = 0; j < w; j++) nrm[i * w + j] = g[j] * r.xhat[i * w + j] + be[j];
    }
    const a = new Float32Array(B * w);
    for (let i = 0; i < a.length; i++) a[i] = f(nrm[i]);
    const z = matmul(a, net.W[l], B, w, w, net.b[l]);
    if (residual) for (let i = 0; i < z.length; i++) z[i] += u[i];
    ns.push(nrm);
    as.push(a);
    h.push(z);
  }
  const aF = new Float32Array(B * w);
  const hD = h[D];
  for (let i = 0; i < aF.length; i++) aF[i] = f(hD[i]);
  const logit = matmul(aF, net.W[D + 1], B, w, 1, net.b[D + 1]);
  const p = new Float32Array(B);
  for (let i = 0; i < B; i++) p[i] = 1 / (1 + Math.exp(-logit[i]));
  return { B, X, h, st, n: ns, a: as, aF, logit, p };
}

/** Mean binary cross-entropy of probabilities p against labels y. */
export function bce(p: ArrayLike<number>, y: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) {
    const q = Math.min(1 - 1e-7, Math.max(1e-7, p[i]));
    s -= y[i] * Math.log(q) + (1 - y[i]) * Math.log(1 - q);
  }
  return s / Math.max(1, p.length);
}

export type DeepGrads = { W: Float32Array[]; b: Float32Array[]; gamma: Float32Array[]; beta: Float32Array[] };

export type DeepBackward = {
  grads: DeepGrads;
  loss: number;
  /** ‖∂L/∂W_l‖_F for l = 0..D+1 (embed, blocks, head) */
  gradNorm: number[];
  /** RMS of ∂L/∂h_l for l = 0..D (the backward signal reaching each layer) */
  signal: number[];
};

/** Backprop of the mean BCE loss through a cache from deepForward (train mode). */
export function deepBackward(net: DeepNet, c: DeepCache, y: ArrayLike<number>): DeepBackward {
  const { width: w, depth: D, inputs: d, norm, residual, act } = net.cfg;
  const { df } = ACTIVATIONS[act];
  const B = c.B;
  const gW = net.W.map((m) => new Float32Array(m.length));
  const gb = net.b.map((m) => new Float32Array(m.length));
  const gg = net.gamma.map((m) => new Float32Array(m.length));
  const gbe = net.beta.map((m) => new Float32Array(m.length));
  const signal = new Array(D + 1).fill(0);
  // head
  const dlogit = new Float32Array(B);
  for (let i = 0; i < B; i++) dlogit[i] = (c.p[i] - y[i]) / B;
  const WH = net.W[D + 1];
  for (let i = 0; i < B; i++) {
    gb[D + 1][0] += dlogit[i];
    for (let j = 0; j < w; j++) gW[D + 1][j] += c.aF[i * w + j] * dlogit[i];
  }
  let dh: Float32Array = new Float32Array(B * w);
  const hD = c.h[D];
  for (let i = 0; i < B; i++) for (let j = 0; j < w; j++) dh[i * w + j] = dlogit[i] * WH[j] * df(hD[i * w + j]);
  for (let l = D; l >= 1; l--) {
    signal[l] = rms(dh) * B; // undo the 1/B so the size is per-example
    const a = c.a[l - 1];
    const Wl = net.W[l];
    // dW = aᵀ dh, db = Σ dh
    for (let i = 0; i < B; i++)
      for (let t = 0; t < w; t++) {
        const at = a[i * w + t];
        if (at === 0) continue;
        for (let j = 0; j < w; j++) gW[l][t * w + j] += at * dh[i * w + j];
      }
    for (let i = 0; i < B; i++) for (let j = 0; j < w; j++) gb[l][j] += dh[i * w + j];
    // da = dh Wᵀ, dn = da ⊙ act'(n)
    const nrm = c.n[l - 1];
    const dn = new Float32Array(B * w);
    for (let i = 0; i < B; i++)
      for (let t = 0; t < w; t++) {
        let s = 0;
        for (let j = 0; j < w; j++) s += dh[i * w + j] * Wl[t * w + j];
        dn[i * w + t] = s * df(nrm[i * w + t]);
      }
    let du: Float32Array;
    const st = c.st[l - 1];
    if (norm === "none" || !st) du = dn;
    else {
      const g = net.gamma[l - 1];
      const dxhat = new Float32Array(B * w);
      for (let i = 0; i < B; i++)
        for (let j = 0; j < w; j++) {
          const k = i * w + j;
          gg[l - 1][j] += dn[k] * st.xhat[k];
          gbe[l - 1][j] += dn[k];
          dxhat[k] = dn[k] * g[j];
        }
      du = normalizeBackward(dxhat, st, B, w, norm);
    }
    if (residual) for (let i = 0; i < du.length; i++) du[i] += dh[i];
    dh = du;
  }
  signal[0] = rms(dh) * B;
  for (let i = 0; i < B; i++)
    for (let t = 0; t < d; t++) {
      const x = c.X[i * d + t];
      for (let j = 0; j < w; j++) gW[0][t * w + j] += x * dh[i * w + j];
    }
  for (let i = 0; i < B; i++) for (let j = 0; j < w; j++) gb[0][j] += dh[i * w + j];
  const gradNorm = gW.map((m) => Math.sqrt(m.reduce((s, v) => s + v * v, 0)));
  return { grads: { W: gW, b: gb, gamma: gg, beta: gbe }, loss: bce(c.p, y), gradNorm, signal };
}

export type DeepOptState = { kind: DeepOpt; lr: number; t: number; m: Float32Array[] | null; v: Float32Array[] | null };
export const makeDeepOpt = (kind: DeepOpt, lr: number): DeepOptState => ({ kind, lr, t: 0, m: null, v: null });

const params = (n: DeepNet) => [...n.W, ...n.b, ...n.gamma, ...n.beta];
const gradList = (g: DeepGrads) => [...g.W, ...g.b, ...g.gamma, ...g.beta];

/** One optimiser update (SGD, heavy-ball momentum β = 0.9, or Adam β = (0.9, 0.999)). Gradients are clipped to norm 50. */
export function deepUpdate(net: DeepNet, g: DeepGrads, o: DeepOptState) {
  const P = params(net);
  const G = gradList(g);
  let tot = 0;
  for (const a of G) for (let i = 0; i < a.length; i++) tot += a[i] * a[i];
  const clip = Math.sqrt(tot) > 50 ? 50 / Math.sqrt(tot) : 1;
  o.t++;
  if (o.kind !== "sgd" && !o.m) o.m = P.map((p) => new Float32Array(p.length));
  if (o.kind === "adam" && !o.v) o.v = P.map((p) => new Float32Array(p.length));
  const c1 = 1 - 0.9 ** o.t;
  const c2 = 1 - 0.999 ** o.t;
  for (let k = 0; k < P.length; k++) {
    const p = P[k];
    const gk = G[k];
    for (let i = 0; i < p.length; i++) {
      const gi = gk[i] * clip;
      if (o.kind === "sgd") p[i] -= o.lr * gi;
      else if (o.kind === "momentum") {
        o.m![k][i] = 0.9 * o.m![k][i] + gi;
        p[i] -= o.lr * o.m![k][i];
      } else {
        o.m![k][i] = 0.9 * o.m![k][i] + 0.1 * gi;
        o.v![k][i] = 0.999 * o.v![k][i] + 0.001 * gi * gi;
        p[i] -= (o.lr * (o.m![k][i] / c1)) / (Math.sqrt(o.v![k][i] / c2) + 1e-8);
      }
    }
  }
}

/** Points → a flat B×2 input matrix and a label vector. */
export function toBatch(pts: readonly Pt[], idx?: readonly number[]): { X: Float32Array; y: Float32Array; B: number } {
  const ids = idx ?? pts.map((_, i) => i);
  const X = new Float32Array(ids.length * 2);
  const y = new Float32Array(ids.length);
  ids.forEach((k, i) => {
    X[2 * i] = pts[k].x;
    X[2 * i + 1] = pts[k].y;
    y[i] = pts[k].label;
  });
  return { X, y, B: ids.length };
}

export type DeepStep = { loss: number; gradNorm: number[]; signal: number[] };

/** One mini-batch step on the given points. */
export function deepTrainStep(net: DeepNet, o: DeepOptState, pts: readonly Pt[], idx?: readonly number[]): DeepStep {
  const { X, y, B } = toBatch(pts, idx);
  const c = deepForward(net, X, B, "train", true);
  const r = deepBackward(net, c, y);
  if (Number.isFinite(r.loss)) deepUpdate(net, r.grads, o);
  return { loss: r.loss, gradNorm: r.gradNorm, signal: r.signal };
}

/** One epoch of shuffled mini-batches of size `batch`; returns the mean batch loss and the last batch's gradient norms. */
export function deepTrainEpoch(net: DeepNet, o: DeepOptState, pts: readonly Pt[], batch: number, rng: Rng): DeepStep {
  const order = shuffled(pts.map((_, i) => i), rng);
  const bs = Math.max(1, Math.min(batch, pts.length));
  let s = 0;
  let last: DeepStep = { loss: 0, gradNorm: [], signal: [] };
  for (let i = 0; i < order.length; i += bs) {
    const ids = order.slice(i, i + bs);
    last = deepTrainStep(net, o, pts, ids);
    s += last.loss * ids.length;
  }
  return { ...last, loss: s / Math.max(1, pts.length) };
}

/** Loss on a data set in eval mode (BN uses its running statistics). */
export function deepLoss(net: DeepNet, pts: readonly Pt[], mode: "train" | "eval" = "eval"): number {
  if (!pts.length) return 0;
  const { X, y, B } = toBatch(pts);
  return bce(deepForward(net, X, B, mode).p, y);
}

export function deepAccuracy(net: DeepNet, pts: readonly Pt[], mode: "train" | "eval" = "eval"): number {
  if (!pts.length) return 0;
  const { X, y, B } = toBatch(pts);
  const p = deepForward(net, X, B, mode).p;
  let ok = 0;
  for (let i = 0; i < B; i++) if ((p[i] > 0.5 ? 1 : 0) === y[i]) ok++;
  return ok / B;
}

/** P(class 1) over an n×n grid of [−1, 1]² (row 0 = top), eval mode. */
export function deepGrid(net: DeepNet, n: number): Float32Array {
  const X = new Float32Array(n * n * 2);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      X[2 * (j * n + i)] = -1 + (2 * (i + 0.5)) / n;
      X[2 * (j * n + i) + 1] = 1 - (2 * (j + 0.5)) / n;
    }
  return deepForward(net, X, n * n, "eval").p;
}

/**
 * A random direction in weight space, filter-normalised (Li et al. 2018): for every output unit (a column of W_l)
 * the random column is rescaled to the norm of that unit's weights. Biases and norm parameters get no direction.
 */
export function filterDirection(net: DeepNet, rng: Rng): Float32Array[] {
  return net.W.map((Wl, l) => {
    const nin = l === 0 ? net.cfg.inputs : net.cfg.width;
    const nout = Wl.length / nin;
    const d = new Float32Array(Wl.length);
    for (let i = 0; i < d.length; i++) d[i] = randn(rng);
    for (let o = 0; o < nout; o++) {
      let nw = 0;
      let nd = 0;
      for (let i = 0; i < nin; i++) {
        nw += Wl[i * nout + o] ** 2;
        nd += d[i * nout + o] ** 2;
      }
      const s = Math.sqrt(nw) / Math.max(1e-12, Math.sqrt(nd));
      for (let i = 0; i < nin; i++) d[i * nout + o] *= s;
    }
    return d;
  });
}

/** The loss along θ + t·d at each t in ts (weights are restored afterwards). */
export function lossSlice(net: DeepNet, pts: readonly Pt[], dir: Float32Array[], ts: readonly number[]): number[] {
  const base = net.W.map((w) => w.slice());
  const out = ts.map((t) => {
    net.W.forEach((Wl, l) => {
      const b0 = base[l];
      const d = dir[l];
      for (let i = 0; i < Wl.length; i++) Wl[i] = b0[i] + t * d[i];
    });
    return deepLoss(net, pts);
  });
  net.W.forEach((Wl, l) => Wl.set(base[l]));
  return out;
}

/**
 * Roughness of a sampled curve: total variation of the slice divided by the variation of its monotone envelope
 * (|L(t₀) − L(min)| + |L(t_end) − L(min)|). 1 = a single clean valley; larger = bumps and wiggles.
 */
export function roughness(ys: readonly number[]): number {
  if (ys.length < 3) return 1;
  let tv = 0;
  for (let i = 1; i < ys.length; i++) tv += Math.abs(ys[i] - ys[i - 1]);
  const lo = Math.min(...ys);
  const env = Math.abs(ys[0] - lo) + Math.abs(ys[ys.length - 1] - lo);
  return tv / Math.max(1e-9, env);
}

// ================================================================ dropout

/** Sample inverted-dropout masks for every hidden layer of an nn.ts Net (null for the output layer). */
export function sampleMasks(net: Net, p: number, rng: Rng): (Float32Array | null)[] {
  const L = net.W.length;
  const keep = 1 / (1 - p);
  return net.sizes.slice(1).map((n, l) => (l === L - 1 ? null : Float32Array.from({ length: n }, () => (rng() < p ? 0 : keep))));
}

/** Forward pass of an nn.ts Net with fixed masks (one "thinned" sub-network). Returns the output activation. */
export function forwardMasked(net: Net, x: ArrayLike<number>, masks: (Float32Array | null)[]): Float32Array {
  let a = Float32Array.from(x);
  for (let l = 0; l < net.W.length; l++) {
    const nin = net.sizes[l];
    const nout = net.sizes[l + 1];
    const f = ACTIVATIONS[net.acts[l]].f;
    const nx = new Float32Array(nout);
    const m = masks[l];
    for (let o = 0; o < nout; o++) {
      let s = net.b[l][o];
      for (let i = 0; i < nin; i++) s += net.W[l][o * nin + i] * a[i];
      nx[o] = f(s) * (m ? m[o] : 1);
    }
    a = nx;
  }
  return a;
}

export type DropoutStep = { loss: number; masks: (Float32Array | null)[] };

/**
 * One mini-batch step with inverted dropout (a fresh mask per example, as in Srivastava et al. 2014).
 * Returns the batch loss and the masks used for the first example (what the visual flickers).
 */
export function dropoutStep(net: Net, X: ArrayLike<number>[], Y: number[], opt: OptState, p: number, rng: Rng): DropoutStep {
  const g: Grads = zeroGrads(net);
  let total = 0;
  let first: (Float32Array | null)[] = [];
  for (let k = 0; k < X.length; k++) {
    const c = forward(net, X[k], p, rng);
    if (k === 0) first = c.mask.slice(1).map((m) => (m ? m.slice() : null));
    total += backward(net, c, Y[k], "bce", g);
  }
  const s = 1 / Math.max(1, X.length);
  for (const arr of [...g.W, ...g.b]) for (let i = 0; i < arr.length; i++) arr[i] *= s;
  applyUpdate(net, g, opt);
  if (!first.length) first = net.sizes.slice(1).map(() => null);
  return { loss: total * s, masks: first };
}

/** P(class 1) of a sub-network (fixed masks) over an n×n grid on [−1, 1]². */
export function maskedGrid(net: Net, masks: (Float32Array | null)[], n: number): Float32Array {
  const out = new Float32Array(n * n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) out[j * n + i] = forwardMasked(net, [-1 + (2 * (i + 0.5)) / n, 1 - (2 * (j + 0.5)) / n], masks)[0];
  return out;
}

/** Element-wise mean of several grids (the ensemble average of thinned sub-networks). */
export function meanGrid(grids: Float32Array[]): Float32Array {
  const n = grids[0]?.length ?? 0;
  const out = new Float32Array(n);
  for (const g of grids) for (let i = 0; i < n; i++) out[i] += g[i] / grids.length;
  return out;
}

/** Number of distinct thinned sub-networks of a net with `units` droppable hidden units: 2^units. */
export const subnetworkCount = (units: number) => 2 ** units;

// ================================================================ sharp and flat minima

/**
 * The 1D "marble" landscape: one example's loss ℓ(w; s) = g(w − s) where g has a narrow well at −1.2 and a wide
 * well at 1.2 of equal depth. A data set is a list of shifts s; its loss is the mean over examples.
 */
export const MARBLE = { sharp: -1.2, flat: 1.2, sharpWidth: 0.12, flatWidth: 0.55, depth: 1 };
export function marbleTemplate(w: number): number {
  const { sharp, flat, sharpWidth: a, flatWidth: b, depth } = MARBLE;
  return 1.1 - depth * Math.exp(-((w - sharp) ** 2) / (2 * a * a)) - depth * Math.exp(-((w - flat) ** 2) / (2 * b * b)) + 0.04 * w * w;
}
export function marbleTemplateGrad(w: number): number {
  const { sharp, flat, sharpWidth: a, flatWidth: b, depth } = MARBLE;
  return (depth * (w - sharp) / (a * a)) * Math.exp(-((w - sharp) ** 2) / (2 * a * a)) + (depth * (w - flat) / (b * b)) * Math.exp(-((w - flat) ** 2) / (2 * b * b)) + 0.08 * w;
}
export function marbleLoss(w: number, shifts: readonly number[]): number {
  let s = 0;
  for (const v of shifts) s += marbleTemplate(w - v);
  return s / Math.max(1, shifts.length);
}
export function marbleGrad(w: number, shifts: readonly number[], idx?: readonly number[]): number {
  const ids = idx ?? shifts.map((_, i) => i);
  let s = 0;
  for (const k of ids) s += marbleTemplateGrad(w - shifts[k]);
  return s / Math.max(1, ids.length);
}
/** n example shifts ~ N(mean, spread²). */
export function marbleShifts(n: number, mean: number, spread: number, seed: number): number[] {
  const r = makeRng(seed);
  return Array.from({ length: n }, () => mean + spread * randn(r));
}
/** Worst-case sharpness max_{|ε| ≤ ρ} L(w + ε) − L(w) (grid search, 41 points). */
export function marbleSharpness(w: number, shifts: readonly number[], rho: number): number {
  const L0 = marbleLoss(w, shifts);
  let worst = 0;
  for (let k = -20; k <= 20; k++) worst = Math.max(worst, marbleLoss(w + (rho * k) / 20, shifts) - L0);
  return worst;
}
/** Second derivative of the data loss at w (central difference). */
export const marbleCurvature = (w: number, shifts: readonly number[], h = 1e-3) =>
  (marbleLoss(w + h, shifts) - 2 * marbleLoss(w, shifts) + marbleLoss(w - h, shifts)) / (h * h);

/** One SGD step on the marble data with a mini-batch of size B drawn without replacement. */
export function marbleStep(w: number, shifts: readonly number[], lr: number, B: number, rng: Rng): number {
  const idx = B >= shifts.length ? undefined : shuffled(shifts.map((_, i) => i), rng).slice(0, B);
  const g = marbleGrad(w, shifts, idx);
  const nw = w - lr * g;
  return Math.max(-2.6, Math.min(2.6, nw));
}

// ---- sharpness of a real network (nn.ts Net)

/** Random filter-normalised perturbation of relative size ρ: each neuron's weight row moves by ρ‖row‖ in a random direction. */
export function perturbNet(net: Net, rho: number, rng: Rng): Net {
  const q = cloneNet(net);
  q.W.forEach((Wl, l) => {
    const nin = q.sizes[l];
    const nout = q.sizes[l + 1];
    for (let o = 0; o < nout; o++) {
      let nw = 0;
      const d = new Float32Array(nin);
      let nd = 0;
      for (let i = 0; i < nin; i++) {
        nw += Wl[o * nin + i] ** 2;
        d[i] = randn(rng);
        nd += d[i] ** 2;
      }
      const s = (rho * Math.sqrt(nw)) / Math.max(1e-12, Math.sqrt(nd));
      for (let i = 0; i < nin; i++) Wl[o * nin + i] += s * d[i];
    }
  });
  return q;
}

/** Average increase of the training loss under k random perturbations of relative size ρ (a "how wobbly is it here" meter). */
export function netSharpness(net: Net, X: ArrayLike<number>[], Y: number[], rho: number, k: number, seed: number): number {
  const base = meanLoss(net, X, Y, "bce");
  const r = makeRng(seed);
  let s = 0;
  for (let t = 0; t < k; t++) s += meanLoss(perturbNet(net, rho, r), X, Y, "bce") - base;
  return s / Math.max(1, k);
}

/**
 * Sharpness-Aware Minimization (Foret et al. 2021), one mini-batch step: g = ∇L(w); ε = ρ g/‖g‖;
 * update w with ∇L(w + ε). Returns the loss at w.
 */
export function samStep(net: Net, X: ArrayLike<number>[], Y: number[], opt: OptState, rho: number): number {
  const grad = (n: Net) => {
    const g = zeroGrads(n);
    let tot = 0;
    for (let k = 0; k < X.length; k++) tot += backward(n, forward(n, X[k]), Y[k], "bce", g);
    const s = 1 / Math.max(1, X.length);
    for (const a of [...g.W, ...g.b]) for (let i = 0; i < a.length; i++) a[i] *= s;
    return { g, loss: tot * s };
  };
  const { g, loss } = grad(net);
  let nrm = 0;
  for (const a of g.W) for (let i = 0; i < a.length; i++) nrm += a[i] * a[i];
  nrm = Math.sqrt(nrm) || 1;
  const adv = cloneNet(net);
  adv.W.forEach((Wl, l) => {
    for (let i = 0; i < Wl.length; i++) Wl[i] += (rho * g.W[l][i]) / nrm;
  });
  const { g: g2 } = grad(adv);
  applyUpdate(net, g2, opt);
  return loss;
}

// ================================================================ data augmentation

export const IMG = 12;
export type ShapeKind = "ring" | "square" | "triangle" | "left" | "right";
export type ShapePose = { cx: number; cy: number; size: number; rot: number; ink: number };

/** Signed "inside-ness" of a point for each shape (≥ 0 inside the stroke), in shape units where the shape has radius 1. */
function shapeInk(kind: ShapeKind, u: number, v: number): number {
  const stroke = 0.28;
  switch (kind) {
    case "ring": {
      const r = Math.hypot(u, v);
      return stroke - Math.abs(r - 0.78);
    }
    case "square": {
      const m = Math.max(Math.abs(u), Math.abs(v));
      return stroke - Math.abs(m - 0.7);
    }
    case "triangle": {
      // outline of an upright equilateral triangle (exact signed distance, after I. Quilez), centred on its centroid
      const k = Math.sqrt(3);
      const r = 0.95;
      let px = Math.abs(u) - r;
      let py = v + r / k;
      if (px + k * py > 0) {
        const nx = (px - k * py) / 2;
        py = (-k * px - py) / 2;
        px = nx;
      }
      px -= Math.max(-2 * r, Math.min(0, px));
      const sd = -Math.hypot(px, py) * Math.sign(py);
      return stroke - Math.abs(sd);
    }
    case "left":
    case "right": {
      const s = kind === "left" ? -1 : 1;
      const x = u * s;
      // shaft along the x axis + an arrowhead at +x
      const shaft = Math.min(0.16 - Math.abs(v), 0.55 - Math.abs(x + 0.15));
      const head = Math.min(x - 0.15, 0.85 - x - Math.abs(v) * 1.27);
      return Math.max(shaft, head);
    }
  }
}

/** Render one shape as an IMG×IMG grey image in [0, 1] (4×4 super-sampling). Image y runs downwards. */
export function drawShape(kind: ShapeKind, pose: ShapePose): Float32Array {
  const img = new Float32Array(IMG * IMG);
  const c = Math.cos(pose.rot);
  const s = Math.sin(pose.rot);
  for (let py = 0; py < IMG; py++)
    for (let px = 0; px < IMG; px++) {
      let hit = 0;
      for (let sy = 0; sy < 4; sy++)
        for (let sx = 0; sx < 4; sx++) {
          const x = px + (sx + 0.5) / 4 - pose.cx;
          const y = -(py + (sy + 0.5) / 4 - pose.cy);
          const u = (c * x + s * y) / pose.size;
          const v = (-s * x + c * y) / pose.size;
          if (shapeInk(kind, u, v) >= 0) hit++;
        }
      img[py * IMG + px] = (hit / 16) * pose.ink;
    }
  return img;
}

export type ShapeSample = { img: Float32Array; label: number; kind: ShapeKind };
export const SHAPE_SETS: Record<"shapes" | "arrows", ShapeKind[]> = { shapes: ["ring", "square", "triangle"], arrows: ["left", "right"] };

/**
 * Draw a data set. "narrow" poses (the few training pictures) sit near the centre, upright, full ink; "wide" poses (the
 * test world) wander: shift ±`shift` px, rotation ±25°, size 3.2–4.8 px, ink 0.55–1.
 */
export function makeShapes(set: "shapes" | "arrows", perClass: number, variety: "narrow" | "wide", seed: number, shift = 3): ShapeSample[] {
  const r = makeRng(seed);
  const kinds = SHAPE_SETS[set];
  const out: ShapeSample[] = [];
  for (let i = 0; i < perClass; i++)
    kinds.forEach((kind, label) => {
      const wide = variety === "wide";
      const pose: ShapePose = {
        cx: IMG / 2 + (wide ? (r() * 2 - 1) * shift : (r() * 2 - 1) * 0.6),
        cy: IMG / 2 + (wide ? (r() * 2 - 1) * shift : (r() * 2 - 1) * 0.6),
        size: wide ? 3.2 + r() * 1.6 : 4 + r() * 0.3,
        rot: wide ? ((r() * 2 - 1) * 25 * Math.PI) / 180 : ((r() * 2 - 1) * 4 * Math.PI) / 180,
        ink: wide ? 0.55 + r() * 0.45 : 1,
      };
      out.push({ img: drawShape(kind, pose), label, kind });
    });
  return out;
}

export type AugOps = { shift?: number; flip?: boolean; rotate?: number; ink?: boolean; noise?: number };

/** Bilinear sample of an image at (x, y) (pixel-centre coordinates), 0 outside. */
function sample(img: Float32Array, x: number, y: number): number {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const at = (i: number, j: number) => (i < 0 || j < 0 || i >= IMG || j >= IMG ? 0 : img[j * IMG + i]);
  return (1 - fy) * ((1 - fx) * at(x0, y0) + fx * at(x0 + 1, y0)) + fy * ((1 - fx) * at(x0, y0 + 1) + fx * at(x0 + 1, y0 + 1));
}

/**
 * A random augmentation of one image: horizontal flip (p = ½), rotation by U(−rotate, rotate) degrees about the
 * centre, translation by whole pixels in U{−shift..shift}² (zero padding, i.e. a random crop of a padded image),
 * ink (brightness) × U(0.55, 1) and additive Gaussian noise of std `noise`. Labels are unchanged — which is
 * exactly what goes wrong when the transformation is not label-preserving (flipping ← into →).
 */
export function augment(img: Float32Array, ops: AugOps, rng: Rng): Float32Array {
  const flip = ops.flip && rng() < 0.5;
  const ang = ops.rotate ? (((rng() * 2 - 1) * ops.rotate) * Math.PI) / 180 : 0;
  const sh = ops.shift ?? 0;
  const tx = sh ? Math.round((rng() * 2 - 1) * sh) : 0;
  const ty = sh ? Math.round((rng() * 2 - 1) * sh) : 0;
  const ink = ops.ink ? 0.55 + rng() * 0.45 : 1;
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  const mid = (IMG - 1) / 2;
  const out = new Float32Array(IMG * IMG);
  for (let y = 0; y < IMG; y++)
    for (let x = 0; x < IMG; x++) {
      // inverse map: output pixel → source pixel
      let u = x - tx - mid;
      const v = y - ty - mid;
      if (flip) u = -u;
      const sx = c * u + s * v + mid;
      const sy = -s * u + c * v + mid;
      let val = sample(img, sx, sy) * ink;
      if (ops.noise) val += ops.noise * randn(rng);
      out[y * IMG + x] = Math.max(0, Math.min(1, val));
    }
  return out;
}

/** Mirror an image left–right. */
export function flipImage(img: Float32Array): Float32Array {
  const out = new Float32Array(img.length);
  for (let y = 0; y < IMG; y++) for (let x = 0; x < IMG; x++) out[y * IMG + x] = img[y * IMG + (IMG - 1 - x)];
  return out;
}

/** Classification accuracy of a softmax nn.ts Net on images. */
export function imageAccuracy(net: Net, data: readonly ShapeSample[]): number {
  if (!data.length) return 0;
  let ok = 0;
  const L = net.W.length;
  for (const d of data) {
    const c = forward(net, d.img);
    const z = c.z[L];
    let best = 0;
    for (let k = 1; k < z.length; k++) if (z[k] > z[best]) best = k;
    if (best === d.label) ok++;
  }
  return ok / data.length;
}

/** Mean softmax cross-entropy on images. */
export function imageLoss(net: Net, data: readonly ShapeSample[]): number {
  if (!data.length) return 0;
  const L = net.W.length;
  let s = 0;
  for (const d of data) {
    const c = forward(net, d.img);
    s += lossOf("softmax-ce", c.z[L], c.a[L], d.label);
  }
  return s / data.length;
}

/** One epoch over the training images, each freshly augmented with `ops` (or not, when ops is null); full-batch Adam step per mini-batch of 6. */
export function imageEpoch(net: Net, data: readonly ShapeSample[], ops: AugOps | null, opt: OptState, rng: Rng): { loss: number; seen: Float32Array[] } {
  const order = shuffled(data.map((_, i) => i), rng);
  const seen: Float32Array[] = new Array(data.length);
  let tot = 0;
  for (let s = 0; s < order.length; s += 6) {
    const g = zeroGrads(net);
    const ids = order.slice(s, s + 6);
    for (const k of ids) {
      const x = ops ? augment(data[k].img, ops, rng) : data[k].img;
      seen[k] = x;
      tot += backward(net, forward(net, x), data[k].label, "softmax-ce", g);
    }
    for (const a of [...g.W, ...g.b]) for (let i = 0; i < a.length; i++) a[i] /= ids.length;
    applyUpdate(net, g, opt);
  }
  return { loss: tot / Math.max(1, data.length), seen };
}
