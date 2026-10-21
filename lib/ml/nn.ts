// lib/ml/nn.ts — a tiny, dependency-free multilayer perceptron for the AI lessons (L11–L15).
//
// Ideas adapted from TensorFlow Playground's nn.ts (Copyright 2016 Google Inc., Apache License 2.0,
// https://github.com/tensorflow/playground): per-neuron activations, Playground datasets (circle,
// XOR, gauss, spiral), L1/L2 regularisation and the "output over the plane" picture of every neuron.
// Rewritten from scratch with flat Float32Array weights, mini-batches, softmax/BCE losses, dropout,
// momentum and Adam, so it is fast enough to train inside a Web Worker at 30 snapshots per second.
//
// Conventions
// - Layer l (1..L) has weights W[l-1] of shape (out × in), stored row-major: W[o * in + i].
// - Inputs are plain number arrays (features); `featurize` turns a 2D point into Playground features.
// - Binary classification: labels 0/1, output activation "sigmoid", loss "bce".
//   Multi-class: labels 0..K−1, output activation "linear" (logits), loss "softmax-ce".
//   Regression: real targets, output "linear", loss "mse".

// ---------------------------------------------------------------- random numbers

export type Rng = () => number;

/** mulberry32: small, fast, seeded PRNG in [0, 1). Same seed → same sequence. */
export function makeRng(seed: number): Rng {
  let a = seed >>> 0 || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal sample (Box–Muller). */
export function randn(rng: Rng): number {
  const u = Math.max(rng(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

/** Fisher–Yates shuffle of a copy. */
export function shuffled<T>(xs: readonly T[], rng: Rng): T[] {
  const a = xs.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// ---------------------------------------------------------------- activations

export type ActName = "relu" | "leaky" | "tanh" | "sigmoid" | "gelu" | "linear";
export type Activation = { f: (x: number) => number; df: (x: number) => number };

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const SQ2PI = Math.sqrt(2 / Math.PI);

/** Each activation and its derivative with respect to its input z. GELU uses the tanh approximation. */
export const ACTIVATIONS: Record<ActName, Activation> = {
  relu: { f: (x) => (x > 0 ? x : 0), df: (x) => (x > 0 ? 1 : 0) },
  leaky: { f: (x) => (x > 0 ? x : 0.01 * x), df: (x) => (x > 0 ? 1 : 0.01) },
  tanh: { f: Math.tanh, df: (x) => 1 - Math.tanh(x) ** 2 },
  sigmoid: { f: sigmoid, df: (x) => sigmoid(x) * (1 - sigmoid(x)) },
  gelu: {
    f: (x) => 0.5 * x * (1 + Math.tanh(SQ2PI * (x + 0.044715 * x ** 3))),
    df: (x) => {
      const u = SQ2PI * (x + 0.044715 * x ** 3);
      const t = Math.tanh(u);
      return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * SQ2PI * (1 + 3 * 0.044715 * x * x);
    },
  },
  linear: { f: (x) => x, df: () => 1 },
};

// ---------------------------------------------------------------- network

export type InitName = "xavier" | "he" | "normal";

export type NetConfig = {
  /** number of input features */
  inputs: number;
  /** hidden layer widths, e.g. [4, 2]; may be empty (a linear/logistic model) */
  hidden: number[];
  /** output units: 1 for binary/regression, K for K-class softmax */
  outputs: number;
  /** hidden activation (default "tanh", as in Playground) */
  activation?: ActName;
  /** output activation (default "sigmoid" when outputs = 1, else "linear" logits) */
  output?: ActName;
  /** weight init (default: "he" for relu-like, else "xavier"); "normal" = N(0, 0.5²) like early nets */
  init?: InitName;
  seed?: number;
};

export type Net = {
  sizes: number[];
  acts: ActName[]; // per non-input layer
  W: Float32Array[]; // W[l] : sizes[l+1] × sizes[l]
  b: Float32Array[]; // b[l] : sizes[l+1]
};

export function createNet(cfg: NetConfig): Net {
  const sizes = [cfg.inputs, ...cfg.hidden, cfg.outputs];
  const hid = cfg.activation ?? "tanh";
  const out = cfg.output ?? (cfg.outputs === 1 ? "sigmoid" : "linear");
  const acts = sizes.slice(1).map((_, i) => (i === sizes.length - 2 ? out : hid));
  const rng = makeRng(cfg.seed ?? 1);
  const init = cfg.init ?? (hid === "relu" || hid === "leaky" || hid === "gelu" ? "he" : "xavier");
  const W: Float32Array[] = [];
  const b: Float32Array[] = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const nin = sizes[l];
    const nout = sizes[l + 1];
    const sd = init === "he" ? Math.sqrt(2 / nin) : init === "xavier" ? Math.sqrt(2 / (nin + nout)) : 0.5;
    const w = new Float32Array(nin * nout);
    for (let i = 0; i < w.length; i++) w[i] = randn(rng) * sd;
    W.push(w);
    b.push(new Float32Array(nout).fill(init === "he" ? 0.01 : 0)); // small positive bias keeps ReLUs alive
  }
  return { sizes, acts, W, b };
}

export function cloneNet(n: Net): Net {
  return { sizes: n.sizes.slice(), acts: n.acts.slice(), W: n.W.map((w) => w.slice()), b: n.b.map((v) => v.slice()) };
}

/** Total number of trainable parameters. */
export const paramCount = (n: Net) => n.W.reduce((s, w) => s + w.length, 0) + n.b.reduce((s, v) => s + v.length, 0);

/** Forward-pass cache: pre-activations z[l] and activations a[l] (a[0] = input). */
export type Cache = { z: Float32Array[]; a: Float32Array[]; mask: (Float32Array | null)[] };

/**
 * Forward pass. With `dropout` (p in [0,1)) and an rng, each hidden unit is zeroed with probability p
 * and the survivors are scaled by 1/(1−p) ("inverted dropout"), so inference needs no rescaling.
 */
export function forward(net: Net, x: ArrayLike<number>, dropout = 0, rng?: Rng): Cache {
  const L = net.W.length;
  const a: Float32Array[] = [Float32Array.from(x as ArrayLike<number>)];
  const z: Float32Array[] = [new Float32Array(0)];
  const mask: (Float32Array | null)[] = [null];
  for (let l = 0; l < L; l++) {
    const nin = net.sizes[l];
    const nout = net.sizes[l + 1];
    const w = net.W[l];
    const prev = a[l];
    const zl = new Float32Array(nout);
    const al = new Float32Array(nout);
    const f = ACTIVATIONS[net.acts[l]].f;
    for (let o = 0; o < nout; o++) {
      let s = net.b[l][o];
      const row = o * nin;
      for (let i = 0; i < nin; i++) s += w[row + i] * prev[i];
      zl[o] = s;
      al[o] = f(s);
    }
    let m: Float32Array | null = null;
    if (dropout > 0 && rng && l < L - 1) {
      m = new Float32Array(nout);
      const keep = 1 / (1 - dropout);
      for (let o = 0; o < nout; o++) {
        m[o] = rng() < dropout ? 0 : keep;
        al[o] *= m[o];
      }
    }
    z.push(zl);
    a.push(al);
    mask.push(m);
  }
  return { z, a, mask };
}

/** Network output for one input (no dropout). */
export const predict = (net: Net, x: ArrayLike<number>) => forward(net, x).a[net.W.length];

export function softmax(z: ArrayLike<number>): Float32Array {
  let m = -Infinity;
  for (let i = 0; i < z.length; i++) m = Math.max(m, z[i]);
  const e = new Float32Array(z.length);
  let s = 0;
  for (let i = 0; i < z.length; i++) s += e[i] = Math.exp(z[i] - m);
  for (let i = 0; i < z.length; i++) e[i] /= s;
  return e;
}

// ---------------------------------------------------------------- losses

export type LossName = "mse" | "bce" | "softmax-ce";
/** Target: a number (binary label 0/1, class index, or scalar regression target) or a vector. */
export type Target = number | ArrayLike<number>;

const tvec = (y: Target, k: number, loss: LossName): Float32Array => {
  if (typeof y !== "number") return Float32Array.from(y);
  const v = new Float32Array(k);
  if (loss === "softmax-ce" || (k > 1 && loss !== "mse")) v[y] = 1;
  else v[0] = y;
  return v;
};

const EPS = 1e-7;

/** Loss of one example given the output layer's z and a. mse = ½Σ(a−y)², bce = −Σ[y ln a + (1−y) ln(1−a)], softmax-ce = −ln softmax(z)_y. */
export function lossOf(loss: LossName, zOut: Float32Array, aOut: Float32Array, y: Target): number {
  const t = tvec(y, aOut.length, loss);
  let s = 0;
  if (loss === "mse") for (let i = 0; i < aOut.length; i++) s += 0.5 * (aOut[i] - t[i]) ** 2;
  else if (loss === "bce")
    for (let i = 0; i < aOut.length; i++) {
      const p = Math.min(1 - EPS, Math.max(EPS, aOut[i]));
      s -= t[i] * Math.log(p) + (1 - t[i]) * Math.log(1 - p);
    }
  else {
    const p = softmax(zOut);
    for (let i = 0; i < p.length; i++) if (t[i]) s -= t[i] * Math.log(Math.max(EPS, p[i]));
  }
  return s;
}

/** ∂loss/∂z for the output layer. Uses the stable closed forms sigmoid+BCE → a−y and softmax+CE → p−y. */
function outputDelta(net: Net, loss: LossName, c: Cache, y: Target): Float32Array {
  const L = net.W.length;
  const z = c.z[L];
  const a = c.a[L];
  const t = tvec(y, a.length, loss);
  const d = new Float32Array(a.length);
  const act = net.acts[L - 1];
  if (loss === "softmax-ce") {
    if (act !== "linear") throw new Error("softmax-ce expects a linear (logit) output layer");
    const p = softmax(z);
    for (let i = 0; i < d.length; i++) d[i] = p[i] - t[i];
    return d;
  }
  const df = ACTIVATIONS[act].df;
  for (let i = 0; i < d.length; i++) {
    if (loss === "mse") d[i] = (a[i] - t[i]) * df(z[i]);
    else if (act === "sigmoid") d[i] = a[i] - t[i];
    else {
      const p = Math.min(1 - EPS, Math.max(EPS, a[i]));
      d[i] = ((p - t[i]) / (p * (1 - p))) * df(z[i]);
    }
  }
  return d;
}

export type Grads = { W: Float32Array[]; b: Float32Array[] };
export const zeroGrads = (net: Net): Grads => ({ W: net.W.map((w) => new Float32Array(w.length)), b: net.b.map((v) => new Float32Array(v.length)) });

/** Backprop one example, ADDING its gradient into g (so a batch accumulates). Returns the example's loss. */
export function backward(net: Net, c: Cache, y: Target, loss: LossName, g: Grads): number {
  const L = net.W.length;
  const value = lossOf(loss, c.z[L], c.a[L], y);
  let delta = outputDelta(net, loss, c, y);
  for (let l = L - 1; l >= 0; l--) {
    const nin = net.sizes[l];
    const nout = net.sizes[l + 1];
    const prev = c.a[l];
    const gw = g.W[l];
    const gb = g.b[l];
    for (let o = 0; o < nout; o++) {
      const d = delta[o];
      if (d === 0) continue;
      gb[o] += d;
      const row = o * nin;
      for (let i = 0; i < nin; i++) gw[row + i] += d * prev[i];
    }
    if (l === 0) break;
    // delta for layer l (hidden): (Wᵀ δ) ⊙ f'(z) ⊙ dropout mask
    const next = new Float32Array(nin);
    const w = net.W[l];
    for (let o = 0; o < nout; o++) {
      const d = delta[o];
      if (d === 0) continue;
      const row = o * nin;
      for (let i = 0; i < nin; i++) next[i] += w[row + i] * d;
    }
    const df = ACTIVATIONS[net.acts[l - 1]].df;
    const zl = c.z[l];
    const m = c.mask[l];
    for (let i = 0; i < nin; i++) next[i] *= df(zl[i]) * (m ? m[i] : 1);
    delta = next;
  }
  return value;
}

// ---------------------------------------------------------------- optimizers

export type OptName = "sgd" | "momentum" | "adam";
export type OptConfig = { kind: OptName; lr: number; beta?: number; beta1?: number; beta2?: number; eps?: number };
export type OptState = OptConfig & { t: number; m: Grads | null; v: Grads | null };

export const makeOptimizer = (cfg: OptConfig): OptState => ({ ...cfg, t: 0, m: null, v: null });

export type Regularization = { l1?: number; l2?: number };

/**
 * One parameter update from (already batch-averaged) gradients g. The regularisation penalty
 * λ₁Σ|w| + ½λ₂Σw² applies to weights only (not biases), as in Playground.
 */
export function applyUpdate(net: Net, g: Grads, opt: OptState, reg: Regularization = {}) {
  const l1 = reg.l1 ?? 0;
  const l2 = reg.l2 ?? 0;
  opt.t++;
  if (opt.kind !== "sgd") {
    opt.m ??= zeroGrads(net);
    if (opt.kind === "adam") opt.v ??= zeroGrads(net);
  }
  const b1 = opt.kind === "adam" ? (opt.beta1 ?? 0.9) : (opt.beta ?? 0.9);
  const b2 = opt.beta2 ?? 0.999;
  const eps = opt.eps ?? 1e-8;
  const c1 = 1 - b1 ** opt.t;
  const c2 = 1 - b2 ** opt.t;
  const step = (p: Float32Array, gp: Float32Array, m: Float32Array | undefined, v: Float32Array | undefined, isW: boolean) => {
    for (let i = 0; i < p.length; i++) {
      let gi = gp[i];
      if (isW) gi += l2 * p[i];
      if (opt.kind === "sgd") p[i] -= opt.lr * gi;
      else if (opt.kind === "momentum") {
        m![i] = b1 * m![i] + gi;
        p[i] -= opt.lr * m![i];
      } else {
        m![i] = b1 * m![i] + (1 - b1) * gi;
        v![i] = b2 * v![i] + (1 - b2) * gi * gi;
        p[i] -= (opt.lr * (m![i] / c1)) / (Math.sqrt(v![i] / c2) + eps);
      }
      // L1 as a proximal "soft-threshold" step: shrink |w| by lr·λ₁ and stop at exactly zero, so
      // useless weights become 0 instead of jittering around it (Playground also clamps at zero)
      if (isW && l1) {
        const a = Math.abs(p[i]) - opt.lr * l1;
        p[i] = a > 0 ? Math.sign(p[i]) * a : 0;
      }
    }
  };
  for (let l = 0; l < net.W.length; l++) {
    step(net.W[l], g.W[l], opt.m?.W[l], opt.v?.W[l], true);
    step(net.b[l], g.b[l], opt.m?.b[l], opt.v?.b[l], false);
  }
}

export type TrainOptions = Regularization & { loss: LossName; dropout?: number; rng?: Rng };

/** One mini-batch step: forward, backprop, average, update. Returns the mean data loss of the batch. */
export function trainBatch(net: Net, X: ArrayLike<number>[], Y: Target[], opt: OptState, o: TrainOptions): number {
  const g = zeroGrads(net);
  let total = 0;
  for (let k = 0; k < X.length; k++) {
    const c = forward(net, X[k], o.dropout ?? 0, o.rng);
    total += backward(net, c, Y[k], o.loss, g);
  }
  const s = 1 / Math.max(1, X.length);
  for (const arr of [...g.W, ...g.b]) for (let i = 0; i < arr.length; i++) arr[i] *= s;
  applyUpdate(net, g, opt, o);
  return total * s;
}

/** One epoch of shuffled mini-batches. Returns mean training loss. */
export function trainEpoch(net: Net, X: ArrayLike<number>[], Y: Target[], opt: OptState, o: TrainOptions & { batch?: number; rng: Rng }): number {
  const idx = shuffled(X.map((_, i) => i), o.rng);
  const bs = Math.max(1, o.batch ?? 10);
  let s = 0;
  for (let i = 0; i < idx.length; i += bs) {
    const ids = idx.slice(i, i + bs);
    s += trainBatch(net, ids.map((j) => X[j]), ids.map((j) => Y[j]), opt, o) * ids.length;
  }
  return s / Math.max(1, X.length);
}

/** Mean loss over a dataset (no dropout, no regularisation term). */
export function meanLoss(net: Net, X: ArrayLike<number>[], Y: Target[], loss: LossName): number {
  if (!X.length) return 0;
  let s = 0;
  const L = net.W.length;
  for (let k = 0; k < X.length; k++) {
    const c = forward(net, X[k]);
    s += lossOf(loss, c.z[L], c.a[L], Y[k]);
  }
  return s / X.length;
}

/** Predicted class: argmax for several outputs, threshold 0.5 for one sigmoid output (0 for tanh). */
export function classify(net: Net, x: ArrayLike<number>): number {
  const out = predict(net, x);
  if (out.length > 1) return out.indexOf(Math.max(...out));
  return out[0] > (net.acts.at(-1) === "tanh" || net.acts.at(-1) === "linear" ? 0 : 0.5) ? 1 : 0;
}

export function accuracy(net: Net, X: ArrayLike<number>[], Y: number[]): number {
  if (!X.length) return 0;
  let ok = 0;
  for (let k = 0; k < X.length; k++) if (classify(net, X[k]) === Y[k]) ok++;
  return ok / X.length;
}

// ---------------------------------------------------------------- gradient check

/**
 * Compares backprop with central finite differences on every parameter for one example.
 * Returns the largest relative error |g − ĝ| / max(1e-3, |g| + |ĝ|). Activations are float32 (≈ 7 digits),
 * so the step is a fairly large h = 1e-2 (truncation error O(h²) ≈ 1e-4) and the 1e-3 floor stops
 * near-zero gradients (dead ReLUs, the 0.01 leaky slope) from turning float32 round-off into "errors".
 * A correct backprop gives ≲ 1e-2; a wrong one gives ≈ 1.
 */
export function gradCheck(net: Net, x: ArrayLike<number>, y: Target, loss: LossName, h = 1e-2): number {
  const g = zeroGrads(net);
  backward(net, forward(net, x), y, loss, g);
  const L = net.W.length;
  const f = () => {
    const c = forward(net, x);
    return lossOf(loss, c.z[L], c.a[L], y);
  };
  let worst = 0;
  const check = (p: Float32Array, gp: Float32Array) => {
    for (let i = 0; i < p.length; i++) {
      const old = p[i];
      p[i] = old + h;
      const up = f();
      p[i] = old - h;
      const dn = f();
      p[i] = old;
      const num = (up - dn) / (2 * h);
      worst = Math.max(worst, Math.abs(num - gp[i]) / Math.max(1e-3, Math.abs(num) + Math.abs(gp[i])));
    }
  };
  for (let l = 0; l < L; l++) {
    check(net.W[l], g.W[l]);
    check(net.b[l], g.b[l]);
  }
  return worst;
}

// ---------------------------------------------------------------- datasets

/** A labelled 2D point. Coordinates live in [−1, 1]²; label is a class index (or a real value for regression). */
export type Pt = { x: number; y: number; label: number };
export type DatasetName = "circle" | "rings" | "xor" | "spiral" | "moons" | "gauss" | "blobs" | "linear";
export type RegressionName = "plane" | "wave" | "bowl" | "ridge";

const clamp1 = (v: number) => Math.max(-1, Math.min(1, v));

/**
 * Classification datasets in [−1, 1]². `noise` in [0, 1] (fraction of the domain); `classes` only for "blobs" (2–5).
 * circle: inside vs outside ring; rings: three concentric rings alternating; xor: quadrant signs; spiral: two arms;
 * moons: two interlocking half-moons; gauss: two Gaussian clusters; blobs: k clusters; linear: a slanted split.
 */
export function makeDataset(name: DatasetName, n = 200, noise = 0.1, seed = 1, classes = 3): Pt[] {
  const rng = makeRng(seed);
  const pts: Pt[] = [];
  const jit = () => randn(rng) * noise * 0.5;
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    let x = 0;
    let y = 0;
    let label = c;
    switch (name) {
      case "circle": {
        const r = c === 0 ? rng() * 0.45 : 0.65 + rng() * 0.3;
        const a = rng() * 2 * Math.PI;
        x = r * Math.cos(a) + jit();
        y = r * Math.sin(a) + jit();
        break;
      }
      case "rings": {
        const ring = i % 3;
        const r = [0.15, 0.5, 0.85][ring] + (rng() - 0.5) * 0.18;
        const a = rng() * 2 * Math.PI;
        x = r * Math.cos(a) + jit();
        y = r * Math.sin(a) + jit();
        label = ring % 2;
        break;
      }
      case "xor": {
        x = (rng() * 2 - 1) * 0.95;
        y = (rng() * 2 - 1) * 0.95;
        const pad = 0.05; // keep a small gap off the axes, like Playground
        x += x > 0 ? pad : -pad;
        y += y > 0 ? pad : -pad;
        label = x * y >= 0 ? 0 : 1;
        x = clamp1(x + jit());
        y = clamp1(y + jit());
        break;
      }
      case "spiral": {
        const t = (Math.floor(i / 2) / (n / 2)) * 1.75 * 2 * Math.PI;
        const r = (Math.floor(i / 2) / (n / 2)) * 0.9 + 0.05;
        const a = t + c * Math.PI;
        x = r * Math.cos(a) + jit();
        y = r * Math.sin(a) + jit();
        break;
      }
      case "moons": {
        const a = rng() * Math.PI;
        x = c === 0 ? Math.cos(a) * 0.6 - 0.3 : 0.3 - Math.cos(a) * 0.6;
        y = c === 0 ? Math.sin(a) * 0.6 - 0.15 : 0.15 - Math.sin(a) * 0.6;
        x += jit();
        y += jit();
        break;
      }
      case "gauss": {
        const m = c === 0 ? 0.45 : -0.45;
        x = m + randn(rng) * (0.15 + noise * 0.3);
        y = m + randn(rng) * (0.15 + noise * 0.3);
        break;
      }
      case "blobs": {
        const k = Math.max(2, Math.min(5, classes));
        label = i % k;
        const a = (label / k) * 2 * Math.PI + 0.4;
        x = 0.55 * Math.cos(a) + randn(rng) * (0.12 + noise * 0.3);
        y = 0.55 * Math.sin(a) + randn(rng) * (0.12 + noise * 0.3);
        break;
      }
      case "linear": {
        x = rng() * 2 - 1;
        y = rng() * 2 - 1;
        label = y > 0.4 * x + 0.1 ? 1 : 0;
        x += jit();
        y += jit();
        break;
      }
    }
    pts.push({ x: clamp1(x), y: clamp1(y), label });
  }
  return pts;
}

/** Real-valued target surfaces f(x, y) for regression on [−1, 1]² (values roughly in [−1, 1]). */
export const REGRESSION: Record<RegressionName, (x: number, y: number) => number> = {
  plane: (x, y) => 0.6 * x + 0.3 * y,
  wave: (x, y) => Math.sin(Math.PI * x) * 0.8 + 0.1 * y,
  bowl: (x, y) => x * x + y * y - 0.7,
  ridge: (x, y) => Math.exp(-((x - y) ** 2) * 4) * 1.6 - 0.8,
};

/** Regression samples: label = f(x, y) + Gaussian noise. */
export function makeRegression(name: RegressionName, n = 200, noise = 0.05, seed = 1): Pt[] {
  const rng = makeRng(seed);
  return Array.from({ length: n }, () => {
    const x = rng() * 2 - 1;
    const y = rng() * 2 - 1;
    return { x, y, label: REGRESSION[name](x, y) + randn(rng) * noise };
  });
}

/** 1D regression curve samples (x ∈ [−1, 1], y = curve(x) + noise), returned as Pt with y = value, label = 0. */
export function makeCurve(kind: "sine" | "cubic" | "step" | "abs", n = 30, noise = 0.1, seed = 1): Pt[] {
  const rng = makeRng(seed);
  const f = { sine: (x: number) => Math.sin(3 * x) * 0.7, cubic: (x: number) => x ** 3 - 0.5 * x, step: (x: number) => (x > 0 ? 0.6 : -0.6), abs: (x: number) => Math.abs(x) * 1.2 - 0.6 }[kind];
  return Array.from({ length: n }, (_, i) => {
    const x = -1 + (2 * (i + rng() * 0.8)) / n;
    return { x, y: f(x) + randn(rng) * noise, label: 0 };
  });
}

/** Deterministic train/test split: every k-th point (by shuffled order) goes to test. */
export function splitData<T>(pts: T[], testFrac = 0.3, seed = 1): { train: T[]; test: T[] } {
  const s = shuffled(pts, makeRng(seed));
  const nt = Math.round(s.length * testFrac);
  return { test: s.slice(0, nt), train: s.slice(nt) };
}

// ---------------------------------------------------------------- features & grids

/** Playground input features of a point. */
export type Feature = "x" | "y" | "x2" | "y2" | "xy" | "sinx" | "siny";
export const FEATURES: Record<Feature, { label: string; f: (x: number, y: number) => number }> = {
  x: { label: "x₁", f: (x) => x },
  y: { label: "x₂", f: (_, y) => y },
  x2: { label: "x₁²", f: (x) => x * x },
  y2: { label: "x₂²", f: (_, y) => y * y },
  xy: { label: "x₁x₂", f: (x, y) => x * y },
  sinx: { label: "sin x₁", f: (x) => Math.sin(Math.PI * x) },
  siny: { label: "sin x₂", f: (_, y) => Math.sin(Math.PI * y) },
};

export const featurize = (x: number, y: number, fs: readonly Feature[]) => fs.map((k) => FEATURES[k].f(x, y));

/** Cell centre of grid cell (i, j) in an n×n grid over [−1, 1]²; row j = 0 is the TOP (y = +1). */
export const gridPoint = (i: number, j: number, n: number): [number, number] => [-1 + (2 * (i + 0.5)) / n, 1 - (2 * (j + 0.5)) / n];

/**
 * Evaluates the network over an n×n grid. Returns one Float32Array per requested quantity:
 * `out` = output 0 for one output (probability of class 1), or for several outputs the winning
 * class + its probability packed as class + p (so floor = class, fraction ≈ confidence).
 * With `neurons` = true also returns every hidden/output neuron's activation map (row-major, top row first).
 */
export function gridEval(net: Net, n: number, fs: readonly Feature[], neurons = false): { out: Float32Array; maps: Float32Array[] } {
  const out = new Float32Array(n * n);
  const L = net.W.length;
  const units = neurons ? net.sizes.slice(1).reduce((s, v) => s + v, 0) + net.sizes[0] : 0;
  const maps = Array.from({ length: units }, () => new Float32Array(n * n));
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const [x, y] = gridPoint(i, j, n);
      const c = forward(net, featurize(x, y, fs));
      const o = c.a[L];
      const k = j * n + i;
      if (o.length === 1) out[k] = o[0];
      else {
        const p = softmax(c.z[L]);
        let best = 0;
        for (let q = 1; q < p.length; q++) if (p[q] > p[best]) best = q;
        out[k] = best + Math.min(0.999, p[best]);
      }
      if (neurons) {
        let u = 0;
        for (let l = 0; l <= L; l++) for (let q = 0; q < c.a[l].length; q++) maps[u++][k] = c.a[l][q];
      }
    }
  return { out, maps };
}

// ---------------------------------------------------------------- k-nearest neighbours

/** k-NN vote at (x, y): fraction of the k nearest points in each class (ties broken by distance order). */
export function knnVotes(pts: readonly Pt[], x: number, y: number, k: number, classes = 2): number[] {
  const d = pts.map((p, i) => [(p.x - x) ** 2 + (p.y - y) ** 2, i] as const).sort((a, b) => a[0] - b[0]);
  const v = new Array(classes).fill(0);
  const kk = Math.min(k, d.length);
  for (let q = 0; q < kk; q++) v[pts[d[q][1]].label] += 1 / kk;
  return v;
}

/** k-NN prediction grid in the gridEval packing (binary: P(class 1); multi-class: class + share). */
export function knnGrid(pts: readonly Pt[], n: number, k: number, classes = 2): Float32Array {
  const out = new Float32Array(n * n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const [x, y] = gridPoint(i, j, n);
      const v = knnVotes(pts, x, y, k, classes);
      if (classes === 2) out[j * n + i] = v[1];
      else {
        let b = 0;
        for (let c = 1; c < classes; c++) if (v[c] > v[b]) b = c;
        out[j * n + i] = b + Math.min(0.999, v[b]);
      }
    }
  return out;
}
