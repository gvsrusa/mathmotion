// lib/ml/adversarial.ts — pure maths for the L15 adversarial and attribution lessons: GANs trained live on 2D
// data (gan, gan-failure), the JS-vs-Wasserstein example, and attribution methods (gradients, integrated
// gradients, exact and sampled Shapley values) on a tiny hand-set network (interpretability-saliency).
//
// The GAN view follows the idea of GAN Lab (Kahng, Thorat, Chau, Viégas & Wattenberg 2018, Poloclub / Google
// PAIR, Apache-2.0, https://github.com/poloclub/ganlab): a generator and a discriminator MLP trained live on 2D
// points, the discriminator drawn as a heatmap and the generator's gradients drawn as arrows. Everything here is
// written from scratch on top of lib/ml/nn.ts (no TF.js). No React; all randomness is seeded.
import { ACTIVATIONS, applyUpdate, createNet, forward, makeOptimizer, makeRng, randn, zeroGrads, type ActName, type Cache, type Grads, type Net, type OptState, type Rng } from "./nn";

// ============================================================================================
// Backprop from an arbitrary output gradient (nn.ts `backward` stops before the input)
// ============================================================================================

/**
 * Backpropagates δ = ∂L/∂z_out (gradient with respect to the OUTPUT PRE-ACTIVATION) through `net` for the forward
 * cache `c`. Adds parameter gradients into `g` when given and returns ∂L/∂x, the gradient with respect to the input.
 * This is what lets the generator learn through the discriminator, and what saliency maps are made of.
 */
export function backpropFrom(net: Net, c: Cache, deltaOut: ArrayLike<number>, g?: Grads): Float32Array {
  const L = net.W.length;
  let delta = Float32Array.from(deltaOut);
  for (let l = L - 1; l >= 0; l--) {
    const nin = net.sizes[l];
    const nout = net.sizes[l + 1];
    const w = net.W[l];
    if (g) {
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
    }
    const next = new Float32Array(nin);
    for (let o = 0; o < nout; o++) {
      const d = delta[o];
      if (d === 0) continue;
      const row = o * nin;
      for (let i = 0; i < nin; i++) next[i] += w[row + i] * d;
    }
    if (l === 0) return next;
    const df = ACTIVATIONS[net.acts[l - 1]].df;
    const zl = c.z[l];
    const m = c.mask[l];
    for (let i = 0; i < nin; i++) next[i] *= df(zl[i]) * (m ? m[i] : 1);
    delta = next;
  }
  return new Float32Array(net.sizes[0]);
}

/** Gradient of output unit `k` (its activation) with respect to the input x. */
export function inputGradient(net: Net, x: ArrayLike<number>, k = 0): Float32Array {
  const c = forward(net, x);
  const L = net.W.length;
  const d = new Float32Array(net.sizes[L]);
  d[k] = ACTIVATIONS[net.acts[L - 1]].df(c.z[L][k]);
  return backpropFrom(net, c, d);
}

// ============================================================================================
// 2D "real data" for the GAN
// ============================================================================================

export type RealKind = "ring" | "blobs" | "sine" | "eight" | "line" | "custom";
export const REAL_KINDS: RealKind[] = ["ring", "blobs", "sine", "eight", "line"];
export type V2 = [number, number];

/** The eight mode centres of the "eight" mixture (radius 0.65). */
export const EIGHT_MODES: V2[] = Array.from({ length: 8 }, (_, k) => [0.65 * Math.cos((k * Math.PI) / 4), 0.65 * Math.sin((k * Math.PI) / 4)]);
export const EIGHT_SD = 0.045;

/**
 * One sample of the real distribution. ring: radius 0.6 ± 0.03; blobs: two Gaussians (sd 0.09); sine: a wavy band;
 * eight: 8 Gaussians on a circle (the classic mode-collapse test, Metz et al. 2017); line: a slanted segment;
 * custom: one of `points` plus a small Gaussian jitter (sd 0.035).
 */
export function sampleReal(kind: RealKind, rng: Rng, points?: readonly V2[]): V2 {
  switch (kind) {
    case "ring": {
      const a = rng() * 2 * Math.PI;
      const r = 0.6 + randn(rng) * 0.03;
      return [r * Math.cos(a), r * Math.sin(a)];
    }
    case "blobs": {
      const c = rng() < 0.5 ? [-0.45, -0.35] : [0.45, 0.4];
      return [c[0] + randn(rng) * 0.09, c[1] + randn(rng) * 0.09];
    }
    case "sine": {
      const x = rng() * 1.6 - 0.8;
      return [x, 0.4 * Math.sin(3.2 * x) + randn(rng) * 0.035];
    }
    case "eight": {
      const m = EIGHT_MODES[Math.floor(rng() * 8)];
      return [m[0] + randn(rng) * EIGHT_SD, m[1] + randn(rng) * EIGHT_SD];
    }
    case "line": {
      const t = rng() * 2 - 1;
      return [0.7 * t + randn(rng) * 0.02, 0.35 * t + 0.2 + randn(rng) * 0.02];
    }
    case "custom": {
      if (!points || !points.length) return sampleReal("ring", rng);
      const p = points[Math.floor(rng() * points.length)];
      return [p[0] + randn(rng) * 0.035, p[1] + randn(rng) * 0.035];
    }
  }
}

// ============================================================================================
// The GAN engine
// ============================================================================================

/**
 * minimax: G minimises log(1 − D(G(z))) (saturates); nonsaturating: G minimises −log D(G(z)); wgan: Wasserstein
 * critic with weight clipping (Arjovsky et al. 2017); wgan-gp: Wasserstein critic with a gradient penalty
 * (Gulrajani et al. 2017).
 */
export type GanLoss = "minimax" | "nonsaturating" | "wgan" | "wgan-gp";
export const isWasserstein = (l: GanLoss) => l === "wgan" || l === "wgan-gp";

export type GanConfig = {
  real: RealKind;
  /** points for real = "custom" */
  points?: V2[];
  loss: GanLoss;
  hiddenG: number[];
  hiddenD: number[];
  activation: ActName;
  lrG: number;
  lrD: number;
  /** discriminator (critic) steps per round */
  dSteps: number;
  /** generator steps per round */
  gSteps: number;
  batch: number;
  /** WGAN weight-clipping bound c (critic weights clipped to [−c, c]) */
  clip: number;
  /** WGAN-GP penalty weight λ */
  gp: number;
  seed: number;
  /** rounds trained per animation tick */
  speed: number;
  maxRounds: number;
};

export const GAN_DEFAULT: GanConfig = {
  real: "ring",
  loss: "nonsaturating",
  hiddenG: [16, 16],
  hiddenD: [16, 16],
  activation: "tanh",
  lrG: 0.01,
  lrD: 0.01,
  dSteps: 1,
  gSteps: 1,
  batch: 64,
  clip: 0.1,
  gp: 1,
  seed: 1,
  speed: 4,
  maxRounds: 6000,
};

export type GanHistory = { round: number; d: number; g: number; mmd: number; dReal: number; dFake: number; modes: number; /** eight only: fakes near each mode */ counts?: number[]; /** mean length of the generator's push −∂L_G/∂x over the fixed fakes */ push: number };

export type GanSnap = {
  round: number;
  /** n×n discriminator map, row-major, top row first: D(x) ∈ [0, 1], or the critic min–max normalised to [0, 1] */
  grid: Float32Array;
  n: number;
  /** fixed noise pushed through G: x0, y0, x1, y1, … */
  fake: Float32Array;
  /** per fake sample, the direction the generator wants to move it (−∂L_G/∂x), same layout */
  arrows: Float32Array;
  /** images of a z-grid: `meshLines` lines of `meshPts` points each (x, y, …) */
  mesh: Float32Array;
  meshLines: number;
  meshPts: number;
  /** fixed real samples (x, y, …) */
  real: Float32Array;
  history: GanHistory[];
  dLoss: number;
  gLoss: number;
  /** mean D on the fixed real / fake samples (critic values for WGAN) */
  dReal: number;
  dFake: number;
  /** squared MMD (Gaussian kernel, σ = 0.1) between fixed fakes and fixed reals */
  mmd: number;
  /** mean generator push |−∂L_G/∂x| */
  push: number;
  /** for real = "eight": number of modes with ≥ 4 % of the fakes within 3 sd; else 0 */
  modes: number;
  /** fraction of fakes within 3 sd of a mode (eight only) */
  quality: number;
  diverged: boolean;
};

export type GanMsg =
  | { cmd: "init"; config: Partial<GanConfig> }
  | { cmd: "config"; config: Partial<GanConfig> }
  | { cmd: "step"; rounds: number }
  | { cmd: "reset"; seed?: number };

const SIG = (x: number) => 1 / (1 + Math.exp(-x));
const EPS = 1e-7;

/** Gaussian-kernel squared MMD (biased V-statistic) between two flat 2D point sets. */
export function mmd2(a: ArrayLike<number>, b: ArrayLike<number>, sigma = 0.1): number {
  const k = (p: ArrayLike<number>, i: number, q: ArrayLike<number>, j: number) => Math.exp(-((p[i] - q[j]) ** 2 + (p[i + 1] - q[j + 1]) ** 2) / (2 * sigma * sigma));
  const mean = (p: ArrayLike<number>, q: ArrayLike<number>) => {
    let s = 0;
    for (let i = 0; i < p.length; i += 2) for (let j = 0; j < q.length; j += 2) s += k(p, i, q, j);
    return s / ((p.length / 2) * (q.length / 2));
  };
  return Math.max(0, mean(a, a) + mean(b, b) - 2 * mean(a, b));
}

/** Mode coverage for the "eight" mixture: modes holding ≥ `minShare` of the samples within 3 sd, and the share near any mode. */
export function modeCoverage(fake: ArrayLike<number>, minShare = 0.04): { modes: number; quality: number; counts: number[] } {
  const counts = new Array(8).fill(0);
  const n = fake.length / 2;
  let near = 0;
  for (let i = 0; i < fake.length; i += 2) {
    for (let k = 0; k < 8; k++) {
      if (Math.hypot(fake[i] - EIGHT_MODES[k][0], fake[i + 1] - EIGHT_MODES[k][1]) < 3 * EIGHT_SD) {
        counts[k]++;
        near++;
        break;
      }
    }
  }
  return { modes: counts.filter((c) => c >= minShare * n).length, quality: near / Math.max(1, n), counts };
}

/**
 * A GAN on 2D points. Generator G: z ∈ [−1, 1]² (uniform) → R², linear output. Discriminator D: R² → (0, 1)
 * (sigmoid), or for "wgan" a critic R² → R (linear) whose weights are clipped to [−c, c] after every step.
 * One round = `dSteps` discriminator updates then `gSteps` generator updates, each on a fresh batch. Adam
 * (β₁ = 0.5, the usual GAN setting; β₁ = 0 for WGAN, close to the RMSProp of the WGAN paper).
 */
export class GanEngine {
  cfg: GanConfig;
  G!: Net;
  D!: Net;
  optG!: OptState;
  optD!: OptState;
  rng!: Rng;
  round = 0;
  history: GanHistory[] = [];
  dLoss = 0;
  gLoss = 0;
  diverged = false;
  zFixed: Float32Array = new Float32Array(0);
  realFixed: Float32Array = new Float32Array(0);
  static readonly NF = 240;
  static readonly GRID = 40;
  static readonly MESH = 9;
  static readonly MESH_PTS = 17;

  constructor(cfg: Partial<GanConfig> = {}) {
    this.cfg = { ...GAN_DEFAULT, ...cfg };
    this.reset();
  }

  reset(seed = this.cfg.seed) {
    const c = this.cfg;
    c.seed = seed;
    this.G = createNet({ inputs: 2, hidden: c.hiddenG, outputs: 2, activation: c.activation, output: "linear", seed: seed * 7 + 1 });
    this.D = createNet({ inputs: 2, hidden: c.hiddenD, outputs: 1, activation: c.activation, output: isWasserstein(c.loss) ? "linear" : "sigmoid", seed: seed * 7 + 2 });
    // shrink the generator's last layer so the first fakes start as a small blob near the centre
    const last = this.G.W.length - 1;
    for (let i = 0; i < this.G.W[last].length; i++) this.G.W[last][i] *= 0.35;
    if (c.loss === "wgan") this.clipD();
    this.optG = this.makeOpt(c.lrG);
    this.optD = this.makeOpt(c.lrD);
    this.rng = makeRng(seed * 101 + 5);
    this.round = 0;
    this.history = [];
    this.diverged = false;
    this.dLoss = 0;
    this.gLoss = 0;
    const zr = makeRng(seed * 13 + 3);
    this.zFixed = new Float32Array(GanEngine.NF * 2).map(() => zr() * 2 - 1);
    this.resample();
  }

  private makeOpt(lr: number) {
    return makeOptimizer({ kind: "adam", lr, beta1: isWasserstein(this.cfg.loss) ? 0 : 0.5, beta2: 0.99 });
  }

  /** Re-draw the fixed real samples shown on screen (after the data changes). */
  resample() {
    const rr = makeRng(this.cfg.seed * 17 + 9);
    const r = new Float32Array(GanEngine.NF * 2);
    for (let i = 0; i < GanEngine.NF; i++) {
      const p = sampleReal(this.cfg.real, rr, this.cfg.points);
      r[2 * i] = p[0];
      r[2 * i + 1] = p[1];
    }
    this.realFixed = r;
  }

  /** Apply a config change: structural changes (sizes, activation, loss, seed) rebuild both nets. */
  configure(p: Partial<GanConfig>) {
    const old = this.cfg;
    this.cfg = { ...old, ...p };
    const rebuild = ["hiddenG", "hiddenD", "activation", "loss", "seed"].some((k) => JSON.stringify(old[k as keyof GanConfig]) !== JSON.stringify(this.cfg[k as keyof GanConfig]));
    if (rebuild) return this.reset(this.cfg.seed);
    if (old.lrG !== this.cfg.lrG) this.optG.lr = this.cfg.lrG;
    if (old.lrD !== this.cfg.lrD) this.optD.lr = this.cfg.lrD;
    if (old.real !== this.cfg.real || JSON.stringify(old.points) !== JSON.stringify(this.cfg.points)) this.resample();
  }

  private z(): V2 {
    return [this.rng() * 2 - 1, this.rng() * 2 - 1];
  }

  private clipD() {
    const c = this.cfg.clip;
    for (const arr of [...this.D.W, ...this.D.b]) for (let i = 0; i < arr.length; i++) arr[i] = Math.max(-c, Math.min(c, arr[i]));
  }

  /** One discriminator (critic) update. Returns its loss. */
  stepD(): number {
    const { batch, loss, real, points } = this.cfg;
    const g = zeroGrads(this.D);
    const L = this.D.W.length;
    let total = 0;
    const s = 1 / batch;
    for (let k = 0; k < batch; k++) {
      // real sample: BCE with label 1 (δ = D − 1), or critic −f (δ = −1)
      const cr = forward(this.D, sampleReal(real, this.rng, points));
      const dr = cr.a[L][0];
      // fake sample: BCE with label 0 (δ = D), or critic +f (δ = +1)
      const cf = forward(this.D, predictG(this.G, this.z()));
      const df = cf.a[L][0];
      if (isWasserstein(loss)) {
        total += df - dr;
        backpropFrom(this.D, cr, [-s], g);
        backpropFrom(this.D, cf, [s], g);
        if (loss === "wgan-gp") {
          const e = this.rng();
          const xr = cr.a[0];
          const xf = cf.a[0];
          total += this.cfg.gp * gradientPenalty(this.D, [e * xr[0] + (1 - e) * xf[0], e * xr[1] + (1 - e) * xf[1]], this.cfg.gp * s, g);
        }
      } else {
        total += -Math.log(Math.max(EPS, dr)) - Math.log(Math.max(EPS, 1 - df));
        backpropFrom(this.D, cr, [(dr - 1) * s], g);
        backpropFrom(this.D, cf, [df * s], g);
      }
    }
    applyUpdate(this.D, g, this.optD);
    if (loss === "wgan") this.clipD();
    return total * s;
  }

  /** ∂L_G/∂z_D for one fake with discriminator pre-activation zD (already divided by nothing). */
  private gDelta(zD: number): number {
    const loss = this.cfg.loss;
    if (isWasserstein(loss)) return -1; // L_G = −f(G(z))
    const d = SIG(zD);
    return loss === "minimax" ? -d : d - 1; // log(1 − D) → −D ; −log D → D − 1
  }

  private gLossOf(zD: number): number {
    const loss = this.cfg.loss;
    if (isWasserstein(loss)) return -zD;
    const d = SIG(zD);
    return loss === "minimax" ? Math.log(Math.max(EPS, 1 - d)) : -Math.log(Math.max(EPS, d));
  }

  /** One generator update through the (frozen) discriminator. Returns its loss. */
  stepG(): number {
    const { batch } = this.cfg;
    const g = zeroGrads(this.G);
    const LD = this.D.W.length;
    const s = 1 / batch;
    let total = 0;
    for (let k = 0; k < batch; k++) {
      const cg = forward(this.G, this.z());
      const LG = this.G.W.length;
      const x = cg.a[LG];
      const cd = forward(this.D, x);
      const zD = cd.z[LD][0];
      total += this.gLossOf(zD);
      const dx = backpropFrom(this.D, cd, [this.gDelta(zD) * s]);
      backpropFrom(this.G, cg, dx, g); // G's output is linear, so ∂L/∂z_out = ∂L/∂x
    }
    applyUpdate(this.G, g, this.optG);
    return total * s;
  }

  /** Train `rounds` rounds. */
  train(rounds = 1) {
    for (let r = 0; r < rounds && !this.diverged; r++) {
      for (let k = 0; k < this.cfg.dSteps; k++) this.dLoss = this.stepD();
      for (let k = 0; k < this.cfg.gSteps; k++) this.gLoss = this.stepG();
      this.round++;
      if (!Number.isFinite(this.dLoss) || !Number.isFinite(this.gLoss)) this.diverged = true;
      if (this.round % 10 === 0 || this.round === 1) this.record();
    }
  }

  /** Fixed fakes G(z_fixed), flat. */
  fakes(): Float32Array {
    const f = new Float32Array(this.zFixed.length);
    for (let i = 0; i < this.zFixed.length; i += 2) {
      const p = predictG(this.G, [this.zFixed[i], this.zFixed[i + 1]]);
      f[i] = p[0];
      f[i + 1] = p[1];
    }
    return f;
  }

  private meanD(pts: Float32Array): number {
    let s = 0;
    const L = this.D.W.length;
    for (let i = 0; i < pts.length; i += 2) s += forward(this.D, [pts[i], pts[i + 1]]).a[L][0];
    return s / (pts.length / 2);
  }

  /** −∂L_G/∂x for each fixed fake (flat) */
  pushes(fake: Float32Array): Float32Array {
    const L = this.D.W.length;
    const arrows = new Float32Array(fake.length);
    for (let i = 0; i < fake.length; i += 2) {
      const cd = forward(this.D, [fake[i], fake[i + 1]]);
      const dx = backpropFrom(this.D, cd, [this.gDelta(cd.z[L][0])]);
      arrows[i] = -dx[0];
      arrows[i + 1] = -dx[1];
    }
    return arrows;
  }

  private record(fake = this.fakes(), arrows = this.pushes(fake)) {
    const cov = this.cfg.real === "eight" ? modeCoverage(fake) : null;
    let push = 0;
    for (let i = 0; i < arrows.length; i += 2) push += Math.hypot(arrows[i], arrows[i + 1]);
    push /= arrows.length / 2;
    const h: GanHistory = { round: this.round, d: this.dLoss, g: this.gLoss, mmd: mmd2(fake, this.realFixed), dReal: this.meanD(this.realFixed), dFake: this.meanD(fake), modes: cov?.modes ?? 0, counts: cov?.counts, push };
    this.history.push(h);
    if (this.history.length > 300) this.history = this.history.slice(-300);
    return h;
  }

  snapshot(): GanSnap {
    const n = GanEngine.GRID;
    const grid = new Float32Array(n * n);
    const L = this.D.W.length;
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) grid[j * n + i] = forward(this.D, [-1 + (2 * (i + 0.5)) / n, 1 - (2 * (j + 0.5)) / n]).a[L][0];
    if (isWasserstein(this.cfg.loss)) {
      let lo = Infinity;
      let hi = -Infinity;
      for (const v of grid) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
      const span = hi - lo || 1;
      for (let k = 0; k < grid.length; k++) grid[k] = (grid[k] - lo) / span;
    }
    const fake = this.fakes();
    const arrows = this.pushes(fake);
    const M = GanEngine.MESH;
    const P = GanEngine.MESH_PTS;
    const mesh = new Float32Array(2 * M * P * 2);
    let q = 0;
    for (let dir = 0; dir < 2; dir++)
      for (let a = 0; a < M; a++)
        for (let b = 0; b < P; b++) {
          const u = -1 + (2 * a) / (M - 1);
          const v = -1 + (2 * b) / (P - 1);
          const p = predictG(this.G, dir ? [u, v] : [v, u]);
          mesh[q++] = p[0];
          mesh[q++] = p[1];
        }
    const last = this.history.at(-1);
    const fresh = !last || last.round !== this.round ? this.record(fake, arrows) : last;
    const cov = this.cfg.real === "eight" ? modeCoverage(fake) : { modes: 0, quality: 0 };
    return {
      round: this.round,
      grid,
      n,
      fake,
      arrows,
      mesh,
      meshLines: 2 * M,
      meshPts: P,
      real: this.realFixed.slice(),
      history: this.history.slice(),
      dLoss: this.dLoss,
      gLoss: this.gLoss,
      dReal: fresh.dReal,
      dFake: fresh.dFake,
      mmd: fresh.mmd,
      push: fresh.push,
      modes: cov.modes,
      quality: cov.quality,
      diverged: this.diverged,
    };
  }

  handle(m: GanMsg): GanSnap {
    if (m.cmd === "init") {
      this.cfg = { ...GAN_DEFAULT, ...m.config };
      this.reset(this.cfg.seed);
    } else if (m.cmd === "config") this.configure(m.config);
    else if (m.cmd === "step") this.train(m.rounds);
    else if (m.cmd === "reset") this.reset(m.seed ?? this.cfg.seed);
    return this.snapshot();
  }
}

/**
 * WGAN-GP penalty λ(‖∇ₓf(x̂)‖ − 1)² at one point, with its parameter gradient (scaled by `scale`, which carries λ and
 * the 1/batch) added into g. Returns the unscaled penalty (‖∇f‖ − 1)². For piecewise-linear activations (relu,
 * leaky) the activation pattern is locally constant, so ∇ₓf = W₀ᵀD₁W₁ᵀD₂…w is linear in each weight matrix and
 * the "double backprop" reduces to backprop through the masked linear "tangent network" fed with u = ∂P/∂(∇ₓf).
 * (For smooth activations this drops the second-derivative term, so use relu/leaky critics with "wgan-gp".)
 */
export function gradientPenalty(D: Net, xh: ArrayLike<number>, scale: number, g: Grads): number {
  const c = forward(D, xh);
  const L = D.W.length;
  const gx = backpropFrom(D, c, [ACTIVATIONS[D.acts[L - 1]].df(c.z[L][0])]);
  let norm = 0;
  for (const v of gx) norm += v * v;
  norm = Math.sqrt(norm) || 1e-12;
  const pen = (norm - 1) ** 2;
  // u = ∂[(‖g‖ − 1)²]/∂g · scale
  const u = Array.from(gx, (v) => (2 * (norm - 1) * v * scale) / norm);
  // tangent forward: t₀ = u, t_{l+1} = f'(z_{l+1}) ⊙ (W_l t_l) (no biases); the output is uᵀ∇ₓf
  const t: Float32Array[] = [Float32Array.from(u)];
  const dfs: Float32Array[] = [];
  for (let l = 0; l < L; l++) {
    const nin = D.sizes[l];
    const nout = D.sizes[l + 1];
    const w = D.W[l];
    const df = ACTIVATIONS[D.acts[l]].df;
    const tl = new Float32Array(nout);
    const dl = new Float32Array(nout);
    for (let o = 0; o < nout; o++) {
      let sum = 0;
      for (let i = 0; i < nin; i++) sum += w[o * nin + i] * t[l][i];
      dl[o] = df(c.z[l + 1][o]);
      tl[o] = sum * dl[o];
    }
    t.push(tl);
    dfs.push(dl);
  }
  // backprop through the tangent network: δ_L = f'(z_L), δ_l = f'(z_l) ⊙ (W_lᵀ δ_{l+1}); ∂/∂W_l = δ_{l+1} t_lᵀ
  let delta = Float32Array.from(dfs[L - 1]);
  for (let l = L - 1; l >= 0; l--) {
    const nin = D.sizes[l];
    const nout = D.sizes[l + 1];
    const w = D.W[l];
    for (let o = 0; o < nout; o++) for (let i = 0; i < nin; i++) g.W[l][o * nin + i] += delta[o] * t[l][i];
    if (l === 0) break;
    const next = new Float32Array(nin);
    for (let o = 0; o < nout; o++) for (let i = 0; i < nin; i++) next[i] += w[o * nin + i] * delta[o];
    for (let i = 0; i < nin; i++) next[i] *= dfs[l - 1][i];
    delta = next;
  }
  return pen;
}

export const ganSnapBuffers = (s: GanSnap): ArrayBuffer[] => [s.grid, s.fake, s.arrows, s.mesh, s.real].map((a) => a.buffer as ArrayBuffer);

/** G's output for one noise vector. */
export function predictG(G: Net, z: ArrayLike<number>): Float32Array {
  return forward(G, z).a[G.W.length];
}

/** The optimal discriminator for densities p (real) and q (fake): D*(x) = p / (p + q). */
export const optimalD = (p: number, q: number) => (p + q > 0 ? p / (p + q) : 0.5);

/** Jensen–Shannon divergence (natural log) between two discrete distributions. */
export function jsDivergence(p: readonly number[], q: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) {
    const m = (p[i] + q[i]) / 2;
    if (p[i] > 0) s += 0.5 * p[i] * Math.log(p[i] / m);
    if (q[i] > 0) s += 0.5 * q[i] * Math.log(q[i] / m);
  }
  return s;
}

/** 1D Wasserstein-1 distance between two equal-size empirical samples (sorted matching). */
export function wasserstein1D(a: readonly number[], b: readonly number[]): number {
  const x = a.slice().sort((u, v) => u - v);
  const y = b.slice().sort((u, v) => u - v);
  let s = 0;
  for (let i = 0; i < x.length; i++) s += Math.abs(x[i] - y[i]);
  return s / x.length;
}

/**
 * Arjovsky et al.'s "parallel lines" example with blur: real = N(0, s²), fake = N(θ, s²) on a 1D grid. Returns the
 * JS divergence (ln units, max ln 2) and W₁ = |θ| (exact for two equal-shape distributions).
 */
export function gapCurves(theta: number, s = 0.08, lo = -1.5, hi = 1.5, n = 601): { js: number; w: number } {
  const p: number[] = [];
  const q: number[] = [];
  for (let i = 0; i < n; i++) {
    const x = lo + ((hi - lo) * i) / (n - 1);
    p.push(Math.exp(-(x * x) / (2 * s * s)));
    q.push(Math.exp(-((x - theta) ** 2) / (2 * s * s)));
  }
  const sp = p.reduce((a, b) => a + b, 0);
  const sq = q.reduce((a, b) => a + b, 0);
  return { js: jsDivergence(p.map((v) => v / sp), q.map((v) => v / sq)), w: Math.abs(theta) };
}

// ============================================================================================
// Attribution on a tiny "smile detector"
// ============================================================================================

/** The 5×5 smile detector's input is 25 pixel intensities in [0, 1], row-major (row 0 at the top). */
export const SMILE_N = 5;
export const EYES = [6, 8]; // (1,1) and (1,3)
export const MOUTH = [15, 19, 21, 22, 23]; // corners (3,0) (3,4) and the bottom (4,1..3)

/**
 * A tiny network with hand-set weights, so we know what it "really" uses:
 *   h₁ = relu(x₆ + x₈ − 0.5)               "eyes" unit
 *   h₂ = relu(Σ mouth − 1.5)               "mouth" unit (five pixels)
 *   h₃ = relu(Σ other pixels − 2)           "mess" unit (anything else)
 *   f(x) = σ(3h₁ + 2.5h₂ − 1.2h₃ − 3)       smile probability
 * It is a 25 → 3 → 1 MLP (relu, sigmoid), built as an nn.ts Net so the same backprop code computes its gradients.
 */
export function smileNet(): Net {
  const net = createNet({ inputs: 25, hidden: [3], outputs: 1, activation: "relu", output: "sigmoid", seed: 1 });
  const W0 = net.W[0];
  W0.fill(0);
  for (const i of EYES) W0[0 * 25 + i] = 1;
  for (const i of MOUTH) W0[1 * 25 + i] = 1;
  for (let i = 0; i < 25; i++) if (!EYES.includes(i) && !MOUTH.includes(i)) W0[2 * 25 + i] = 1;
  net.b[0].set([-0.5, -1.5, -2]);
  net.W[1].set([3, 2.5, -1.2]);
  net.b[1][0] = -3;
  return net;
}

export type Model = { net: Net; f: (x: ArrayLike<number>) => number };
export const smileModel = (): Model => {
  const net = smileNet();
  return { net, f: (x) => forward(net, x).a[2][0] };
};

/** Plain gradient ∂f/∂xᵢ (vanilla saliency, Simonyan et al. 2014). */
export const saliency = (m: Model, x: ArrayLike<number>) => Array.from(inputGradient(m.net, x));

/** Gradient × input (Shrikumar et al. 2016). */
export const gradTimesInput = (m: Model, x: ArrayLike<number>) => saliency(m, x).map((g, i) => g * x[i]);

/**
 * Integrated gradients (Sundararajan, Taly & Yan 2017) along the straight path from `base` to x, with an
 * m-step midpoint Riemann sum: IGᵢ ≈ (xᵢ − x'ᵢ) · (1/m) Σₖ ∂f/∂xᵢ(x' + ((k − ½)/m)(x − x')).
 */
export function integratedGradients(m: Model, x: ArrayLike<number>, base: ArrayLike<number>, steps = 32): number[] {
  const n = x.length;
  const acc = new Array(n).fill(0);
  const p = new Float32Array(n);
  for (let k = 0; k < steps; k++) {
    const a = (k + 0.5) / steps;
    for (let i = 0; i < n; i++) p[i] = base[i] + a * (x[i] - base[i]);
    const g = inputGradient(m.net, p);
    for (let i = 0; i < n; i++) acc[i] += g[i];
  }
  return acc.map((s, i) => (s / steps) * (x[i] - base[i]));
}

/** f along the IG path: f(x' + α(x − x')) for α = 0, 1/(n−1), …, 1. */
export function pathValues(m: Model, x: ArrayLike<number>, base: ArrayLike<number>, n = 41): number[] {
  const p = new Float32Array(x.length);
  return Array.from({ length: n }, (_, k) => {
    const a = k / (n - 1);
    for (let i = 0; i < x.length; i++) p[i] = base[i] + a * (x[i] - base[i]);
    return m.f(p);
  });
}

/** v(S) = f(x on S, baseline elsewhere): the "game" whose fair split is the Shapley value (SHAP's interventional value function). */
export function coalitionValue(m: Model, x: ArrayLike<number>, base: ArrayLike<number>, players: readonly number[][], mask: number): number {
  const p = Float32Array.from(base);
  players.forEach((idx, k) => {
    if (mask & (1 << k)) for (const i of idx) p[i] = x[i];
  });
  return m.f(p);
}

/**
 * Exact Shapley values of a game with n ≤ 16 players given v on every bitmask (length 2ⁿ):
 * φᵢ = Σ_{S ∌ i} |S|!(n − |S| − 1)!/n! · (v(S ∪ i) − v(S)).
 */
export function shapleyExact(v: ArrayLike<number>, n: number): number[] {
  const fact = [1];
  for (let k = 1; k <= n; k++) fact[k] = fact[k - 1] * k;
  const phi = new Array(n).fill(0);
  const pop = (s: number) => {
    let c = 0;
    for (; s; s &= s - 1) c++;
    return c;
  };
  for (let S = 0; S < 1 << n; S++) {
    const k = pop(S);
    const w = (fact[k] * fact[n - k - 1]) / fact[n];
    for (let i = 0; i < n; i++) if (!(S & (1 << i))) phi[i] += w * (v[S | (1 << i)] - v[S]);
  }
  return phi;
}

/**
 * Shapley values of the model's prediction for groups of pixels (`players`), relative to `base`. Exact (2ⁿ model
 * calls) for n ≤ 14 players, otherwise a seeded permutation-sampling estimate (Castro et al. 2009) with `samples`
 * permutations. Pixels equal to the baseline are null players and get exactly 0, so only painted pixels count.
 */
export function shapleyPixels(m: Model, x: ArrayLike<number>, base: ArrayLike<number>, players?: number[][], samples = 200, seed = 1): { phi: number[]; exact: boolean; calls: number } {
  const groups = players ?? Array.from({ length: x.length }, (_, i) => [i]);
  const active = groups.map((g, k) => [g, k] as const).filter(([g]) => g.some((i) => x[i] !== base[i]));
  const phi = new Array(groups.length).fill(0);
  const n = active.length;
  if (n === 0) return { phi, exact: true, calls: 0 };
  const sub = active.map(([g]) => g);
  if (n <= 14) {
    const v = new Float64Array(1 << n);
    for (let S = 0; S < 1 << n; S++) v[S] = coalitionValue(m, x, base, sub, S);
    shapleyExact(v, n).forEach((p, j) => (phi[active[j][1]] = p));
    return { phi, exact: true, calls: 1 << n };
  }
  const rng = makeRng(seed);
  const order = sub.map((_, j) => j);
  let calls = 0;
  for (let s = 0; s < samples; s++) {
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    let mask = 0;
    let prev = coalitionValue(m, x, base, sub, 0);
    calls++;
    for (const j of order) {
      mask |= 1 << j;
      const cur = coalitionValue(m, x, base, sub, mask);
      calls++;
      phi[active[j][1]] += (cur - prev) / samples;
      prev = cur;
    }
  }
  return { phi, exact: false, calls };
}
