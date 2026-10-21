// Optimization & training maths for the L12 "training" lessons: optimizer update rules, test surfaces,
// mini-batch gradients, learning-rate schedules, a toy noisy training run, floating-point formats and
// quantization, ring all-reduce and pipeline schedules. Pure functions only (no DOM); every visual in
// components/visuals/ai/training/ calls into this file. Tested in tests/unit/optim.test.ts.

// ---------- seeded randomness ----------
/** mulberry32: small, fast, seeded PRNG returning floats in [0, 1). */
export function rng32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
/** Standard normal sample (Box–Muller) from a uniform source. */
export function gauss(r: () => number) {
  const u = Math.max(1e-12, r());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}

// ---------- optimizers ----------
export type OptName = "sgd" | "momentum" | "nesterov" | "adagrad" | "rmsprop" | "adam";
export type Hyper = { lr: number; beta?: number; beta1?: number; beta2?: number; rho?: number; eps?: number };
export type OptState = { t: number; m: number[]; v: number[] };
export const newState = (d: number): OptState => ({ t: 0, m: Array(d).fill(0), v: Array(d).fill(0) });

/**
 * One optimizer step (PyTorch conventions). Mutates `s` and returns the new parameters.
 *  sgd       θ ← θ − η g
 *  momentum  v ← βv + g;            θ ← θ − η v              (heavy ball, Polyak 1964)
 *  nesterov  v ← βv + g;            θ ← θ − η (g + βv)
 *  adagrad   G ← G + g²;            θ ← θ − η g / (√G + ε)
 *  rmsprop   E ← ρE + (1−ρ) g²;     θ ← θ − η g / (√E + ε)
 *  adam      m ← β₁m + (1−β₁)g;  v ← β₂v + (1−β₂)g²;  θ ← θ − η m̂ / (√v̂ + ε),  m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ)
 */
export function optStep(name: OptName, p: number[], g: number[], s: OptState, h: Hyper): number[] {
  const eps = h.eps ?? 1e-8;
  s.t += 1;
  const out = p.slice();
  for (let i = 0; i < p.length; i++) {
    const gi = g[i];
    switch (name) {
      case "sgd":
        out[i] = p[i] - h.lr * gi;
        break;
      case "momentum":
        s.m[i] = (h.beta ?? 0.9) * s.m[i] + gi;
        out[i] = p[i] - h.lr * s.m[i];
        break;
      case "nesterov": {
        const b = h.beta ?? 0.9;
        s.m[i] = b * s.m[i] + gi;
        out[i] = p[i] - h.lr * (gi + b * s.m[i]);
        break;
      }
      case "adagrad":
        s.v[i] += gi * gi;
        out[i] = p[i] - (h.lr * gi) / (Math.sqrt(s.v[i]) + eps);
        break;
      case "rmsprop": {
        const r = h.rho ?? 0.9;
        s.v[i] = r * s.v[i] + (1 - r) * gi * gi;
        out[i] = p[i] - (h.lr * gi) / (Math.sqrt(s.v[i]) + eps);
        break;
      }
      case "adam": {
        const b1 = h.beta1 ?? 0.9;
        const b2 = h.beta2 ?? 0.999;
        s.m[i] = b1 * s.m[i] + (1 - b1) * gi;
        s.v[i] = b2 * s.v[i] + (1 - b2) * gi * gi;
        const mh = s.m[i] / (1 - b1 ** s.t);
        const vh = s.v[i] / (1 - b2 ** s.t);
        out[i] = p[i] - (h.lr * mh) / (Math.sqrt(vh) + eps);
        break;
      }
    }
  }
  return out;
}

export type Pt = [number, number];
export type Fn2 = { f: (x: number, y: number) => number; grad: (x: number, y: number) => Pt };

/** Run `steps` optimizer steps from `start`; stops early (and flags it) if the iterate leaves |θ| ≤ `blow`. */
export function optPath(name: OptName, F: Fn2, start: Pt, h: Hyper, steps: number, blow = 1e3) {
  const s = newState(2);
  let p: number[] = [...start];
  const path: Pt[] = [[p[0], p[1]]];
  let diverged = false;
  for (let k = 0; k < steps; k++) {
    p = optStep(name, p, F.grad(p[0], p[1]), s, h);
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1]) || Math.abs(p[0]) > blow || Math.abs(p[1]) > blow) {
      diverged = true;
      break;
    }
    path.push([p[0], p[1]]);
  }
  return { path, diverged };
}

// ---------- test surfaces ----------
export type SurfName = "rosenbrock" | "beale" | "saddle" | "ravine" | "tilted";
export type Surface = Fn2 & {
  label: string;
  note: string;
  xr: Pt;
  yr: Pt;
  start: Pt;
  minima: Pt[];
  fmin: number;
  /** tuned learning rates per optimizer (the race's "×1" setting) */
  lr: Record<OptName, number>;
};
const R2 = Math.SQRT1_2;
export const SURFACES: Record<SurfName, Surface> = {
  rosenbrock: {
    label: "Banana valley",
    note: "Rosenbrock's function: a curved, flat-bottomed valley. Finding the valley is easy; following it to (1, 1) is hard.",
    f: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2,
    grad: (x, y) => [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)],
    xr: [-2, 2],
    yr: [-1, 3],
    start: [-1.5, 2.5],
    minima: [[1, 1]],
    fmin: 0,
    lr: { sgd: 0.0015, momentum: 0.0008, nesterov: 0.0008, adagrad: 0.3, rmsprop: 0.01, adam: 0.1 },
  },
  beale: {
    label: "Beale's cliffs",
    note: "Beale's function: huge cliffs next to flat plains. Gradients range over many powers of ten.",
    f: (x, y) => (1.5 - x + x * y) ** 2 + (2.25 - x + x * y * y) ** 2 + (2.625 - x + x * y ** 3) ** 2,
    grad: (x, y) => {
      const a = 1.5 - x + x * y;
      const b = 2.25 - x + x * y * y;
      const c = 2.625 - x + x * y ** 3;
      return [2 * a * (y - 1) + 2 * b * (y * y - 1) + 2 * c * (y ** 3 - 1), 2 * a * x + 4 * b * x * y + 6 * c * x * y * y];
    },
    xr: [-1, 4.5],
    yr: [-1.5, 2],
    start: [0.7, 1.4],
    minima: [[3, 0.5]],
    fmin: 0,
    lr: { sgd: 0.01, momentum: 0.002, nesterov: 0.002, adagrad: 0.5, rmsprop: 0.05, adam: 0.1 },
  },
  saddle: {
    label: "Saddle pass",
    note: "A mountain pass at (0, 0): downhill on both sides, but almost flat where you start.",
    f: (x, y) => x * x - y * y + 0.25 * y ** 4,
    grad: (x, y) => [2 * x, -2 * y + y ** 3],
    xr: [-2, 2],
    yr: [-2, 2],
    start: [1.8, 0.001],
    minima: [
      [0, Math.SQRT2],
      [0, -Math.SQRT2],
    ],
    fmin: -1,
    lr: { sgd: 0.05, momentum: 0.02, nesterov: 0.02, adagrad: 0.3, rmsprop: 0.03, adam: 0.05 },
  },
  ravine: {
    label: "Ravine",
    note: "Steep in y, gentle in x — and the steep direction lines up with an axis.",
    f: (x, y) => 0.05 * x * x + 2 * y * y,
    grad: (x, y) => [0.1 * x, 4 * y],
    xr: [-4, 4],
    yr: [-2, 2],
    start: [-3.6, 1.2],
    minima: [[0, 0]],
    fmin: 0,
    lr: { sgd: 0.4, momentum: 0.1, nesterov: 0.1, adagrad: 0.5, rmsprop: 0.05, adam: 0.1 },
  },
  tilted: {
    label: "Tilted ravine",
    note: "The same ravine turned 45°. Now the steep direction is diagonal, so per-axis step sizes cannot help.",
    f: (x, y) => {
      const u = R2 * (x + y);
      const w = R2 * (y - x);
      return 0.05 * u * u + 2 * w * w;
    },
    grad: (x, y) => {
      const u = R2 * (x + y);
      const w = R2 * (y - x);
      return [R2 * (0.1 * u - 4 * w), R2 * (0.1 * u + 4 * w)];
    },
    xr: [-3, 3],
    yr: [-3, 3],
    start: [-2.4, -1.5],
    minima: [[0, 0]],
    fmin: 0,
    lr: { sgd: 0.4, momentum: 0.1, nesterov: 0.1, adagrad: 0.5, rmsprop: 0.05, adam: 0.1 },
  },
};

// ---------- contour lines (marching squares) ----------
/** Levels spaced evenly in log(f − fmin + 1e-3), from just above fmin to fmax. */
export function logLevels(fmin: number, fmax: number, n: number) {
  const a = Math.log(1e-2);
  const b = Math.log(Math.max(fmax - fmin, 0.02));
  return Array.from({ length: n }, (_, i) => fmin + Math.exp(a + ((i + 0.5) / n) * (b - a)));
}
/**
 * Marching squares on an nx×ny grid over xr×yr. Returns, per level, a flat list of segments
 * [x1, y1, x2, y2, …] in data coordinates (saddle cells use the cell-centre value to decide).
 */
export function contours(f: (x: number, y: number) => number, xr: Pt, yr: Pt, nx: number, ny: number, levels: number[]) {
  const dx = (xr[1] - xr[0]) / nx;
  const dy = (yr[1] - yr[0]) / ny;
  const v: number[] = [];
  for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) v.push(f(xr[0] + i * dx, yr[0] + j * dy));
  const at = (i: number, j: number) => v[j * (nx + 1) + i];
  return levels.map((L) => {
    const seg: number[] = [];
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1);
        const x0 = xr[0] + i * dx, y0 = yr[0] + j * dy;
        const pts: Pt[] = [];
        const cut = (p: number, q: number, P: Pt, Q: Pt) => {
          if ((p < L) !== (q < L)) {
            const t = (L - p) / (q - p);
            pts.push([P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])]);
          }
        };
        const A: Pt = [x0, y0], B: Pt = [x0 + dx, y0], C: Pt = [x0 + dx, y0 + dy], D: Pt = [x0, y0 + dy];
        cut(a, b, A, B);
        cut(b, c, B, C);
        cut(c, d, C, D);
        cut(d, a, D, A);
        if (pts.length === 2) seg.push(pts[0][0], pts[0][1], pts[1][0], pts[1][1]);
        else if (pts.length === 4) {
          // saddle cell: pair edges according to the centre value
          const centre = f(x0 + dx / 2, y0 + dy / 2);
          if ((centre < L) === (a < L)) seg.push(...pts[0], ...pts[3], ...pts[1], ...pts[2]);
          else seg.push(...pts[0], ...pts[1], ...pts[2], ...pts[3]);
        }
      }
    return seg;
  });
}

// ---------- mini-batch SGD on a line fit ----------
export type XY = { x: number; y: number };
/** n points on y = 1.5x + 0.5 plus Gaussian noise (σ = 0.6), x uniform in [0, 2]. */
export function lineData(n: number, seed = 7): XY[] {
  const r = rng32(seed);
  return Array.from({ length: n }, () => {
    const x = 2 * r();
    return { x, y: 1.5 * x + 0.5 + 0.6 * gauss(r) };
  });
}
/** L(w, b) = (1/2n) Σ (w xᵢ + b − yᵢ)² over the points with the given indices (all points by default). */
export function lineLoss(d: XY[], w: number, b: number, idx?: number[]) {
  const I = idx ?? d.map((_, i) => i);
  let s = 0;
  for (const i of I) s += (w * d[i].x + b - d[i].y) ** 2;
  return s / (2 * I.length);
}
/** ∇L over a batch: ((1/B) Σ rᵢ xᵢ, (1/B) Σ rᵢ) with residual rᵢ = w xᵢ + b − yᵢ. */
export function lineGrad(d: XY[], w: number, b: number, idx?: number[]): Pt {
  const I = idx ?? d.map((_, i) => i);
  let gw = 0, gb = 0;
  for (const i of I) {
    const r = w * d[i].x + b - d[i].y;
    gw += r * d[i].x;
    gb += r;
  }
  return [gw / I.length, gb / I.length];
}
/** Closed-form least-squares minimiser (w*, b*) of lineLoss. */
export function lineFit(d: XY[]): Pt {
  const n = d.length;
  const mx = d.reduce((s, p) => s + p.x, 0) / n;
  const my = d.reduce((s, p) => s + p.y, 0) / n;
  let sxy = 0, sxx = 0;
  for (const p of d) {
    sxy += (p.x - mx) * (p.y - my);
    sxx += (p.x - mx) ** 2;
  }
  const w = sxy / sxx;
  return [w, my - w * mx];
}
/** A random permutation of 0..n−1 cut into batches of size B (the last batch may be smaller). One epoch. */
export function epochBatches(n: number, B: number, r: () => number) {
  const perm = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }
  const out: number[][] = [];
  for (let i = 0; i < n; i += B) out.push(perm.slice(i, i + B));
  return out;
}
/** Std of a size-B mini-batch mean (sampled without replacement from N) relative to a single sample: √((N−B)/(B(N−1))). */
export const batchNoiseRatio = (N: number, B: number) => Math.sqrt((N - B) / (B * (N - 1)));

// ---------- heavy-ball analysis on a quadratic ----------
/** Spectral radius of heavy-ball momentum on the 1-D quadratic λx²/2: roots of z² − (1 + β − αλ)z + β = 0. */
export function hbRadius(alpha: number, beta: number, lambda: number) {
  const tr = 1 + beta - alpha * lambda;
  const disc = tr * tr - 4 * beta;
  if (disc < 0) return Math.sqrt(beta);
  const s = Math.sqrt(disc);
  return Math.max(Math.abs((tr + s) / 2), Math.abs((tr - s) / 2));
}
/** Worst-case per-step error contraction over the curvatures `lambdas` (≥ 1 means no convergence). */
export const hbRate = (alpha: number, beta: number, lambdas: number[]) => Math.max(...lambdas.map((l) => hbRadius(alpha, beta, l)));
/** Polyak's optimal heavy-ball parameters for curvatures in [μ, L]: α = 4/(√L+√μ)², β = ((√κ−1)/(√κ+1))². */
export function hbOptimal(mu: number, L: number) {
  const k = Math.sqrt(L / mu);
  return { alpha: 4 / (Math.sqrt(L) + Math.sqrt(mu)) ** 2, beta: ((k - 1) / (k + 1)) ** 2, rate: (k - 1) / (k + 1) };
}

// ---------- learning-rate schedules ----------
export type SchedName = "constant" | "step" | "cosine" | "linear" | "wsd";
export type Sched = { name: SchedName; peak: number; warmup: number; T: number; floor?: number };
/**
 * Learning rate at step t ∈ [0, T). Linear warmup from peak/W to peak over the first W steps, then on the
 * remaining T − W steps (progress u ∈ [0, 1)):
 *  constant: peak · step: ÷10 at u = ½ and again at u = ¾ · cosine: floor + (peak − floor)(1 + cos πu)/2 ·
 *  linear: peak → floor · wsd (warmup–stable–decay): peak until u = 0.8, then linear to floor.
 */
export function lrAt(s: Sched, t: number) {
  const W = Math.max(0, Math.round(s.warmup));
  if (t < W) return (s.peak * (t + 1)) / W;
  const u = (t - W) / Math.max(1, s.T - W);
  const lo = s.floor ?? 0;
  switch (s.name) {
    case "constant":
      return s.peak;
    case "step":
      return s.peak * (u < 0.5 ? 1 : u < 0.75 ? 0.1 : 0.01);
    case "cosine":
      return lo + ((s.peak - lo) * (1 + Math.cos(Math.PI * u))) / 2;
    case "linear":
      return s.peak + (lo - s.peak) * u;
    case "wsd":
      return u < 0.8 ? s.peak : s.peak + ((lo - s.peak) * (u - 0.8)) / 0.2;
  }
}

/** Toy "network" for ScheduleLab: f(θ) = Σ λᵢθᵢ²/2 + γ/4 Σ θᵢ⁴ over 6 coordinates, curvatures λ from 1 down to 0.02. */
export const TOY = { lambdas: [1, 0.5, 0.2, 0.1, 0.05, 0.02], gamma: 0.2, start: 4, noise: 0.1 };
export function toyLoss(th: number[]) {
  let s = 0;
  th.forEach((v, i) => (s += 0.5 * TOY.lambdas[i] * v * v + 0.25 * TOY.gamma * v ** 4));
  return s;
}
/**
 * Noisy SGD on the toy loss with schedule `s`: θ ← θ − η_t (∇f(θ) + σξ), ξ ~ N(0, I), seeded.
 * Returns the loss before each step and after the last (length ≤ T + 1; shorter and `diverged` if it blew up).
 */
export function toyRun(s: Sched, seed = 3) {
  const r = rng32(seed);
  let th = TOY.lambdas.map(() => TOY.start);
  const loss = [toyLoss(th)];
  const trace = [th];
  for (let t = 0; t < s.T; t++) {
    const eta = lrAt(s, t);
    th = th.map((v, i) => v - eta * (TOY.lambdas[i] * v + TOY.gamma * v ** 3 + TOY.noise * gauss(r)));
    const L = toyLoss(th);
    if (!Number.isFinite(L) || L > 1e4) return { loss, trace, diverged: true };
    loss.push(L);
    trace.push(th);
  }
  return { loss, trace, diverged: false };
}
/** Stationary E[f] − f* of SGD with gradient-noise variance σ² on λx²/2 at fixed step η: ησ²/(2(2 − ηλ)). */
export const noiseFloor = (eta: number, lambda: number, sigma: number) => (eta * sigma * sigma) / (2 * (2 - eta * lambda));

// ---------- floating point formats ----------
export type FloatName = "fp32" | "fp16" | "bf16" | "fp8";
export type FloatSpec = { label: string; exp: number; man: number; bias: number; /** IEEE-style ∞/NaN in the top exponent (false for OCP FP8 E4M3) */ ieee: boolean };
export const FLOATS: Record<FloatName, FloatSpec> = {
  fp32: { label: "FP32", exp: 8, man: 23, bias: 127, ieee: true },
  fp16: { label: "FP16", exp: 5, man: 10, bias: 15, ieee: true },
  bf16: { label: "BF16", exp: 8, man: 7, bias: 127, ieee: true },
  fp8: { label: "FP8 E4M3", exp: 4, man: 3, bias: 7, ieee: false },
};
/** Largest finite value: IEEE (2 − 2^−m)·2^bias; E4M3 reserves only S.1111.111 for NaN, so max = 1.75·2⁸ = 448. */
export function maxFinite(F: FloatSpec) {
  if (F.ieee) return (2 - 2 ** -F.man) * 2 ** F.bias;
  return (2 - 2 ** (1 - F.man)) * 2 ** (2 ** F.exp - 1 - F.bias);
}
/** Smallest positive normal 2^(1−bias) and subnormal 2^(1−bias−m). */
export const minNormal = (F: FloatSpec) => 2 ** (1 - F.bias);
export const minSubnormal = (F: FloatSpec) => 2 ** (1 - F.bias - F.man);
/** Unit roundoff u = 2^−(m+1): the worst relative rounding error for normal numbers. */
export const unitRoundoff = (F: FloatSpec) => 2 ** -(F.man + 1);

function roundHalfEven(r: number) {
  const f = Math.floor(r);
  const d = r - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}
/**
 * Round a double to the nearest value of format F (round-half-to-even, subnormals kept). Overflow gives ±∞ for IEEE
 * formats and saturates to ±max for FP8 E4M3 (the usual "satfinite" conversion).
 */
export function roundTo(x: number, F: FloatSpec) {
  if (Number.isNaN(x)) return NaN;
  if (x === 0 || !Number.isFinite(x)) return F.ieee || x === 0 ? x : Math.sign(x) * maxFinite(F);
  const a = Math.abs(x);
  const emin = 1 - F.bias;
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e -= 1;
  else if (2 ** (e + 1) <= a) e += 1;
  e = Math.max(e, emin);
  const q = 2 ** (e - F.man);
  let v = roundHalfEven(a / q) * q;
  const M = maxFinite(F);
  if (v > M) v = F.ieee ? Infinity : M;
  return Math.sign(x) * v;
}
/** Bits of x after rounding to F, most-significant first: [sign, exponent…, mantissa…]. */
export function encode(x: number, F: FloatSpec): number[] {
  const v = roundTo(x, F);
  const n = 1 + F.exp + F.man;
  const bits = Array(n).fill(0);
  const neg = v < 0 || Object.is(v, -0);
  bits[0] = neg ? 1 : 0;
  const put = (val: number, from: number, len: number) => {
    for (let i = 0; i < len; i++) bits[from + i] = Math.floor(val / 2 ** (len - 1 - i)) % 2;
  };
  const a = Math.abs(v);
  if (Number.isNaN(v)) {
    put(2 ** F.exp - 1, 1, F.exp);
    put(2 ** F.man - 1, 1 + F.exp, F.man);
  } else if (!Number.isFinite(a)) put(2 ** F.exp - 1, 1, F.exp);
  else if (a > 0) {
    if (a < minNormal(F)) put(Math.round(a / minSubnormal(F)), 1 + F.exp, F.man);
    else {
      const e = Math.floor(Math.log2(a));
      const ee = 2 ** e > a ? e - 1 : 2 ** (e + 1) <= a ? e + 1 : e;
      put(ee + F.bias, 1, F.exp);
      put(Math.round((a / 2 ** ee - 1) * 2 ** F.man), 1 + F.exp, F.man);
    }
  }
  return bits;
}
/** Value of a bit pattern in format F. */
export function decode(bits: number[], F: FloatSpec) {
  const s = bits[0] ? -1 : 1;
  let E = 0;
  for (let i = 0; i < F.exp; i++) E = E * 2 + bits[1 + i];
  let Mi = 0;
  for (let i = 0; i < F.man; i++) Mi = Mi * 2 + bits[1 + F.exp + i];
  const top = 2 ** F.exp - 1;
  if (F.ieee && E === top) return Mi === 0 ? s * Infinity : NaN;
  if (!F.ieee && E === top && Mi === 2 ** F.man - 1) return NaN;
  if (E === 0) return s * Mi * minSubnormal(F);
  return s * (1 + Mi / 2 ** F.man) * 2 ** (E - F.bias);
}
/** Gap from |v| to the next representable magnitude in F (one ulp at v). */
export function ulp(v: number, F: FloatSpec) {
  const a = Math.abs(roundTo(v, F));
  if (!Number.isFinite(a)) return NaN;
  if (a < minNormal(F)) return minSubnormal(F);
  const e = Math.floor(Math.log2(a));
  const ee = 2 ** e > a ? e - 1 : e;
  return 2 ** (ee - F.man);
}

/** The k representable values on each side of round(x) in F (by stepping the bit pattern's integer code). */
export function neighbors(x: number, F: FloatSpec, k: number) {
  const bits = encode(x, F);
  const n = bits.length;
  const sign = bits[0];
  let code = 0;
  for (let i = 1; i < n; i++) code = code * 2 + bits[i];
  const out: number[] = [];
  for (let d = -k; d <= k; d++) {
    const c = code + d;
    if (c < 0) continue;
    const b = [sign];
    for (let i = n - 2; i >= 0; i--) b.push(Math.floor(c / 2 ** i) % 2);
    const v = decode(b, F);
    if (Number.isFinite(v)) out.push(v);
  }
  return out.sort((a, b) => a - b);
}

// ---------- integer quantization ----------
/** Symmetric per-tensor quantization to b-bit signed ints: scale = max|x| / (2^(b−1) − 1), q = clamp(round(x/scale)). */
export function quantScale(xs: number[], b: number) {
  const m = xs.reduce((a, v) => Math.max(a, Math.abs(v)), 0);
  return m / (2 ** (b - 1) - 1) || 1;
}
export function quantize(x: number, scale: number, b: number) {
  const Q = 2 ** (b - 1) - 1;
  return Math.max(-Q, Math.min(Q, roundHalfEven(x / scale)));
}
/** Two's-complement bits (MSB first) of a b-bit signed integer. */
export function intBits(q: number, b: number) {
  const u = q < 0 ? q + 2 ** b : q;
  return Array.from({ length: b }, (_, i) => Math.floor(u / 2 ** (b - 1 - i)) % 2);
}
export function intFromBits(bits: number[]) {
  const b = bits.length;
  const u = bits.reduce((a, v) => a * 2 + v, 0);
  return u >= 2 ** (b - 1) ? u - 2 ** b : u;
}
/** Bins of equal width over [lo, hi]; values outside are dropped. */
export function histogram(xs: number[], lo: number, hi: number, bins: number) {
  const h = Array(bins).fill(0);
  for (const x of xs) {
    const k = Math.floor(((x - lo) / (hi - lo)) * bins);
    if (k >= 0 && k < bins) h[k]++;
    else if (x === hi) h[bins - 1]++;
  }
  return h;
}
/** Seeded "layer weights": N(0, σ²) plus optional large outliers (as in LLM activations/weights). */
export function sampleWeights(n: number, sigma: number, outliers: number, seed = 11) {
  const r = rng32(seed);
  const w = Array.from({ length: n }, () => sigma * gauss(r));
  for (let i = 0; i < outliers; i++) w[Math.floor(r() * n)] = (r() < 0.5 ? -1 : 1) * sigma * (12 + 6 * r());
  return w;
}
/** Seeded gradient magnitudes spread log-uniformly over 10^lo … 10^hi (signs random). */
export function sampleGrads(n: number, lo: number, hi: number, seed = 5) {
  const r = rng32(seed);
  return Array.from({ length: n }, () => (r() < 0.5 ? -1 : 1) * 10 ** (lo + (hi - lo) * r()));
}

// ---------- distributed training ----------
export type RingFrame = { /** buf[g][c]: value of chunk c on GPU g */ buf: number[][]; /** who[g][c]: bitmask of GPUs whose share is included */ who: number[][]; sends: { from: number; to: number; chunk: number }[]; phase: "start" | "reduce-scatter" | "all-gather" };
/**
 * Ring all-reduce on N GPUs, each holding N chunks (grads[g][c]). Reduce-scatter: at step s GPU g sends chunk
 * (g − s) mod N to g + 1, which adds it. After N − 1 steps GPU g owns the full sum of chunk (g + 1) mod N. All-gather:
 * at step s GPU g forwards chunk (g + 1 − s) mod N, which overwrites. 2(N − 1) steps; frames[0] is the start.
 */
export function ringAllReduce(grads: number[][]): RingFrame[] {
  const N = grads.length;
  let buf = grads.map((r) => r.slice());
  let who = grads.map((r, g) => r.map(() => 1 << g));
  const frames: RingFrame[] = [{ buf, who, sends: [], phase: "start" }];
  const mod = (a: number) => ((a % N) + N) % N;
  for (let s = 0; s < 2 * (N - 1); s++) {
    const rs = s < N - 1;
    const st = rs ? s : s - (N - 1);
    const sends = Array.from({ length: N }, (_, g) => ({ from: g, to: mod(g + 1), chunk: rs ? mod(g - st) : mod(g + 1 - st) }));
    const nb = buf.map((r) => r.slice());
    const nw = who.map((r) => r.slice());
    for (const { from, to, chunk } of sends) {
      if (rs) {
        nb[to][chunk] = buf[to][chunk] + buf[from][chunk];
        nw[to][chunk] = who[to][chunk] | who[from][chunk];
      } else {
        nb[to][chunk] = buf[from][chunk];
        nw[to][chunk] = who[from][chunk];
      }
    }
    buf = nb;
    who = nw;
    frames.push({ buf, who, sends, phase: rs ? "reduce-scatter" : "all-gather" });
  }
  return frames;
}
/** Data each GPU sends in a ring all-reduce of a size-n buffer: 2(N − 1)/N · n (bandwidth-optimal). */
export const ringBytes = (N: number, n: number) => (2 * (N - 1) * n) / N;
/** α–β time model: 2(N − 1) messages of n/N each → 2(N−1)α + 2(N−1)/N · n·β. */
export const ringTime = (N: number, n: number, alpha: number, beta: number) => 2 * (N - 1) * alpha + ringBytes(N, n) * beta;

export type PipeCell = { stage: number; t: number; mb: number; kind: "F" | "B" };
/** GPipe schedule for p stages and m micro-batches: all forwards, then all backwards (one time unit each). */
export function gpipe(p: number, m: number) {
  const cells: PipeCell[] = [];
  for (let s = 0; s < p; s++)
    for (let j = 0; j < m; j++) {
      cells.push({ stage: s, t: s + j, mb: j, kind: "F" });
      cells.push({ stage: s, t: m + p - 1 + (p - 1 - s) + j, mb: j, kind: "B" });
    }
  const T = 2 * (m + p - 1);
  return { cells, T, bubble: (p - 1) / (m + p - 1) };
}
