// lib/ml/supervised.ts — pure math behind the L11 supervised-learning visuals (TeachDot, HypothesisDrag,
// L1L2Contours, RegressionBowl, SigmoidSurface, SoftmaxTemperature, ScalingZigzag). No DOM, no timers.
// Everything here is covered by tests/unit/supervised.test.ts.
import { gridPoint, makeRng, randn, type Rng } from "./nn";

export type P2 = [number, number];
export const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));
const mean = (v: number[]) => (v.length ? v.reduce((s, x) => s + x, 0) / v.length : NaN);

// ---------------------------------------------------------------- TeachDot: secret rules

/** Colour rules over the plane [−1, 1]² (1 = orange, 0 = blue). */
export type SortRule = "sky" | "island" | "checker" | "wave";
export const SORT_RULES: Record<SortRule, { label: string; hint: string; f: (x: number, y: number) => 0 | 1 }> = {
  sky: { label: "Sky and sea", hint: "orange above a tilted line", f: (x, y) => (y > 0.35 * x - 0.1 ? 1 : 0) },
  island: { label: "The island", hint: "orange inside a circle", f: (x, y) => (x * x + y * y < 0.36 ? 1 : 0) },
  checker: { label: "Checkerboard", hint: "orange where x and y have the same sign", f: (x, y) => (x * y > 0 ? 1 : 0) },
  wave: { label: "Wavy beach", hint: "orange above a wave", f: (x, y) => (y > 0.45 * Math.sin(3 * x) ? 1 : 0) },
};

/** Number rules y = f(x) on [−1, 1]. */
export type NumberRule = "ramp" | "hill" | "wave";
export const NUMBER_RULES: Record<NumberRule, { label: string; hint: string; f: (x: number) => number }> = {
  ramp: { label: "The ramp", hint: "y = 0.7x − 0.1", f: (x) => 0.7 * x - 0.1 },
  hill: { label: "The hill", hint: "y = 0.8 − 1.5x²", f: (x) => 0.8 - 1.5 * x * x },
  wave: { label: "The wave", hint: "y = 0.7 sin 3x", f: (x) => 0.7 * Math.sin(3 * x) },
};

/** Fraction of the n×n grid (row-major, top row first; values = P(orange)) where the guess matches the rule. */
export function gridAgreement(grid: ArrayLike<number>, n: number, rule: (x: number, y: number) => number): number {
  if (!grid || grid.length !== n * n || !n) return 0;
  let ok = 0;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const [x, y] = gridPoint(i, j, n);
      if ((grid[j * n + i] >= 0.5 ? 1 : 0) === rule(x, y)) ok++;
    }
  return ok / (n * n);
}

/** Fraction of curve samples (at the n cell-centre x's) within `tol` of the rule. */
export function curveAgreement(curve: ArrayLike<number>, rule: (x: number) => number, tol = 0.15): number {
  const n = curve.length;
  if (!n) return 0;
  let ok = 0;
  for (let i = 0; i < n; i++) {
    const x = -1 + (2 * (i + 0.5)) / n;
    if (Math.abs(curve[i] - rule(x)) <= tol) ok++;
  }
  return ok / n;
}

/** m fresh quiz points in [−0.95, 0.95]², seeded. */
export function quizPoints(m: number, seed: number): P2[] {
  const r = makeRng(seed);
  return Array.from({ length: m }, () => [r() * 1.9 - 0.95, r() * 1.9 - 0.95] as P2);
}

// ---------------------------------------------------------------- 1-D linear regression

export type XY = { x: number; y: number };

/** Mean squared error of the line y = w x + b. */
export const mse = (d: XY[], w: number, b: number) => mean(d.map((p) => (w * p.x + b - p.y) ** 2));
/** Mean absolute error of the line y = w x + b. */
export const mae = (d: XY[], w: number, b: number) => mean(d.map((p) => Math.abs(w * p.x + b - p.y)));
/** ∇ of the MSE in (w, b): (2/n) Σ r x, (2/n) Σ r with r = w x + b − y. */
export function mseGrad(d: XY[], w: number, b: number): P2 {
  let gw = 0;
  let gb = 0;
  for (const p of d) {
    const r = w * p.x + b - p.y;
    gw += r * p.x;
    gb += r;
  }
  return [(2 * gw) / d.length, (2 * gb) / d.length];
}
/** Ordinary least squares: w = cov(x, y)/var(x), b = ȳ − w x̄ (w = 0 if every x is equal). */
export function ols(d: XY[]): P2 {
  const mx = mean(d.map((p) => p.x));
  const my = mean(d.map((p) => p.y));
  let sxy = 0;
  let sxx = 0;
  for (const p of d) {
    sxy += (p.x - mx) * (p.y - my);
    sxx += (p.x - mx) ** 2;
  }
  const w = sxx > 1e-12 ? sxy / sxx : 0;
  return [w, my - w * mx];
}
/** Hessian of the MSE in (w, b) as [a, b, c] for [[a, b], [b, c]]: 2[[E x², E x], [E x, 1]]. */
export function mseHessian(d: XY[]): [number, number, number] {
  return [2 * mean(d.map((p) => p.x * p.x)), 2 * mean(d.map((p) => p.x)), 2];
}

/** Eigenvalues (descending) and unit eigenvectors of the symmetric matrix [[a, b], [b, c]]. */
export function eig2(a: number, b: number, c: number): { l1: number; l2: number; v1: P2; v2: P2 } {
  const m = (a + c) / 2;
  const r = Math.hypot((a - c) / 2, b);
  const l1 = m + r;
  const l2 = m - r;
  let v1: P2 = Math.abs(b) > 1e-14 ? [l1 - c, b] : a >= c ? [1, 0] : [0, 1];
  const n = Math.hypot(v1[0], v1[1]);
  v1 = [v1[0] / n, v1[1] / n];
  return { l1, l2, v1, v2: [-v1[1], v1[0]] };
}

/** Plain gradient descent θ ← θ − η∇f. Stops early (diverged) when |θ| exceeds `blow` or goes non-finite. */
export function gdPath(grad: (p: P2) => P2, start: P2, lr: number, steps: number, blow = 1e3) {
  const path: P2[] = [start];
  let p = start;
  let diverged = false;
  for (let k = 0; k < steps; k++) {
    const g = grad(p);
    p = [p[0] - lr * g[0], p[1] - lr * g[1]];
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1]) || Math.abs(p[0]) > blow || Math.abs(p[1]) > blow) {
      diverged = true;
      break;
    }
    path.push(p);
  }
  return { path, diverged };
}

/** First index k with f(path[k]) − fstar ≤ tol·(f(path[0]) − fstar); −1 if never. */
export function stepsToTol(losses: number[], fstar: number, tol = 1e-3): number {
  const gap0 = losses[0] - fstar;
  if (gap0 <= 0) return 0;
  return losses.findIndex((v) => v - fstar <= tol * gap0);
}

/** Seeded noisy line data: x evenly spread in [x0, x1] with jitter, y = w x + b + σ ε. */
export function lineData(n: number, w: number, b: number, sigma: number, seed = 3, x0 = 0, x1 = 2): XY[] {
  const r = makeRng(seed);
  return Array.from({ length: n }, (_, i) => {
    const x = x0 + ((x1 - x0) * (i + 0.2 + 0.6 * r())) / n;
    return { x, y: w * x + b + sigma * randn(r) };
  });
}

// ---------------------------------------------------------------- regularization on a 2-D quadratic

/** Loss L(w) = ½ (w − w*)ᵀ H (w − w*), with H = [[a, b], [b, c]] positive definite. */
export type Quad = { H: [number, number, number]; ws: P2 };
export function quadLoss(q: Quad, w: P2): number {
  const [a, b, c] = q.H;
  const d0 = w[0] - q.ws[0];
  const d1 = w[1] - q.ws[1];
  return 0.5 * (a * d0 * d0 + 2 * b * d0 * d1 + c * d1 * d1);
}
/** H with eigenvalues (l1, l2) and the first eigenvector at angle θ. */
export function quadH(l1: number, l2: number, theta: number): [number, number, number] {
  const co = Math.cos(theta);
  const si = Math.sin(theta);
  return [l1 * co * co + l2 * si * si, (l1 - l2) * co * si, l1 * si * si + l2 * co * co];
}
/** Ridge: argmin L(w) + (λ/2)‖w‖₂², i.e. (H + λI) w = H w*. */
export function ridge2(q: Quad, lam: number): P2 {
  const [a, b, c] = q.H;
  const r0 = a * q.ws[0] + b * q.ws[1];
  const r1 = b * q.ws[0] + c * q.ws[1];
  const A = a + lam;
  const C = c + lam;
  const det = A * C - b * b;
  return [(C * r0 - b * r1) / det, (A * r1 - b * r0) / det];
}
/** Soft-thresholding S(z, λ) = sign(z) max(|z| − λ, 0): the proximal map of λ|·|. */
export const softThreshold = (z: number, lam: number) => Math.sign(z) * Math.max(Math.abs(z) - lam, 0);
/** Lasso: argmin L(w) + λ‖w‖₁ by exact cyclic coordinate descent (converges for positive-definite H). */
export function lasso2(q: Quad, lam: number, iters = 400): P2 {
  const [a, b, c] = q.H;
  const r0 = a * q.ws[0] + b * q.ws[1];
  const r1 = b * q.ws[0] + c * q.ws[1];
  let w0 = 0;
  let w1 = 0;
  for (let k = 0; k < iters; k++) {
    const p0 = w0;
    const p1 = w1;
    w0 = softThreshold(r0 - b * w1, lam) / a;
    w1 = softThreshold(r1 - b * w0, lam) / c;
    if (Math.abs(w0 - p0) + Math.abs(w1 - p1) < 1e-13) break;
  }
  return [w0, w1];
}
/** The smallest λ at which the lasso solution is w = 0: ‖H w*‖∞. */
export function lassoLambdaMax(q: Quad): number {
  const [a, b, c] = q.H;
  return Math.max(Math.abs(a * q.ws[0] + b * q.ws[1]), Math.abs(b * q.ws[0] + c * q.ws[1]));
}
/** KKT residual of the lasso at w (0 at the optimum): max over coordinates of the subgradient violation. */
export function lassoKKT(q: Quad, w: P2, lam: number): number {
  const [a, b, c] = q.H;
  const g = [a * (w[0] - q.ws[0]) + b * (w[1] - q.ws[1]), b * (w[0] - q.ws[0]) + c * (w[1] - q.ws[1])];
  let worst = 0;
  for (let i = 0; i < 2; i++) {
    const v = Math.abs(w[i]) > 1e-12 ? Math.abs(g[i] + lam * Math.sign(w[i])) : Math.max(0, Math.abs(g[i]) - lam);
    worst = Math.max(worst, v);
  }
  return worst;
}
export const l1 = (w: P2) => Math.abs(w[0]) + Math.abs(w[1]);
export const l2 = (w: P2) => Math.hypot(w[0], w[1]);

// ---------------------------------------------------------------- logistic regression (2 features)

export type LP = { x: number; y: number; label: number };
export const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
/** log(1 + e^z), computed without overflow. */
export const softplus = (z: number) => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)));
/** Mean binary cross-entropy (nats) of p = σ(w₁x + w₂y + b): mean of softplus(z) − label·z. */
export function logLoss(d: LP[], w: P2, b: number): number {
  return mean(d.map((p) => {
    const z = w[0] * p.x + w[1] * p.y + b;
    return softplus(z) - p.label * z;
  }));
}
/** Gradient of logLoss in (w₁, w₂, b): mean of (σ(z) − label)·(x, y, 1). */
export function logGrad(d: LP[], w: P2, b: number): [number, number, number] {
  let g0 = 0;
  let g1 = 0;
  let g2 = 0;
  for (const p of d) {
    const r = sigmoid(w[0] * p.x + w[1] * p.y + b) - p.label;
    g0 += r * p.x;
    g1 += r * p.y;
    g2 += r;
  }
  const n = d.length || 1;
  return [g0 / n, g1 / n, g2 / n];
}
export function logAccuracy(d: LP[], w: P2, b: number): number {
  if (!d.length) return NaN;
  return d.filter((p) => (w[0] * p.x + w[1] * p.y + b >= 0 ? 1 : 0) === p.label).length / d.length;
}
/** True when some line puts every label-1 point strictly on one side and every label-0 point on the other. */
export function linearlySeparable(d: LP[]): boolean {
  // perceptron with a margin-free check: runs to convergence if separable (bounded by many epochs)
  let w0 = 0;
  let w1 = 0;
  let b = 0;
  for (let e = 0; e < 2000; e++) {
    let mistakes = 0;
    for (const p of d) {
      const s = p.label ? 1 : -1;
      if (s * (w0 * p.x + w1 * p.y + b) <= 0) {
        w0 += s * p.x;
        w1 += s * p.y;
        b += s;
        mistakes++;
      }
    }
    if (!mistakes) return true;
  }
  return false;
}

/** Two seeded Gaussian blobs (labels 0/1) centred at ±c with spread s. */
export function twoBlobs(n: number, c: P2, s: number, seed = 5): LP[] {
  const r = makeRng(seed);
  return Array.from({ length: n }, (_, i) => {
    const k = i % 2;
    const sg = k ? 1 : -1;
    return { x: clamp(sg * c[0] + s * randn(r), -0.97, 0.97), y: clamp(sg * c[1] + s * randn(r), -0.97, 0.97), label: k };
  });
}

// ---------------------------------------------------------------- softmax with temperature

/** softmax(z / T), shifted by max for stability. */
export function softmaxT(z: number[], T = 1): number[] {
  const t = Math.max(T, 1e-9);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp((v - m) / t));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
/** Shannon entropy −Σ p log p (natural log by default; base 2 for bits). */
export function entropy(p: number[], base = Math.E): number {
  return 0 - p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0) / Math.log(base) + 0;
}
/** Cross-entropy loss −log p_k (nats). */
export const crossEntropy = (p: number[], k: number) => -Math.log(Math.max(p[k], 1e-300));
/** ∂(−log softmax(z/T)_k)/∂z = (p − e_k)/T. */
export const softmaxGrad = (p: number[], k: number, T = 1) => p.map((v, i) => (v - (i === k ? 1 : 0)) / T);
/** Inverse-CDF sample from a categorical distribution given u ∈ [0, 1). */
export function sampleCat(p: number[], u: number): number {
  let acc = 0;
  for (let i = 0; i < p.length; i++) {
    acc += p[i];
    if (u < acc) return i;
  }
  return p.length - 1;
}

// ---------------------------------------------------------------- feature scaling (ScalingZigzag)

/**
 * Population MSE of a 2-feature linear model when feature 2 is measured s times larger than its standardised
 * version: L(w) = (v − a)ᵀ C (v − a), v = (w₁, s w₂), C = [[1, ρ], [ρ, 1]], a = (1, 1).
 * Its Hessian is 2 D C D with D = diag(1, s); the minimum is w* = (1, 1/s) and L(w*) = 0.
 */
export function scaledQuad(s: number, rho: number) {
  const H: [number, number, number] = [2, 2 * rho * s, 2 * s * s];
  const f = (w: P2) => {
    const v0 = w[0] - 1;
    const v1 = s * w[1] - 1;
    return v0 * v0 + 2 * rho * v0 * v1 + v1 * v1;
  };
  const grad = (w: P2): P2 => {
    const v0 = w[0] - 1;
    const v1 = s * w[1] - 1;
    return [2 * (v0 + rho * v1), 2 * s * (rho * v0 + v1)];
  };
  const e = eig2(...H);
  return { H, f, grad, wstar: [1, 1 / s] as P2, lmax: e.l1, lmin: e.l2, kappa: e.l1 / e.l2, lrMax: 2 / e.l1, lrBest: 2 / (e.l1 + e.l2) };
}

/** Standardise columns: (x − mean)/sd (population sd); returns the scaled rows plus mean and sd per column. */
export function standardize(rows: number[][]) {
  const d = rows[0]?.length ?? 0;
  const mu = Array.from({ length: d }, (_, j) => mean(rows.map((r) => r[j])));
  const sd = mu.map((m, j) => Math.sqrt(mean(rows.map((r) => (r[j] - m) ** 2))) || 1);
  return { rows: rows.map((r) => r.map((v, j) => (v - mu[j]) / sd[j])), mu, sd };
}

/** Steps for GD with step η on a quadratic with curvatures λ to shrink the error by `tol` (∞ if unstable). */
export function quadSteps(lr: number, lambdas: number[], tol = 1e-3): number {
  const rate = Math.max(...lambdas.map((l) => Math.abs(1 - lr * l)));
  if (rate >= 1) return Infinity;
  if (rate === 0) return 1;
  return Math.ceil(Math.log(tol) / Math.log(rate));
}

export type { Rng };
