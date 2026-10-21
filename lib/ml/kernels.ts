// lib/ml/kernels.ts — the numeric core of the "kernels & probabilistic supervised learning" lessons (L11):
// support vector machines solved by SMO, kernels and explicit feature maps, Gaussian-process regression,
// maximum likelihood / MAP and GLMs fitted by IRLS, k-nearest neighbours with several metrics, and a
// multinomial naive Bayes text classifier. Pure functions, no DOM; every visual in
// components/visuals/ai/kernels/ calls into this file. Tests: tests/unit/ml-kernels.test.ts.
//
// SMO follows Platt (1998) for the analytic two-variable step and Keerthi, Shevade, Bhattacharyya &
// Murthy (2001) / Fan, Chen & Lin (2005, "WSS1", as in LIBSVM) for choosing the maximal violating pair.

export type Vec = readonly number[];

// ---------------------------------------------------------------- kernels

export type KernelSpec = { kind: "linear" } | { kind: "poly"; degree: number; c?: number } | { kind: "rbf"; gamma: number };

export const dot = (a: Vec, b: Vec) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
export const sqDist = (a: Vec, b: Vec) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return s;
};

/** k(a, b) for a kernel spec. linear a·b; poly (a·b + c)^d; rbf exp(−γ‖a − b‖²). */
export function kernel(spec: KernelSpec): (a: Vec, b: Vec) => number {
  if (spec.kind === "linear") return dot;
  if (spec.kind === "poly") {
    const c = spec.c ?? 1;
    return (a, b) => (dot(a, b) + c) ** spec.degree;
  }
  const g = spec.gamma;
  return (a, b) => Math.exp(-g * sqDist(a, b));
}

/** Gram matrix K[i][j] = k(xᵢ, xⱼ). */
export function gram(X: readonly Vec[], spec: KernelSpec): number[][] {
  const k = kernel(spec);
  const n = X.length;
  const K = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = i; j < n; j++) {
      const v = k(X[i], X[j]);
      K[i][j] = v;
      K[j][i] = v;
    }
  return K;
}

/** Explicit degree-2 feature map with φ(a)·φ(b) = (a·b)² for 2D inputs: (x², √2·xy, y²). */
export const phiQuad = ([x, y]: Vec): [number, number, number] => [x * x, Math.SQRT2 * x * y, y * y];

/** The "lift" used for rings: (x, y) ↦ (x, y, x² + y²). A plane in this space is a circle in the plane. */
export const liftRadial = ([x, y]: Vec): [number, number, number] => [x, y, x * x + y * y];

// ---------------------------------------------------------------- SVM by SMO

/**
 * Soft-margin SVM dual: minimise ½ Σᵢⱼ αᵢαⱼyᵢyⱼKᵢⱼ − Σᵢ αᵢ subject to 0 ≤ αᵢ ≤ C and Σᵢ αᵢyᵢ = 0, labels ±1.
 * State keeps α and F_t = Σₖ αₖyₖKₖₜ − y_t (the error without the bias), updated incrementally.
 */
export type SmoState = { alpha: Float64Array; F: Float64Array; iter: number; gap: number; done: boolean; last: [number, number] | null };

export function smoInit(y: Vec): SmoState {
  const n = y.length;
  const F = new Float64Array(n);
  for (let t = 0; t < n; t++) F[t] = -y[t];
  return { alpha: new Float64Array(n), F, iter: 0, gap: Infinity, done: n < 2 || !y.some((v) => v > 0) || !y.some((v) => v < 0), last: null };
}

const inUp = (a: number, y: number, C: number, e: number) => (y > 0 ? a < C - e : a > e);
const inLow = (a: number, y: number, C: number, e: number) => (y > 0 ? a > e : a < C - e);

/** Maximal violating pair (i ∈ I_up minimising F, j ∈ I_low maximising F) and the KKT gap max F_low − min F_up. */
export function violatingPair(s: SmoState, y: Vec, C: number): { i: number; j: number; gap: number } {
  let i = -1;
  let j = -1;
  let lo = Infinity;
  let hi = -Infinity;
  const eps = 1e-12 * Math.max(1, C);
  for (let t = 0; t < y.length; t++) {
    const a = s.alpha[t];
    if (inUp(a, y[t], C, eps) && s.F[t] < lo) {
      lo = s.F[t];
      i = t;
    }
    if (inLow(a, y[t], C, eps) && s.F[t] > hi) {
      hi = s.F[t];
      j = t;
    }
  }
  return { i, j, gap: i < 0 || j < 0 ? 0 : hi - lo };
}

/** One SMO step: pick the maximal violating pair and solve its 2-variable sub-problem exactly (mutates s). */
export function smoStep(s: SmoState, K: readonly (readonly number[])[], y: Vec, C: number, tol = 1e-3): SmoState {
  if (s.done) return s;
  const { i: a, j: b, gap } = violatingPair(s, y, C);
  s.gap = gap;
  if (a < 0 || b < 0 || gap < tol) {
    s.done = true;
    return s;
  }
  const eta = Math.max(1e-12, K[a][a] + K[b][b] - 2 * K[a][b]);
  const aa = s.alpha[a];
  const ab = s.alpha[b];
  const [L, H] = y[a] !== y[b] ? [Math.max(0, ab - aa), Math.min(C, C + ab - aa)] : [Math.max(0, aa + ab - C), Math.min(C, aa + ab)];
  let nb = ab + (y[b] * (s.F[a] - s.F[b])) / eta;
  nb = Math.min(H, Math.max(L, nb));
  const na = aa + y[a] * y[b] * (ab - nb);
  const da = na - aa;
  const db = nb - ab;
  s.alpha[a] = na;
  s.alpha[b] = nb;
  for (let t = 0; t < y.length; t++) s.F[t] += y[a] * da * K[a][t] + y[b] * db * K[b][t];
  s.iter++;
  s.last = [a, b];
  return s;
}

/** Bias from the KKT conditions: −F averaged over free support vectors, else the midpoint of the feasible interval. */
export function smoBias(s: SmoState, y: Vec, C: number): number {
  let sum = 0;
  let m = 0;
  const e = 1e-8 * Math.max(1, C);
  for (let t = 0; t < y.length; t++)
    if (s.alpha[t] > e && s.alpha[t] < C - e) {
      sum += -s.F[t];
      m++;
    }
  if (m) return sum / m;
  const { i, j } = violatingPair(s, y, C);
  if (i < 0 || j < 0) return 0;
  return -(s.F[i] + s.F[j]) / 2;
}

export type SvmModel = {
  alpha: number[];
  b: number;
  X: Vec[];
  y: number[];
  C: number;
  spec: KernelSpec;
  iter: number;
  converged: boolean;
  /** indices with α > 0 */
  sv: number[];
};

/** Train an SVM by SMO. Labels must be ±1 (0/1 are mapped: 0 → −1). */
export function trainSvm(X: readonly Vec[], labels: Vec, C: number, spec: KernelSpec = { kind: "linear" }, { tol = 1e-3, maxIter = 50_000 } = {}): SvmModel {
  const y = labels.map((v) => (v > 0 ? 1 : -1));
  const K = gram(X, spec);
  const s = smoInit(y);
  while (!s.done && s.iter < maxIter) smoStep(s, K, y, C, tol);
  return modelFrom(s, X, y, C, spec);
}

export function modelFrom(s: SmoState, X: readonly Vec[], y: Vec, C: number, spec: KernelSpec): SvmModel {
  const alpha = Array.from(s.alpha);
  const sv = alpha.map((a, i) => [a, i] as const).filter(([a]) => a > 1e-8 * Math.max(1, C)).map(([, i]) => i);
  return { alpha, b: smoBias(s, y, C), X: X.slice(), y: y.slice(), C, spec, iter: s.iter, converged: s.done, sv };
}

/** Decision value f(x) = Σ αᵢyᵢk(xᵢ, x) + b. */
export function svmDecision(m: SvmModel, x: Vec): number {
  const k = kernel(m.spec);
  let f = m.b;
  for (const i of m.sv) f += m.alpha[i] * m.y[i] * k(m.X[i], x);
  return f;
}

/** Primal weights w = Σ αᵢyᵢxᵢ (linear kernel only). */
export function svmWeights(m: SvmModel): number[] {
  const d = m.X[0]?.length ?? 2;
  const w = new Array<number>(d).fill(0);
  for (const i of m.sv) for (let q = 0; q < d; q++) w[q] += m.alpha[i] * m.y[i] * m.X[i][q];
  return w;
}

/** Margin width 2/‖w‖ in the feature space (‖w‖² = αᵀQα). */
export function svmMargin(m: SvmModel): number {
  const k = kernel(m.spec);
  let w2 = 0;
  for (const i of m.sv) for (const j of m.sv) w2 += m.alpha[i] * m.alpha[j] * m.y[i] * m.y[j] * k(m.X[i], m.X[j]);
  return w2 > 0 ? 2 / Math.sqrt(w2) : Infinity;
}

/** Dual objective Σα − ½αᵀQα (maximised) and primal ½‖w‖² + C Σ hinge (minimised); equal at the optimum. */
export function svmObjectives(m: SvmModel): { dual: number; primal: number; hinge: number } {
  const k = kernel(m.spec);
  let w2 = 0;
  for (const i of m.sv) for (const j of m.sv) w2 += m.alpha[i] * m.alpha[j] * m.y[i] * m.y[j] * k(m.X[i], m.X[j]);
  const sa = m.alpha.reduce((s, a) => s + a, 0);
  const hinge = m.X.reduce((s, x, i) => s + Math.max(0, 1 - m.y[i] * svmDecision(m, x)), 0);
  return { dual: sa - w2 / 2, primal: w2 / 2 + m.C * hinge, hinge };
}

/** Largest violation of the KKT conditions (0 at the exact optimum). */
export function kktViolation(m: SvmModel): number {
  const e = 1e-8 * Math.max(1, m.C);
  let worst = Math.abs(m.alpha.reduce((s, a, i) => s + a * m.y[i], 0));
  m.X.forEach((x, i) => {
    const yf = m.y[i] * svmDecision(m, x);
    const a = m.alpha[i];
    const v = a <= e ? Math.max(0, 1 - yf) : a >= m.C - e ? Math.max(0, yf - 1) : Math.abs(yf - 1);
    worst = Math.max(worst, v);
  });
  return worst;
}

// ---------------------------------------------------------------- dense linear algebra helpers

/** Cholesky A = L Lᵀ (lower). Adds `jitter` to the diagonal; throws if not positive definite. */
export function cholesky(A: readonly (readonly number[])[], jitter = 0): number[][] {
  const n = A.length;
  const L = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i][j] + (i === j ? jitter : 0);
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (s <= 0) throw new Error("matrix not positive definite");
        L[i][i] = Math.sqrt(s);
      } else L[i][j] = s / L[j][j];
    }
  return L;
}

/** Solve L x = b (forward). */
export function forwardSub(L: readonly (readonly number[])[], b: Vec): number[] {
  const x = new Array<number>(b.length);
  for (let i = 0; i < b.length; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i][k] * x[k];
    x[i] = s / L[i][i];
  }
  return x;
}

/** Solve Lᵀ x = b (backward). */
export function backSub(L: readonly (readonly number[])[], b: Vec): number[] {
  const n = b.length;
  const x = new Array<number>(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k];
    x[i] = s / L[i][i];
  }
  return x;
}

/** Cholesky with growing jitter until it succeeds (for nearly singular covariances). */
export function safeCholesky(A: readonly (readonly number[])[], start = 1e-10): { L: number[][]; jitter: number } {
  let j = 0;
  for (let t = 0; t < 12; t++) {
    try {
      return { L: cholesky(A, j), jitter: j };
    } catch {
      j = j ? j * 10 : start;
    }
  }
  throw new Error("covariance could not be factorised");
}

// ---------------------------------------------------------------- Gaussian processes (1D inputs)

export type GPKernel = "rbf" | "matern32" | "periodic";
export type GPParams = { kernel?: GPKernel; ell: number; sf2?: number; sn2?: number; period?: number };

/** Covariance k(a, b) for 1D inputs. sf2 = signal variance; ell = length-scale. */
export function gpCov(a: number, b: number, { kernel: kind = "rbf", ell, sf2 = 1, period = 1 }: GPParams): number {
  const r = Math.abs(a - b);
  if (kind === "matern32") {
    const s = (Math.sqrt(3) * r) / ell;
    return sf2 * (1 + s) * Math.exp(-s);
  }
  if (kind === "periodic") return sf2 * Math.exp((-2 * Math.sin((Math.PI * r) / period) ** 2) / (ell * ell));
  return sf2 * Math.exp((-r * r) / (2 * ell * ell));
}

export type GPPosterior = {
  mean: number[];
  /** posterior variance of f at each query (without observation noise) */
  variance: number[];
  /** full posterior covariance of f at the queries */
  cov: number[][];
  /** log marginal likelihood log p(y | X, θ) */
  lml: number;
};

/**
 * Exact GP regression posterior with zero prior mean: m = K*ᵀ(K + σₙ²I)⁻¹y, Σ = K** − K*ᵀ(K + σₙ²I)⁻¹K*,
 * via the Cholesky factor of K + σₙ²I (Rasmussen & Williams 2006, Algorithm 2.1).
 */
export function gpPosterior(X: Vec, y: Vec, Q: Vec, p: GPParams): GPPosterior {
  const sn2 = p.sn2 ?? 1e-4;
  const n = X.length;
  const m = Q.length;
  const Kss = Q.map((a) => Q.map((b) => gpCov(a, b, p)));
  if (!n) return { mean: new Array(m).fill(0), variance: Kss.map((r, i) => r[i]), cov: Kss, lml: 0 };
  const K = X.map((a, i) => X.map((b, j) => gpCov(a, b, p) + (i === j ? sn2 : 0)));
  const { L } = safeCholesky(K);
  const alpha = backSub(L, forwardSub(L, y));
  const Ks = Q.map((q) => X.map((x) => gpCov(x, q, p))); // m × n
  const mean = Ks.map((row) => dot(row, alpha));
  const V = Ks.map((row) => forwardSub(L, row)); // m × n, columns of L⁻¹K*
  const cov = Kss.map((r, i) => r.map((v, j) => v - dot(V[i], V[j])));
  const variance = cov.map((r, i) => Math.max(0, r[i]));
  let logdet = 0;
  for (let i = 0; i < n; i++) logdet += Math.log(L[i][i]);
  const lml = -0.5 * dot(y, alpha) - logdet - (n / 2) * Math.log(2 * Math.PI);
  return { mean, variance, cov, lml };
}

/** Log marginal likelihood only (cheap: n×n). */
export function gpLogMarginal(X: Vec, y: Vec, p: GPParams): number {
  const n = X.length;
  if (!n) return 0;
  const sn2 = p.sn2 ?? 1e-4;
  const K = X.map((a, i) => X.map((b, j) => gpCov(a, b, p) + (i === j ? sn2 : 0)));
  const { L } = safeCholesky(K);
  const alpha = backSub(L, forwardSub(L, y));
  let logdet = 0;
  for (let i = 0; i < n; i++) logdet += Math.log(L[i][i]);
  return -0.5 * dot(y, alpha) - logdet - (n / 2) * Math.log(2 * Math.PI);
}

/** Length-scale with the highest marginal likelihood on a log grid (type-II maximum likelihood). */
export function gpFitEll(X: Vec, y: Vec, p: Omit<GPParams, "ell">, lo = 0.03, hi = 3, steps = 60): number {
  let best = lo;
  let bv = -Infinity;
  for (let s = 0; s <= steps; s++) {
    const ell = lo * (hi / lo) ** (s / steps);
    const v = gpLogMarginal(X, y, { ...p, ell });
    if (v > bv) {
      bv = v;
      best = ell;
    }
  }
  return best;
}

/** Sample f = m + L z with z ~ N(0, I); `z` is supplied so animations can rotate it smoothly. */
export function gpSample(mean: Vec, Lpost: readonly (readonly number[])[], z: Vec): number[] {
  return mean.map((mu, i) => {
    let s = mu;
    const row = Lpost[i];
    for (let k = 0; k <= i; k++) s += row[k] * z[k];
    return s;
  });
}

// ---------------------------------------------------------------- MLE, MAP and GLMs

/** Coin with h heads in n flips and a Beta(a, b) prior: MLE, MAP (posterior mode) and posterior mean. */
export function coinEstimates(h: number, n: number, a = 1, b = 1): { mle: number; map: number; mean: number } {
  const mle = n ? h / n : NaN;
  const den = n + a + b - 2;
  const map = den > 0 ? Math.min(1, Math.max(0, (h + a - 1) / den)) : NaN;
  return { mle, map, mean: (h + a) / (n + a + b) };
}

/** log Γ via Lanczos (g = 7). */
export function lgamma(z: number): number {
  const g = 7;
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * z))) - lgamma(1 - z);
  z -= 1;
  let x = c[0];
  for (let i = 1; i < g + 2; i++) x += c[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

/** Beta(a, b) density at p. */
export function betaPdf(p: number, a: number, b: number): number {
  if (p <= 0 || p >= 1) return (p === 0 && a === 1) || (p === 1 && b === 1) ? Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b)) : 0;
  return Math.exp((a - 1) * Math.log(p) + (b - 1) * Math.log(1 - p) + lgamma(a + b) - lgamma(a) - lgamma(b));
}

export type Family = "gaussian" | "bernoulli" | "poisson";

/** Mean function (inverse canonical link): identity, logistic, exp. */
export const glmMean = (f: Family, eta: number) => (f === "gaussian" ? eta : f === "bernoulli" ? 1 / (1 + Math.exp(-eta)) : Math.exp(Math.min(30, eta)));

/** Log-likelihood of one observation y given η (Gaussian with σ² = 1; full normalising constants). */
function llTerm(f: Family, y: number, eta: number): number {
  if (f === "gaussian") return -0.5 * (y - eta) ** 2 - 0.5 * Math.log(2 * Math.PI);
  if (f === "bernoulli") return y * eta - (eta > 30 ? eta : Math.log1p(Math.exp(eta)));
  return y * eta - Math.exp(Math.min(30, eta)) - lgamma(y + 1);
}

/** Log-likelihood ℓ(β₀, β₁) of a 1-feature GLM, minus the Gaussian prior penalty ½λ‖β‖² when λ > 0 (log-posterior). */
export function glmLogLik(f: Family, x: Vec, y: Vec, b0: number, b1: number, lambda = 0): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += llTerm(f, y[i], b0 + b1 * x[i]);
  return s - 0.5 * lambda * (b0 * b0 + b1 * b1);
}

/** Gradient of the (penalised) log-likelihood: Σ (yᵢ − μᵢ)·(1, xᵢ) − λβ. */
export function glmGradient(f: Family, x: Vec, y: Vec, b: [number, number], lambda = 0): [number, number] {
  let g0 = -lambda * b[0];
  let g1 = -lambda * b[1];
  for (let i = 0; i < x.length; i++) {
    const r = y[i] - glmMean(f, b[0] + b[1] * x[i]);
    g0 += r;
    g1 += r * x[i];
  }
  return [g0, g1];
}

/**
 * Fit a canonical-link GLM by IRLS = Newton's method on the log-likelihood (Nelder & Wedderburn 1972).
 * λ > 0 adds a Gaussian prior N(0, λ⁻¹I) on β, giving the MAP estimate. Returns the path of iterates.
 */
export function glmIRLS(f: Family, x: Vec, y: Vec, lambda = 0, { iters = 25, start = [0, 0] as [number, number], tol = 1e-10 } = {}): { beta: [number, number]; path: [number, number][]; converged: boolean } {
  let b: [number, number] = [start[0], start[1]];
  const path: [number, number][] = [[...b]];
  for (let t = 0; t < iters; t++) {
    let h00 = lambda;
    let h01 = 0;
    let h11 = lambda;
    for (let i = 0; i < x.length; i++) {
      const mu = glmMean(f, b[0] + b[1] * x[i]);
      const w = f === "gaussian" ? 1 : f === "bernoulli" ? mu * (1 - mu) : mu; // Var(y)/dispersion = dμ/dη for canonical links
      h00 += w;
      h01 += w * x[i];
      h11 += w * x[i] * x[i];
    }
    const g = glmGradient(f, x, y, b, lambda);
    const det = h00 * h11 - h01 * h01;
    if (!(Math.abs(det) > 1e-14)) return { beta: b, path, converged: false };
    const step: [number, number] = [(h11 * g[0] - h01 * g[1]) / det, (-h01 * g[0] + h00 * g[1]) / det];
    // damp huge steps (separable data drive the logistic MLE to infinity)
    const len = Math.hypot(step[0], step[1]);
    const sc = len > 4 ? 4 / len : 1;
    b = [b[0] + sc * step[0], b[1] + sc * step[1]];
    path.push([...b]);
    if (len < tol) return { beta: b, path, converged: true };
  }
  return { beta: b, path, converged: false };
}

// ---------------------------------------------------------------- k-nearest neighbours

export type Metric = "l2" | "l1" | "linf";
export type LPt = { x: number; y: number; label: number };

export const distance = (m: Metric, ax: number, ay: number, bx: number, by: number) => {
  const dx = Math.abs(ax - bx);
  const dy = Math.abs(ay - by);
  return m === "l1" ? dx + dy : m === "linf" ? Math.max(dx, dy) : Math.hypot(dx, dy);
};

/** Indices of the k nearest points to (x, y) (ties by index), with their distances, and per-class vote counts. */
export function knnQuery(pts: readonly LPt[], x: number, y: number, k: number, metric: Metric = "l2", classes = 2, skip = -1) {
  const d = pts.map((p, i) => [i === skip ? Infinity : distance(metric, p.x, p.y, x, y), i] as const).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const kk = Math.min(k, pts.length - (skip >= 0 ? 1 : 0));
  const idx = d.slice(0, Math.max(0, kk)).map((e) => e[1]);
  const votes = new Array<number>(classes).fill(0);
  for (const i of idx) votes[pts[i].label]++;
  // majority; ties broken by the class of the nearest neighbour among the tied classes
  const top = Math.max(...votes);
  const tied = votes.map((v, c) => (v === top ? c : -1)).filter((c) => c >= 0);
  const pred = tied.length === 1 ? tied[0] : (idx.map((i) => pts[i].label).find((l) => tied.includes(l)) ?? tied[0]);
  return { idx, dist: d.slice(0, Math.max(0, kk)).map((e) => e[0]), votes, pred, radius: kk ? d[kk - 1][0] : 0 };
}

/** n×n prediction grid (row-major, top row first): binary → share of class-1 votes; multi-class → class + share. */
export function knnRegionGrid(pts: readonly LPt[], n: number, k: number, metric: Metric = "l2", classes = 2): Float32Array {
  const out = new Float32Array(n * n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const x = -1 + (2 * (i + 0.5)) / n;
      const y = 1 - (2 * (j + 0.5)) / n;
      const q = knnQuery(pts, x, y, k, metric, classes);
      const kk = Math.max(1, q.idx.length);
      // nudge exact ties toward the predicted class so the painted region matches the prediction
      if (classes === 2) out[j * n + i] = q.votes[1] / kk + (q.votes[0] === q.votes[1] ? (q.pred ? 0.01 : -0.01) : 0);
      else out[j * n + i] = q.pred + Math.min(0.999, q.votes[q.pred] / kk);
    }
  return out;
}

/** Leave-one-out error rate for each k = 1..kMax. */
export function knnLooCurve(pts: readonly LPt[], kMax: number, metric: Metric = "l2", classes = 2): number[] {
  const out: number[] = [];
  for (let k = 1; k <= kMax; k++) {
    let wrong = 0;
    pts.forEach((p, i) => {
      if (knnQuery(pts, p.x, p.y, k, metric, classes, i).pred !== p.label) wrong++;
    });
    out.push(pts.length ? wrong / pts.length : 0);
  }
  return out;
}

// ---------------------------------------------------------------- multinomial naive Bayes

export type NBModel = { classes: string[]; vocab: string[]; counts: number[][]; docs: number[]; alpha: number };

/** Train from labelled token lists. counts[c][w] = occurrences of word w in class c. */
export function nbTrain(docs: readonly { tokens: readonly string[]; label: number }[], classes: string[], alpha = 1, vocab?: string[]): NBModel {
  const V = vocab ?? [...new Set(docs.flatMap((d) => d.tokens))].sort();
  const at = new Map(V.map((w, i) => [w, i]));
  const counts = classes.map(() => new Array<number>(V.length).fill(0));
  const nd = classes.map(() => 0);
  for (const d of docs) {
    nd[d.label]++;
    for (const t of d.tokens) {
      const w = at.get(t);
      if (w !== undefined) counts[d.label][w]++;
    }
  }
  return { classes, vocab: V, counts, docs: nd, alpha };
}

/** P(word | class) with additive (Laplace / Lidstone) smoothing α. */
export function nbWordProb(m: NBModel, c: number, w: number): number {
  const total = m.counts[c].reduce((s, v) => s + v, 0);
  const den = total + m.alpha * m.vocab.length;
  return den > 0 ? (m.counts[c][w] + m.alpha) / den : 0;
}

/** Class prior P(c) = docs in c / all docs (uniform when untrained). */
export function nbPrior(m: NBModel, c: number): number {
  const all = m.docs.reduce((s, v) => s + v, 0);
  return all ? m.docs[c] / all : 1 / m.classes.length;
}

/**
 * Posterior over classes for a token list: log P(c) + Σ log P(wₜ | c), normalised with log-sum-exp.
 * Unknown words are ignored. A zero probability (α = 0) gives −∞ for that class.
 */
export function nbPosterior(m: NBModel, tokens: readonly string[]): { logScore: number[]; posterior: number[]; perToken: number[][] } {
  const at = new Map(m.vocab.map((w, i) => [w, i]));
  const perToken: number[][] = [];
  const logScore = m.classes.map((_, c) => Math.log(nbPrior(m, c)));
  for (const t of tokens) {
    const w = at.get(t);
    const row = m.classes.map((_, c) => (w === undefined ? 0 : Math.log(nbWordProb(m, c, w))));
    perToken.push(row);
    row.forEach((v, c) => (logScore[c] += v));
  }
  const mx = Math.max(...logScore);
  if (!Number.isFinite(mx)) return { logScore, posterior: m.classes.map(() => 1 / m.classes.length), perToken };
  const ex = logScore.map((v) => Math.exp(v - mx));
  const z = ex.reduce((s, v) => s + v, 0);
  return { logScore, posterior: ex.map((v) => v / z), perToken };
}
