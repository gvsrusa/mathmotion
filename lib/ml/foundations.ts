// Pure maths for the ML-foundations lessons (L11, ml-foundations track): losses and robust line fits,
// polynomial fits and the bias–variance decomposition, k-fold cross-validation, classification metrics
// (confusion matrix, ROC, PR, AUC), random-feature regression for double descent, k-NN with
// train/validation/test splits, and exact shattering checks for half-planes and rectangles.
// Everything random goes through the seeded PRNG in lib/math/probability so runs are reproducible.
import { makeRng, choose, type Rng } from "@/lib/math/probability";

export { makeRng, type Rng };
export type P2 = [number, number];

// ---------- small linear algebra ----------

/** Solve A x = b by Gaussian elimination with partial pivoting (A is copied, not mutated). */
export function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    const d = M[c][c] || 1e-300;
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / d;
      if (f === 0) continue;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / (M[r][r] || 1e-300);
  }
  return x;
}

export const mean = (v: number[]) => (v.length ? v.reduce((s, x) => s + x, 0) / v.length : NaN);
export const sd = (v: number[]) => {
  const m = mean(v);
  return v.length > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1)) : 0;
};
export const mseOf = (pred: number[], y: number[]) => mean(pred.map((p, i) => (p - y[i]) ** 2));

/** Fisher–Yates permutation of 0..n−1. */
export function permutation(n: number, rng: Rng): number[] {
  const p = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    [p[i], p[j]] = [p[j], p[i]];
  }
  return p;
}

// ---------- losses ----------

export type RegLoss = "mse" | "mae" | "huber";
export type ClsLoss = "zeroOne" | "hinge" | "log";

/** Regression loss of one residual r = y − ŷ. Squared r², absolute |r|, Huber ½r² (|r| ≤ δ) else δ(|r| − ½δ). */
export function regLoss(name: RegLoss, r: number, delta = 1): number {
  const a = Math.abs(r);
  if (name === "mse") return r * r;
  if (name === "mae") return a;
  return a <= delta ? 0.5 * r * r : delta * (a - 0.5 * delta);
}

/** d loss / d r: the "pull" a point exerts on the fit. */
export function regLossGrad(name: RegLoss, r: number, delta = 1): number {
  if (name === "mse") return 2 * r;
  if (name === "mae") return Math.sign(r);
  return Math.abs(r) <= delta ? r : delta * Math.sign(r);
}

/** Classification loss of a margin m = y·f(x) with y ∈ {−1, +1}. Log-loss uses the natural log: ln(1 + e^(−m)). */
export function clsLoss(name: ClsLoss, m: number): number {
  if (name === "zeroOne") return m <= 0 ? 1 : 0;
  if (name === "hinge") return Math.max(0, 1 - m);
  // stable softplus(−m)
  return m > 0 ? Math.log1p(Math.exp(-m)) : -m + Math.log1p(Math.exp(m));
}

export type Line = { a: number; b: number }; // y = a + b x

/** Least-squares line. */
export function fitLineMSE(x: number[], y: number[]): Line {
  const mx = mean(x);
  const my = mean(y);
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < x.length; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
  }
  const b = sxx > 0 ? sxy / sxx : 0;
  return { a: my - b * mx, b };
}

const sumLoss = (name: RegLoss, l: Line, x: number[], y: number[], delta: number) =>
  x.reduce((s, xi, i) => s + regLoss(name, y[i] - (l.a + l.b * xi), delta), 0);

/** Least-absolute-deviations line, exact: some optimal line passes through two data points (LP vertex). O(n³). */
export function fitLineMAE(x: number[], y: number[]): Line {
  let best = fitLineMSE(x, y);
  let bestL = sumLoss("mae", best, x, y, 1);
  for (let i = 0; i < x.length; i++)
    for (let j = i + 1; j < x.length; j++) {
      if (x[i] === x[j]) continue;
      const b = (y[j] - y[i]) / (x[j] - x[i]);
      const l = { a: y[i] - b * x[i], b };
      const L = sumLoss("mae", l, x, y, 1);
      if (L < bestL - 1e-12) {
        best = l;
        bestL = L;
      }
    }
  return best;
}

/** Huber line by iteratively reweighted least squares (weights min(1, δ/|r|)), started from the LAD line. */
export function fitLineHuber(x: number[], y: number[], delta = 1, iters = 200): Line {
  let l = fitLineMAE(x, y);
  for (let t = 0; t < iters; t++) {
    let sw = 0, swx = 0, swy = 0, swxx = 0, swxy = 0;
    for (let i = 0; i < x.length; i++) {
      const r = Math.abs(y[i] - (l.a + l.b * x[i]));
      const w = r <= delta ? 1 : delta / r;
      sw += w; swx += w * x[i]; swy += w * y[i]; swxx += w * x[i] * x[i]; swxy += w * x[i] * y[i];
    }
    const det = sw * swxx - swx * swx;
    if (Math.abs(det) < 1e-14) break;
    const b = (sw * swxy - swx * swy) / det;
    const a = (swy - b * swx) / sw;
    const done = Math.abs(a - l.a) + Math.abs(b - l.b) < 1e-12;
    l = { a, b };
    if (done) break;
  }
  return l;
}

export function fitLine(name: RegLoss, x: number[], y: number[], delta = 1): Line {
  return name === "mse" ? fitLineMSE(x, y) : name === "mae" ? fitLineMAE(x, y) : fitLineHuber(x, y, delta);
}

// ---------- 1-D regression data and polynomial fits ----------

/** The hidden "true rule" used by the regression lessons, on x ∈ [−1, 1]. */
export const wave = (x: number) => Math.sin(2.6 * x) * 0.9 + 0.25 * x;

/**
 * n points spread across [−1, 1] (an even grid, each x jittered inside its own cell by up to `jitter` of the cell
 * width, so points never pile up) with y = f(x) + N(0, noise²). jitter = 1 gives stratified uniform sampling.
 */
export function sampleData(rng: Rng, n: number, noise: number, f: (x: number) => number = wave, jitter = 0.8) {
  const x = Array.from({ length: n }, (_, i) => -1 + (2 * (i + 0.5 + jitter * (rng.next() - 0.5))) / n);
  const y = x.map((v) => f(v) + noise * rng.normal());
  return { x, y };
}

/** Legendre polynomials P₀..P_d at x (well conditioned on [−1, 1]). */
export function legendre(x: number, d: number): number[] {
  const p = [1, x];
  for (let k = 1; k < d; k++) p.push(((2 * k + 1) * x * p[k] - k * p[k - 1]) / (k + 1));
  return p.slice(0, d + 1);
}

/** Least-squares polynomial of degree d (Legendre coefficients); a tiny ridge keeps d ≥ n − 1 solvable (min-norm-ish). */
export function polyFit(x: number[], y: number[], d: number, ridge = 1e-9): number[] {
  const m = d + 1;
  const A = Array.from({ length: m }, () => new Array<number>(m).fill(0));
  const v = new Array<number>(m).fill(0);
  for (let i = 0; i < x.length; i++) {
    const p = legendre(x[i], d);
    for (let r = 0; r < m; r++) {
      v[r] += p[r] * y[i];
      for (let c = 0; c < m; c++) A[r][c] += p[r] * p[c];
    }
  }
  for (let r = 0; r < m; r++) A[r][r] += ridge;
  return solve(A, v);
}

export function polyEval(c: number[], x: number): number {
  const p = legendre(x, c.length - 1);
  return c.reduce((s, ci, i) => s + ci * p[i], 0);
}

export const grid = (n: number, a = -1, b = 1) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));

export type BV = { degree: number; bias2: number; variance: number; noise2: number; test: number; train: number };

/**
 * Monte-Carlo bias–variance decomposition for polynomial fits of `degree` to n noisy samples of `wave`.
 * bias² and variance are averaged over a uniform grid on [−1, 1]; expected test error = bias² + variance + σ².
 */
export function biasVariance(degree: number, opts: { n?: number; noise?: number; trials?: number; seed?: number; points?: number } = {}): BV {
  const { n = 14, noise = 0.3, trials = 80, seed = 7, points = 41 } = opts;
  const rng = makeRng(seed);
  const xs = grid(points);
  const preds: number[][] = [];
  let train = 0;
  for (let t = 0; t < trials; t++) {
    const d = sampleData(rng, n, noise);
    const c = polyFit(d.x, d.y, degree);
    preds.push(xs.map((x) => polyEval(c, x)));
    train += mseOf(d.x.map((x) => polyEval(c, x)), d.y);
  }
  let bias2 = 0;
  let variance = 0;
  xs.forEach((x, j) => {
    const col = preds.map((p) => p[j]);
    const m = mean(col);
    bias2 += (m - wave(x)) ** 2;
    variance += col.reduce((s, v) => s + (v - m) ** 2, 0) / trials;
  });
  bias2 /= xs.length;
  variance /= xs.length;
  const noise2 = noise * noise;
  return { degree, bias2, variance, noise2, test: bias2 + variance + noise2, train: train / trials };
}

// ---------- cross-validation ----------

/** Fold label (0..k−1) for each of n points; `order` (a permutation) decides which points share a fold. */
export function foldAssign(n: number, k: number, order?: number[]): number[] {
  const o = order ?? Array.from({ length: n }, (_, i) => i);
  const f = new Array<number>(n).fill(0);
  o.forEach((idx, pos) => (f[idx] = Math.floor((pos * k) / n)));
  return f;
}

export type CV = { fold: number[]; scores: number[]; mean: number; sd: number };

/** k-fold CV score (validation MSE per fold) of a degree-d polynomial. */
export function cvPoly(x: number[], y: number[], d: number, fold: number[], k: number): CV {
  const scores: number[] = [];
  for (let f = 0; f < k; f++) {
    const tx: number[] = [], ty: number[] = [], vx: number[] = [], vy: number[] = [];
    x.forEach((xi, i) => (fold[i] === f ? (vx.push(xi), vy.push(y[i])) : (tx.push(xi), ty.push(y[i]))));
    if (!vx.length) continue;
    const c = polyFit(tx, ty, d);
    scores.push(mseOf(vx.map((v) => polyEval(c, v)), vy));
  }
  return { fold, scores, mean: mean(scores), sd: sd(scores) };
}

// ---------- classification metrics ----------

export type Confusion = { tp: number; fp: number; tn: number; fn: number };

/** Predict "positive" when score ≥ t. labels: 1 positive, 0 negative. */
export function confusion(scores: number[], labels: number[], t: number): Confusion {
  const c = { tp: 0, fp: 0, tn: 0, fn: 0 };
  scores.forEach((s, i) => {
    const pred = s >= t;
    if (labels[i]) {
      if (pred) c.tp++;
      else c.fn++;
    } else if (pred) c.fp++;
    else c.tn++;
  });
  return c;
}

/** Precision is defined as 1 when nothing is predicted positive (the usual convention for PR curves). */
export function rates(c: Confusion) {
  const P = c.tp + c.fn;
  const N = c.fp + c.tn;
  const precision = c.tp + c.fp ? c.tp / (c.tp + c.fp) : 1;
  const recall = P ? c.tp / P : 0;
  const fpr = N ? c.fp / N : 0;
  const accuracy = (c.tp + c.tn) / Math.max(1, P + N);
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  return { precision, recall, tpr: recall, fpr, accuracy, f1, specificity: 1 - fpr };
}

/** Distinct thresholds from high to low, each a score value (plus +∞ first). */
function thresholds(scores: number[]) {
  return [Infinity, ...[...new Set(scores)].sort((a, b) => b - a)];
}

/** ROC curve as [fpr, tpr] points from (0,0) to (1,1); ties are stepped together (diagonal segment). */
export function rocCurve(scores: number[], labels: number[]): P2[] {
  return thresholds(scores).map((t) => {
    const r = rates(confusion(scores, labels, t));
    return [r.fpr, r.tpr];
  });
}

/** PR curve as [recall, precision] points, threshold high → low. */
export function prCurve(scores: number[], labels: number[]): P2[] {
  return thresholds(scores).map((t) => {
    const r = rates(confusion(scores, labels, t));
    return [r.recall, r.precision];
  });
}

/** Trapezoid area under a curve given as points sorted by x. */
export function trapezoid(pts: P2[]): number {
  let a = 0;
  for (let i = 1; i < pts.length; i++) a += (pts[i][0] - pts[i - 1][0]) * (pts[i][1] + pts[i - 1][1]) * 0.5;
  return a;
}

/** AUC as P(score of a random positive > score of a random negative), ties counted ½ (Mann–Whitney U / mn). */
export function aucRank(scores: number[], labels: number[]): number {
  const pos = scores.filter((_, i) => labels[i]);
  const neg = scores.filter((_, i) => !labels[i]);
  let u = 0;
  for (const p of pos) for (const q of neg) u += p > q ? 1 : p === q ? 0.5 : 0;
  return u / (pos.length * neg.length);
}

/** Average precision: Σ (R_k − R_{k−1}) · P_k over thresholds high → low. */
export function averagePrecision(scores: number[], labels: number[]): number {
  const pr = prCurve(scores, labels);
  let ap = 0;
  for (let i = 1; i < pr.length; i++) ap += (pr[i][0] - pr[i - 1][0]) * pr[i][1];
  return ap;
}

/** Scores for a two-class problem: negatives ~ N(0, 1), positives ~ N(sep, 1). Returned unsorted, labels 1/0. */
export function makeScores(rng: Rng, nPos: number, nNeg: number, sep: number) {
  const scores: number[] = [];
  const labels: number[] = [];
  for (let i = 0; i < nPos; i++) {
    scores.push(sep + rng.normal());
    labels.push(1);
  }
  for (let i = 0; i < nNeg; i++) {
    scores.push(rng.normal());
    labels.push(0);
  }
  return { scores, labels };
}

// ---------- double descent: random Fourier features ----------

/** Feature j(x) = √2 · cos(ω_j x + φ_j): a bank of random waves (Rahimi & Recht 2007). */
export type Waves = { w: number[]; ph: number[] };

/** p random waves: frequency ω ~ N(0, bw²), phase φ ~ U(0, 2π). */
export function randomWaves(rng: Rng, p: number, bw = 4): Waves {
  const w: number[] = [];
  const ph: number[] = [];
  for (let j = 0; j < p; j++) {
    w.push(bw * rng.normal());
    ph.push(2 * Math.PI * rng.next());
  }
  return { w, ph };
}

export const waveRow = (f: Waves, x: number, p = f.w.length) => {
  const r = new Array<number>(p);
  for (let j = 0; j < p; j++) r[j] = Math.SQRT2 * Math.cos(f.w[j] * x + f.ph[j]);
  return r;
};

/**
 * Minimum-norm least squares (ridge λ ≥ 0, with λ → 0 giving the pseudo-inverse solution):
 * p ≤ n: (ΦᵀΦ + λI) w = Φᵀy;  p > n: w = Φᵀ (ΦΦᵀ + λI)⁻¹ y. Both equal the ridge solution when λ > 0.
 */
export function minNormFit(Phi: number[][], y: number[], ridge = 1e-10): number[] {
  const n = Phi.length;
  const p = Phi[0]?.length ?? 0;
  const lam = Math.max(ridge, 1e-12);
  if (p <= n) {
    const A = Array.from({ length: p }, () => new Array<number>(p).fill(0));
    const v = new Array<number>(p).fill(0);
    for (let i = 0; i < n; i++)
      for (let r = 0; r < p; r++) {
        v[r] += Phi[i][r] * y[i];
        for (let c = 0; c < p; c++) A[r][c] += Phi[i][r] * Phi[i][c];
      }
    for (let r = 0; r < p; r++) A[r][r] += lam;
    return solve(A, v);
  }
  const G = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => Phi[i].reduce((s, v, k) => s + v * Phi[j][k], 0) + (i === j ? lam : 0)));
  const a = solve(G, y);
  const w = new Array<number>(p).fill(0);
  for (let i = 0; i < n; i++) for (let k = 0; k < p; k++) w[k] += Phi[i][k] * a[i];
  return w;
}

export type DDPoint = { p: number; train: number; test: number; norm: number };

/**
 * Double-descent sweep: fixed training set (x, y), test on `testX` against the noiseless rule f. For each p, fit the
 * first p features of each of `draws` random feature banks and average train MSE, test MSE and ‖w‖.
 */
export function ddSweep(x: number[], y: number[], banks: Waves[], pMax: number, ridge: number, testX: number[], f: (x: number) => number = wave): DDPoint[] {
  const out: DDPoint[] = [];
  const rowsTr = banks.map((b) => x.map((xi) => waveRow(b, xi)));
  const rowsTe = banks.map((b) => testX.map((xi) => waveRow(b, xi)));
  const truth = testX.map(f);
  for (let p = 1; p <= pMax; p++) {
    let tr = 0, te = 0, nm = 0;
    banks.forEach((_, k) => {
      const Phi = rowsTr[k].map((r) => r.slice(0, p));
      const w = minNormFit(Phi, y, ridge);
      tr += mseOf(Phi.map((r) => r.reduce((s, v, j) => s + v * w[j], 0)), y);
      te += mseOf(rowsTe[k].map((r) => w.reduce((s, wj, j) => s + wj * r[j], 0)), truth);
      nm += Math.sqrt(w.reduce((s, v) => s + v * v, 0));
    });
    out.push({ p, train: tr / banks.length, test: te / banks.length, norm: nm / banks.length });
  }
  return out;
}

// ---------- k-NN, blobs and splits ----------

/** Two overlapping 2-D Gaussian blobs in the unit-ish square; label 0 around (−d, 0), label 1 around (+d, 0). */
export function makeBlobs(rng: Rng, n: number, d = 0.35, spread = 0.38) {
  const pts: P2[] = [];
  const lab: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    pts.push([(c ? d : -d) + spread * rng.normal(), spread * rng.normal()]);
    lab.push(c);
  }
  return { pts, lab };
}

/** k-NN majority vote; a tie goes to the label of the single nearest neighbour. */
export function knnPredict(X: P2[], Y: number[], q: P2, k: number): number {
  const d = X.map((p, i) => [(p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2, i] as const).sort((a, b) => a[0] - b[0]);
  const kk = Math.min(k, d.length);
  let ones = 0;
  for (let j = 0; j < kk; j++) ones += Y[d[j][1]];
  if (ones * 2 === kk) return Y[d[0][1]];
  return ones * 2 > kk ? 1 : 0;
}

export function knnAccuracy(X: P2[], Y: number[], Q: P2[], L: number[], k: number): number {
  if (!Q.length) return NaN;
  return Q.reduce((s, q, i) => s + (knnPredict(X, Y, q, k) === L[i] ? 1 : 0), 0) / Q.length;
}

/** Split a permutation into train / validation / test by fractions (test gets the rest). */
export function splitIdx(order: number[], fTrain: number, fVal: number) {
  const n = order.length;
  const a = Math.round(n * fTrain);
  const b = Math.round(n * (fTrain + fVal));
  return { train: order.slice(0, a), val: order.slice(a, b), test: order.slice(b) };
}

// ---------- shattering & VC dimension ----------

export type HalfPlane = { u: P2; c: number }; // positive side: u·x > c

/**
 * Exact strict linear separability of `pos` vs `neg` (pos on the side u·x > c). The order of the projections u·x only
 * changes at directions perpendicular to some xᵢ − xⱼ, so testing one direction inside every arc between those
 * critical angles is exhaustive. Returns a separating half-plane or null.
 */
export function separateLine(pos: P2[], neg: P2[]): HalfPlane | null {
  const all = [...pos, ...neg];
  const crit: number[] = [];
  const TAU = 2 * Math.PI;
  for (let i = 0; i < all.length; i++)
    for (let j = i + 1; j < all.length; j++) {
      const dx = all[j][0] - all[i][0];
      const dy = all[j][1] - all[i][1];
      if (dx === 0 && dy === 0) continue;
      const t = Math.atan2(dy, dx) + Math.PI / 2;
      crit.push(((t % TAU) + TAU) % TAU, (((t + Math.PI) % TAU) + TAU) % TAU);
    }
  crit.sort((a, b) => a - b);
  const tests = crit.length ? crit.map((t, i) => (i + 1 < crit.length ? (t + crit[i + 1]) / 2 : (t + crit[0] + TAU) / 2)) : [0.3];
  for (const th of tests) {
    const u: P2 = [Math.cos(th), Math.sin(th)];
    const pr = (p: P2) => u[0] * p[0] + u[1] * p[1];
    const minP = pos.length ? Math.min(...pos.map(pr)) : Infinity;
    const maxN = neg.length ? Math.max(...neg.map(pr)) : -Infinity;
    if (minP > maxN + 1e-9) {
      const c = Number.isFinite(minP) && Number.isFinite(maxN) ? (minP + maxN) / 2 : Number.isFinite(minP) ? minP - 0.3 : maxN + 0.3;
      return { u, c };
    }
  }
  return null;
}

export type Box = { x0: number; x1: number; y0: number; y1: number } | "empty";

/** Axis-aligned rectangle with every positive inside and every negative outside (closed box), or null. */
export function separateRect(pos: P2[], neg: P2[]): Box | null {
  if (!pos.length) return "empty";
  const xs = pos.map((p) => p[0]);
  const ys = pos.map((p) => p[1]);
  const b = { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
  return neg.some((q) => q[0] >= b.x0 && q[0] <= b.x1 && q[1] >= b.y0 && q[1] <= b.y1) ? null : b;
}

export type HypClass = "line" | "rect";

/** All 2ⁿ labellings (bit i set ⇒ point i positive) and whether the class realises each one. */
export function shatter(pts: P2[], cls: HypClass) {
  const n = pts.length;
  const rows: { mask: number; ok: boolean; line: HalfPlane | null; box: Box | null }[] = [];
  for (let mask = 0; mask < 1 << n; mask++) {
    const pos = pts.filter((_, i) => (mask >> i) & 1);
    const neg = pts.filter((_, i) => !((mask >> i) & 1));
    if (cls === "line") {
      const line = separateLine(pos, neg);
      rows.push({ mask, ok: !!line, line, box: null });
    } else {
      const box = separateRect(pos, neg);
      rows.push({ mask, ok: !!box, line: null, box });
    }
  }
  return { rows, realised: rows.filter((r) => r.ok).length, shattered: rows.every((r) => r.ok) };
}

/** Sauer–Shelah bound on the growth function: Π_H(m) ≤ Σ_{i=0}^{d} C(m, i). */
export const sauer = (m: number, d: number) => Array.from({ length: Math.min(d, m) + 1 }, (_, i) => choose(m, i)).reduce((s, v) => s + v, 0);

/** Realisable-case sample size for a finite class: m ≥ (ln|H| + ln(1/δ)) / ε. */
export const pacFinite = (H: number, eps: number, delta: number) => Math.ceil((Math.log(H) + Math.log(1 / delta)) / eps);
