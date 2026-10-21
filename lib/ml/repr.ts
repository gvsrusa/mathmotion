// lib/ml/repr.ts — representation learning & generative models (package k-repr: PCA, t-SNE/UMAP, autoencoders,
// the generative-model zoo, autoregressive models, VAEs). Pure functions and small engines, no DOM, Vitest-tested.
//
// Contents
// 1. Doodles: tiny procedurally drawn images (digits from lib/ml/latent.ts + simple shapes), rasterised to n×n.
// 2. PCA: Jacobi eigen-decomposition, project / reconstruct, the variance–residual split of a 2D axis.
// 3. Neighbour embeddings: exact t-SNE (van der Maaten & Hinton 2008) and a compact UMAP (McInnes et al. 2018).
// 4. Autoencoders on nn.ts: linear / deep AE engine, VAE engine with the reparameterisation trick.
// 5. Autoregressive: a fully visible sigmoid belief network (FVSBN) over binary pixels.
// 6. A 2D Gaussian-mixture "target" with exact samplers for every family of the generative zoo
//    (autoregressive, latent variable, flow / probability-flow ODE, diffusion, energy + Langevin, pushforward).
// Everything is written from scratch; the t-SNE optimiser follows the published recipe (momentum + gains).
import {
  applyUpdate, createNet, forward, makeOptimizer, makeRng, randn, shuffled, trainEpoch, meanLoss, ACTIVATIONS,
  type Cache, type Grads, type Net, type OptState, type Rng,
} from "./nn";
import { DIGITS, resample } from "./latent";

export type V2 = [number, number];

// =============================================================== 1. doodles

/** Simple shapes as strokes in a unit box (y down), alongside the digit strokes of lib/ml/latent.ts. */
const ring = (r = 0.32): V2[] => Array.from({ length: 33 }, (_, i) => { const a = (i / 32) * 2 * Math.PI; return [0.5 + r * Math.cos(a), 0.5 + r * Math.sin(a)]; });
export const SHAPES: Record<string, V2[][]> = {
  ring: [ring()],
  square: [[[0.24, 0.24], [0.76, 0.24], [0.76, 0.76], [0.24, 0.76], [0.24, 0.24]]],
  triangle: [[[0.5, 0.18], [0.82, 0.78], [0.18, 0.78], [0.5, 0.18]]],
  plus: [[[0.5, 0.16], [0.5, 0.84]], [[0.16, 0.5], [0.84, 0.5]]],
  cross: [[[0.22, 0.22], [0.78, 0.78]], [[0.78, 0.22], [0.22, 0.78]]],
  bar: [[[0.18, 0.5], [0.82, 0.5]]],
};
export const DOODLE_KINDS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ...Object.keys(SHAPES)];

export function strokesOf(kind: string): V2[][] {
  if (/^\d$/.test(kind)) return [DIGITS[Number(kind)] as V2[]];
  return SHAPES[kind] ?? SHAPES.ring;
}

function segDist(px: number, py: number, a: V2, b: V2): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const L = dx * dx + dy * dy;
  const t = L ? Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / L)) : 0;
  return Math.hypot(px - a[0] - t * dx, py - a[1] - t * dy);
}

/**
 * Rasterise strokes (unit box, y down) into an n×n image with values in [0, 1], row-major, top row first.
 * Pixel centres at ((i+½)/n, (j+½)/n); ink = 1 within `width`/2 of a stroke, with a one-pixel anti-aliased edge.
 */
export function rasterize(strokes: readonly (readonly V2[])[], n: number, width = 1.6 / n): Float32Array {
  const img = new Float32Array(n * n);
  const r = width / 2;
  const aa = 1 / n;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const px = (i + 0.5) / n;
      const py = (j + 0.5) / n;
      let d = Infinity;
      for (const s of strokes) for (let k = 0; k + 1 < s.length; k++) d = Math.min(d, segDist(px, py, s[k], s[k + 1]));
      img[j * n + i] = Math.max(0, Math.min(1, 1 - (d - r) / aa));
    }
  return img;
}

/** Random similarity transform about the box centre: scale, rotation (radians), shift. */
export function transformStrokes(strokes: readonly (readonly V2[])[], scale: number, rot: number, dx: number, dy: number): V2[][] {
  const c = Math.cos(rot);
  const s = Math.sin(rot);
  return strokes.map((st) => st.map(([x, y]) => {
    const u = (x - 0.5) * scale;
    const v = (y - 0.5) * scale;
    return [0.5 + c * u - s * v + dx, 0.5 + s * u + c * v + dy] as V2;
  }));
}

export type Doodles = { X: Float32Array[]; y: number[]; kinds: string[]; size: number };

/**
 * A seeded dataset of `perKind` jittered doodles of every kind (size×size pixels, values in [0, 1]).
 * jitter 0 = identical copies; 1 = scale ±12 %, rotation ±12°, shift ±1 px, stroke width ±25 %.
 */
export function makeDoodles({ size = 12, perKind = 40, kinds = ["0", "1", "7"], seed = 1, jitter = 1 }: { size?: number; perKind?: number; kinds?: string[]; seed?: number; jitter?: number } = {}): Doodles {
  const rng = makeRng(seed);
  const X: Float32Array[] = [];
  const y: number[] = [];
  const u = () => 2 * rng() - 1;
  kinds.forEach((k, ci) => {
    const base = strokesOf(k);
    for (let t = 0; t < perKind; t++) {
      const st = transformStrokes(base, 0.92 + 0.12 * jitter * u(), 0.21 * jitter * u(), (jitter * u()) / size, (jitter * u()) / size);
      X.push(rasterize(st, size, (1.7 + 0.4 * jitter * u()) / size));
      y.push(ci);
    }
  });
  const order = shuffled(X.map((_, i) => i), rng);
  return { X: order.map((i) => X[i]), y: order.map((i) => y[i]), kinds, size };
}

// =============================================================== 2. PCA

/**
 * Eigen-decomposition of a symmetric d×d matrix (row-major) by cyclic Jacobi rotations.
 * Returns eigenvalues in descending order and the matching unit eigenvectors (vectors[k] is the k-th).
 * O(d³) per sweep; fine for d ≤ ~200.
 */
export function symEig(A: ArrayLike<number>, d: number, maxSweeps = 60): { values: number[]; vectors: Float64Array[] } {
  const a = Float64Array.from(A as ArrayLike<number>);
  const v = new Float64Array(d * d);
  for (let i = 0; i < d; i++) v[i * d + i] = 1;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < d; p++) for (let q = p + 1; q < d; q++) off += a[p * d + q] ** 2;
    if (off < 1e-22) break;
    for (let p = 0; p < d; p++)
      for (let q = p + 1; q < d; q++) {
        const apq = a[p * d + q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (a[q * d + q] - a[p * d + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < d; k++) {
          // rotate columns p, q
          const akp = a[k * d + p];
          const akq = a[k * d + q];
          a[k * d + p] = c * akp - s * akq;
          a[k * d + q] = s * akp + c * akq;
        }
        for (let k = 0; k < d; k++) {
          // rotate rows p, q
          const apk = a[p * d + k];
          const aqk = a[q * d + k];
          a[p * d + k] = c * apk - s * aqk;
          a[q * d + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < d; k++) {
          const vkp = v[k * d + p];
          const vkq = v[k * d + q];
          v[k * d + p] = c * vkp - s * vkq;
          v[k * d + q] = s * vkp + c * vkq;
        }
      }
  }
  const idx = Array.from({ length: d }, (_, i) => i).sort((i, j) => a[j * d + j] - a[i * d + i]);
  return {
    values: idx.map((i) => a[i * d + i]),
    vectors: idx.map((i) => { const e = new Float64Array(d); for (let k = 0; k < d; k++) e[k] = v[k * d + i]; return e; }),
  };
}

export type PCA = { d: number; mean: Float64Array; values: number[]; vectors: Float64Array[]; total: number };

/** PCA of the rows of X (covariance with 1/N). values = variances along each principal direction. */
export function pca(X: readonly ArrayLike<number>[]): PCA {
  const N = X.length;
  const d = X[0].length;
  const mean = new Float64Array(d);
  for (const x of X) for (let i = 0; i < d; i++) mean[i] += x[i] / N;
  const C = new Float64Array(d * d);
  const c = new Float64Array(d);
  for (const x of X) {
    for (let i = 0; i < d; i++) c[i] = x[i] - mean[i];
    for (let i = 0; i < d; i++) {
      const ci = c[i];
      if (ci === 0) continue;
      for (let j = i; j < d; j++) C[i * d + j] += ci * c[j];
    }
  }
  for (let i = 0; i < d; i++) for (let j = i; j < d; j++) { C[i * d + j] /= N; C[j * d + i] = C[i * d + j]; }
  const { values, vectors } = symEig(C, d);
  const vals = values.map((v) => Math.max(0, v));
  return { d, mean, values: vals, vectors, total: vals.reduce((s, v) => s + v, 0) };
}

/** Coordinates of x along the first k principal directions. */
export function pcaProject(p: PCA, x: ArrayLike<number>, k: number): number[] {
  return p.vectors.slice(0, k).map((e) => { let s = 0; for (let i = 0; i < p.d; i++) s += (x[i] - p.mean[i]) * e[i]; return s; });
}

/** Rank-k reconstruction: mean + Σ_{j<k} (e_j·(x − mean)) e_j. */
export function pcaReconstruct(p: PCA, x: ArrayLike<number>, k: number): Float64Array {
  const out = Float64Array.from(p.mean);
  pcaProject(p, x, k).forEach((c, j) => { const e = p.vectors[j]; for (let i = 0; i < p.d; i++) out[i] += c * e[i]; });
  return out;
}

/** Mean squared reconstruction error of the training set with k components = sum of the discarded eigenvalues. */
export const pcaResidual = (p: PCA, k: number) => p.values.slice(k).reduce((s, v) => s + v, 0);

/**
 * Split the spread of 2D points around their mean for a unit axis at angle θ:
 * along = variance of the shadows on the axis, perp = mean squared distance to the axis line, along + perp = total.
 */
export function axisSplit(pts: readonly V2[], theta: number) {
  const N = pts.length || 1;
  const m: V2 = [0, 0];
  for (const p of pts) { m[0] += p[0] / N; m[1] += p[1] / N; }
  const u: V2 = [Math.cos(theta), Math.sin(theta)];
  let along = 0;
  let perp = 0;
  for (const p of pts) {
    const dx = p[0] - m[0];
    const dy = p[1] - m[1];
    const a = dx * u[0] + dy * u[1];
    along += (a * a) / N;
    perp += (dx * dx + dy * dy - a * a) / N;
  }
  return { mean: m, along, perp, total: along + perp };
}

/** 2×2 covariance [sxx, sxy, syy] of 2D points (1/N). */
export function cov2(pts: readonly V2[]): [number, number, number] {
  const N = pts.length || 1;
  let mx = 0, my = 0;
  for (const p of pts) { mx += p[0] / N; my += p[1] / N; }
  let a = 0, b = 0, c = 0;
  for (const p of pts) { const x = p[0] - mx; const y = p[1] - my; a += (x * x) / N; b += (x * y) / N; c += (y * y) / N; }
  return [a, b, c];
}

/** One power-iteration step v ← Cv/|Cv| for a 2×2 covariance, returned as an axis angle in [0, π). */
export function powerStep2(C: [number, number, number], theta: number): number {
  const v: V2 = [Math.cos(theta), Math.sin(theta)];
  const w: V2 = [C[0] * v[0] + C[1] * v[1], C[1] * v[0] + C[2] * v[1]];
  const a = Math.atan2(w[1], w[0]);
  return ((a % Math.PI) + Math.PI) % Math.PI;
}

/** Angle in [0, π) of the first principal axis of a 2×2 covariance. */
export const pc1Angle2 = (C: [number, number, number]) => (((0.5 * Math.atan2(2 * C[1], C[0] - C[2])) % Math.PI) + Math.PI) % Math.PI;

// =============================================================== 3. neighbour embeddings

/** All pairwise squared Euclidean distances, N×N row-major. */
export function sqDists(X: readonly ArrayLike<number>[]): Float64Array {
  const N = X.length;
  const d = X[0]?.length ?? 0;
  const D = new Float64Array(N * N);
  for (let i = 0; i < N; i++)
    for (let j = i + 1; j < N; j++) {
      let s = 0;
      for (let k = 0; k < d; k++) { const t = X[i][k] - X[j][k]; s += t * t; }
      D[i * N + j] = D[j * N + i] = s;
    }
  return D;
}

/**
 * t-SNE input affinities. For each i, binary-search the Gaussian precision β_i so that the conditional
 * distribution p_{j|i} ∝ exp(−β_i‖x_i − x_j‖²) has entropy log(perplexity); then symmetrise
 * p_ij = (p_{j|i} + p_{i|j}) / 2N. Returns P (N×N, sums to 1) and the per-point σ_i = 1/√(2β_i).
 */
export function tsneP(D: Float64Array, N: number, perplexity: number, tol = 1e-5): { P: Float64Array; Pc: Float64Array; sigma: Float64Array } {
  const Pc = new Float64Array(N * N);
  const sigma = new Float64Array(N);
  const H = Math.log(Math.max(1.01, Math.min(perplexity, N - 1)));
  for (let i = 0; i < N; i++) {
    let beta = 1;
    let lo = -Infinity;
    let hi = Infinity;
    // scale the starting β to the typical distance so the search converges fast for any data scale
    let mean = 0;
    for (let j = 0; j < N; j++) if (j !== i) mean += D[i * N + j] / (N - 1);
    beta = 1 / Math.max(1e-12, mean);
    let dmin = Infinity;
    for (let j = 0; j < N; j++) if (j !== i) dmin = Math.min(dmin, D[i * N + j]);
    for (let it = 0; it < 64; it++) {
      let sum = 0;
      let sumDP = 0;
      for (let j = 0; j < N; j++) {
        if (j === i) { Pc[i * N + j] = 0; continue; }
        const p = Math.exp(-beta * (D[i * N + j] - dmin));
        Pc[i * N + j] = p;
        sum += p;
        sumDP += (D[i * N + j] - dmin) * p;
      }
      const h = Math.log(sum) + (beta * sumDP) / sum; // entropy of the normalised row
      for (let j = 0; j < N; j++) Pc[i * N + j] /= sum;
      const diff = h - H;
      if (Math.abs(diff) < tol) break;
      if (diff > 0) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; }
      else { hi = beta; beta = lo === -Infinity ? beta / 2 : (beta + lo) / 2; }
    }
    sigma[i] = 1 / Math.sqrt(2 * beta);
  }
  const P = new Float64Array(N * N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) P[i * N + j] = (Pc[i * N + j] + Pc[j * N + i]) / (2 * N);
  return { P, Pc, sigma };
}

/** Perplexity 2^H of row i of a conditional matrix (for tests / readouts). */
export function rowPerplexity(Pc: ArrayLike<number>, N: number, i: number) {
  let h = 0;
  for (let j = 0; j < N; j++) { const p = Pc[i * N + j]; if (p > 0) h -= p * Math.log(p); }
  return Math.exp(h);
}

export type TSNEOptions = { perplexity?: number; seed?: number; lr?: number; exaggeration?: number; exaggerationIters?: number };

/**
 * Exact O(N²) t-SNE in 2D. Each `step()` is one gradient iteration:
 * ∂C/∂y_i = 4 Σ_j (α p_ij − q_ij)(y_i − y_j)(1 + ‖y_i − y_j‖²)⁻¹, with early exaggeration α for the first
 * iterations, momentum 0.5 → 0.8 and per-coordinate adaptive gains (van der Maaten & Hinton 2008).
 */
export class TSNE {
  N: number;
  P: Float64Array;
  Y: Float64Array;
  iter = 0;
  private U: Float64Array;
  private G: Float64Array;
  private o: Required<TSNEOptions>;
  constructor(X: readonly ArrayLike<number>[], opts: TSNEOptions = {}, D?: Float64Array) {
    this.o = { perplexity: 30, seed: 1, lr: 100, exaggeration: 4, exaggerationIters: 100, ...opts };
    this.N = X.length;
    this.P = tsneP(D ?? sqDists(X), this.N, this.o.perplexity).P;
    const rng = makeRng(this.o.seed);
    this.Y = Float64Array.from({ length: 2 * this.N }, () => randn(rng) * 1e-2);
    this.U = new Float64Array(2 * this.N);
    this.G = new Float64Array(2 * this.N).fill(1);
  }
  /** Low-dimensional affinities q_ij (N×N) for the current layout. */
  Q(): Float64Array {
    const { N, Y } = this;
    const Q = new Float64Array(N * N);
    let Z = 0;
    for (let i = 0; i < N; i++)
      for (let j = i + 1; j < N; j++) {
        const w = 1 / (1 + (Y[2 * i] - Y[2 * j]) ** 2 + (Y[2 * i + 1] - Y[2 * j + 1]) ** 2);
        Q[i * N + j] = Q[j * N + i] = w;
        Z += 2 * w;
      }
    for (let k = 0; k < Q.length; k++) Q[k] /= Z;
    return Q;
  }
  /** The gradient of KL(P‖Q) w.r.t. Y (with the current exaggeration). */
  gradient(alpha = this.iter < this.o.exaggerationIters ? this.o.exaggeration : 1): Float64Array {
    const { N, Y, P } = this;
    const W = new Float64Array(N * N);
    let Z = 0;
    for (let i = 0; i < N; i++)
      for (let j = i + 1; j < N; j++) {
        const w = 1 / (1 + (Y[2 * i] - Y[2 * j]) ** 2 + (Y[2 * i + 1] - Y[2 * j + 1]) ** 2);
        W[i * N + j] = W[j * N + i] = w;
        Z += 2 * w;
      }
    const g = new Float64Array(2 * N);
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const w = W[i * N + j];
        const m = 4 * (alpha * P[i * N + j] - w / Z) * w;
        g[2 * i] += m * (Y[2 * i] - Y[2 * j]);
        g[2 * i + 1] += m * (Y[2 * i + 1] - Y[2 * j + 1]);
      }
    return g;
  }
  step(n = 1) {
    const { N, Y, U, G } = this;
    for (let s = 0; s < n; s++) {
      const g = this.gradient();
      const mom = this.iter < 250 ? 0.5 : 0.8;
      for (let k = 0; k < 2 * N; k++) {
        G[k] = Math.sign(g[k]) !== Math.sign(U[k]) ? G[k] + 0.2 : Math.max(0.01, G[k] * 0.8);
        U[k] = mom * U[k] - this.o.lr * G[k] * g[k];
        Y[k] += U[k];
      }
      let mx = 0, my = 0;
      for (let i = 0; i < N; i++) { mx += Y[2 * i] / N; my += Y[2 * i + 1] / N; }
      for (let i = 0; i < N; i++) { Y[2 * i] -= mx; Y[2 * i + 1] -= my; }
      this.iter++;
    }
  }
  /** KL(P‖Q) in nats, the quantity t-SNE minimises (without exaggeration). */
  kl(): number {
    const Q = this.Q();
    let s = 0;
    for (let k = 0; k < this.P.length; k++) if (this.P[k] > 1e-12) s += this.P[k] * Math.log(this.P[k] / Math.max(1e-12, Q[k]));
    return s;
  }
}

/**
 * Fit UMAP's curve 1/(1 + a d^{2b}) to the target "1 for d < minDist, exp(−(d − minDist)/spread) beyond"
 * by least squares over d ∈ (0, 3·spread] (coarse grid search, then refinement). minDist 0.1 → a ≈ 1.58, b ≈ 0.90.
 */
export function umapAB(minDist = 0.1, spread = 1): { a: number; b: number } {
  const ds = Array.from({ length: 300 }, (_, i) => ((i + 1) / 300) * 3 * spread);
  const target = ds.map((d) => (d < minDist ? 1 : Math.exp(-(d - minDist) / spread)));
  const err = (a: number, b: number) => ds.reduce((s, d, i) => s + (1 / (1 + a * d ** (2 * b)) - target[i]) ** 2, 0);
  let best = { a: 1, b: 1, e: err(1, 1) };
  for (let a = 0.1; a <= 6; a += 0.1) for (let b = 0.3; b <= 2; b += 0.02) { const e = err(a, b); if (e < best.e) best = { a, b, e }; }
  let step = [0.05, 0.01];
  for (let r = 0; r < 40; r++) {
    let moved = false;
    for (const [da, db] of [[step[0], 0], [-step[0], 0], [0, step[1]], [0, -step[1]]]) {
      const e = err(best.a + da, best.b + db);
      if (e < best.e) { best = { a: best.a + da, b: best.b + db, e }; moved = true; }
    }
    if (!moved) step = [step[0] / 2, step[1] / 2];
  }
  return { a: best.a, b: best.b };
}

/**
 * UMAP's fuzzy neighbour graph: for each point its k nearest neighbours, ρ_i = distance to the nearest one, σ_i
 * chosen so Σ_j exp(−(d_ij − ρ_i)/σ_i) = log₂ k; edge weights are combined by fuzzy union w = a + b − ab.
 */
export function umapGraph(D: Float64Array, N: number, k: number): { i: number; j: number; w: number }[] {
  const K = Math.max(2, Math.min(k, N - 1));
  const target = Math.log2(K);
  const W = new Map<number, number>();
  for (let i = 0; i < N; i++) {
    const nb = Array.from({ length: N }, (_, j) => j).filter((j) => j !== i).sort((a, b) => D[i * N + a] - D[i * N + b]).slice(0, K);
    const d = nb.map((j) => Math.sqrt(D[i * N + j]));
    const rho = d[0];
    let lo = 0, hi = Infinity, s = 1;
    for (let it = 0; it < 64; it++) {
      const v = d.reduce((acc, dj) => acc + Math.exp(-Math.max(0, dj - rho) / s), 0);
      if (Math.abs(v - target) < 1e-5) break;
      if (v > target) { hi = s; s = (lo + hi) / 2; } else { lo = s; s = hi === Infinity ? s * 2 : (lo + hi) / 2; }
    }
    nb.forEach((j, t) => W.set(i * N + j, Math.exp(-Math.max(0, d[t] - rho) / s)));
  }
  const edges: { i: number; j: number; w: number }[] = [];
  for (let i = 0; i < N; i++)
    for (let j = i + 1; j < N; j++) {
      const a = W.get(i * N + j) ?? 0;
      const b = W.get(j * N + i) ?? 0;
      const w = a + b - a * b;
      if (w > 1e-4) edges.push({ i, j, w });
    }
  return edges;
}

/**
 * A compact UMAP layout optimiser: stochastic gradient descent on the fuzzy cross-entropy, one pass over the edges
 * per epoch (each edge applied with probability w), 5 negative samples per positive, learning rate 1 → 0.
 * Initialisation is random (the reference implementation uses a spectral layout).
 */
export class UMAPLite {
  N: number;
  Y: Float64Array;
  epoch = 0;
  edges: { i: number; j: number; w: number }[];
  a: number;
  b: number;
  epochs: number;
  private rng: Rng;
  constructor(X: readonly ArrayLike<number>[], { neighbors = 15, seed = 1, epochs = 300, minDist = 0.1 }: { neighbors?: number; seed?: number; epochs?: number; minDist?: number } = {}, D?: Float64Array) {
    this.N = X.length;
    this.edges = umapGraph(D ?? sqDists(X), this.N, neighbors);
    ({ a: this.a, b: this.b } = umapAB(minDist));
    this.epochs = epochs;
    this.rng = makeRng(seed);
    this.Y = Float64Array.from({ length: 2 * this.N }, () => (this.rng() * 2 - 1) * 10);
  }
  step(n = 1) {
    const { Y, a, b, rng, N } = this;
    const clip = (v: number) => Math.max(-4, Math.min(4, v));
    for (let s = 0; s < n && this.epoch < this.epochs; s++) {
      const lr = 1 - this.epoch / this.epochs;
      for (const e of this.edges) {
        if (rng() > e.w) continue;
        const { i, j } = e;
        let dx = Y[2 * i] - Y[2 * j];
        let dy = Y[2 * i + 1] - Y[2 * j + 1];
        let d2 = dx * dx + dy * dy;
        if (d2 > 0) {
          const c = (-2 * a * b * d2 ** (b - 1)) / (1 + a * d2 ** b);
          const gx = clip(c * dx) * lr;
          const gy = clip(c * dy) * lr;
          Y[2 * i] += gx; Y[2 * i + 1] += gy; Y[2 * j] -= gx; Y[2 * j + 1] -= gy;
        }
        for (let q = 0; q < 5; q++) {
          const k = Math.floor(rng() * N);
          if (k === i) continue;
          dx = Y[2 * i] - Y[2 * k];
          dy = Y[2 * i + 1] - Y[2 * k + 1];
          d2 = dx * dx + dy * dy;
          const c = d2 > 0 ? (2 * b) / ((0.001 + d2) * (1 + a * d2 ** b)) : 0;
          Y[2 * i] += (c > 0 ? clip(c * dx) : 4) * lr;
          Y[2 * i + 1] += (c > 0 ? clip(c * dy) : 4) * lr;
        }
      }
      this.epoch++;
    }
  }
}

/** Fraction of each point's k nearest neighbours (high-dim) that are also among its k nearest in the layout. */
export function neighbourKept(D: Float64Array, Y: ArrayLike<number>, N: number, k = 10): number {
  let kept = 0;
  for (let i = 0; i < N; i++) {
    const others = Array.from({ length: N }, (_, j) => j).filter((j) => j !== i);
    const hi = new Set(others.slice().sort((a, b) => D[i * N + a] - D[i * N + b]).slice(0, k));
    const d2 = (j: number) => (Y[2 * i] - Y[2 * j]) ** 2 + (Y[2 * i + 1] - Y[2 * j + 1]) ** 2;
    kept += others.sort((a, b) => d2(a) - d2(b)).slice(0, k).filter((j) => hi.has(j)).length;
  }
  return kept / (N * k);
}

export type HighDimName = "blobs" | "sizes" | "distances" | "noise" | "rings" | "trefoil" | "doodles";
export type HighDim = { X: number[][]; labels: number[]; dim: number };

/**
 * High-dimensional toy datasets for t-SNE / UMAP (labels are colours 0–4, never seen by the method):
 * blobs: 3 equal Gaussian clusters in 10-D · sizes: 3 clusters with spreads 0.2, 1 and 4 (t-SNE equalises them) ·
 * distances: two clusters 6 apart and a third 60 away · noise: one Gaussian cloud in 10-D (no clusters at all) ·
 * rings: two interlocked circles in 3-D · trefoil: a knotted closed curve in 3-D, coloured along its length ·
 * doodles: 12×12 drawings of 0, 1, 7, rings and crosses (144-D).
 */
export function makeHighDim(name: HighDimName, seed = 1, n = 150): HighDim {
  const rng = makeRng(seed);
  const g = () => randn(rng);
  const per = Math.floor(n / 3);
  const cluster = (centre: number[], s: number, k: number) => Array.from({ length: k }, () => centre.map((c) => c + s * g()));
  const e1 = (v: number) => Array.from({ length: 10 }, (_, i) => (i === 0 ? v : 0));
  switch (name) {
    case "blobs":
    case "sizes": {
      const sd = name === "sizes" ? [0.2, 1, 4] : [1, 1, 1];
      const centres = [e1(0), [0, 12, 0, 0, 0, 0, 0, 0, 0, 0], [12, 6, 0, 0, 0, 0, 0, 0, 0, 0].map((v, i) => (i === 2 ? 4 : v))];
      const X = centres.flatMap((c, k) => cluster(c, sd[k], per));
      return { X, labels: centres.flatMap((_, k) => Array(per).fill(k)), dim: 10 };
    }
    case "distances": {
      const centres = [e1(0), e1(6), e1(60)];
      const X = centres.flatMap((c) => cluster(c, 1, per));
      return { X, labels: [0, 1, 2].flatMap((k) => Array(per).fill(k)), dim: 10 };
    }
    case "noise":
      return { X: cluster(e1(0), 1, n), labels: Array(n).fill(0), dim: 10 };
    case "rings": {
      const k = Math.floor(n / 2);
      const A = Array.from({ length: k }, (_, i) => { const t = (i / k) * 2 * Math.PI; return [Math.cos(t) + 0.03 * g(), Math.sin(t) + 0.03 * g(), 0.03 * g()]; });
      const B = Array.from({ length: k }, (_, i) => { const t = (i / k) * 2 * Math.PI; return [1 + Math.cos(t) + 0.03 * g(), 0.03 * g(), Math.sin(t) + 0.03 * g()]; });
      return { X: [...A, ...B], labels: [...Array(k).fill(0), ...Array(k).fill(1)], dim: 3 };
    }
    case "trefoil": {
      const X = Array.from({ length: n }, (_, i) => {
        const t = (i / n) * 2 * Math.PI;
        return [Math.sin(t) + 2 * Math.sin(2 * t), Math.cos(t) - 2 * Math.cos(2 * t), -Math.sin(3 * t)].map((v) => v + 0.04 * g());
      });
      return { X, labels: X.map((_, i) => Math.floor((i / n) * 5)), dim: 3 };
    }
    case "doodles": {
      const kinds = ["0", "1", "7", "ring", "cross"];
      const dd = makeDoodles({ size: 12, perKind: Math.floor(n / kinds.length), kinds, seed });
      return { X: dd.X.map((x) => Array.from(x)), labels: dd.y, dim: 144 };
    }
  }
}

// =============================================================== 4. autoencoders

export type AEMode = "linear" | "deep";
export type AEConfig = { k: number; mode: AEMode; lr: number; seed: number; hidden: number; batch: number };
export const AE_DEFAULT: AEConfig = { k: 2, mode: "linear", lr: 0.01, seed: 1, hidden: 32, batch: 16 };

/** d → k → d linear autoencoder (encoder W₁, decoder W₂, biases) or a deep tanh one d → h → k → h → d (sigmoid out). */
export function makeAE(d: number, c: AEConfig): Net {
  return c.mode === "linear"
    ? createNet({ inputs: d, hidden: [c.k], outputs: d, activation: "linear", output: "linear", init: "xavier", seed: c.seed })
    : createNet({ inputs: d, hidden: [c.hidden, c.k, c.hidden], outputs: d, activation: "tanh", output: "sigmoid", seed: c.seed });
}
/** Index into Cache.a of an AE's bottleneck code. */
export const aeCodeLayer = (net: Net) => Math.floor(net.W.length / 2);

/** Optimal (PCA) value of the linear AE loss ½ E‖x − x̂‖² with k units: half the discarded variance. */
export const aeFloor = (p: PCA, k: number) => 0.5 * pcaResidual(p, k);

export type AESnap = {
  kind: "ae";
  epoch: number;
  loss: number;
  history: number[];
  /** reconstructions of the first `previews` training images, concatenated */
  recon: Float32Array;
  /** bottleneck codes of every training image (N × k) */
  codes: Float32Array;
  k: number;
  diverged: boolean;
};

/** Training engine for the autoencoder visual (runs in reprTrainer.worker.ts or on the main thread). */
export class AEEngine {
  cfg: AEConfig;
  X: Float32Array[];
  net!: Net;
  opt!: OptState;
  rng!: Rng;
  epoch = 0;
  history: number[] = [];
  diverged = false;
  previews: number;
  constructor(cfg: Partial<AEConfig>, X: Float32Array[], previews = 6) {
    this.cfg = { ...AE_DEFAULT, ...cfg };
    this.X = X;
    this.previews = previews;
    this.rebuild();
  }
  get loss() { return this.cfg.mode === "linear" ? ("mse" as const) : ("bce" as const); }
  rebuild() {
    this.net = makeAE(this.X[0]?.length ?? 1, this.cfg);
    this.opt = makeOptimizer({ kind: "adam", lr: this.cfg.lr });
    this.rng = makeRng(this.cfg.seed * 31 + 7);
    this.epoch = 0;
    this.diverged = false;
    this.history = [this.mse()];
  }
  setConfig(p: Partial<AEConfig>) {
    const before = this.cfg;
    this.cfg = { ...before, ...p };
    if (this.cfg.k !== before.k || this.cfg.mode !== before.mode || this.cfg.seed !== before.seed || this.cfg.hidden !== before.hidden) this.rebuild();
    else this.opt.lr = this.cfg.lr;
  }
  /** ½ mean ‖x − x̂‖² (comparable with aeFloor for every mode). */
  mse(): number {
    return meanLoss(this.net, this.X, this.X, "mse");
  }
  train(epochs = 1) {
    if (this.diverged) return;
    for (let e = 0; e < epochs; e++) {
      const l = trainEpoch(this.net, this.X, this.X, this.opt, { loss: this.loss, batch: this.cfg.batch, rng: this.rng });
      this.epoch++;
      if (!Number.isFinite(l) || l > 1e6) { this.diverged = true; break; }
    }
    this.history.push(this.mse());
    if (this.history.length > 300) this.history = this.history.filter((_, i) => i % 2 === 0 || i === this.history.length - 1);
  }
  snapshot(): AESnap {
    const d = this.X[0]?.length ?? 0;
    const P = Math.min(this.previews, this.X.length);
    const recon = new Float32Array(P * d);
    const L = this.net.W.length;
    const cl = aeCodeLayer(this.net);
    const codes = new Float32Array(this.X.length * this.cfg.k);
    this.X.forEach((x, i) => {
      const c = forward(this.net, x);
      if (i < P) recon.set(c.a[L], i * d);
      codes.set(c.a[cl], i * this.cfg.k);
    });
    return { kind: "ae", epoch: this.epoch, loss: this.history.at(-1)!, history: this.history.slice(), recon, codes, k: this.cfg.k, diverged: this.diverged };
  }
}

/**
 * Backprop an arbitrary output-layer delta (∂L/∂z_out) through `net`, ADDING parameter gradients into g.
 * Returns ∂L/∂input (needed to chain the decoder into the encoder in a VAE).
 */
export function backpropDelta(net: Net, c: Cache, deltaOut: Float32Array, g: Grads): Float32Array {
  let delta = deltaOut;
  for (let l = net.W.length - 1; l >= 0; l--) {
    const nin = net.sizes[l];
    const nout = net.sizes[l + 1];
    const prev = c.a[l];
    const w = net.W[l];
    const next = new Float32Array(nin);
    for (let o = 0; o < nout; o++) {
      const d = delta[o];
      if (d === 0) continue;
      g.b[l][o] += d;
      const row = o * nin;
      for (let i = 0; i < nin; i++) { g.W[l][row + i] += d * prev[i]; next[i] += w[row + i] * d; }
    }
    if (l > 0) {
      const df = ACTIVATIONS[net.acts[l - 1]].df;
      for (let i = 0; i < nin; i++) next[i] *= df(c.z[l][i]);
    }
    delta = next;
  }
  return delta;
}

export type VAEConfig = { beta: number; lr: number; seed: number; hidden: number; batch: number };
export const VAE_DEFAULT: VAEConfig = { beta: 1, lr: 0.004, seed: 1, hidden: 48, batch: 16 };

const EPS = 1e-6;

export type VAEParts = { enc: Net; dec: Net };
export function makeVAE(d: number, c: VAEConfig): VAEParts {
  return {
    enc: createNet({ inputs: d, hidden: [c.hidden], outputs: 4, activation: "tanh", output: "linear", seed: c.seed }),
    dec: createNet({ inputs: 2, hidden: [c.hidden], outputs: d, activation: "tanh", output: "sigmoid", seed: c.seed + 1 }),
  };
}

/** Encoder mean and log-variance for x (log-variance clamped to [−8, 4] for stability). */
export function vaeEncode(enc: Net, x: ArrayLike<number>): { mu: V2; lv: V2; cache: Cache } {
  const cache = forward(enc, x);
  const o = cache.a[enc.W.length];
  const cl = (v: number) => Math.max(-8, Math.min(4, v));
  return { mu: [o[0], o[1]], lv: [cl(o[2]), cl(o[3])], cache };
}

/**
 * One example's negative ELBO terms and gradients for fixed noise ε:
 * rec = −Σ_p [x log x̂ + (1 − x) log(1 − x̂)] (Bernoulli decoder), kl = ½ Σ (μ² + σ² − 1 − log σ²),
 * loss = rec + β·kl. Gradients are ADDED into gE (encoder) and gD (decoder).
 */
export function vaeExample(m: VAEParts, x: ArrayLike<number>, eps: V2, beta: number, gE?: Grads, gD?: Grads): { rec: number; kl: number } {
  const { mu, lv, cache: ce } = vaeEncode(m.enc, x);
  const sd: V2 = [Math.exp(lv[0] / 2), Math.exp(lv[1] / 2)];
  const z: V2 = [mu[0] + sd[0] * eps[0], mu[1] + sd[1] * eps[1]];
  const cd = forward(m.dec, z);
  const xh = cd.a[m.dec.W.length];
  let rec = 0;
  for (let p = 0; p < xh.length; p++) {
    const q = Math.min(1 - EPS, Math.max(EPS, xh[p]));
    rec -= x[p] * Math.log(q) + (1 - x[p]) * Math.log(1 - q);
  }
  const kl = 0.5 * (mu[0] ** 2 + mu[1] ** 2 + Math.exp(lv[0]) + Math.exp(lv[1]) - 2 - lv[0] - lv[1]);
  if (gE && gD) {
    const dOut = new Float32Array(xh.length);
    for (let p = 0; p < xh.length; p++) dOut[p] = xh[p] - x[p]; // sigmoid + BCE
    const dz = backpropDelta(m.dec, cd, dOut, gD);
    const o = ce.a[m.enc.W.length];
    const dEnc = new Float32Array(4);
    for (let k = 0; k < 2; k++) {
      dEnc[k] = dz[k] + beta * mu[k];
      // only pass the gradient through log-variance where the clamp is inactive
      const inside = o[2 + k] > -8 && o[2 + k] < 4;
      dEnc[2 + k] = inside ? dz[k] * 0.5 * sd[k] * eps[k] + beta * 0.5 * (Math.exp(lv[k]) - 1) : 0;
    }
    backpropDelta(m.enc, ce, dEnc, gE);
  }
  return { rec, kl };
}

export type VAESnap = {
  kind: "vae";
  epoch: number;
  rec: number;
  kl: number;
  history: { rec: number; kl: number }[];
  /** encoder means (N × 2) and log-variances (N × 2) of every training image */
  mu: Float32Array;
  lv: Float32Array;
  /** decoder weights, so the page can decode the cursor instantly */
  decW: Float32Array[];
  decB: Float32Array[];
  /** decodings on a G×G grid over latent [−R, R]², each d pixels, top row (z₂ = +R) first */
  gridN: number;
  grid: Float32Array;
  beta: number;
  diverged: boolean;
};

export const VAE_EXTENT = 3;

export class VAEEngine {
  cfg: VAEConfig;
  X: Float32Array[];
  m!: VAEParts;
  oE!: OptState;
  oD!: OptState;
  rng!: Rng;
  epoch = 0;
  history: { rec: number; kl: number }[] = [];
  diverged = false;
  gridN: number;
  constructor(cfg: Partial<VAEConfig>, X: Float32Array[], gridN = 9) {
    this.cfg = { ...VAE_DEFAULT, ...cfg };
    this.X = X;
    this.gridN = gridN;
    this.rebuild();
  }
  rebuild() {
    this.m = makeVAE(this.X[0]?.length ?? 1, this.cfg);
    this.oE = makeOptimizer({ kind: "adam", lr: this.cfg.lr });
    this.oD = makeOptimizer({ kind: "adam", lr: this.cfg.lr });
    this.rng = makeRng(this.cfg.seed * 97 + 3);
    this.epoch = 0;
    this.diverged = false;
    this.history = [this.evaluate()];
  }
  setConfig(p: Partial<VAEConfig>) {
    const before = this.cfg;
    this.cfg = { ...before, ...p };
    if (this.cfg.seed !== before.seed || this.cfg.hidden !== before.hidden) this.rebuild();
    else { this.oE.lr = this.cfg.lr; this.oD.lr = this.cfg.lr; }
  }
  /** mean reconstruction and KL over the data with ε = 0 for rec (posterior mean) — a stable readout */
  evaluate(): { rec: number; kl: number } {
    let rec = 0, kl = 0;
    for (const x of this.X) { const r = vaeExample(this.m, x, [0, 0], this.cfg.beta); rec += r.rec; kl += r.kl; }
    const N = Math.max(1, this.X.length);
    return { rec: rec / N, kl: kl / N };
  }
  train(epochs = 1) {
    if (this.diverged) return;
    const { X } = this;
    for (let e = 0; e < epochs; e++) {
      const idx = shuffled(X.map((_, i) => i), this.rng);
      const bs = this.cfg.batch;
      for (let s = 0; s < idx.length; s += bs) {
        const gE: Grads = { W: this.m.enc.W.map((w) => new Float32Array(w.length)), b: this.m.enc.b.map((b) => new Float32Array(b.length)) };
        const gD: Grads = { W: this.m.dec.W.map((w) => new Float32Array(w.length)), b: this.m.dec.b.map((b) => new Float32Array(b.length)) };
        const ids = idx.slice(s, s + bs);
        let tot = 0;
        for (const i of ids) { const r = vaeExample(this.m, X[i], [randn(this.rng), randn(this.rng)], this.cfg.beta, gE, gD); tot += r.rec + this.cfg.beta * r.kl; }
        if (!Number.isFinite(tot)) { this.diverged = true; return; }
        const sc = 1 / ids.length;
        for (const g of [gE, gD]) for (const a of [...g.W, ...g.b]) for (let k = 0; k < a.length; k++) a[k] *= sc;
        applyUpdate(this.m.enc, gE, this.oE);
        applyUpdate(this.m.dec, gD, this.oD);
      }
      this.epoch++;
    }
    this.history.push(this.evaluate());
    if (this.history.length > 300) this.history = this.history.filter((_, i) => i % 2 === 0 || i === this.history.length - 1);
  }
  snapshot(): VAESnap {
    const N = this.X.length;
    const mu = new Float32Array(2 * N);
    const lv = new Float32Array(2 * N);
    this.X.forEach((x, i) => { const r = vaeEncode(this.m.enc, x); mu.set(r.mu, 2 * i); lv.set(r.lv, 2 * i); });
    const G = this.gridN;
    const d = this.X[0]?.length ?? 0;
    const grid = new Float32Array(G * G * d);
    for (let j = 0; j < G; j++)
      for (let i = 0; i < G; i++) {
        const z: V2 = [-VAE_EXTENT + ((i + 0.5) / G) * 2 * VAE_EXTENT, VAE_EXTENT - ((j + 0.5) / G) * 2 * VAE_EXTENT];
        grid.set(forward(this.m.dec, z).a[this.m.dec.W.length], (j * G + i) * d);
      }
    const h = this.history.at(-1)!;
    return {
      kind: "vae", epoch: this.epoch, rec: h.rec, kl: h.kl, history: this.history.slice(), mu, lv,
      decW: this.m.dec.W.map((w) => w.slice()), decB: this.m.dec.b.map((b) => b.slice()), gridN: G, grid, beta: this.cfg.beta, diverged: this.diverged,
    };
  }
}

/** Decode a latent point with weights from a VAESnap (main thread, instant). */
export function decodeWith(W: Float32Array[], b: Float32Array[], z: V2): Float32Array {
  const net: Net = { sizes: [W[0].length / b[0].length, ...b.map((v) => v.length)], acts: [...b.slice(1).map(() => "tanh" as const), "sigmoid"], W, b };
  return forward(net, z).a[W.length];
}

// =============================================================== 5. autoregressive (FVSBN)

const sig = (x: number) => 1 / (1 + Math.exp(-x));

/**
 * Fully visible sigmoid belief network over n binary pixels in raster order:
 * p(x) = Π_i p(x_i | x_<i), p(x_i = 1 | x_<i) = σ(b_i + Σ_{j<i} W_ij x_j). Exact likelihood, sequential sampling.
 */
export class FVSBN {
  n: number;
  W: Float64Array;
  b: Float64Array;
  private m: Float64Array;
  private v: Float64Array;
  private t = 0;
  constructor(n: number) {
    this.n = n;
    this.W = new Float64Array(n * n);
    this.b = new Float64Array(n);
    this.m = new Float64Array(n * n + n);
    this.v = new Float64Array(n * n + n);
  }
  /** logit of p(x_i = 1 | x_<i) */
  logit(x: ArrayLike<number>, i: number): number {
    let s = this.b[i];
    const row = i * this.n;
    for (let j = 0; j < i; j++) if (x[j]) s += this.W[row + j];
    return s;
  }
  /** p(x_i = 1 | x_<i) at a temperature T (logit / T; T → 0 is greedy) */
  prob(x: ArrayLike<number>, i: number, T = 1): number {
    const l = this.logit(x, i);
    return T <= 1e-3 ? (l > 0 ? 1 : l < 0 ? 0 : 0.5) : sig(l / T);
  }
  /** log₂ p(x) in bits */
  logLik(x: ArrayLike<number>): number {
    let s = 0;
    for (let i = 0; i < this.n; i++) {
      const p = Math.min(1 - 1e-9, Math.max(1e-9, sig(this.logit(x, i))));
      s += Math.log2(x[i] ? p : 1 - p);
    }
    return s;
  }
  /** one full-batch Adam step on the mean negative log-likelihood (+ ½λ‖W‖²). Returns mean bits per image. */
  trainStep(X: readonly ArrayLike<number>[], lr = 0.05, l2 = 1e-3): number {
    const n = this.n;
    const gW = new Float64Array(n * n);
    const gb = new Float64Array(n);
    let nll = 0;
    for (const x of X)
      for (let i = 0; i < n; i++) {
        const p = sig(this.logit(x, i));
        const e = p - (x[i] ? 1 : 0); // ∂(−log p(x_i|·))/∂logit
        nll -= Math.log2(Math.min(1 - 1e-9, Math.max(1e-9, x[i] ? p : 1 - p)));
        gb[i] += e;
        const row = i * n;
        for (let j = 0; j < i; j++) if (x[j]) gW[row + j] += e;
      }
    const N = X.length || 1;
    this.t++;
    const b1 = 0.9, b2 = 0.999;
    const c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t;
    const upd = (arr: Float64Array, k: number, off: number, g: number) => {
      this.m[off] = b1 * this.m[off] + (1 - b1) * g;
      this.v[off] = b2 * this.v[off] + (1 - b2) * g * g;
      arr[k] -= (lr * this.m[off]) / c1 / (Math.sqrt(this.v[off] / c2) + 1e-8);
    };
    for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) upd(this.W, i * n + j, i * n + j, gW[i * n + j] / N + l2 * this.W[i * n + j]);
    for (let i = 0; i < n; i++) upd(this.b, i, n * n + i, gb[i] / N);
    return nll / N;
  }
  /** Sample an image; pixels with index < keep are copied from `prefix` (conditional completion). */
  sample(rng: Rng, T = 1, prefix?: ArrayLike<number>, keep = 0): Uint8Array {
    const x = new Uint8Array(this.n);
    for (let i = 0; i < this.n; i++) x[i] = i < keep && prefix ? (prefix[i] ? 1 : 0) : rng() < this.prob(x, i, T) ? 1 : 0;
    return x;
  }
}

/** Binarise an image at 0.5. */
export const binarize = (x: ArrayLike<number>) => Uint8Array.from({ length: x.length }, (_, i) => (x[i] >= 0.5 ? 1 : 0));

/** Bits per image of the best model that treats pixels as independent coins (the baseline AR models beat). */
export function independentBits(X: readonly ArrayLike<number>[]): number {
  const n = X[0].length;
  let bits = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - 1e-9, Math.max(1e-9, X.reduce((s, x) => s + (x[i] ? 1 : 0), 0) / X.length));
    bits += -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
  }
  return bits;
}

// =============================================================== 6. a 2D target and the generative zoo

/** Isotropic Gaussian mixture in the plane: equal weights, common standard deviation s. */
export type GMM = { means: V2[]; s: number };

/** Strokes in the plane [−1, 1]² (y up) → a mixture with K components evenly spread along their total length. */
export function gmmFromStrokes(strokes: readonly (readonly V2[])[], K = 40, s = 0.06): GMM {
  const lens = strokes.map((st) => st.reduce((acc, p, i) => (i ? acc + Math.hypot(p[0] - st[i - 1][0], p[1] - st[i - 1][1]) : 0), 0));
  const tot = lens.reduce((a, b) => a + b, 0) || 1;
  const means: V2[] = [];
  strokes.forEach((st, k) => {
    const m = Math.max(1, Math.round((K * lens[k]) / tot));
    if (st.length < 2) { means.push([st[0][0], st[0][1]]); return; }
    const pts = resample(st as [number, number][], m + 1);
    const closed = Math.hypot(st[0][0] - st.at(-1)![0], st[0][1] - st.at(-1)![1]) < 1e-6;
    (closed ? pts.slice(0, m) : resample(st as [number, number][], m)).forEach((p) => means.push([p[0], p[1]]));
  });
  return { means, s };
}

/** Unit-box (y down) strokes → plane (y up), scaled into [−0.8, 0.8]². */
export const boxToPlane = (strokes: readonly (readonly V2[])[]): V2[][] => strokes.map((st) => st.map(([x, y]) => [(x - 0.5) * 1.6, (0.5 - y) * 1.6] as V2));

export const TARGETS: Record<string, V2[][]> = {
  heart: [Array.from({ length: 81 }, (_, i) => { const t = (i / 80) * 2 * Math.PI; return [0.05 * 16 * Math.sin(t) ** 3, 0.05 * (13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) + 0.1] as V2; })],
  spiral: [Array.from({ length: 81 }, (_, i) => { const t = (i / 80) * 3.2 * Math.PI + 0.6; const r = 0.07 * t; return [r * Math.cos(t), r * Math.sin(t)] as V2; })],
  moons: [
    Array.from({ length: 31 }, (_, i) => { const t = (i / 30) * Math.PI; return [-0.25 + 0.5 * Math.cos(t), 0.05 + 0.5 * Math.sin(t)] as V2; }),
    Array.from({ length: 31 }, (_, i) => { const t = (i / 30) * Math.PI; return [0.25 - 0.5 * Math.cos(t), 0.2 - 0.5 * Math.sin(t)] as V2; }),
  ],
  two: boxToPlane([DIGITS[2] as V2[]]),
};

const LOG2PI = Math.log(2 * Math.PI);

/** log p(x) of the mixture after adding Gaussian noise of variance `noiseVar` (0 = the clean target). */
export function gmmLogPdf(g: GMM, x: number, y: number, noiseVar = 0): number {
  const v = g.s * g.s + noiseVar;
  let mx = -Infinity;
  const e = g.means.map(([a, b]) => { const t = -((x - a) ** 2 + (y - b) ** 2) / (2 * v); mx = Math.max(mx, t); return t; });
  const s = e.reduce((acc, t) => acc + Math.exp(t - mx), 0);
  return mx + Math.log(s / g.means.length) - LOG2PI - Math.log(v);
}

/** Score ∇ₓ log p_σ(x) of the noised mixture p_σ = p ∗ N(0, noiseVar·I) (exact). */
export function gmmScore(g: GMM, x: number, y: number, noiseVar = 0): V2 {
  const v = g.s * g.s + noiseVar;
  let mx = -Infinity;
  const e = g.means.map(([a, b]) => { const t = -((x - a) ** 2 + (y - b) ** 2) / (2 * v); mx = Math.max(mx, t); return t; });
  let s = 0, gx = 0, gy = 0;
  e.forEach((t, k) => { const w = Math.exp(t - mx); s += w; gx += w * (g.means[k][0] - x); gy += w * (g.means[k][1] - y); });
  return [gx / (s * v), gy / (s * v)];
}

export function gmmSample(g: GMM, rng: Rng): V2 {
  const m = g.means[Math.floor(rng() * g.means.length)];
  return [m[0] + g.s * randn(rng), m[1] + g.s * randn(rng)];
}

/** Marginal density of the first coordinate p(x₁) (a 1D mixture). */
export function gmmMarginalX(g: GMM, x: number): number {
  const v = g.s * g.s;
  return g.means.reduce((acc, [a]) => acc + Math.exp(-((x - a) ** 2) / (2 * v)), 0) / (g.means.length * Math.sqrt(2 * Math.PI * v));
}

/** Autoregressive sampling, exact: x₁ ~ p(x₁), then x₂ ~ p(x₂ | x₁) (component weights re-weighted by x₁). */
export function gmmSampleAR(g: GMM, rng: Rng): { x1: number; x2: number; weights: number[] } {
  const x1 = gmmSample(g, rng)[0];
  const v = g.s * g.s;
  const w = g.means.map(([a]) => Math.exp(-((x1 - a) ** 2) / (2 * v)));
  const tot = w.reduce((a, b) => a + b, 0);
  let u = rng() * tot;
  let k = 0;
  while (k < w.length - 1 && (u -= w[k]) > 0) k++;
  return { x1, x2: g.means[k][1] + g.s * randn(rng), weights: w.map((q) => q / tot) };
}

/** Geometric noise levels σ_max → σ_min (length `steps`). */
export const sigmaLadder = (steps: number, sMax = 1.2, sMin = 0.01) => Array.from({ length: steps }, (_, i) => sMax * (sMin / sMax) ** (i / Math.max(1, steps - 1)));

/**
 * One reverse step of variance-exploding diffusion from noise level σ to σ' < σ.
 * stochastic (reverse SDE, Euler–Maruyama): x ← x + (σ² − σ'²)·score + √(σ² − σ'²)·ξ.
 * deterministic (probability-flow ODE, Heun): dx/dσ = −σ·score — an invertible "flow" from noise to data.
 */
export function reverseStep(g: GMM, p: V2, s: number, s2: number, rng: Rng | null): V2 {
  if (rng) {
    const dv = s * s - s2 * s2;
    const sc = gmmScore(g, p[0], p[1], s * s);
    const r = Math.sqrt(Math.max(0, dv));
    return [p[0] + dv * sc[0] + r * randn(rng), p[1] + dv * sc[1] + r * randn(rng)];
  }
  const f = (q: V2, sig: number): V2 => { const sc = gmmScore(g, q[0], q[1], sig * sig); return [-sig * sc[0], -sig * sc[1]]; };
  const h = s2 - s;
  const k1 = f(p, s);
  const mid: V2 = [p[0] + h * k1[0], p[1] + h * k1[1]];
  const k2 = f(mid, s2);
  return [p[0] + (h / 2) * (k1[0] + k2[0]), p[1] + (h / 2) * (k1[1] + k2[1])];
}

/** Unadjusted Langevin step on the clean target: x ← x + ε·∇log p + √(2ε)·ξ (energy-based sampling). */
export function langevinStep(g: GMM, p: V2, eps: number, rng: Rng): V2 {
  const sc = gmmScore(g, p[0], p[1], 0);
  const r = Math.sqrt(2 * eps);
  return [p[0] + eps * sc[0] + r * randn(rng), p[1] + eps * sc[1] + r * randn(rng)];
}

/** Standard normal CDF (Abramowitz–Stegun 7.1.26 erf, |error| < 1.5e-7). */
export function normCdf(z: number): number {
  const t = 1 / (1 + (0.3275911 * Math.abs(z)) / Math.SQRT2);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-(z * z) / 2);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

/**
 * A latent-variable generator for the target: z₁ ~ N(0,1) picks a spot along the strokes through u = Φ(z₁)
 * (so every component is equally likely), z₂ adds the spread. This is the pushforward a GAN generator
 * or a VAE decoder learns; here it is written by hand.
 */
export function gmmPushforward(g: GMM, z1: number, z2: number, z3: number): V2 {
  const K = g.means.length;
  const k = Math.min(K - 1, Math.floor(normCdf(z1) * K));
  return [g.means[k][0] + g.s * z2, g.means[k][1] + g.s * z3];
}
