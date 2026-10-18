// Linear algebra core for the linalg visuals. Pure functions, no dependencies.
// Matrices are row-major arrays of rows: [[a, b], [c, d]] is the matrix with first ROW (a, b).
// Its COLUMNS are the images of the basis vectors: î ↦ (a, c), ĵ ↦ (b, d).

export type Vec = number[];
export type Mat = number[][];
export type V2 = [number, number];
export type M2 = [[number, number], [number, number]];

const EPS = 1e-10;

// ── vectors ──────────────────────────────────────────────────────────────────
export const dot = (u: Vec, v: Vec) => u.reduce((s, x, i) => s + x * v[i], 0);
export const norm = (v: Vec) => Math.sqrt(dot(v, v));
export const addV = (u: Vec, v: Vec) => u.map((x, i) => x + v[i]);
export const subV = (u: Vec, v: Vec) => u.map((x, i) => x - v[i]);
export const scaleV = (v: Vec, k: number) => v.map((x) => x * k);
export const normalize = (v: Vec) => {
  const n = norm(v);
  return n < EPS ? v.map(() => 0) : scaleV(v, 1 / n);
};
/** Orthogonal projection of v onto the line spanned by u: (v·u / u·u) u. Zero if u = 0. */
export const proj = (v: Vec, u: Vec) => {
  const uu = dot(u, u);
  return uu < EPS ? u.map(() => 0) : scaleV(u, dot(v, u) / uu);
};
/** Angle between u and v in radians (0..π). NaN if either is zero. */
export const angleBetween = (u: Vec, v: Vec) => {
  const n = norm(u) * norm(v);
  return n < EPS ? NaN : Math.acos(Math.max(-1, Math.min(1, dot(u, v) / n)));
};
/** Outer product u vᵀ (a rank-1 matrix). */
export const outer = (u: Vec, v: Vec): Mat => u.map((x) => v.map((y) => x * y));
/** Rank-1 order-3 tensor T[i][j][k] = u_i v_j w_k. */
export const outer3 = (u: Vec, v: Vec, w: Vec): number[][][] => u.map((x) => v.map((y) => w.map((z) => x * y * z)));

// ── matrices ─────────────────────────────────────────────────────────────────
export const identity = (n: number): Mat => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
export const transpose = (A: Mat): Mat => A[0].map((_, j) => A.map((r) => r[j]));
export const matMul = (A: Mat, B: Mat): Mat => A.map((r) => B[0].map((_, j) => r.reduce((s, x, k) => s + x * B[k][j], 0)));
export const apply = (A: Mat, v: Vec): Vec => A.map((r) => dot(r, v));
export const apply2 = (A: Mat, v: V2): V2 => [A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1]];
/** (1−t)·A + t·B, entrywise. With A = I this is the "identity → B" animation path. */
export const lerpMat = (A: Mat, B: Mat, t: number): Mat => A.map((r, i) => r.map((x, j) => x + (B[i][j] - x) * t));
export const col = (A: Mat, j: number): Vec => A.map((r) => r[j]);
export const trace = (A: Mat) => A.reduce((s, r, i) => s + r[i], 0);

export const det2 = (A: Mat) => A[0][0] * A[1][1] - A[0][1] * A[1][0];
export const det3 = (A: Mat) =>
  A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);

/** Determinant of any square matrix (Gaussian elimination with partial pivoting). */
export function det(A: Mat): number {
  const n = A.length;
  if (n === 1) return A[0][0];
  if (n === 2) return det2(A);
  if (n === 3) return det3(A);
  const M = A.map((r) => [...r]);
  let d = 1;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < EPS) return 0;
    if (p !== c) {
      [M[p], M[c]] = [M[c], M[p]];
      d = -d;
    }
    d *= M[c][c];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k < n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return d;
}

/** Reduced row-echelon form, the pivot columns, and the rank. `tol` treats tiny entries as 0. */
export function rref(A: Mat, tol = 1e-9): { R: Mat; pivots: number[]; rank: number } {
  const R = A.map((r) => [...r]);
  const m = R.length;
  const n = R[0].length;
  const pivots: number[] = [];
  let row = 0;
  for (let c = 0; c < n && row < m; c++) {
    let p = row;
    for (let r = row + 1; r < m; r++) if (Math.abs(R[r][c]) > Math.abs(R[p][c])) p = r;
    if (Math.abs(R[p][c]) < tol) continue;
    [R[p], R[row]] = [R[row], R[p]];
    const piv = R[row][c];
    for (let k = 0; k < n; k++) R[row][k] /= piv;
    for (let r = 0; r < m; r++) {
      if (r === row) continue;
      const f = R[r][c];
      if (f !== 0) for (let k = 0; k < n; k++) R[r][k] -= f * R[row][k];
    }
    pivots.push(c);
    row++;
  }
  for (const r of R) for (let k = 0; k < n; k++) if (Math.abs(r[k]) < tol) r[k] = 0;
  return { R, pivots, rank: pivots.length };
}

export const rank = (A: Mat, tol = 1e-9) => rref(A, tol).rank;

/** A basis of the null space {x : Ax = 0} (one vector per free column). Empty if only x = 0. */
export function nullSpace(A: Mat, tol = 1e-9): Vec[] {
  const { R, pivots } = rref(A, tol);
  const n = A[0].length;
  const free = Array.from({ length: n }, (_, i) => i).filter((c) => !pivots.includes(c));
  return free.map((f) => {
    const x = Array(n).fill(0);
    x[f] = 1;
    pivots.forEach((pc, r) => (x[pc] = -R[r][f]));
    return x;
  });
}

/** Inverse by Gauss–Jordan, or null if the matrix is singular (|det| below tol). */
export function inverse(A: Mat, tol = 1e-10): Mat | null {
  const n = A.length;
  const aug = A.map((r, i) => [...r, ...identity(n)[i]]);
  const { R, rank: rk } = rref(aug, tol);
  if (rk < n || R.slice(0, n).some((r, i) => Math.abs(r[i] - 1) > 1e-9)) return null;
  return R.map((r) => r.slice(n));
}

/** Solve A x = b for square invertible A (null if singular). */
export const solve = (A: Mat, b: Vec): Vec | null => {
  const inv = inverse(A);
  return inv ? apply(inv, b) : null;
};

// ── eigen ────────────────────────────────────────────────────────────────────
export type Eig2 =
  | { real: true; values: [number, number]; vectors: [V2, V2] }
  | { real: false; values: [{ re: number; im: number }, { re: number; im: number }]; vectors: null };

/**
 * Eigen-decomposition of a 2×2 matrix from λ² − (tr)λ + det = 0. Real case returns unit
 * eigenvectors with values sorted descending (λ1 ≥ λ2). For a repeated eigenvalue the two vectors
 * may coincide (defective, e.g. a shear) or be any orthonormal pair (λI).
 */
export function eig2(A: Mat): Eig2 {
  const [[a, b], [c, d]] = A;
  const tr = a + d;
  const disc = (a - d) ** 2 + 4 * b * c;
  if (disc < -1e-12) {
    const s = Math.sqrt(-disc) / 2;
    return { real: false, values: [{ re: tr / 2, im: s }, { re: tr / 2, im: -s }], vectors: null };
  }
  const s = Math.sqrt(Math.max(0, disc)) / 2;
  const l1 = tr / 2 + s;
  const l2 = tr / 2 - s;
  const vecFor = (l: number, other: V2 | null): V2 => {
    // (A − λI) v = 0: use the larger row for stability
    const r1: V2 = [a - l, b];
    const r2: V2 = [c, d - l];
    const r = Math.hypot(...r1) >= Math.hypot(...r2) ? r1 : r2;
    if (Math.hypot(...r) < 1e-9) return other ? [-other[1], other[0]] : [1, 0]; // A = λI: everything is an eigenvector
    const v: V2 = [-r[1], r[0]];
    const n = Math.hypot(...v);
    const u: V2 = [v[0] / n, v[1] / n];
    // canonical sign: first non-zero component positive
    const flip = u[0] < -1e-12 || (Math.abs(u[0]) <= 1e-12 && u[1] < 0) ? -1 : 1;
    return [u[0] * flip + 0, u[1] * flip + 0]; // + 0 turns −0 into 0
  };
  const v1 = vecFor(l1, null);
  const v2 = Math.abs(l1 - l2) < 1e-12 ? vecFor(l2, v1) : vecFor(l2, null);
  return { real: true, values: [l1, l2], vectors: [v1, v2] };
}

/**
 * Symmetric eigen-decomposition by cyclic Jacobi rotations (any n). Returns eigenvalues sorted
 * descending and the matching orthonormal eigenvectors as `vectors[i]`. A = Q Λ Qᵀ.
 */
export function eigSym(A: Mat, maxSweeps = 60): { values: number[]; vectors: Vec[] } {
  const n = A.length;
  const M = A.map((r) => [...r]);
  const V = identity(n);
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += M[p][q] ** 2;
    if (off < 1e-24) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(M[p][q]) < 1e-300) continue;
        const theta = (M[q][q] - M[p][p]) / (2 * M[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const mkp = M[k][p];
          const mkq = M[k][q];
          M[k][p] = c * mkp - s * mkq;
          M[k][q] = s * mkp + c * mkq;
        }
        for (let k = 0; k < n; k++) {
          const mpk = M[p][k];
          const mqk = M[q][k];
          M[p][k] = c * mpk - s * mqk;
          M[q][k] = s * mpk + c * mqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => M[j][j] - M[i][i]);
  return {
    values: order.map((i) => M[i][i]),
    vectors: order.map((i) => {
      const v = V.map((r) => r[i]);
      const k = v.findIndex((x) => Math.abs(x) > 1e-12);
      return k >= 0 && v[k] < 0 ? v.map((x) => -x) : v;
    }),
  };
}

// ── orthogonality ────────────────────────────────────────────────────────────
export type GSStep = { v: Vec; projections: Vec[]; w: Vec; e: Vec | null };

/**
 * Classical Gram–Schmidt with the intermediate steps: for each input v_k, the projections onto the
 * previous e's, the leftover w_k = v_k − Σ proj, and e_k = w_k/|w_k| (null if v_k is dependent).
 */
export function gramSchmidtSteps(vs: Vec[], tol = 1e-9): GSStep[] {
  const es: Vec[] = [];
  return vs.map((v) => {
    const projections = es.map((e) => scaleV(e, dot(v, e)));
    const w = projections.reduce((acc, p) => subV(acc, p), v);
    const e = norm(w) < tol ? null : normalize(w);
    if (e) es.push(e);
    return { v, projections, w, e };
  });
}

/** Orthonormal basis of span(vs) (dependent vectors are skipped). */
export const gramSchmidt = (vs: Vec[]) => gramSchmidtSteps(vs).flatMap((s) => (s.e ? [s.e] : []));

/** QR from Gram–Schmidt: A = Q R with Q's columns orthonormal, R upper triangular (A full column rank). */
export function qr(A: Mat): { Q: Mat; R: Mat } {
  const cols = transpose(A);
  const es = gramSchmidt(cols);
  const Q = transpose(es);
  const R = es.map((e, i) => cols.map((c, j) => (j < i ? 0 : dot(e, c))));
  return { Q, R };
}

/** Least squares: the x minimising |Ax − b|, from the normal equations AᵀA x = Aᵀb (A full column rank). */
export function leastSquares(A: Mat, b: Vec): Vec | null {
  const At = transpose(A);
  return solve(matMul(At, A), apply(At, b));
}

export type LineFit = { m: number; b: number; residuals: number[]; sse: number; fitted: number[] };

/** Best-fit line y = m x + b through points (least squares, vertical residuals). */
export function fitLine(points: V2[]): LineFit | null {
  const A = points.map(([x]) => [x, 1]);
  const y = points.map((p) => p[1]);
  const sol = points.length >= 2 ? leastSquares(A, y) : null;
  if (!sol) return null;
  const [m, b] = sol;
  return { m, b, ...lineErrors(points, m, b) };
}

/** Residuals r_i = y_i − (m x_i + b) and their sum of squares, for any line. */
export function lineErrors(points: V2[], m: number, b: number) {
  const fitted = points.map(([x]) => m * x + b);
  const residuals = points.map((p, i) => p[1] - fitted[i]);
  return { fitted, residuals, sse: residuals.reduce((s, r) => s + r * r, 0) };
}

// ── SVD / PCA ────────────────────────────────────────────────────────────────
export type SVD2 = { U: Mat; S: [number, number]; V: Mat };

/** SVD of a 2×2 matrix: A = U diag(σ1, σ2) Vᵀ with σ1 ≥ σ2 ≥ 0 and U, V orthogonal. */
export function svd2(A: Mat): SVD2 {
  const { values, vectors } = eigSym(matMul(transpose(A), A));
  const S: [number, number] = [Math.sqrt(Math.max(0, values[0])), Math.sqrt(Math.max(0, values[1]))];
  const V = transpose(vectors);
  const us: V2[] = [];
  for (let i = 0; i < 2; i++) {
    if (S[i] > 1e-9) {
      const u = apply2(A, vectors[i] as V2);
      us.push([u[0] / S[i], u[1] / S[i]]);
    } else {
      const prev = us[0] ?? ([1, 0] as V2);
      us.push(i === 0 ? [1, 0] : [-prev[1], prev[0]]);
    }
  }
  return { U: transpose(us), S, V };
}

/**
 * The same SVD written as rotation · stretch · rotation, ready to animate:
 * A = R(phiU) · diag(s1, s2) · R(phiV)ᵀ, with s1 ≥ |s2|. If det A < 0 the reflection is
 * carried by a negative s2 (a "flip" during the stretch step) so both outer factors are rotations.
 */
export function svd2Rotations(A: Mat): { phiU: number; phiV: number; s1: number; s2: number } {
  const { U, S, V } = svd2(A);
  let u = U;
  let v = V;
  let s2 = S[1];
  if (det2(v) < 0) {
    v = [[v[0][0], -v[0][1]], [v[1][0], -v[1][1]]];
    u = [[u[0][0], -u[0][1]], [u[1][0], -u[1][1]]];
  }
  if (det2(u) < 0) {
    u = [[u[0][0], -u[0][1]], [u[1][0], -u[1][1]]];
    s2 = -s2;
  }
  return { phiU: Math.atan2(u[1][0], u[0][0]), phiV: Math.atan2(v[1][0], v[0][0]), s1: S[0], s2 };
}

export const rot = (phi: number): M2 => [
  [Math.cos(phi), -Math.sin(phi)],
  [Math.sin(phi), Math.cos(phi)],
];

export const mean2 = (pts: V2[]): V2 => {
  const n = pts.length || 1;
  return [pts.reduce((s, p) => s + p[0], 0) / n, pts.reduce((s, p) => s + p[1], 0) / n];
};

/** Sample covariance matrix (divides by n − 1) of 2D points. */
export function cov2(pts: V2[]): M2 {
  const [mx, my] = mean2(pts);
  const d = Math.max(1, pts.length - 1);
  let xx = 0, xy = 0, yy = 0;
  for (const [x, y] of pts) {
    xx += (x - mx) ** 2;
    xy += (x - mx) * (y - my);
    yy += (y - my) ** 2;
  }
  return [[xx / d, xy / d], [xy / d, yy / d]];
}

export type PCA2 = { mean: V2; axes: [V2, V2]; variances: [number, number]; explained: [number, number] };

/** PCA of a 2D point cloud: principal axes (unit, PC1 first), their variances and explained fractions. */
export function pca2(pts: V2[]): PCA2 {
  const C = cov2(pts);
  const { values, vectors } = eigSym(C);
  const total = values[0] + values[1] || 1;
  return {
    mean: mean2(pts),
    axes: [vectors[0] as V2, vectors[1] as V2],
    variances: [values[0], values[1]],
    explained: [values[0] / total, values[1] / total],
  };
}

/** Variance of the cloud measured along a unit direction u: uᵀ C u. */
export const varianceAlong = (pts: V2[], u: V2) => {
  const C = cov2(pts);
  return dot(apply2(C, u), u);
};

/** Tiny seeded PRNG (mulberry32) and a standard normal sample, so clouds are reproducible. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

/** A reproducible elongated cloud: n points, std devs (sx, sy) along axes rotated by angle, centred at c. */
export function makeCloud(n: number, sx: number, sy: number, angle: number, seed = 7, c: V2 = [0, 0]): V2[] {
  const r = rng(seed);
  const R = rot(angle);
  return Array.from({ length: n }, () => {
    const p = apply2(R, [gauss(r) * sx, gauss(r) * sy]);
    return [p[0] + c[0], p[1] + c[1]] as V2;
  });
}

// ── functions as vectors ─────────────────────────────────────────────────────
/** Named functions a lesson can pick by string (props must be serialisable). */
export const FN_LIBRARY: Record<string, { label: string; f: (x: number) => number }> = {
  "1": { label: "1", f: () => 1 },
  x: { label: "x", f: (x) => x },
  x2: { label: "x²", f: (x) => x * x },
  x3: { label: "x³", f: (x) => x * x * x },
  sin: { label: "sin x", f: Math.sin },
  cos: { label: "cos x", f: Math.cos },
  exp: { label: "eˣ", f: Math.exp },
  bump: { label: "e^(−x²)", f: (x) => Math.exp(-x * x) },
  abs: { label: "|x|", f: Math.abs },
};

/** Values of f at n equally spaced points from a to b (inclusive): the function as a vector in ℝⁿ. */
export const sampleFn = (f: (x: number) => number, a: number, b: number, n: number) =>
  Array.from({ length: n }, (_, i) => f(n === 1 ? a : a + ((b - a) * i) / (n - 1)));

/** ⟨f, g⟩ = ∫ₐᵇ f g dx by composite Simpson's rule (n even). */
export function fnInner(f: (x: number) => number, g: (x: number) => number, a: number, b: number, n = 200) {
  const h = (b - a) / n;
  let s = f(a) * g(a) + f(b) * g(b);
  for (let i = 1; i < n; i++) {
    const x = a + i * h;
    s += (i % 2 ? 4 : 2) * f(x) * g(x);
  }
  return (s * h) / 3;
}

/** Polynomial c₀ + c₁x + c₂x² + … evaluated by Horner's rule. */
export const polyEval = (c: number[], x: number) => c.reduceRight((acc, k) => acc * x + k, 0);
