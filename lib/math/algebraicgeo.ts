// Algebraic geometry helpers: zero sets of f(x, y) by marching squares, curve intersections,
// numerical degree, and the group law on elliptic curves over ℝ and over 𝔽_p.

export type F2 = (x: number, y: number) => number;
export type View = { xmin: number; xmax: number; ymin: number; ymax: number };
export type Seg = [number, number, number, number]; // x1 y1 x2 y2

/** Sample f on an (n+1)×(n+1) grid over the view. Row j is y = ymin + j·dy. */
export function sampleGrid(f: F2, v: View, n: number) {
  const dx = (v.xmax - v.xmin) / n;
  const dy = (v.ymax - v.ymin) / n;
  const g = new Float64Array((n + 1) * (n + 1));
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) g[j * (n + 1) + i] = f(v.xmin + i * dx, v.ymin + j * dy);
  return { g, dx, dy };
}

/**
 * Marching squares: line segments approximating { f = 0 } inside the view, on an n×n grid.
 * Each cell's corners are classified by sign; the zero crossing on each edge is found by linear
 * interpolation. Saddle cells (cases 5 and 10) are resolved with the value at the cell centre.
 */
export function marchingSquares(f: F2, v: View, n = 80): Seg[] {
  const { g, dx, dy } = sampleGrid(f, v, n);
  const W = n + 1;
  const segs: Seg[] = [];
  const lerp = (a: number, b: number) => (a === b ? 0.5 : a / (a - b));
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const v0 = g[j * W + i]; // bottom-left
      const v1 = g[j * W + i + 1]; // bottom-right
      const v2 = g[(j + 1) * W + i + 1]; // top-right
      const v3 = g[(j + 1) * W + i]; // top-left
      if (![v0, v1, v2, v3].every(Number.isFinite)) continue;
      const c = (v0 > 0 ? 1 : 0) | (v1 > 0 ? 2 : 0) | (v2 > 0 ? 4 : 0) | (v3 > 0 ? 8 : 0);
      if (c === 0 || c === 15) continue;
      const x0 = v.xmin + i * dx;
      const y0 = v.ymin + j * dy;
      // edge points: b(ottom) r(ight) t(op) l(eft)
      const B: [number, number] = [x0 + lerp(v0, v1) * dx, y0];
      const R: [number, number] = [x0 + dx, y0 + lerp(v1, v2) * dy];
      const T: [number, number] = [x0 + lerp(v3, v2) * dx, y0 + dy];
      const L: [number, number] = [x0, y0 + lerp(v0, v3) * dy];
      const add = (p: [number, number], q: [number, number]) => segs.push([p[0], p[1], q[0], q[1]]);
      const centre = f(x0 + dx / 2, y0 + dy / 2) > 0;
      switch (c) {
        case 1: case 14: add(L, B); break;
        case 2: case 13: add(B, R); break;
        case 3: case 12: add(L, R); break;
        case 4: case 11: add(R, T); break;
        case 6: case 9: add(B, T); break;
        case 7: case 8: add(L, T); break;
        case 5: // v0, v2 positive
          if (centre) { add(L, T); add(B, R); } else { add(L, B); add(R, T); }
          break;
        case 10: // v1, v3 positive
          if (centre) { add(L, B); add(R, T); } else { add(L, T); add(B, R); }
          break;
      }
    }
  }
  return segs;
}

/** Newton's method on the system f = g = 0 with a numerical Jacobian. Returns null if it fails. */
export function newton2(f: F2, g: F2, x: number, y: number, iters = 30): [number, number] | null {
  for (let k = 0; k < iters; k++) {
    const fv = f(x, y);
    const gv = g(x, y);
    if (!Number.isFinite(fv) || !Number.isFinite(gv)) return null;
    if (Math.abs(fv) < 1e-12 && Math.abs(gv) < 1e-12) return [x, y];
    const h = 1e-6 * Math.max(1, Math.abs(x), Math.abs(y));
    const fx = (f(x + h, y) - f(x - h, y)) / (2 * h);
    const fy = (f(x, y + h) - f(x, y - h)) / (2 * h);
    const gx = (g(x + h, y) - g(x - h, y)) / (2 * h);
    const gy = (g(x, y + h) - g(x, y - h)) / (2 * h);
    const det = fx * gy - fy * gx;
    if (Math.abs(det) < 1e-14) return null;
    x -= (fv * gy - fy * gv) / det;
    y -= (fx * gv - fv * gx) / det;
  }
  return Math.abs(f(x, y)) < 1e-8 && Math.abs(g(x, y)) < 1e-8 ? [x, y] : null;
}

/**
 * Real intersection points of { f = 0 } and { g = 0 } inside the view: every grid cell where both
 * f and g change sign seeds Newton's method; results are de-duplicated.
 */
export function intersections(f: F2, g: F2, v: View, n = 60): [number, number][] {
  const A = sampleGrid(f, v, n);
  const Bg = sampleGrid(g, v, n);
  const W = n + 1;
  const out: [number, number][] = [];
  const tol = 1e-4 * Math.max(v.xmax - v.xmin, v.ymax - v.ymin);
  const changes = (arr: Float64Array, i: number, j: number) => {
    const c = [arr[j * W + i], arr[j * W + i + 1], arr[(j + 1) * W + i], arr[(j + 1) * W + i + 1]];
    if (!c.every(Number.isFinite)) return false;
    return Math.min(...c) <= 0 && Math.max(...c) >= 0;
  };
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      if (!changes(A.g, i, j) || !changes(Bg.g, i, j)) continue;
      const r = newton2(f, g, v.xmin + (i + 0.5) * A.dx, v.ymin + (j + 0.5) * A.dy);
      if (!r) continue;
      const [x, y] = r;
      if (x < v.xmin || x > v.xmax || y < v.ymin || y > v.ymax) continue;
      if (out.some(([a, b]) => Math.hypot(a - x, b - y) < tol)) continue;
      out.push([x, y]);
    }
  return out.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
}

/**
 * Total degree of a polynomial f(x, y), found numerically: along a generic line the restriction
 * g(t) = f(p + t·u) is a one-variable polynomial whose degree is the total degree of f, and its
 * (d+1)-st finite difference vanishes. Returns null if no degree ≤ maxDeg fits (not a polynomial).
 */
export function polyDegree(f: F2, maxDeg = 10): number | null {
  const p = [0.3127, -0.2459];
  const u = [0.8121, 0.5835];
  const vals = Array.from({ length: maxDeg + 3 }, (_, k) => f(p[0] + (k / 2) * u[0], p[1] + (k / 2) * u[1]));
  if (!vals.every(Number.isFinite)) return null;
  const scale = Math.max(1e-12, ...vals.map(Math.abs));
  let d = vals.slice();
  for (let deg = 0; deg <= maxDeg; deg++) {
    d = d.slice(1).map((v, i) => v - d[i]);
    if (d.every((v) => Math.abs(v) < 1e-10 * scale * 2 ** deg)) return deg;
  }
  return null;
}

// ---------- Elliptic curves y² = x³ + a x + b ----------

/** A point on an elliptic curve; null is the point at infinity O (the identity). */
export type ECPoint = [number, number] | null;

/** Discriminant Δ = −16(4a³ + 27b²); the curve is smooth (elliptic) iff Δ ≠ 0. */
export const ecDiscriminant = (a: number, b: number) => -16 * (4 * a ** 3 + 27 * b ** 2);

export const ecRhs = (a: number, b: number, x: number) => x ** 3 + a * x + b;

export const onCurve = (a: number, b: number, P: ECPoint, tol = 1e-6) =>
  P === null || Math.abs(P[1] ** 2 - ecRhs(a, b, P[0])) < tol * Math.max(1, Math.abs(P[1]) ** 2);

export const ecNeg = (P: ECPoint): ECPoint => (P === null ? null : [P[0], -P[1]]);

/**
 * Chord-and-tangent law over ℝ. The line through P and Q (tangent if P = Q) meets the curve in a
 * third point R*; P + Q is R* reflected in the x-axis. Returns the slope used too (null = vertical).
 */
export function ecAddDetail(a: number, P: ECPoint, Q: ECPoint, eps = 1e-9): { sum: ECPoint; third: ECPoint; slope: number | null } {
  if (P === null) return { sum: Q, third: ecNeg(Q), slope: null };
  if (Q === null) return { sum: P, third: ecNeg(P), slope: null };
  const [x1, y1] = P;
  const [x2, y2] = Q;
  let m: number;
  if (Math.abs(x1 - x2) < eps) {
    if (Math.abs(y1 + y2) < eps) return { sum: null, third: null, slope: null }; // Q = −P (incl. 2-torsion)
    m = (3 * x1 * x1 + a) / (2 * y1); // tangent
  } else m = (y2 - y1) / (x2 - x1);
  const x3 = m * m - x1 - x2;
  const y3 = m * (x1 - x3) - y1;
  return { sum: [x3, y3], third: [x3, -y3], slope: m };
}

export const ecAdd = (a: number, P: ECPoint, Q: ECPoint) => ecAddDetail(a, P, Q).sum;

// ---------- over 𝔽_p ----------

export const mod = (n: number, p: number) => ((n % p) + p) % p;

/** Modular inverse by the extended Euclidean algorithm (p prime, n ≢ 0). */
export function invMod(n: number, p: number): number {
  let [r0, r1] = [mod(n, p), p];
  let [s0, s1] = [1, 0];
  while (r1 !== 0) {
    const q = Math.floor(r0 / r1);
    [r0, r1] = [r1, r0 - q * r1];
    [s0, s1] = [s1, s0 - q * s1];
  }
  if (r0 !== 1) throw new Error(`${n} has no inverse mod ${p}`);
  return mod(s0, p);
}

export const isPrime = (n: number) => {
  if (n < 2 || !Number.isInteger(n)) return false;
  for (let d = 2; d * d <= n; d++) if (n % d === 0) return false;
  return true;
};

export const ecSmoothMod = (a: number, b: number, p: number) => mod(4 * a ** 3 + 27 * b ** 2, p) !== 0;

/** Group law on E(𝔽_p): y² = x³ + ax + b (p an odd prime). */
export function ecAddMod(a: number, p: number, P: ECPoint, Q: ECPoint): ECPoint {
  if (P === null) return Q;
  if (Q === null) return P;
  const [x1, y1] = P;
  const [x2, y2] = Q;
  let m: number;
  if (x1 === x2) {
    if (mod(y1 + y2, p) === 0) return null;
    m = mod((3 * x1 * x1 + a) * invMod(2 * y1, p), p);
  } else m = mod((y2 - y1) * invMod(x2 - x1, p), p);
  const x3 = mod(m * m - x1 - x2, p);
  const y3 = mod(m * (x1 - x3) - y1, p);
  return [x3, y3];
}

/** All affine points of E(𝔽_p), sorted by x then y. (#E = length + 1 for O.) */
export function ecPointsMod(a: number, b: number, p: number): [number, number][] {
  const sq: number[][] = Array.from({ length: p }, () => []);
  for (let y = 0; y < p; y++) sq[(y * y) % p].push(y);
  const pts: [number, number][] = [];
  for (let x = 0; x < p; x++) for (const y of sq[mod(x * x * x + a * x + b, p)]) pts.push([x, y]);
  return pts;
}

/** Multiples P, 2P, 3P, … until O; the order of P is the length (O counted). */
export function ecMultiplesMod(a: number, p: number, P: ECPoint, max = 1000): ECPoint[] {
  const out: ECPoint[] = [];
  let Q: ECPoint = P;
  for (let k = 0; k < max; k++) {
    out.push(Q);
    if (Q === null) break;
    Q = ecAddMod(a, p, Q, P);
  }
  return out;
}

export const ecOrderMod = (a: number, p: number, P: ECPoint) => (P === null ? 1 : ecMultiplesMod(a, p, P).length);
