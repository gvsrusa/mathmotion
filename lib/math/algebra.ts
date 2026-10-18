// Pure math for the algebra / functions / sequences / Euclid visuals (p2-c).
import type { Fn } from "./calculus";

export type Pt = [number, number];

/* ---------- polynomials & factoring ---------- */

/** Tiles in the rectangle (x + p)(x + q): one x², (p + q) x-strips and p·q unit squares. */
export function tileCounts(p: number, q: number) {
  return { x2: 1, x: p + q, unit: p * q };
}

/** Integer pairs (p, q), p ≤ q, with p + q = b and p·q = c — the factorisations x² + bx + c = (x + p)(x + q). */
export function factorPairs(b: number, c: number): [number, number][] {
  const out: [number, number][] = [];
  const lim = Math.max(Math.abs(b), Math.abs(c), 1) + 1;
  for (let p = -lim; p <= lim; p++) {
    const q = b - p;
    if (p <= q && p * q === c) out.push([p, q]);
  }
  return out;
}

/** Expand (x + p)(x + q) → [1, p + q, p·q] (coefficients of x², x, 1). */
export const expandBinomials = (p: number, q: number): [number, number, number] => [1, p + q, p * q];

/* ---------- quadratics ---------- */

export const discriminant = (a: number, b: number, c: number) => b * b - 4 * a * c;

/** Real roots of ax² + bx + c (a ≠ 0), sorted ascending; a double root is returned once. */
export function quadRoots(a: number, b: number, c: number): number[] {
  const d = discriminant(a, b, c);
  if (d < -1e-12) return [];
  if (Math.abs(d) <= 1e-12) return [-b / (2 * a)];
  const s = Math.sqrt(d);
  // numerically stable form
  const q = -0.5 * (b + Math.sign(b || 1) * s);
  const r = [q / a, c / q].filter(Number.isFinite);
  if (r.length < 2) return [(-b - s) / (2 * a), (-b + s) / (2 * a)].sort((u, v) => u - v);
  return r.map((v) => v + 0).sort((u, v) => u - v);
}

/** Vertex (h, k) of ax² + bx + c: completing the square gives a(x − h)² + k. */
export function vertexOf(a: number, b: number, c: number): Pt {
  const h = -b / (2 * a);
  return [h, c - (b * b) / (4 * a)];
}

/** Standard-form coefficients [b, c] of a(x − h)² + k. */
export const fromVertex = (a: number, h: number, k: number): [number, number] => [-2 * a * h, a * h * h + k];

/* ---------- functions ---------- */

/**
 * Sample f on [a, b]: the range is the y-shadow, the defined pieces the x-shadow.
 * Returns min/max of finite values, the sub-intervals where f is finite (|y| ≤ cap, ends found
 * by bisection) and the range as a union of intervals (assuming f is continuous between samples).
 */
export function sampleShadow(f: Fn, a: number, b: number, n = 600, cap = 1e6) {
  const val = (x: number) => {
    try {
      const y = f(x);
      return Number.isFinite(y) && Math.abs(y) <= cap ? y : NaN;
    } catch {
      return NaN;
    }
  };
  // boundary between a defined point g and an undefined point u
  const edge = (g: number, u: number) => {
    for (let i = 0; i < 50; i++) {
      const m = (g + u) / 2;
      if (Number.isNaN(val(m))) u = m;
      else g = m;
    }
    return g;
  };
  const pieces: [number, number][] = [];
  const spans: [number, number][] = [];
  const add = (y0: number, y1: number) => spans.push([Math.min(y0, y1), Math.max(y0, y1)]);
  // a jump (pole) between two defined samples: the midpoint escapes far outside them
  const jump = (x0: number, y0: number, x1: number, y1: number) => {
    const ym = val((x0 + x1) / 2);
    const d = Math.abs(y1 - y0) + 1e-9;
    if (Number.isNaN(ym) || ym < Math.min(y0, y1) - d || ym > Math.max(y0, y1) + d) return true;
    if (y0 * y1 >= 0) return false;
    // sign change: a root (|f| small there) or a pole like 1/x (|f| blows up)?
    let [l, r, yl] = [x0, x1, y0];
    for (let i = 0; i < 50; i++) {
      const m = (l + r) / 2;
      const v = val(m);
      if (Number.isNaN(v)) return true;
      if (Math.sign(v) === Math.sign(yl)) [l, yl] = [m, v];
      else r = m;
    }
    return Math.abs(yl) > d;
  };
  let start: number | null = null;
  let px = a;
  let py = NaN;
  for (let i = 0; i <= n; i++) {
    const x = a + ((b - a) * i) / n;
    const y = val(x);
    if (!Number.isNaN(y)) {
      if (start === null) {
        start = i === 0 ? x : edge(x, px);
        add(val(start), y);
      } else if (jump(px, py, x, y)) {
        pieces.push([start, px]);
        start = x;
        add(y, y);
      } else add(py, y);
    } else if (start !== null) {
      const e = edge(px, x);
      add(py, val(e));
      pieces.push([start, e]);
      start = null;
    }
    px = x;
    py = y;
  }
  if (start !== null) pieces.push([start, b]);
  spans.sort((p, q) => p[0] - q[0]);
  const range: [number, number][] = [];
  for (const sp of spans) {
    const last = range[range.length - 1];
    if (last && sp[0] <= last[1] + 1e-9) last[1] = Math.max(last[1], sp[1]);
    else range.push([...sp]);
  }
  const min = range.length ? range[0][0] : Infinity;
  const max = range.length ? range[range.length - 1][1] : -Infinity;
  return { min, max, pieces, range };
}

/**
 * Outputs of f on an unbounded tail: x ≥ from (dir = 1) or x ≤ from (dir = −1), sampled geometrically
 * out to |x − from| ≈ 10⁸. Returns the span [lo, hi] of finite outputs (|y| ≤ cap) and, for each end,
 * whether it is only *approached* far out (an asymptote such as 1/x → 0, so that value is never
 * reached and the range end is open). Null if f has no finite output on the tail.
 */
export function tailShadow(f: Fn, from: number, dir: 1 | -1, cap = 1e6) {
  const ys: number[] = [];
  for (let k = 0; k <= 80; k++) {
    let y: number;
    try {
      y = f(from + dir * (10 ** (k / 10) - 1));
    } catch {
      y = NaN;
    }
    if (Number.isFinite(y) && Math.abs(y) <= cap) ys.push(y);
  }
  if (!ys.length) return null;
  let lo = Math.min(...ys);
  let hi = Math.max(...ys);
  const last = ys[ys.length - 1];
  const settled = ys.length > 3 && Math.abs(last - ys[ys.length - 2]) < 1e-6 * (1 + Math.abs(last));
  const limit = Math.abs(last) < 1e-6 ? 0 : last;
  const loOpen = settled && last === lo && ys[ys.length - 2] !== last;
  const hiOpen = settled && last === hi && ys[ys.length - 2] !== last;
  if (loOpen) lo = limit;
  if (hiOpen) hi = limit;
  return { lo, hi, loOpen, hiOpen };
}

/** Apply machines in order: compose([f, g])(x) = g(f(x)). Returns every intermediate value. */
export function runChain(fs: Fn[], x: number): number[] {
  const vals = [x];
  for (const f of fs) vals.push(f(vals[vals.length - 1]));
  return vals;
}

/** Reflect a point in the line y = x, with t ∈ [0, 1] sliding it straight across (t = 1: (y, x)). */
export const mirrorPoint = ([x, y]: Pt, t = 1): Pt => [x + (y - x) * t, y + (x - y) * t];

/** Horizontal-line test on samples: true if some y-value is hit at two x's that are not neighbours. */
export function failsHorizontalLineTest(f: Fn, a: number, b: number, n = 400) {
  let dir = 0;
  let prev = f(a);
  for (let i = 1; i <= n; i++) {
    const y = f(a + ((b - a) * i) / n);
    if (!Number.isFinite(y) || !Number.isFinite(prev)) {
      prev = y;
      continue;
    }
    const d = Math.sign(y - prev);
    if (d !== 0) {
      if (dir !== 0 && d !== dir) return true;
      dir = d;
    }
    prev = y;
  }
  return false;
}

/* ---------- exponentials & logs ---------- */

export const expValue = (a: number, r: number, t: number) => a * r ** t;
export const linValue = (a: number, d: number, t: number) => a + d * t;
/** Time for a·rᵗ to double (r > 1) or halve (r < 1): ln 2 / |ln r|. */
export const doublingTime = (r: number) => Math.LN2 / Math.abs(Math.log(r));
/** First whole t ≥ 0 at which the exponential a·rᵗ overtakes the line a₀ + d·t (or −1 within tMax). */
export function overtake(a: number, r: number, a0: number, d: number, tMax = 200) {
  for (let t = 1; t <= tMax; t++) if (expValue(a, r, t) > linValue(a0, d, t)) return t;
  return -1;
}
/** log_b(n): how many multiplications by b take 1 to n. */
export const logBase = (b: number, n: number) => Math.log(n) / Math.log(b);
/** The whole-step staircase 1, b, b², … up to the last power ≤ n (b > 1, n ≥ 1). */
export function powerSteps(b: number, n: number): number[] {
  const out = [1];
  while (out[out.length - 1] * b <= n * (1 + 1e-12) && out.length < 64) out.push(out[out.length - 1] * b);
  return out;
}

/* ---------- sequences & series ---------- */

export const arithTerm = (a: number, d: number, n: number) => a + (n - 1) * d;
export const geomTerm = (a: number, r: number, n: number) => a * r ** (n - 1);
export const arithSum = (a: number, d: number, n: number) => (n * (2 * a + (n - 1) * d)) / 2;
export const geomSum = (a: number, r: number, n: number) => (r === 1 ? a * n : (a * (1 - r ** n)) / (1 - r));
export function terms(kind: "arith" | "geom", a: number, k: number, n: number): number[] {
  return Array.from({ length: n }, (_, i) => (kind === "arith" ? arithTerm(a, k, i + 1) : geomTerm(a, k, i + 1)));
}
export const partialSums = (t: number[]) => t.reduce<number[]>((s, v) => [...s, (s[s.length - 1] ?? 0) + v], []);

/* ---------- Euclid: angles & triangles ---------- */

const deg = (r: number) => (r * 180) / Math.PI;
/** Angle at vertex V between rays V→A and V→B, in degrees, 0…180. */
export function angleAt(V: Pt, A: Pt, B: Pt) {
  const u = [A[0] - V[0], A[1] - V[1]];
  const v = [B[0] - V[0], B[1] - V[1]];
  const c = (u[0] * v[0] + u[1] * v[1]) / (Math.hypot(u[0], u[1]) * Math.hypot(v[0], v[1]));
  return deg(Math.acos(Math.max(-1, Math.min(1, c))));
}
/** Counter-clockwise turn from ray direction a to b, degrees in [0, 360). */
export const ccwAngle = (a: number, b: number) => (((b - a) % 360) + 360) % 360;
export function angleType(d: number) {
  const e = 1e-6;
  if (d < e) return "zero";
  if (d < 90 - e) return "acute";
  if (d <= 90 + e) return "right";
  if (d < 180 - e) return "obtuse";
  if (d <= 180 + e) return "straight";
  if (d < 360 - e) return "reflex";
  return "full turn";
}
/** The eight angles where a transversal crosses two parallels at angle θ (degrees): pairs equal θ or 180 − θ. */
export function transversalAngles(theta: number): number[] {
  const s = 180 - theta;
  // order at each crossing: top-right, top-left, bottom-left, bottom-right
  return [theta, s, theta, s, theta, s, theta, s];
}

export const dist = (a: Pt, b: Pt) => Math.hypot(a[0] - b[0], a[1] - b[1]);
/** Angles (degrees) at A, B, C of triangle ABC. */
export const triAngles = (A: Pt, B: Pt, C: Pt): [number, number, number] => [angleAt(A, B, C), angleAt(B, C, A), angleAt(C, A, B)];
/** Side lengths [a, b, c] opposite A, B, C. */
export const triSides = (A: Pt, B: Pt, C: Pt): [number, number, number] => [dist(B, C), dist(C, A), dist(A, B)];
export const triArea = (A: Pt, B: Pt, C: Pt) => Math.abs((B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1])) / 2;
/** SSS: same three side lengths (in any order). */
export function congruentSSS(s: number[], t: number[], tol = 0.05) {
  const a = [...s].sort((x, y) => x - y);
  const b = [...t].sort((x, y) => x - y);
  return a.every((v, i) => Math.abs(v - b[i]) <= tol);
}
/** Scale factor k if t's sorted sides are k × s's sorted sides (within relative tol), else NaN. */
export function similarityRatio(s: number[], t: number[], tol = 0.02) {
  const a = [...s].sort((x, y) => x - y);
  const b = [...t].sort((x, y) => x - y);
  if (a[0] <= 0) return NaN;
  const k = b[0] / a[0];
  return a.every((v, i) => Math.abs(b[i] - k * v) <= tol * k * v + 1e-9) ? k : NaN;
}
/** Scale points about a centre. */
export const scaleAbout = (P: Pt, O: Pt, k: number): Pt => [O[0] + k * (P[0] - O[0]), O[1] + k * (P[1] - O[1])];
