// Pure numeric core for the "calculus techniques" visuals (product rule, optimisation, FTC,
// integration by parts / substitution, convergence tests, parametric curves).
import { derivative, type Fn } from "./calculus";

/** Composite Simpson's rule on [a, b] with n (made even) panels. Works for b < a (signed). */
export function simpson(f: Fn, a: number, b: number, n = 200): number {
  if (a === b) return 0;
  const m = n % 2 ? n + 1 : n;
  const h = (b - a) / m;
  let s = f(a) + f(b);
  for (let i = 1; i < m; i++) s += (i % 2 ? 4 : 2) * f(a + i * h);
  return (s * h) / 3;
}

/** Running integral A(x) = ∫_a^x f on an n-step grid from a to b (trapezoid on a fine grid). */
export function cumulativeIntegral(f: Fn, a: number, b: number, n = 400) {
  const xs = [a];
  const As = [0];
  const h = (b - a) / n;
  let prev = f(a);
  let acc = 0;
  for (let i = 1; i <= n; i++) {
    const x = a + i * h;
    // Simpson on each cell (midpoint sample) keeps it accurate with modest n
    const mid = f(x - h / 2);
    const cur = f(x);
    acc += (h / 6) * (prev + 4 * mid + cur);
    xs.push(x);
    As.push(acc);
    prev = cur;
  }
  return { xs, As };
}

/** Linear interpolation into a sampled table. */
export function interp(xs: number[], ys: number[], x: number): number {
  if (x <= xs[0]) return ys[0];
  const n = xs.length - 1;
  if (x >= xs[n]) return ys[n];
  const h = (xs[n] - xs[0]) / n;
  const i = Math.min(n - 1, Math.floor((x - xs[0]) / h));
  const t = (x - xs[i]) / (xs[i + 1] - xs[i]);
  return ys[i] + t * (ys[i + 1] - ys[i]);
}

// ---------- product & chain rule ----------

/** Growing rectangle u·v when u → u+du, v → v+dv: the three new pieces. */
export function productPieces(u: number, v: number, du: number, dv: number) {
  return { vdu: v * du, udv: u * dv, corner: du * dv, total: (u + du) * (v + dv) - u * v };
}

/** Chain rule factors at x: inner slope g'(x), outer slope f'(g(x)), product = (f∘g)'(x). */
export function chainFactors(outer: Fn, inner: Fn, x: number) {
  const u = inner(x);
  const gp = derivative(inner, x);
  const fp = derivative(outer, u);
  return { u, y: outer(u), gp, fp, total: gp * fp };
}

// ---------- optimisation & related rates ----------

/** Open box from a W×H sheet with x×x squares cut from each corner. */
export const boxVolume = (x: number, W: number, H: number) => x * (W - 2 * x) * (H - 2 * x);
export const boxVolumeDeriv = (x: number, W: number, H: number) => 12 * x * x - 4 * (W + H) * x + W * H;
/** Cut size that maximises the volume: the smaller root of V'(x) = 0. */
export const boxOptimum = (W: number, H: number) => (W + H - Math.sqrt(W * W - W * H + H * H)) / 6;

/** Ladder of length L, foot x from the wall moving at dx/dt: top height and its rate. */
export function ladder(L: number, x: number, dxdt: number) {
  const y = Math.sqrt(Math.max(0, L * L - x * x));
  return { y, dydt: y > 0 ? (-x / y) * dxdt : -Infinity };
}

/** Position, velocity and acceleration of s(t) by central differences. */
export function motion(s: Fn, t: number, h = 1e-3) {
  return { s: s(t), v: (s(t + h) - s(t - h)) / (2 * h), a: (s(t + h) - 2 * s(t) + s(t - h)) / (h * h) };
}

// ---------- integration by parts / substitution ----------

/** For the curve (u(t), v(t)), t0 → t1: ∫v du, ∫u dv and the rectangle difference u1v1 − u0v0. */
export function partsAreas(u: Fn, v: Fn, t0: number, t1: number, n = 400) {
  const vdu = simpson((t) => v(t) * derivative(u, t), t0, t1, n);
  const udv = simpson((t) => u(t) * derivative(v, t), t0, t1, n);
  return { vdu, udv, boundary: u(t1) * v(t1) - u(t0) * v(t0) };
}

/** Substitution u = g(x): ∫_a^b f(g(x)) g'(x) dx and ∫_{g(a)}^{g(b)} f(u) du (equal). */
export function substitution(f: Fn, g: Fn, a: number, b: number, n = 400) {
  return {
    xSide: simpson((x) => f(g(x)) * derivative(g, x), a, b, n),
    uSide: simpson(f, g(a), g(b), n),
    ua: g(a),
    ub: g(b),
  };
}

// ---------- series ----------

export type SeriesKind = "harmonic" | "p" | "geometric" | "alternating" | "factorial";

/** n-th term (n starts at 1) of a preset series. p: exponent for "p"; r: ratio for "geometric". */
export function seriesTerm(kind: SeriesKind, n: number, p = 2, r = 0.5): number {
  switch (kind) {
    case "harmonic":
      return 1 / n;
    case "p":
      return 1 / n ** p;
    case "geometric":
      return r ** (n - 1);
    case "alternating":
      return (n % 2 ? 1 : -1) / n;
    case "factorial": {
      let f = 1;
      for (let k = 2; k <= n - 1; k++) f *= k;
      return 1 / f; // 1/(n−1)!  → sums to e
    }
  }
}

export function partialSums(terms: number[]): number[] {
  let s = 0;
  return terms.map((a) => (s += a));
}

/** Riemann zeta ζ(p) for p > 1 via Euler–Maclaurin tail correction. */
export function zeta(p: number, N = 1000): number {
  let s = 0;
  for (let n = 1; n < N; n++) s += n ** -p;
  return s + N ** (1 - p) / (p - 1) + N ** -p / 2 + (p * N ** (-p - 1)) / 12;
}

/** Sum of the infinite series, or ±Infinity / NaN when it diverges. */
export function seriesLimit(kind: SeriesKind, p = 2, r = 0.5): number {
  switch (kind) {
    case "harmonic":
      return Infinity;
    case "p":
      return p > 1 ? zeta(p) : Infinity;
    case "geometric":
      return Math.abs(r) < 1 ? 1 / (1 - r) : r >= 1 ? Infinity : NaN;
    case "alternating":
      return Math.LN2;
    case "factorial":
      return Math.E;
  }
}

/** Ratio-test readout |a_{n+1} / a_n| at n. */
export const ratioAt = (kind: SeriesKind, n: number, p = 2, r = 0.5) =>
  Math.abs(seriesTerm(kind, n + 1, p, r) / seriesTerm(kind, n, p, r));

// ---------- parametric curves ----------

/** Samples of (x(t), y(t)) on [t0, t1] with cumulative arc length (chord sums on a fine grid). */
export function traceCurve(x: Fn, y: Fn, t0: number, t1: number, n = 1200) {
  const ts: number[] = [];
  const pts: [number, number][] = [];
  const len: number[] = [];
  let acc = 0;
  for (let i = 0; i <= n; i++) {
    const t = t0 + ((t1 - t0) * i) / n;
    const p: [number, number] = [x(t), y(t)];
    if (i) acc += Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]);
    ts.push(t);
    pts.push(p);
    len.push(acc);
  }
  return { ts, pts, len };
}

/** Velocity vector (x'(t), y'(t)) and speed. */
export function velocity(x: Fn, y: Fn, t: number) {
  const vx = derivative(x, t);
  const vy = derivative(y, t);
  return { vx, vy, speed: Math.hypot(vx, vy) };
}

export type CurvePreset = "circle" | "lissajous" | "cycloid" | "spiral" | "heart";

/** Built-in curves (no expression parser needed). a, b are shape parameters. */
export function presetCurve(name: CurvePreset, a = 3, b = 2): { x: Fn; y: Fn; t1: number } {
  switch (name) {
    case "circle":
      return { x: Math.cos, y: Math.sin, t1: 2 * Math.PI };
    case "lissajous":
      return { x: (t) => Math.sin(a * t), y: (t) => Math.sin(b * t), t1: 2 * Math.PI };
    case "cycloid":
      return { x: (t) => t - Math.sin(t), y: (t) => 1 - Math.cos(t), t1: 4 * Math.PI };
    case "spiral":
      return { x: (t) => (t / 6) * Math.cos(t), y: (t) => (t / 6) * Math.sin(t), t1: 6 * Math.PI };
    case "heart":
      return {
        x: (t) => (16 * Math.sin(t) ** 3) / 16,
        y: (t) => (13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) / 16,
        t1: 2 * Math.PI,
      };
  }
}
