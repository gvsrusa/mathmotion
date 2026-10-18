// Pure numerics for ODEs, dynamical systems and optimisation (L7 visuals).

export type Vec = number[];
/** Scalar ODE y' = f(t, y). */
export type ODE1 = (t: number, y: number) => number;
/** System y' = F(t, y) for a state vector y. */
export type ODEN = (t: number, y: Vec) => Vec;
export type Method = "euler" | "midpoint" | "rk4";

const add = (a: Vec, b: Vec, s = 1) => a.map((v, i) => v + s * b[i]);

/** One step of size h for a scalar ODE. */
export function step1(f: ODE1, t: number, y: number, h: number, method: Method = "rk4"): number {
  if (method === "euler") return y + h * f(t, y);
  if (method === "midpoint") return y + h * f(t + h / 2, y + (h / 2) * f(t, y));
  const k1 = f(t, y);
  const k2 = f(t + h / 2, y + (h / 2) * k1);
  const k3 = f(t + h / 2, y + (h / 2) * k2);
  const k4 = f(t + h, y + h * k3);
  return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
}

/** One step of size h for a system. */
export function stepN(F: ODEN, t: number, y: Vec, h: number, method: Method = "rk4"): Vec {
  if (method === "euler") return add(y, F(t, y), h);
  if (method === "midpoint") return add(y, F(t + h / 2, add(y, F(t, y), h / 2)), h);
  const k1 = F(t, y);
  const k2 = F(t + h / 2, add(y, k1, h / 2));
  const k3 = F(t + h / 2, add(y, k2, h / 2));
  const k4 = F(t + h, add(y, k3, h));
  return y.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}

/** Solve a scalar ODE from (t0, y0) to t1 with fixed step h. Returns the grid points [t, y]. */
export function solve1(f: ODE1, t0: number, y0: number, t1: number, h: number, method: Method = "rk4"): [number, number][] {
  const n = Math.max(1, Math.round(Math.abs(t1 - t0) / Math.abs(h)));
  const dh = (t1 - t0) / n;
  const out: [number, number][] = [[t0, y0]];
  let y = y0;
  for (let i = 0; i < n; i++) {
    const t = t0 + i * dh;
    y = step1(f, t, y, dh, method);
    out.push([t0 + (i + 1) * dh, y]);
    if (!Number.isFinite(y)) break;
  }
  return out;
}

/** Solve a system with fixed step h for n steps. Returns states (index 0 = y0). */
export function solveN(F: ODEN, t0: number, y0: Vec, h: number, n: number, method: Method = "rk4"): Vec[] {
  const out: Vec[] = [y0.slice()];
  let y = y0.slice();
  for (let i = 0; i < n; i++) {
    y = stepN(F, t0 + i * h, y, h, method);
    out.push(y);
    if (!y.every(Number.isFinite)) break;
  }
  return out;
}

// ---------- growth ----------

/** Exponential growth P(t) = P0 e^{rt}. */
export const expGrowth = (P0: number, r: number, t: number) => P0 * Math.exp(r * t);
/** Logistic solution of P' = rP(1 − P/K). */
export const logistic = (P0: number, r: number, K: number, t: number) => K / (1 + ((K - P0) / P0) * Math.exp(-r * t));
/** Logistic growth with constant harvesting: P' = rP(1 − P/K) − H. */
export const harvestRate = (r: number, K: number, H: number) => (_t: number, P: number) => r * P * (1 - P / K) - H;
/** Equilibria of P' = rP(1 − P/K) − H (sorted ascending; empty when H > rK/4, the maximum sustainable yield). */
export function harvestEquilibria(r: number, K: number, H: number): number[] {
  const disc = 1 - (4 * H) / (r * K);
  if (disc < -1e-12) return [];
  const s = Math.sqrt(Math.max(0, disc));
  return s < 1e-12 ? [K / 2] : [(K / 2) * (1 - s), (K / 2) * (1 + s)];
}
/** Time for exponential growth to double: ln 2 / r. */
export const doublingTime = (r: number) => Math.LN2 / r;

// ---------- oscillators ----------

/** Damped, driven spring: x'' + 2ζω0 x' + ω0² x = F cos(ωt). State [x, v]. */
export const springRHS = (w0: number, zeta: number, F = 0, w = 0): ODEN => (t, [x, v]) => [v, -2 * zeta * w0 * v - w0 * w0 * x + F * Math.cos(w * t)];
/** Damped, driven pendulum: θ'' + 2ζω0 θ' + ω0² sin θ = F cos(ωt). State [θ, ω]. */
export const pendulumRHS = (w0: number, zeta: number, F = 0, w = 0): ODEN => (t, [th, om]) => [om, -2 * zeta * w0 * om - w0 * w0 * Math.sin(th) + F * Math.cos(w * t)];
/** Steady-state amplitude of the driven damped spring at drive frequency ω. */
export const responseAmplitude = (w0: number, zeta: number, F: number, w: number) => F / Math.hypot(w0 * w0 - w * w, 2 * zeta * w0 * w);
/** Energy of the spring per unit mass: ½v² + ½ω0²x². */
export const springEnergy = (w0: number, x: number, v: number) => 0.5 * v * v + 0.5 * w0 * w0 * x * x;
/** Damping regime of x'' + 2ζω0 x' + ω0² x = 0. */
export const dampingRegime = (zeta: number) => (zeta < 1e-9 ? "undamped" : zeta < 1 - 1e-9 ? "underdamped" : zeta > 1 + 1e-9 ? "overdamped" : "critically damped");

// ---------- linear stability ----------

export type Eigen = { re: [number, number]; im: [number, number]; tr: number; det: number; disc: number };
/** Eigenvalues of the 2×2 matrix [[a, b], [c, d]]. */
export function eig2(a: number, b: number, c: number, d: number): Eigen {
  const tr = a + d;
  const det = a * d - b * c;
  const disc = tr * tr - 4 * det;
  if (disc >= 0) {
    const s = Math.sqrt(disc);
    return { re: [(tr - s) / 2, (tr + s) / 2], im: [0, 0], tr, det, disc };
  }
  const s = Math.sqrt(-disc) / 2;
  return { re: [tr / 2, tr / 2], im: [-s, s], tr, det, disc };
}

export type EqKind = "stable node" | "unstable node" | "saddle" | "stable spiral" | "unstable spiral" | "centre" | "degenerate";
/** Classify the equilibrium of x' = Ax from trace and determinant. */
export function classify(tr: number, det: number, eps = 1e-9): EqKind {
  if (Math.abs(det) < eps) return "degenerate";
  if (det < 0) return "saddle";
  const disc = tr * tr - 4 * det;
  if (Math.abs(tr) < eps) return "centre";
  if (disc >= 0) return tr < 0 ? "stable node" : "unstable node";
  return tr < 0 ? "stable spiral" : "unstable spiral";
}
export const isStable = (k: EqKind) => k === "stable node" || k === "stable spiral";

/** Numerical Jacobian of a planar field at (x, y). */
export function jacobian2(F: (x: number, y: number) => [number, number], x: number, y: number, h = 1e-5): [number, number, number, number] {
  const [px1, qx1] = F(x + h, y);
  const [px0, qx0] = F(x - h, y);
  const [py1, qy1] = F(x, y + h);
  const [py0, qy0] = F(x, y - h);
  return [(px1 - px0) / (2 * h), (py1 - py0) / (2 * h), (qx1 - qx0) / (2 * h), (qy1 - qy0) / (2 * h)];
}

// ---------- predator–prey ----------

/** Lotka–Volterra: x' = αx − βxy (prey), y' = δxy − γy (predators). State [x, y]. */
export const lotkaVolterra = (al: number, be: number, ga: number, de: number): ODEN => (_t, [x, y]) => [al * x - be * x * y, de * x * y - ga * y];
/** Coexistence equilibrium (γ/δ, α/β). */
export const lvEquilibrium = (al: number, be: number, ga: number, de: number): [number, number] => [ga / de, al / be];
/** Conserved quantity V = δx − γ ln x + βy − α ln y (constant along every orbit). */
export const lvInvariant = (al: number, be: number, ga: number, de: number, x: number, y: number) => de * x - ga * Math.log(x) + be * y - al * Math.log(y);

// ---------- epidemics ----------

/** SIR with fractions: S' = −βSI, I' = βSI − γI, R' = γI. State [S, I, R]. */
export const sirRHS = (beta: number, gamma: number): ODEN => (_t, [S, I]) => [-beta * S * I, beta * S * I - gamma * I, gamma * I];
/** Herd-immunity threshold 1 − 1/R0 (0 when R0 ≤ 1). */
export const herdThreshold = (R0: number) => (R0 <= 1 ? 0 : 1 - 1 / R0);
/**
 * Final epidemic size z (fraction ever infected among the susceptible start S0 = 1 − v − i0, i0 → 0):
 * solves z = S0 (1 − e^{−R0 z}) by bisection on (0, S0]. Returns 0 when R0·S0 ≤ 1.
 */
export function finalSize(R0: number, S0 = 1): number {
  if (R0 * S0 <= 1) return 0;
  const g = (z: number) => z - S0 * (1 - Math.exp(-R0 * z));
  let lo = 1e-9;
  let hi = S0;
  for (let i = 0; i < 100; i++) {
    const m = (lo + hi) / 2;
    if (g(m) < 0) lo = m;
    else hi = m;
  }
  return (lo + hi) / 2;
}
/** Simulate SIR (RK4) with vaccinated fraction v moved straight to R. Returns rows [t, S, I, R]. */
export function simulateSIR(R0: number, gamma: number, v: number, i0: number, T: number, h = 0.1): [number, number, number, number][] {
  const beta = R0 * gamma;
  const F = sirRHS(beta, gamma);
  const n = Math.round(T / h);
  const states = solveN(F, 0, [Math.max(0, 1 - v - i0), i0, v], h, n);
  return states.map((s, k) => [k * h, s[0], s[1], s[2]]);
}

// ---------- root finding ----------

export type NewtonStep = { x: number; fx: number; dfx: number; next: number };
/** Newton iterations x ← x − f(x)/f'(x) (derivative by central difference when df is omitted). Stops at |f| < tol or a flat tangent. */
export function newton(f: (x: number) => number, x0: number, n = 8, df?: (x: number) => number, tol = 1e-12): NewtonStep[] {
  const d = df ?? ((x: number) => (f(x + 1e-6) - f(x - 1e-6)) / 2e-6);
  const out: NewtonStep[] = [];
  let x = x0;
  for (let i = 0; i < n; i++) {
    const fx = f(x);
    const dfx = d(x);
    if (!Number.isFinite(fx) || !Number.isFinite(dfx) || Math.abs(dfx) < 1e-14) break;
    const next = x - fx / dfx;
    out.push({ x, fx, dfx, next });
    x = next;
    if (Math.abs(fx) < tol) break;
  }
  return out;
}

export type BisectStep = { a: number; b: number; m: number; fm: number };
/** Bisection on [a, b] (needs a sign change). Returns each bracket and its midpoint. */
export function bisection(f: (x: number) => number, a: number, b: number, n = 20): BisectStep[] {
  const out: BisectStep[] = [];
  let fa = f(a);
  if (fa * f(b) > 0) return out;
  for (let i = 0; i < n; i++) {
    const m = (a + b) / 2;
    const fm = f(m);
    out.push({ a, b, m, fm });
    if (fm === 0) break;
    if (fa * fm < 0) b = m;
    else {
      a = m;
      fa = fm;
    }
  }
  return out;
}

// ---------- gradient descent ----------

/** Plain gradient descent on f: R² → R using a supplied gradient. Returns visited points. */
export function gradientDescent(grad: (x: number, y: number) => [number, number], p0: [number, number], lr: number, n: number): [number, number][] {
  const out: [number, number][] = [p0];
  let [x, y] = p0;
  for (let i = 0; i < n; i++) {
    const [gx, gy] = grad(x, y);
    x -= lr * gx;
    y -= lr * gy;
    out.push([x, y]);
    if (!Number.isFinite(x + y) || Math.abs(x) + Math.abs(y) > 1e6) break;
  }
  return out;
}

// ---------- linear programming (2 variables) ----------

/** Constraint a·x + b·y ≤ c. */
export type Constraint = { a: number; b: number; c: number };
export type LPResult = { vertices: [number, number][]; best: [number, number] | null; value: number; bounded: boolean };

const feasible = (cs: Constraint[], x: number, y: number, eps = 1e-7) => cs.every((k) => k.a * x + k.b * y <= k.c + eps * (1 + Math.abs(k.c)));

/**
 * Vertices of the feasible polygon {a·x + b·y ≤ c for all constraints}, by enumerating every pairwise
 * intersection and keeping the feasible ones, sorted counter-clockwise. Duplicates are merged.
 */
export function lpVertices(cs: Constraint[]): [number, number][] {
  const pts: [number, number][] = [];
  for (let i = 0; i < cs.length; i++)
    for (let j = i + 1; j < cs.length; j++) {
      const p = cs[i];
      const q = cs[j];
      const det = p.a * q.b - p.b * q.a;
      if (Math.abs(det) < 1e-12) continue;
      const x = (p.c * q.b - p.b * q.c) / det;
      const y = (p.a * q.c - p.c * q.a) / det;
      if (feasible(cs, x, y) && !pts.some(([u, v]) => Math.hypot(u - x, v - y) < 1e-7)) pts.push([x, y]);
    }
  if (pts.length < 2) return pts;
  const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
  return pts.sort((p, q) => Math.atan2(p[1] - cy, p[0] - cx) - Math.atan2(q[1] - cy, q[0] - cx));
}

/**
 * Maximise px + qy over the feasible region. `bounded` is false when the objective can grow without
 * limit (tested by probing far along the objective direction); then `best` is null.
 */
export function lpSolve(cs: Constraint[], p: number, q: number): LPResult {
  const vertices = lpVertices(cs);
  if (!vertices.length) return { vertices, best: null, value: NaN, bounded: true };
  let best = vertices[0];
  let value = -Infinity;
  for (const v of vertices) {
    const z = p * v[0] + q * v[1];
    if (z > value + 1e-12) {
      value = z;
      best = v;
    }
  }
  // unbounded if some feasible point far along (p, q) beats every vertex
  const n = Math.hypot(p, q) || 1;
  for (const v of vertices) {
    const far: [number, number] = [v[0] + (p / n) * 1e6, v[1] + (q / n) * 1e6];
    if (feasible(cs, far[0], far[1])) return { vertices, best: null, value: Infinity, bounded: false };
  }
  return { vertices, best, value, bounded: true };
}
