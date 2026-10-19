// Classical mechanics & relativity numerics (pure functions, units with m = 1, c = 1, G = 1).

export type P2 = [number, number];

/* ───────────────────────── Hamiltonian mechanics ───────────────────────── */

/** "pendulum": H = p²/2 + ω²(1 − cos q).  "oscillator": H = p²/2 + ω²q²/2. */
export type HamSystem = "pendulum" | "oscillator";

export function potential(sys: HamSystem, q: number, w = 1): number {
  return sys === "pendulum" ? w * w * (1 - Math.cos(q)) : 0.5 * w * w * q * q;
}

/** Force −∂V/∂q = −∂H/∂q (so ṗ = force). */
export function force(sys: HamSystem, q: number, w = 1): number {
  return sys === "pendulum" ? -w * w * Math.sin(q) : -w * w * q;
}

export function hamiltonian(sys: HamSystem, q: number, p: number, w = 1): number {
  return 0.5 * p * p + potential(sys, q, w);
}

/** Lagrangian L = T − V with T = q̇²/2 (unit mass, so p = ∂L/∂q̇ = q̇). */
export function lagrangian(sys: HamSystem, q: number, qdot: number, w = 1): number {
  return 0.5 * qdot * qdot - potential(sys, q, w);
}

/** Separatrix energy (top of the pendulum swing): 2ω²; Infinity for the oscillator. */
export const separatrixEnergy = (sys: HamSystem, w = 1) => (sys === "pendulum" ? 2 * w * w : Infinity);

export type Integrator = "leapfrog" | "euler";

/**
 * One step of Hamilton's equations q̇ = p, ṗ = F(q).
 * "leapfrog" = Störmer–Verlet (kick–drift–kick), symplectic: preserves phase-space area exactly.
 * "euler" = explicit Euler, not symplectic: for the oscillator it multiplies area by 1 + ω²dt² each step.
 */
export function hamStep(sys: HamSystem, q: number, p: number, dt: number, w = 1, method: Integrator = "leapfrog"): P2 {
  if (method === "euler") return [q + dt * p, p + dt * force(sys, q, w)];
  const ph = p + 0.5 * dt * force(sys, q, w);
  const qn = q + dt * ph;
  return [qn, ph + 0.5 * dt * force(sys, qn, w)];
}

/** Evolve (q, p) for n steps; returns n + 1 states. */
export function hamFlow(sys: HamSystem, q: number, p: number, dt: number, n: number, w = 1, method: Integrator = "leapfrog"): P2[] {
  const out: P2[] = [[q, p]];
  let s: P2 = [q, p];
  for (let i = 0; i < n; i++) {
    s = hamStep(sys, s[0], s[1], dt, w, method);
    out.push(s);
  }
  return out;
}

/** Jacobian determinant of one integrator step at (q, p) (= 1 for a symplectic map in 1 degree of freedom). */
export function stepJacobianDet(sys: HamSystem, q: number, p: number, dt: number, w = 1, method: Integrator = "leapfrog", h = 1e-6): number {
  const a = hamStep(sys, q + h, p, dt, w, method);
  const b = hamStep(sys, q - h, p, dt, w, method);
  const c = hamStep(sys, q, p + h, dt, w, method);
  const d = hamStep(sys, q, p - h, dt, w, method);
  const dqdq = (a[0] - b[0]) / (2 * h);
  const dpdq = (a[1] - b[1]) / (2 * h);
  const dqdp = (c[0] - d[0]) / (2 * h);
  const dpdp = (c[1] - d[1]) / (2 * h);
  return dqdq * dpdp - dqdp * dpdq;
}

/** Signed shoelace area of a closed polygon (counter-clockwise > 0). */
export function polygonArea(pts: P2[]): number {
  let s = 0;
  for (let i = 0, n = pts.length; i < n; i++) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % n];
    s += x1 * y2 - x2 * y1;
  }
  return s / 2;
}

/** n points on a circle (counter-clockwise). */
export function circlePoly(cx: number, cy: number, r: number, n = 96): P2[] {
  return Array.from({ length: n }, (_, i): P2 => [cx + r * Math.cos((2 * Math.PI * i) / n), cy + r * Math.sin((2 * Math.PI * i) / n)]);
}

/**
 * Insert midpoints where neighbouring boundary points are farther apart than `maxGap`
 * (a stretched blob stays a faithful polygon). Caps the result at `cap` points.
 * Callers must evolve the inserted points from the same time (they are interpolated now).
 */
export function refinePoly(pts: P2[], maxGap: number, cap = 2400): P2[] {
  if (pts.length >= cap) return pts;
  const out: P2[] = [];
  for (let i = 0, n = pts.length; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    out.push(a);
    if (out.length + (n - i) < cap && Math.hypot(b[0] - a[0], b[1] - a[1]) > maxGap) out.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
  }
  return out;
}

/** Points (q, ±p) on the energy level H = E, as two branches (NaN-free runs separated by NaN gaps). */
export function energyLevel(sys: HamSystem, E: number, qRange: P2, w = 1, n = 240): { upper: P2[]; lower: P2[] } {
  const upper: P2[] = [];
  const lower: P2[] = [];
  for (let i = 0; i <= n; i++) {
    const q = qRange[0] + ((qRange[1] - qRange[0]) * i) / n;
    const k = E - potential(sys, q, w);
    const p = k >= 0 ? Math.sqrt(2 * k) : NaN;
    upper.push([q, p]);
    lower.push([q, -p]);
  }
  return { upper, lower };
}

/** Small-swing period 2π/ω; exact pendulum period from amplitude q₀ via the AGM: T = 2π / (ω·AGM(1, cos(q₀/2))). */
export function pendulumPeriod(q0: number, w = 1): number {
  let a = 1;
  let b = Math.cos(Math.abs(q0) / 2);
  if (!(b > 0)) return Infinity;
  for (let i = 0; i < 40 && Math.abs(a - b) > 1e-15; i++) [a, b] = [(a + b) / 2, Math.sqrt(a * b)];
  return (2 * Math.PI) / (w * a);
}

/* ───────────────────────── Special relativity (c = 1) ───────────────────────── */

export type Event2 = { t: number; x: number };

export const gammaOf = (v: number) => 1 / Math.sqrt(1 - v * v);
export const rapidity = (v: number) => Math.atanh(v);

/** Coordinates of event (t, x) as measured in a frame moving at velocity v along +x. */
export function boost(v: number, e: Event2): Event2 {
  const g = gammaOf(v);
  return { t: g * (e.t - v * e.x), x: g * (e.x - v * e.t) };
}

/** 2×2 matrix [[γ, −γv], [−γv, γ]] acting on (t, x). */
export function boostMatrix(v: number): [[number, number], [number, number]] {
  const g = gammaOf(v);
  return [
    [g, -g * v],
    [-g * v, g],
  ];
}

/** Spacetime interval s² = t² − x² (> 0 timelike, < 0 spacelike, 0 lightlike). */
export const interval = (e: Event2) => e.t * e.t - e.x * e.x;

export function intervalKind(e: Event2, eps = 1e-9): "timelike" | "spacelike" | "lightlike" {
  const s = interval(e);
  return s > eps ? "timelike" : s < -eps ? "spacelike" : "lightlike";
}

/** Relativistic velocity addition (u ⊕ v) = (u + v)/(1 + uv). */
export const addVelocities = (u: number, v: number) => (u + v) / (1 + u * v);

/** Proper time ticked by a clock moving at v during coordinate time t: t/γ. */
export const properTime = (t: number, v: number) => t / gammaOf(v);

/** Length of a rod of rest length L₀ moving at v: L₀/γ. */
export const contractedLength = (L0: number, v: number) => L0 / gammaOf(v);

/* ───────────────────────── Orbits & geodesics (G = c = 1) ───────────────────────── */

/**
 * "newton": a = −M r̂ / r².
 * "gr": Schwarzschild equatorial geodesic written as a central-force problem in proper time
 *   (affine parameter for light): a = −r̂ (μM/r² + 3ML²/r⁴), μ = 1 for matter, 0 for light,
 *   L = |r × v|. This reproduces the exact Binet equation u″ + u = μM/L² + 3Mu².
 */
export type Gravity = "newton" | "gr";

export type OrbitState = { x: number; y: number; vx: number; vy: number };

export const angMom = (s: OrbitState) => s.x * s.vy - s.y * s.vx;

function accel(g: Gravity, x: number, y: number, M: number, L: number, light: boolean): P2 {
  const r2 = x * x + y * y;
  const r = Math.sqrt(r2);
  const mu = light && g === "gr" ? 0 : 1;
  const mag = (mu * M) / r2 + (g === "gr" ? (3 * M * L * L) / (r2 * r2) : 0);
  return [(-mag * x) / r, (-mag * y) / r];
}

/**
 * Conserved energy of the central-force problem.
 * newton: v²/2 − M/r.  gr: v²/2 − μM/r − ML²/r³, which equals (E² − μ)/2 for the Schwarzschild
 * Killing energy E.
 */
export function orbitEnergy(g: Gravity, s: OrbitState, M: number, light = false): number {
  const r = Math.hypot(s.x, s.y);
  const L = angMom(s);
  const mu = light && g === "gr" ? 0 : 1;
  return 0.5 * (s.vx * s.vx + s.vy * s.vy) - (mu * M) / r - (g === "gr" ? (M * L * L) / (r * r * r) : 0);
}

/**
 * Velocity-Verlet integration (exactly conserves L for any central force; energy error bounded).
 * Stops early if r < `rStop` (default 2M for gr: horizon; 0.2M for newton) or r > rMax.
 */
export function integrateOrbit(
  g: Gravity,
  s0: OrbitState,
  M: number,
  dt: number,
  n: number,
  opts: { light?: boolean; rMax?: number; rStop?: number } = {},
): { pts: P2[]; states: OrbitState[]; captured: boolean; escaped: boolean } {
  const light = !!opts.light;
  const rStop = opts.rStop ?? (g === "gr" ? 2 * M : 0.2 * M);
  const rMax = opts.rMax ?? Infinity;
  const L = angMom(s0);
  let { x, y, vx, vy } = s0;
  let [ax, ay] = accel(g, x, y, M, L, light);
  const pts: P2[] = [[x, y]];
  const states: OrbitState[] = [{ x, y, vx, vy }];
  for (let i = 0; i < n; i++) {
    vx += 0.5 * dt * ax;
    vy += 0.5 * dt * ay;
    x += dt * vx;
    y += dt * vy;
    [ax, ay] = accel(g, x, y, M, L, light);
    vx += 0.5 * dt * ax;
    vy += 0.5 * dt * ay;
    pts.push([x, y]);
    states.push({ x, y, vx, vy });
    const r = Math.hypot(x, y);
    if (r < rStop) return { pts, states, captured: true, escaped: false };
    if (r > rMax) return { pts, states, captured: false, escaped: true };
  }
  return { pts, states, captured: false, escaped: false };
}

/** Total turning angle of a path's velocity, accumulated step by step (radians, signed; may exceed π). */
export function deflection(states: OrbitState[]): number {
  let sum = 0;
  for (let i = 1; i < states.length; i++) {
    const a = states[i - 1];
    const b = states[i];
    sum += Math.atan2(a.vx * b.vy - a.vy * b.vx, a.vx * b.vx + a.vy * b.vy);
  }
  return sum;
}

/** Weak-field light deflection: GR 4M/b, Newtonian corpuscle 2M/b. */
export const lightDeflection = (g: Gravity, M: number, b: number) => (g === "gr" ? 4 : 2) * (M / b);

/**
 * Measured perihelion shift (radians) between the first two pericentres of a sampled path:
 * swept polar angle (unwrapped, so shifts above π are not folded back) minus 2π. NaN if fewer
 * than two pericentres.
 */
export function perihelionShift(pts: P2[]): number {
  const r = pts.map(([x, y]) => Math.hypot(x, y));
  const mins: number[] = [];
  let phi = Math.atan2(pts[0][1], pts[0][0]);
  for (let i = 1; i < pts.length - 1; i++) {
    const d = Math.atan2(pts[i][1], pts[i][0]) - Math.atan2(pts[i - 1][1], pts[i - 1][0]);
    phi += Math.atan2(Math.sin(d), Math.cos(d));
    if (r[i] < r[i - 1] && r[i] <= r[i + 1]) mins.push(phi);
  }
  return mins.length < 2 ? NaN : mins[1] - mins[0] - 2 * Math.PI;
}

/** GR perihelion advance per orbit (weak field): 6πM²/L² (= 6πM / (a(1 − e²))). */
export const perihelionAdvance = (M: number, L: number) => (6 * Math.PI * M * M) / (L * L);

/** Schwarzschild radius r_s = 2M; photon sphere 3M; innermost stable circular orbit 6M. */
export const schwarzschildRadius = (M: number) => 2 * M;

/** Circular-orbit speed (|r × v|/r) at radius r: Newton √(M/r); gr (proper time) √(M/(r − 3M)). */
export function circularSpeed(g: Gravity, M: number, r: number): number {
  return g === "gr" ? Math.sqrt(M / (r - 3 * M)) : Math.sqrt(M / r);
}

/** Gravitational time dilation factor dτ/dt = √(1 − 2M/r) for a static clock. */
export const staticClockRate = (M: number, r: number) => Math.sqrt(1 - (2 * M) / r);

/** Rubber-sheet height (visual analogy only): softened Newtonian potential −M/√(r² + ε²). */
export const sheetHeight = (M: number, r: number, eps = 0.6) => -M / Math.sqrt(r * r + eps * eps);
