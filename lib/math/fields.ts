// Pure math for the L9 quantum-field-theory & gauge lessons:
// coupled-oscillator chains (normal modes, Fock occupation numbers), discretised actions and
// sums over paths, block-spin renormalisation of the Ising model, Noether conserved quantities,
// and holonomy of line / circle bundles over a loop.

import { mulberry32 } from "./probability";

/* ───────────────────────── 1. Chain of coupled oscillators ───────────────────────── */

/**
 * Normal-mode angular frequencies of N equal masses m joined by N+1 springs k with both ends fixed:
 * ω_n = 2√(k/m)·|sin(nπ / (2(N+1)))|, n = 1…N (ascending).
 */
export function chainFrequencies(N: number, k = 1, m = 1): number[] {
  return Array.from({ length: N }, (_, i) => 2 * Math.sqrt(k / m) * Math.abs(Math.sin(((i + 1) * Math.PI) / (2 * (N + 1)))));
}

/** Orthonormal mode shape n (1-based): φ_n(j) = √(2/(N+1))·sin(jnπ/(N+1)), j = 1…N. */
export function chainModeShape(N: number, n: number): number[] {
  const c = Math.sqrt(2 / (N + 1));
  return Array.from({ length: N }, (_, j) => c * Math.sin(((j + 1) * n * Math.PI) / (N + 1)));
}

/** Dynamical matrix (k/m)·tridiag(−1, 2, −1) of the fixed-end chain: ü = −D u. */
export function chainMatrix(N: number, k = 1, m = 1): number[][] {
  return Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (i === j ? 2 : Math.abs(i - j) === 1 ? -1 : 0) * (k / m)));
}

/** Eigenvalues (ascending) and eigenvectors (columns, as arrays) of a real symmetric matrix by cyclic Jacobi rotations. */
export function jacobiEigen(A0: number[][], tol = 1e-13, maxSweeps = 100): { values: number[]; vectors: number[][] } {
  const n = A0.length;
  const A = A0.map((r) => r.slice());
  const V: number[][] = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < tol * tol) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  const order = A.map((r, i) => [r[i], i] as const).sort((a, b) => a[0] - b[0]);
  return { values: order.map((o) => o[0]), vectors: order.map(([, i]) => V.map((row) => row[i])) };
}

/** Project a displacement (and velocity) pattern onto the normal modes: q_n = Σ_j φ_n(j) u_j. */
export function modeCoordinates(u: number[], v: number[] | undefined, N = u.length): { q: number[]; p: number[] } {
  const q: number[] = [], p: number[] = [];
  for (let n = 1; n <= N; n++) {
    const phi = chainModeShape(N, n);
    q.push(phi.reduce((s, f, j) => s + f * u[j], 0));
    p.push(v ? phi.reduce((s, f, j) => s + f * v[j], 0) : 0);
  }
  return { q, p };
}

/** Exact displacement at time t from initial mode coordinates: q_n(t) = q_n cos ω_n t + (p_n/ω_n) sin ω_n t. */
export function chainDisplacement(q0: number[], p0: number[], omegas: number[], t: number): number[] {
  const N = q0.length;
  const u = new Array<number>(N).fill(0);
  for (let n = 0; n < N; n++) {
    const qn = q0[n] * Math.cos(omegas[n] * t) + (p0[n] / omegas[n]) * Math.sin(omegas[n] * t);
    if (qn === 0) continue;
    const phi = chainModeShape(N, n + 1);
    for (let j = 0; j < N; j++) u[j] += qn * phi[j];
  }
  return u;
}

/** Energy in each mode, E_n = ½m(p_n² + ω_n² q_n²). Their sum is the chain's total energy. */
export function modeEnergies(q: number[], p: number[], omegas: number[], m = 1): number[] {
  return q.map((qn, i) => 0.5 * m * (p[i] * p[i] + omegas[i] * omegas[i] * qn * qn));
}

/** Total energy of the chain directly from positions/velocities (fixed ends, springs k). */
export function chainEnergy(u: number[], v: number[], k = 1, m = 1): number {
  let E = 0;
  const N = u.length;
  for (let j = 0; j < N; j++) E += 0.5 * m * v[j] * v[j];
  for (let j = 0; j <= N; j++) {
    const a = j === 0 ? 0 : u[j - 1], b = j === N ? 0 : u[j];
    E += 0.5 * k * (b - a) * (b - a);
  }
  return E;
}

/** Fock-state energy E = Σ ħω_n (n_n + ½). */
export function fockEnergy(occ: number[], omegas: number[], hbar = 1): number {
  return occ.reduce((s, n, i) => s + hbar * omegas[i] * (n + 0.5), 0);
}

/** Ket label |n₁,n₂,…⟩. */
export const fockKet = (occ: number[]) => `|${occ.join(",")}⟩`;

/* ───────────────────────── 2. Actions & sums over paths ───────────────────────── */

/**
 * Discretised action of a path x_0…x_n on [0, T] for mass m in the potential V(x) = m·g·x:
 * S = Σ [ m(Δx)²/(2Δt) − Δt·m·g·(x_j + x_{j+1})/2 ].
 */
export function pathAction(xs: number[], T: number, m = 1, g = 0): number {
  const n = xs.length - 1, dt = T / n;
  let S = 0;
  for (let j = 0; j < n; j++) {
    const dx = xs[j + 1] - xs[j];
    S += (m * dx * dx) / (2 * dt) - dt * m * g * 0.5 * (xs[j] + xs[j + 1]);
  }
  return S;
}

/** Classical path from x_a (t=0) to x_b (t=T) under gravity g (ẍ = −g): x(t) = x_a + (x_b−x_a)t/T + ½g·t(T−t), sampled at n+1 points. */
export function classicalPath(xa: number, xb: number, T: number, n: number, g = 0): number[] {
  return Array.from({ length: n + 1 }, (_, j) => {
    const t = (j / n) * T;
    return xa + ((xb - xa) * t) / T + 0.5 * g * t * (T - t);
  });
}

/**
 * Stationary-action path found numerically: repeatedly set each interior point to the value that
 * makes ∂S/∂x_j = 0 (Gauss–Seidel on the discrete Euler–Lagrange equation), endpoints fixed.
 */
export function relaxPath(xs0: number[], T: number, g = 0, iters = 4000): number[] {
  const xs = xs0.slice();
  const n = xs.length - 1, dt = T / n;
  for (let it = 0; it < iters; it++) for (let j = 1; j < n; j++) xs[j] = 0.5 * (xs[j - 1] + xs[j + 1]) + 0.5 * g * dt * dt;
  return xs;
}

/** A sampled path: classical path + Σ c_k sin(kπt/T) (vanishes at both ends). */
export function wigglePath(base: number[], coeffs: number[]): number[] {
  const n = base.length - 1;
  return base.map((x, j) => x + coeffs.reduce((s, c, k) => s + c * Math.sin(((k + 1) * Math.PI * j) / n), 0));
}

/**
 * A family of paths for the "sum over paths" picture: path i = classical + α_i sin(πt/T) + (seeded
 * random higher wiggles if `wiggle` > 0), with α_i evenly spread on [−spread, spread].
 */
export function samplePaths(opts: { xa: number; xb: number; T: number; g?: number; count: number; spread: number; wiggle?: number; seed?: number; steps?: number }): { paths: number[][]; alphas: number[] } {
  const { xa, xb, T, g = 0, count, spread, wiggle = 0, seed = 7, steps = 48 } = opts;
  const base = classicalPath(xa, xb, T, steps, g);
  const rnd = mulberry32(seed);
  const paths: number[][] = [], alphas: number[] = [];
  for (let i = 0; i < count; i++) {
    const a = count === 1 ? 0 : -spread + (2 * spread * i) / (count - 1);
    const extra = [2, 3, 4].map((k) => (wiggle * (rnd() * 2 - 1)) / k);
    paths.push(wigglePath(base, [a, ...extra]));
    alphas.push(a);
  }
  return { paths, alphas };
}

/** Phasor sum Σ e^{i(S−S₀)/ħ}/count; returns the head-to-tail partial sums (starting at 0) and the phases. */
export function phasorSum(actions: number[], hbar: number, S0 = 0): { partial: [number, number][]; phases: number[] } {
  const partial: [number, number][] = [[0, 0]];
  const phases: number[] = [];
  let re = 0, im = 0;
  const w = 1 / actions.length;
  for (const S of actions) {
    const ph = (S - S0) / hbar;
    phases.push(ph);
    re += w * Math.cos(ph);
    im += w * Math.sin(ph);
    partial.push([re, im]);
  }
  return { partial, phases };
}

/* ───────────────────────── 3. Block-spin renormalisation ───────────────────────── */

export type Spins = Int8Array; // row-major L×L of ±1

/** Majority rule: each b×b block (b odd) becomes the sign of its sum. L must be divisible by b. */
export function blockSpin(s: Spins, L: number, b = 3): Spins {
  const M = L / b;
  const out = new Int8Array(M * M);
  for (let I = 0; I < M; I++)
    for (let J = 0; J < M; J++) {
      let sum = 0;
      for (let i = 0; i < b; i++) for (let j = 0; j < b; j++) sum += s[(I * b + i) * L + J * b + j];
      out[I * M + J] = sum > 0 ? 1 : sum < 0 ? -1 : s[I * b * L + J * b];
    }
  return out;
}

/** Fraction of nearest-neighbour pairs (periodic) that agree: 0.5 = random, 1 = all aligned. */
export function neighbourAgreement(s: Spins, L: number): number {
  let agree = 0;
  for (let i = 0; i < L; i++)
    for (let j = 0; j < L; j++) {
      const v = s[i * L + j];
      if (v === s[i * L + ((j + 1) % L)]) agree++;
      if (v === s[((i + 1) % L) * L + j]) agree++;
    }
  return agree / (2 * L * L);
}

export const magnetization = (s: Spins) => s.reduce((a, v) => a + v, 0) / s.length;

/** Equilibrium-ish 2D Ising configuration at coupling K = J/kT by heat-bath sweeps then Wolff cluster flips (periodic, seeded). */
export function isingSample(L: number, K: number, seed = 1, flips = 150, sweeps = 60): Spins {
  const rnd = mulberry32(seed);
  const s = new Int8Array(L * L);
  for (let i = 0; i < s.length; i++) s[i] = rnd() < 0.5 ? 1 : -1;
  // heat-bath sweeps (fast to equilibrate when hot) …
  for (let sweep = 0; sweep < sweeps; sweep++)
    for (let c = 0; c < L * L; c++) {
      const i = Math.floor(c / L), j = c % L;
      const h = s[i * L + ((j + 1) % L)] + s[i * L + ((j + L - 1) % L)] + s[((i + 1) % L) * L + j] + s[((i + L - 1) % L) * L + j];
      s[c] = rnd() < 1 / (1 + Math.exp(-2 * K * h)) ? 1 : -1;
    }
  // … then Wolff cluster flips (fast near and below the critical temperature)
  const pAdd = 1 - Math.exp(-2 * K);
  const stack = new Int32Array(L * L);
  const seen = new Uint8Array(L * L);
  for (let f = 0; f < flips; f++) {
    seen.fill(0);
    const start = Math.floor(rnd() * L * L);
    const spin = s[start];
    let top = 0;
    stack[top++] = start;
    seen[start] = 1;
    while (top) {
      const c = stack[--top];
      s[c] = -spin as -1 | 1;
      const i = Math.floor(c / L), j = c % L;
      const nb = [i * L + ((j + 1) % L), i * L + ((j + L - 1) % L), ((i + 1) % L) * L + j, ((i + L - 1) % L) * L + j];
      for (const q of nb) if (!seen[q] && s[q] === spin && rnd() < pAdd) { seen[q] = 1; stack[top++] = q; }
    }
  }
  return s;
}

/** Exact 1D Ising decimation (keep every other spin): K' = ½ ln cosh 2K. Flows to 0 for all finite K. */
export const decimate1D = (K: number) => 0.5 * Math.log(Math.cosh(2 * K));

/** Migdal–Kadanoff recursion for the 2D Ising model (b = 2): K' = ½ ln cosh 4K. */
export const migdalKadanoff = (K: number) => 0.5 * Math.log(Math.cosh(4 * K));

/** Non-trivial fixed point K* of a monotone recursion by bisection on [lo, hi]. */
export function fixedPoint(R: (K: number) => number, lo = 0.05, hi = 2): number {
  let a = lo, b = hi;
  for (let i = 0; i < 200; i++) {
    const mid = (a + b) / 2;
    if ((R(mid) - mid) * (R(a) - a) > 0) a = mid;
    else b = mid;
  }
  return (a + b) / 2;
}

/** Onsager's exact critical coupling of the square-lattice Ising model: K_c = ½ ln(1 + √2) ≈ 0.4407. */
export const ISING_KC = 0.5 * Math.log(1 + Math.SQRT2);

/** The RG flow K → R(K) → R(R(K)) … (steps values, capped for display). */
export function rgFlow(K: number, steps: number, R: (K: number) => number = migdalKadanoff, cap = 5): number[] {
  const out = [K];
  for (let i = 0; i < steps; i++) out.push(Math.min(cap, R(out[out.length - 1])));
  return out;
}

/* ───────────────────────── 4. Noether: symmetries & conserved quantities ───────────────────────── */

export type PotentialName = "free" | "central" | "field" | "ellipse" | "pulsing";
export type State2 = { x: number; y: number; vx: number; vy: number };

/** Which symmetries each potential has: [time shift, x-shift, rotation]. */
export const SYMMETRIES: Record<PotentialName, [boolean, boolean, boolean]> = {
  free: [true, true, true],
  central: [true, false, true],
  field: [true, true, false],
  ellipse: [true, false, false],
  pulsing: [false, false, true],
};

/** Potential energy V(x, y, t) for unit mass. */
export function potential(name: PotentialName, x: number, y: number, t: number): number {
  switch (name) {
    case "free": return 0;
    case "central": return 0.5 * (x * x + y * y);
    case "field": return 0.6 * y; // uniform gravity-like field along −y
    case "ellipse": return 0.5 * (x * x + 4 * y * y);
    case "pulsing": return 0.5 * (1 + 0.5 * Math.sin(1.2 * t)) * (x * x + y * y);
  }
}

/** Force −∇V. */
export function force(name: PotentialName, x: number, y: number, t: number): [number, number] {
  switch (name) {
    case "free": return [0, 0];
    case "central": return [-x, -y];
    case "field": return [0, -0.6];
    case "ellipse": return [-x, -4 * y];
    case "pulsing": { const k = 1 + 0.5 * Math.sin(1.2 * t); return [-k * x, -k * y]; }
  }
}

export const energy2 = (name: PotentialName, s: State2, t: number) => 0.5 * (s.vx * s.vx + s.vy * s.vy) + potential(name, s.x, s.y, t);
export const momentumX = (s: State2) => s.vx;
export const angularMomentum = (s: State2) => s.x * s.vy - s.y * s.vx;

/** Velocity-Verlet trajectory (symplectic; conserves L exactly for central forces and p_x exactly when F_x = 0). */
export function simulate(name: PotentialName, s0: State2, T: number, dt = 0.005): { t: number[]; states: State2[] } {
  const n = Math.round(T / dt);
  const ts = [0], states = [s0];
  let { x, y, vx, vy } = s0;
  let [fx, fy] = force(name, x, y, 0);
  for (let i = 1; i <= n; i++) {
    const t1 = i * dt;
    vx += 0.5 * dt * fx; vy += 0.5 * dt * fy;
    x += dt * vx; y += dt * vy;
    [fx, fy] = force(name, x, y, t1);
    vx += 0.5 * dt * fx; vy += 0.5 * dt * fy;
    ts.push(t1);
    states.push({ x, y, vx, vy });
  }
  return { t: ts, states };
}

/** Largest deviation from the starting value, relative to max(|start|, scale). */
export function drift(values: number[], scale = 1): number {
  const v0 = values[0];
  let m = 0;
  for (const v of values) m = Math.max(m, Math.abs(v - v0));
  return m / Math.max(Math.abs(v0), scale);
}

/* ───────────────────────── 5. Bundles over a circle & holonomy ───────────────────────── */

export type V3 = [number, number, number];

/** Fibre direction of a ribbon over the unit circle with `halfTwists` half-twists, at base angle θ (unit vector). */
export function fibreDir(theta: number, halfTwists: number): V3 {
  const a = (halfTwists * theta) / 2 + Math.PI / 2; // starts vertical; turns by halfTwists·π over one lap
  const radial: V3 = [Math.cos(theta), Math.sin(theta), 0];
  return [Math.cos(a) * radial[0], Math.cos(a) * radial[1], Math.sin(a)];
}

/** Point of the ribbon: centre circle of radius R plus s ∈ [−1, 1] times half-width w along the fibre. */
export function ribbonPoint(theta: number, s: number, halfTwists: number, R = 1, w = 0.35): V3 {
  const f = fibreDir(theta, halfTwists);
  return [R * Math.cos(theta) + s * w * f[0], R * Math.sin(theta) + s * w * f[1], s * w * f[2]];
}

/**
 * Parallel transport of a fibre arrow (a real number c times the fibre direction) around the loop:
 * at each small step the arrow is projected orthogonally onto the next fibre (the natural connection on
 * the ribbon). Returns the coefficient c along the path; the final value / initial value is the holonomy.
 */
export function transportRibbon(halfTwists: number, steps = 720, c0 = 1): number[] {
  const out = [c0];
  let c = c0;
  for (let i = 1; i <= steps; i++) {
    const prev = fibreDir((2 * Math.PI * (i - 1)) / steps, halfTwists);
    const next = fibreDir((2 * Math.PI * i) / steps, halfTwists);
    const d = prev[0] * next[0] + prev[1] * next[1] + prev[2] * next[2];
    c = (c * d) / Math.abs(d); // keep length, keep orientation relative to the fibre
    out.push(c);
  }
  return out;
}

/** Holonomy of the ribbon: +1 (cylinder-like, even half-twists) or −1 (Möbius-like, odd). Computed from the base point's identification fibre(2π) = ±fibre(0). */
export function ribbonHolonomy(halfTwists: number, steps = 720): number {
  const c = transportRibbon(halfTwists, steps);
  const f0 = fibreDir(0, halfTwists), f1 = fibreDir(2 * Math.PI, halfTwists);
  const same = f0[0] * f1[0] + f0[1] * f1[1] + f0[2] * f1[2];
  return Math.sign(c[c.length - 1] * same);
}

/** U(1) bundle: transport a phase e^{iφ} along the loop with connection A(θ): φ(θ) = φ₀ + ∫₀^θ A. Trapezoid rule. */
export function transportPhase(A: (theta: number) => number, steps = 720, phi0 = 0): number[] {
  const out = [phi0];
  let phi = phi0;
  const h = (2 * Math.PI) / steps;
  for (let i = 1; i <= steps; i++) {
    phi += 0.5 * h * (A((i - 1) * h) + A(i * h));
    out.push(phi);
  }
  return out;
}

/** Wilson loop W = e^{i∮A} as [re, im]. */
export function wilsonLoop(A: (theta: number) => number, steps = 720): [number, number] {
  const p = transportPhase(A, steps);
  const ph = p[p.length - 1];
  return [Math.cos(ph), Math.sin(ph)];
}

/** Gauge transform A → A + dλ/dθ for a periodic gauge function λ(θ) (numerical derivative). */
export function gaugeTransform(A: (theta: number) => number, lambda: (theta: number) => number): (theta: number) => number {
  const e = 1e-5;
  return (th) => A(th) + (lambda(th + e) - lambda(th - e)) / (2 * e);
}

/** Wrap an angle to (−π, π]. */
export const wrapAngle = (a: number) => {
  const r = ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;
  return r === -Math.PI ? Math.PI : r;
};

/** Complete elliptic integral of the first kind K(k) (modulus k) by the arithmetic–geometric mean. */
export function ellipticK(k: number): number {
  let a = 1, b = Math.sqrt(1 - k * k);
  for (let i = 0; i < 40 && Math.abs(a - b) > 1e-15; i++) [a, b] = [(a + b) / 2, Math.sqrt(a * b)];
  return Math.PI / (2 * a);
}

/**
 * Onsager's exact nearest-neighbour correlation ⟨s_i s_j⟩ of the infinite square-lattice Ising model at
 * coupling K (= minus the energy per bond / J): ½ coth 2K · [1 + (2/π)(2 tanh² 2K − 1) K(κ)], κ = 2 sinh 2K / cosh² 2K.
 */
export function isingNNCorrelation(K: number): number {
  if (K <= 0) return 0;
  const s = Math.sinh(2 * K), c = Math.cosh(2 * K), t = Math.tanh(2 * K);
  let kappa = (2 * s) / (c * c);
  if (kappa > 1 - 1e-12) kappa = 1 - 1e-12;
  // Onsager's formula gives −(energy per site)/J = 2 bonds × correlation
  return (0.5 * c / s) * (1 + (2 / Math.PI) * (2 * t * t - 1) * ellipticK(kappa));
}

/** Effective coupling: the K whose exact nearest-neighbour correlation equals `corr` (bisection; capped at `cap`). */
export function effectiveK(corr: number, cap = 1.5): number {
  if (corr <= 0) return 0;
  if (corr >= isingNNCorrelation(cap)) return cap;
  let a = 0, b = cap;
  for (let i = 0; i < 80; i++) {
    const m = (a + b) / 2;
    if (isingNNCorrelation(m) < corr) a = m;
    else b = m;
  }
  return (a + b) / 2;
}
