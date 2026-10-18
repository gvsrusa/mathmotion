// Qubit math: complex 2×2 / 4×4 matrices, gates, Bloch vectors, density matrices, Bell/CHSH.
// Complex numbers are [re, im] tuples; matrices are row-major arrays of rows.
import { mulberry32 } from "./probability";

export type C = [number, number];
export type Vec = C[];
export type Mat = C[][];
export type V3 = [number, number, number];

export const cx = (re: number, im = 0): C => [re, im];
export const cadd = (a: C, b: C): C => [a[0] + b[0], a[1] + b[1]];
export const csub = (a: C, b: C): C => [a[0] - b[0], a[1] - b[1]];
export const cmul = (a: C, b: C): C => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
export const cconj = (a: C): C => [a[0], -a[1]];
export const cscale = (a: C, k: number): C => [a[0] * k, a[1] * k];
export const cabs2 = (a: C) => a[0] * a[0] + a[1] * a[1];
export const cexpi = (t: number): C => [Math.cos(t), Math.sin(t)];

export const identity = (n: number): Mat =>
  Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => cx(i === j ? 1 : 0)));

export function matMul(A: Mat, B: Mat): Mat {
  return A.map((row) =>
    B[0].map((_, j) => row.reduce<C>((s, a, k) => cadd(s, cmul(a, B[k][j])), [0, 0])),
  );
}
export const dagger = (A: Mat): Mat => A[0].map((_, j) => A.map((row) => cconj(row[j])));
export const matAdd = (A: Mat, B: Mat): Mat => A.map((r, i) => r.map((a, j) => cadd(a, B[i][j])));
export const matScale = (A: Mat, k: number | C): Mat =>
  A.map((r) => r.map((a) => (typeof k === "number" ? cscale(a, k) : cmul(a, k))));
export const apply = (A: Mat, v: Vec): Vec => A.map((row) => row.reduce<C>((s, a, k) => cadd(s, cmul(a, v[k])), [0, 0]));
export const trace = (A: Mat): C => A.reduce<C>((s, r, i) => cadd(s, r[i]), [0, 0]);
export const maxDiff = (A: Mat, B: Mat) =>
  Math.max(...A.flatMap((r, i) => r.map((a, j) => Math.hypot(a[0] - B[i][j][0], a[1] - B[i][j][1]))));

/** Kronecker (tensor) product A ⊗ B. */
export function kron(A: Mat, B: Mat): Mat {
  const n = A.length, m = B.length;
  return Array.from({ length: n * m }, (_, i) =>
    Array.from({ length: n * m }, (_, j) => cmul(A[Math.floor(i / m)][Math.floor(j / m)], B[i % m][j % m])),
  );
}
export function kronVec(a: Vec, b: Vec): Vec {
  return a.flatMap((x) => b.map((y) => cmul(x, y)));
}

export const isUnitary = (U: Mat, tol = 1e-12) => maxDiff(matMul(dagger(U), U), identity(U.length)) < tol;

const r2 = Math.SQRT1_2;
export const GATES = {
  I: identity(2),
  X: [[cx(0), cx(1)], [cx(1), cx(0)]] as Mat,
  Y: [[cx(0), cx(0, -1)], [cx(0, 1), cx(0)]] as Mat,
  Z: [[cx(1), cx(0)], [cx(0), cx(-1)]] as Mat,
  H: [[cx(r2), cx(r2)], [cx(r2), cx(-r2)]] as Mat,
  S: [[cx(1), cx(0)], [cx(0), cx(0, 1)]] as Mat,
  T: [[cx(1), cx(0)], [cx(0), cexpi(Math.PI / 4)]] as Mat,
};
export type GateName = "X" | "Y" | "Z" | "H" | "S" | "T";

/** Each single-qubit gate is (up to a global phase) a rotation of the Bloch sphere: axis + angle. */
export const GATE_ROTATION: Record<GateName, { axis: V3; angle: number }> = {
  X: { axis: [1, 0, 0], angle: Math.PI },
  Y: { axis: [0, 1, 0], angle: Math.PI },
  Z: { axis: [0, 0, 1], angle: Math.PI },
  H: { axis: [r2, 0, r2], angle: Math.PI },
  S: { axis: [0, 0, 1], angle: Math.PI / 2 },
  T: { axis: [0, 0, 1], angle: Math.PI / 4 },
};

/** R_n(θ) = exp(−iθ n·σ/2) = cos(θ/2) I − i sin(θ/2) n·σ. */
export function rotation(n: V3, theta: number): Mat {
  const c = Math.cos(theta / 2), s = Math.sin(theta / 2);
  const [x, y, z] = n;
  return [
    [cx(c, -s * z), cx(-s * y, -s * x)],
    [cx(s * y, -s * x), cx(c, s * z)],
  ];
}

/** Rotate a 3-vector about the unit axis n by angle θ (Rodrigues). */
export function rotateVec(v: V3, n: V3, theta: number): V3 {
  const c = Math.cos(theta), s = Math.sin(theta);
  const d = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
  const cr: V3 = [n[1] * v[2] - n[2] * v[1], n[2] * v[0] - n[0] * v[2], n[0] * v[1] - n[1] * v[0]];
  return [0, 1, 2].map((i) => v[i] * c + cr[i] * s + n[i] * d * (1 - c)) as V3;
}

/** |ψ⟩ = cos(θ/2)|0⟩ + e^{iφ} sin(θ/2)|1⟩. */
export const stateFromAngles = (theta: number, phi: number): Vec => [cx(Math.cos(theta / 2)), cscale(cexpi(phi), Math.sin(theta / 2))];

/** Bloch vector (⟨X⟩, ⟨Y⟩, ⟨Z⟩) of a (normalised) qubit state. */
export function blochVector(psi: Vec): V3 {
  const [a, b] = psi;
  const ab = cmul(cconj(a), b);
  return [2 * ab[0], 2 * ab[1], cabs2(a) - cabs2(b)];
}

/** Polar angle θ and azimuth φ of a Bloch vector. */
export function blochAngles(r: V3): { theta: number; phi: number } {
  const len = Math.hypot(...r) || 1;
  return { theta: Math.acos(Math.max(-1, Math.min(1, r[2] / len))), phi: Math.atan2(r[1], r[0]) };
}

/** Z-basis measurement probabilities [P(0), P(1)]. */
export const probabilities = (psi: Vec): number[] => psi.map(cabs2);

/** Outer product |ψ⟩⟨ψ|. */
export const density = (psi: Vec): Mat => psi.map((a) => psi.map((b) => cmul(a, cconj(b))));

/** ρ = (I + r·σ)/2 for a Bloch vector with |r| ≤ 1 (|r| = 1 pure, < 1 mixed). */
export function rhoFromBloch(r: V3): Mat {
  const [x, y, z] = r;
  return [
    [cx((1 + z) / 2), cx(x / 2, -y / 2)],
    [cx(x / 2, y / 2), cx((1 - z) / 2)],
  ];
}
/** r_i = tr(ρ σ_i). */
export const blochFromRho = (rho: Mat): V3 => [2 * rho[1][0][0], 2 * rho[1][0][1], rho[0][0][0] - rho[1][1][0]];

/** Purity tr(ρ²): 1 for pure states, 1/d for the maximally mixed state. */
export const purity = (rho: Mat) => trace(matMul(rho, rho))[0];

/** Eigenvalues (1 ± |r|)/2 of a qubit density matrix. */
export const rhoEigen = (r: V3): [number, number] => {
  const l = Math.hypot(...r);
  return [(1 + l) / 2, (1 - l) / 2];
};

/** Von Neumann entropy in bits from eigenvalues. */
export const entropyBits = (ev: number[]) => -ev.reduce((s, p) => (p > 1e-12 ? s + p * Math.log2(p) : s), 0);

/** P(+) for measuring spin along unit axis n: (1 + r·n)/2. */
export const probAlong = (r: V3, n: V3) => (1 + r[0] * n[0] + r[1] * n[1] + r[2] * n[2]) / 2;

/** Partial trace over the second qubit of a 4×4 ρ_AB → ρ_A. */
export function partialTraceB(rho: Mat): Mat {
  return [0, 1].map((i) => [0, 1].map((j) => cadd(rho[2 * i][2 * j], rho[2 * i + 1][2 * j + 1])));
}
/** Partial trace over the first qubit → ρ_B. */
export function partialTraceA(rho: Mat): Mat {
  return [0, 1].map((i) => [0, 1].map((j) => cadd(rho[i][j], rho[2 + i][2 + j])));
}

export const BELL: Record<"phi+" | "phi-" | "psi+" | "psi-", Vec> = {
  "phi+": [cx(r2), cx(0), cx(0), cx(r2)],
  "phi-": [cx(r2), cx(0), cx(0), cx(-r2)],
  "psi+": [cx(0), cx(r2), cx(r2), cx(0)],
  "psi-": [cx(0), cx(r2), cx(-r2), cx(0)],
};

/** Spin observable along angle a in the x–z plane: cos a · Z + sin a · X (eigenvalues ±1). */
export const spinXZ = (a: number): Mat => matAdd(matScale(GATES.Z, Math.cos(a)), matScale(GATES.X, Math.sin(a)));

/** ⟨ψ| A ⊗ B |ψ⟩ for a two-qubit state. */
export function expect2(psi: Vec, A: Mat, B: Mat): number {
  const v = apply(kron(A, B), psi);
  return psi.reduce((s, p, i) => s + cmul(cconj(p), v[i])[0], 0);
}

/** Quantum correlation E(a, b) of |Φ+⟩ measured along angles a, b in the x–z plane: cos(a − b). */
export const quantumE = (a: number, b: number) => expect2(BELL["phi+"], spinXZ(a), spinXZ(b));

/**
 * Classical "hidden coin" model: each pair shares a random hidden angle λ; each side answers
 * sign(cos(setting − λ)). Exact correlation: 1 − 2|Δ|/π with Δ the angle difference wrapped to [−π, π].
 */
export function classicalE(a: number, b: number) {
  let d = Math.abs(a - b) % (2 * Math.PI);
  if (d > Math.PI) d = 2 * Math.PI - d;
  return 1 - (2 * d) / Math.PI;
}

/** CHSH score S = E(a,b) + E(a,b′) + E(a′,b) − E(a′,b′). */
export const chsh = (E: (a: number, b: number) => number, a: number, a2: number, b: number, b2: number) =>
  E(a, b) + E(a, b2) + E(a2, b) - E(a2, b2);

/** Optimal CHSH settings for |Φ+⟩ (angles on the Bloch circle): S = 2√2. */
export const CHSH_OPT = { a: 0, a2: Math.PI / 2, b: Math.PI / 4, b2: -Math.PI / 4 };

export type Shot = { A: 1 | -1; B: 1 | -1 };

/** Sample n measurement pairs. Quantum: P(same) = (1 + cos(a−b))/2. Classical: hidden-angle model. */
export function sampleShots(model: "quantum" | "classical", a: number, b: number, n: number, seed: number): Shot[] {
  const rnd = mulberry32(seed);
  const out: Shot[] = [];
  for (let k = 0; k < n; k++) {
    if (model === "quantum") {
      const A = rnd() < 0.5 ? 1 : -1;
      const same = rnd() < (1 + Math.cos(a - b)) / 2;
      out.push({ A, B: same ? A : (-A as 1 | -1) });
    } else {
      const lam = rnd() * 2 * Math.PI;
      out.push({ A: Math.cos(a - lam) >= 0 ? 1 : -1, B: Math.cos(b - lam) >= 0 ? 1 : -1 });
    }
  }
  return out;
}
export const shotCorrelation = (s: Shot[]) => (s.length ? s.reduce((t, x) => t + x.A * x.B, 0) / s.length : 0);
