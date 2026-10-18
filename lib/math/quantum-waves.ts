// Quantum mechanics I numerics (units ħ = m = 1): kets and inner products, measurement as
// projection (Born rule), superposed waves, and the 1D time-dependent Schrödinger equation
// i ψ_t = −½ ψ_xx + V ψ solved by split-step Fourier (free packet, barrier) or by an exact
// sine-mode expansion (infinite square well). Pure functions, no DOM.

import { fft } from "./fourier";
import { c, type Complex } from "./complex";

export type { Complex };

// ---------- kets (finite-dimensional complex vectors) ----------

/** Complex conjugate. */
export const conj = (a: Complex): Complex => c(a.re, -a.im);

/** Inner product ⟨a|b⟩ = Σ conj(aᵢ)·bᵢ (antilinear in the first slot, physics convention). */
export function inner(a: readonly Complex[], b: readonly Complex[]): Complex {
  let re = 0;
  let im = 0;
  for (let i = 0; i < a.length; i++) {
    re += a[i].re * b[i].re + a[i].im * b[i].im;
    im += a[i].re * b[i].im - a[i].im * b[i].re;
  }
  return c(re, im);
}

/** ‖a‖ = √⟨a|a⟩. */
export const ketNorm = (a: readonly Complex[]) => Math.sqrt(a.reduce((s, z) => s + z.re * z.re + z.im * z.im, 0));

/** a / ‖a‖ (the zero vector is returned unchanged). */
export function normalizeKet(a: readonly Complex[]): Complex[] {
  const n = ketNorm(a);
  return n === 0 ? a.map((z) => c(z.re, z.im)) : a.map((z) => c(z.re / n, z.im / n));
}

/** Multiply every component by e^{iγ} (a global phase). */
export const globalPhase = (a: readonly Complex[], g: number): Complex[] =>
  a.map((z) => c(z.re * Math.cos(g) - z.im * Math.sin(g), z.re * Math.sin(g) + z.im * Math.cos(g)));

/** Two-level ket r₀e^{iφ₀}|0⟩ + r₁e^{iφ₁}|1⟩ from magnitudes and phases. */
export const ket2 = (r0: number, p0: number, r1: number, p1: number): Complex[] => [
  c(r0 * Math.cos(p0), r0 * Math.sin(p0)),
  c(r1 * Math.cos(p1), r1 * Math.sin(p1)),
];

/** Born rule: probabilities |⟨eₖ|ψ⟩|² / ⟨ψ|ψ⟩ for an orthonormal basis (eₖ). Sum to 1 when the basis is complete. */
export function projectionProbs(psi: readonly Complex[], basis: readonly (readonly Complex[])[]): number[] {
  const n2 = ketNorm(psi) ** 2;
  return basis.map((e) => {
    const a = inner(e, psi);
    return n2 === 0 ? 0 : (a.re * a.re + a.im * a.im) / n2;
  });
}

/** Orthogonal projection of ψ onto the unit vector e: ⟨e|ψ⟩ e. */
export function project(psi: readonly Complex[], e: readonly Complex[]): Complex[] {
  const a = inner(e, psi);
  return e.map((z) => c(a.re * z.re - a.im * z.im, a.re * z.im + a.im * z.re));
}

/** Real orthonormal basis of the plane turned by α: e₊ = (cos α, sin α), e₋ = (−sin α, cos α). */
export const rotatedBasis = (alpha: number): Complex[][] => [
  [c(Math.cos(alpha)), c(Math.sin(alpha))],
  [c(-Math.sin(alpha)), c(Math.cos(alpha))],
];

/**
 * Eigen-decomposition of the 2×2 Hermitian matrix [[a, b], [b̄, d]] (a, d real).
 * Returns eigenvalues λ₁ ≥ λ₂ and orthonormal eigenvectors.
 */
export function hermitian2Eig(a: number, b: Complex, d: number): { values: [number, number]; vectors: [Complex[], Complex[]] } {
  const m = (a + d) / 2;
  const h = (a - d) / 2;
  const bb = Math.hypot(b.re, b.im);
  const r = Math.hypot(h, bb);
  const l1 = m + r;
  const l2 = m - r;
  if (bb < 1e-14) {
    const e0 = [c(1), c(0)];
    const e1 = [c(0), c(1)];
    return a >= d ? { values: [l1, l2], vectors: [e0, e1] } : { values: [l1, l2], vectors: [e1, e0] };
  }
  // (A − λ) v = 0 with v = (b, λ − a)
  const vec = (l: number) => normalizeKet([c(b.re, b.im), c(l - a)]);
  return { values: [l1, l2], vectors: [vec(l1), vec(l2)] };
}

/** ⟨A⟩ = Σ pₖ λₖ. */
export const expectation = (probs: readonly number[], values: readonly number[]) => probs.reduce((s, p, i) => s + p * values[i], 0);

/** Index of the outcome drawn from probabilities `probs` with a uniform number u ∈ [0, 1). */
export function sampleOutcome(probs: readonly number[], u: number) {
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (u < acc) return i;
  }
  return probs.length - 1;
}

// ---------- superposed waves ----------

export type WaveTerm = { k: number; amp: number; phase: number };

/** Free plane-wave superposition ψ(x, t) = Σ Aⱼ e^{i(kⱼx − ωⱼt + φⱼ)}, ω = k²/2. */
export function planeWaves(terms: readonly WaveTerm[], x: number, t: number): Complex {
  let re = 0;
  let im = 0;
  for (const w of terms) {
    const th = w.k * x - 0.5 * w.k * w.k * t + w.phase;
    re += w.amp * Math.cos(th);
    im += w.amp * Math.sin(th);
  }
  return c(re, im);
}

/** Infinite-well eigenfunction φₙ(x) = √(2/L) sin(nπx/L) on [0, L] (0 outside). */
export const boxMode = (n: number, x: number, L: number) => (x <= 0 || x >= L ? 0 : Math.sqrt(2 / L) * Math.sin((n * Math.PI * x) / L));

/** Infinite-well energy Eₙ = n²π² / (2L²). */
export const boxEnergy = (n: number, L: number) => (n * n * Math.PI * Math.PI) / (2 * L * L);

/** Box superposition ψ(x, t) = Σ cₙ φₙ(x) e^{−iEₙt}, with terms given as {k: n, amp, phase}. */
export function boxWaves(terms: readonly WaveTerm[], x: number, t: number, L: number): Complex {
  let re = 0;
  let im = 0;
  for (const w of terms) {
    const f = w.amp * boxMode(w.k, x, L);
    const th = w.phase - boxEnergy(w.k, L) * t;
    re += f * Math.cos(th);
    im += f * Math.sin(th);
  }
  return c(re, im);
}

// ---------- grids & wavefunctions ----------

/** Complex wavefunction sampled on a grid. */
export type Psi = { re: Float64Array; im: Float64Array };

export type Grid = { x: Float64Array; k: Float64Array; dx: number; L: number; N: number };

/** Periodic grid of N points on [−L/2, L/2) and its FFT wavenumbers k = 2πj/L (j wrapped to [−N/2, N/2)). */
export function makeGrid(N: number, L: number): Grid {
  const dx = L / N;
  const x = new Float64Array(N);
  const k = new Float64Array(N);
  for (let j = 0; j < N; j++) {
    x[j] = -L / 2 + j * dx;
    k[j] = ((2 * Math.PI) / L) * (j < N / 2 ? j : j - N);
  }
  return { x, k, dx, L, N };
}

/** ∫|ψ|² dx. */
export function normSq(psi: Psi, dx: number) {
  let s = 0;
  for (let j = 0; j < psi.re.length; j++) s += psi.re[j] ** 2 + psi.im[j] ** 2;
  return s * dx;
}

/** Scale ψ so that ∫|ψ|² = 1 (in place) and return it. */
export function normalize(psi: Psi, dx: number): Psi {
  const n = Math.sqrt(normSq(psi, dx));
  if (n > 0)
    for (let j = 0; j < psi.re.length; j++) {
      psi.re[j] /= n;
      psi.im[j] /= n;
    }
  return psi;
}

/** Normalised Gaussian packet ψ ∝ exp(−(x−x₀)²/(4σ²) + ik₀x): Δx = σ, ⟨p⟩ = k₀, Δp = 1/(2σ). */
export function gaussianPacket(x: ArrayLike<number>, x0: number, sigma: number, k0: number, dx: number): Psi {
  const N = x.length;
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let j = 0; j < N; j++) {
    const a = Math.exp(-((x[j] - x0) ** 2) / (4 * sigma * sigma));
    re[j] = a * Math.cos(k0 * x[j]);
    im[j] = a * Math.sin(k0 * x[j]);
  }
  return normalize({ re, im }, dx);
}

/** Position statistics ⟨x⟩ and Δx = √(⟨x²⟩ − ⟨x⟩²). */
export function positionStats(psi: Psi, x: ArrayLike<number>, dx: number) {
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  for (let j = 0; j < x.length; j++) {
    const p = psi.re[j] ** 2 + psi.im[j] ** 2;
    s0 += p;
    s1 += p * x[j];
    s2 += p * x[j] * x[j];
  }
  const m = s1 / s0;
  return { mean: m, sd: Math.sqrt(Math.max(0, s2 / s0 - m * m)), norm: s0 * dx };
}

/** Momentum distribution |φ(kⱼ)|² (normalised to sum 1) from the FFT of ψ. */
export function momentumDensity(psi: Psi): Float64Array {
  const f = fft(psi.re, psi.im);
  const N = psi.re.length;
  const p = new Float64Array(N);
  let s = 0;
  for (let j = 0; j < N; j++) {
    p[j] = f.re[j] ** 2 + f.im[j] ** 2;
    s += p[j];
  }
  if (s > 0) for (let j = 0; j < N; j++) p[j] /= s;
  return p;
}

/** Momentum statistics ⟨p⟩ and Δp (ħ = 1, so p = k). */
export function momentumStats(psi: Psi, k: ArrayLike<number>) {
  const p = momentumDensity(psi);
  let s1 = 0;
  let s2 = 0;
  for (let j = 0; j < p.length; j++) {
    s1 += p[j] * k[j];
    s2 += p[j] * k[j] * k[j];
  }
  return { mean: s1, sd: Math.sqrt(Math.max(0, s2 - s1 * s1)) };
}

/** ⟨H⟩ = ⟨k²/2⟩ (spectral) + ∫V|ψ|² for a normalised ψ. */
export function energyExpectation(psi: Psi, V: ArrayLike<number>, k: ArrayLike<number>, dx: number) {
  const p = momentumDensity(psi);
  let T = 0;
  for (let j = 0; j < p.length; j++) T += 0.5 * k[j] * k[j] * p[j];
  let U = 0;
  for (let j = 0; j < V.length; j++) U += V[j] * (psi.re[j] ** 2 + psi.im[j] ** 2) * dx;
  return (T * normSq(psi, dx) + U) / normSq(psi, dx);
}

/**
 * Rectangular barrier V(x) = V₀ on [0, a], 0 elsewhere, sampled on a grid of spacing dx: each cell
 * [x − dx/2, x + dx/2] gets V₀ times the fraction of it inside the barrier, so the sampled barrier
 * has exactly the right width·height even when a is not a multiple of dx.
 */
export function barrierPotential(x: ArrayLike<number>, V0: number, a: number, dx = x.length > 1 ? x[1] - x[0] : 1): Float64Array {
  return Float64Array.from(x as ArrayLike<number>, (v) => {
    const lo = Math.max(v - dx / 2, 0);
    const hi = Math.min(v + dx / 2, a);
    return hi > lo ? (V0 * (hi - lo)) / dx : 0;
  });
}

/** Precomputed operators for repeated split-step updates with a fixed V and dt. */
export type SplitStepper = { halfV: { c: Float64Array; s: Float64Array }; kin: { c: Float64Array; s: Float64Array } };

export function makeStepper(V: ArrayLike<number>, k: ArrayLike<number>, dt: number): SplitStepper {
  const N = k.length;
  const hc = new Float64Array(N);
  const hs = new Float64Array(N);
  const kc = new Float64Array(N);
  const ks = new Float64Array(N);
  for (let j = 0; j < N; j++) {
    hc[j] = Math.cos((-V[j] * dt) / 2);
    hs[j] = Math.sin((-V[j] * dt) / 2);
    kc[j] = Math.cos(-0.5 * k[j] * k[j] * dt);
    ks[j] = Math.sin(-0.5 * k[j] * k[j] * dt);
  }
  return { halfV: { c: hc, s: hs }, kin: { c: kc, s: ks } };
}

function mulPhase(re: Float64Array, im: Float64Array, ph: { c: Float64Array; s: Float64Array }) {
  for (let j = 0; j < re.length; j++) {
    const a = re[j];
    const b = im[j];
    re[j] = a * ph.c[j] - b * ph.s[j];
    im[j] = a * ph.s[j] + b * ph.c[j];
  }
}

/**
 * Strang split-step Fourier: ψ ← e^{−iVdt/2} F⁻¹ e^{−ik²dt/2} F e^{−iVdt/2} ψ, repeated `steps` times.
 * Every factor is a pure phase, so the scheme is exactly unitary (norm conserved to round-off).
 */
export function splitStep(psi: Psi, op: SplitStepper, steps: number): Psi {
  let re: Float64Array = Float64Array.from(psi.re);
  let im: Float64Array = Float64Array.from(psi.im);
  for (let s = 0; s < steps; s++) {
    mulPhase(re, im, op.halfV);
    const f = fft(re, im);
    mulPhase(f.re, f.im, op.kin);
    const b = fft(f.re, f.im, true);
    re = b.re;
    im = b.im;
    mulPhase(re, im, op.halfV);
  }
  return { re, im };
}

/** ∫_{x > x₀} |ψ|² dx — e.g. the transmitted probability past a barrier. */
export function probabilityBeyond(psi: Psi, x: ArrayLike<number>, x0: number, dx: number) {
  let s = 0;
  for (let j = 0; j < x.length; j++) if (x[j] > x0) s += psi.re[j] ** 2 + psi.im[j] ** 2;
  return s * dx;
}

/**
 * Exact transmission coefficient of a rectangular barrier (height V₀, width a) for energy E = k²/2:
 * E < V₀: T = 1 / (1 + V₀² sinh²(κa) / (4E(V₀ − E))), κ = √(2(V₀ − E));
 * E > V₀: T = 1 / (1 + V₀² sin²(qa) / (4E(E − V₀))), q = √(2(E − V₀)); E = V₀: T = 1 / (1 + V₀a²/2).
 */
export function barrierTransmission(E: number, V0: number, a: number) {
  if (E <= 0) return 0;
  if (V0 === 0 || a === 0) return 1;
  const d = E - V0;
  if (Math.abs(d) < 1e-9) return 1 / (1 + (V0 * a * a) / 2);
  if (d < 0) {
    const kap = Math.sqrt(-2 * d);
    const sh = Math.sinh(kap * a);
    return 1 / (1 + (V0 * V0 * sh * sh) / (4 * E * -d));
  }
  const q = Math.sqrt(2 * d);
  const sn = Math.sin(q * a);
  return 1 / (1 + (V0 * V0 * sn * sn) / (4 * E * d));
}

/** Transmission averaged over a packet's momentum distribution (left-to-right movers only). */
export function packetTransmission(psi: Psi, k: ArrayLike<number>, V0: number, a: number) {
  const p = momentumDensity(psi);
  let s = 0;
  let w = 0;
  for (let j = 0; j < p.length; j++)
    if (k[j] > 0) {
      s += p[j] * barrierTransmission(0.5 * k[j] * k[j], V0, a);
      w += p[j];
    }
  return w > 0 ? s / w : 0;
}

// ---------- infinite square well by mode expansion ----------

/** Precomputed box basis: rows φₙ(xⱼ), n = 1…M, on sample points xⱼ ∈ [0, L]. */
export type BoxBasis = { L: number; x: Float64Array; dx: number; M: number; phi: Float64Array[]; E: Float64Array };

export function makeBoxBasis(L: number, samples: number, M: number): BoxBasis {
  const dx = L / (samples - 1);
  const x = Float64Array.from({ length: samples }, (_, j) => j * dx);
  const phi = Array.from({ length: M }, (_, i) => Float64Array.from(x, (v) => boxMode(i + 1, v, L)));
  const E = Float64Array.from({ length: M }, (_, i) => boxEnergy(i + 1, L));
  return { L, x, dx, M, phi, E };
}

/** Coefficients cₙ = ∫ φₙ ψ dx (trapezoid rule; ψ vanishes at the walls). */
export function boxCoefficients(b: BoxBasis, psi: Psi): Complex[] {
  return b.phi.map((f) => {
    let re = 0;
    let im = 0;
    for (let j = 0; j < f.length; j++) {
      re += f[j] * psi.re[j];
      im += f[j] * psi.im[j];
    }
    return c(re * b.dx, im * b.dx);
  });
}

/** ψ(x, t) = Σ cₙ e^{−iEₙt} φₙ(x) on the basis' sample points. */
export function boxEvolve(b: BoxBasis, coef: readonly Complex[], t: number): Psi {
  const N = b.x.length;
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let n = 0; n < b.M; n++) {
    const cn = coef[n];
    if (!cn || (cn.re === 0 && cn.im === 0)) continue;
    const ct = Math.cos(b.E[n] * t);
    const st = -Math.sin(b.E[n] * t);
    const ar = cn.re * ct - cn.im * st;
    const ai = cn.re * st + cn.im * ct;
    const f = b.phi[n];
    for (let j = 0; j < N; j++) {
      re[j] += ar * f[j];
      im[j] += ai * f[j];
    }
  }
  return { re, im };
}

/** Uncertainty product for the current state on a periodic grid. */
export function uncertaintyProduct(psi: Psi, g: Grid) {
  return positionStats(psi, g.x, g.dx).sd * momentumStats(psi, g.k).sd;
}
