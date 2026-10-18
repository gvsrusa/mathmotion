// Pure core for Markov chains and random walks. Randomness comes from lib/math/probability's seeded Rng.
import type { Rng } from "./probability";

export type Matrix = number[][];

/** Row vector times matrix: one step of the distribution, v ↦ vP. */
export function stepDist(P: Matrix, v: number[]): number[] {
  const n = P.length;
  const out = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[j] += v[i] * P[i][j];
  return out;
}

export function distAfter(P: Matrix, v0: number[], steps: number): number[] {
  let v = v0.slice();
  for (let k = 0; k < steps; k++) v = stepDist(P, v);
  return v;
}

export function matMul(A: Matrix, B: Matrix): Matrix {
  return A.map((row) => B[0].map((_, j) => row.reduce((s, a, k) => s + a * B[k][j], 0)));
}

export function matPow(P: Matrix, k: number): Matrix {
  let R: Matrix = P.map((_, i) => P.map((__, j) => (i === j ? 1 : 0)));
  let B = P;
  while (k > 0) {
    if (k & 1) R = matMul(R, B);
    B = matMul(B, B);
    k >>= 1;
  }
  return R;
}

/** Rows non-negative and summing to 1 (± tol). */
export const isStochastic = (P: Matrix, tol = 1e-9) => P.every((r) => r.length === P.length && r.every((x) => x >= -tol) && Math.abs(r.reduce((a, b) => a + b, 0) - 1) < tol);

/** Rescale each row to sum to 1 (a zero row becomes a self-loop). */
export const normalizeRows = (P: Matrix): Matrix =>
  P.map((r, i) => {
    const s = r.reduce((a, b) => a + Math.max(0, b), 0);
    return s > 0 ? r.map((x) => Math.max(0, x) / s) : r.map((_, j) => (i === j ? 1 : 0));
  });

/**
 * Stationary distribution π with πP = π, Σπ = 1, by solving (Pᵀ − I)π = 0 with one equation replaced by Σπ = 1
 * (Gaussian elimination with partial pivoting). Unique when the chain is irreducible.
 */
export function stationary(P: Matrix): number[] {
  const n = P.length;
  const A: number[][] = [];
  for (let i = 0; i < n; i++) A.push([...P.map((row, j) => row[i] - (i === j ? 1 : 0)), 0]);
  A[n - 1] = [...new Array(n).fill(1), 1];
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
    [A[c], A[piv]] = [A[piv], A[c]];
    if (Math.abs(A[c][c]) < 1e-12) return distAfter(P, new Array(n).fill(1 / n), 2000); // reducible: fall back
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      for (let k = c; k <= n; k++) A[r][k] -= f * A[c][k];
    }
  }
  return A.map((row, i) => Math.max(0, row[n] / row[i]));
}

/** Total-variation distance ½ Σ |a − b|. */
export const tvDistance = (a: number[], b: number[]) => 0.5 * a.reduce((s, x, i) => s + Math.abs(x - b[i]), 0);

/** Sample the next state from a probability row using one uniform u ∈ [0,1). */
export function sampleRow(row: number[], u: number): number {
  let c = 0;
  for (let j = 0; j < row.length; j++) {
    c += row[j];
    if (u < c) return j;
  }
  return row.length - 1;
}

/** One ±1 step (right with probability p). */
export const step1D = (rng: Rng, p = 0.5) => (rng.next() < p ? 1 : -1);

/** One lattice step in 2D: up/down/left/right with equal chance. */
export function step2D(rng: Rng): [number, number] {
  const k = rng.int(4);
  return k === 0 ? [1, 0] : k === 1 ? [-1, 0] : k === 2 ? [0, 1] : [0, -1];
}

/** Root-mean-square distance after n unbiased unit steps (any dimension, lattice): √n. */
export const rmsTheory = (n: number) => Math.sqrt(n);

/** Gambler's ruin: chance to reach N before 0, starting with i, winning each ±1 bet with probability p. */
export function ruinWinProb(i: number, N: number, p = 0.5): number {
  if (i <= 0) return 0;
  if (i >= N) return 1;
  if (Math.abs(p - 0.5) < 1e-12) return i / N;
  const r = (1 - p) / p;
  return (1 - r ** i) / (1 - r ** N);
}

/** Expected number of bets until the gambler hits 0 or N. */
export function ruinDuration(i: number, N: number, p = 0.5): number {
  if (i <= 0 || i >= N) return 0;
  if (Math.abs(p - 0.5) < 1e-12) return i * (N - i);
  const q = 1 - p;
  return i / (q - p) - (N / (q - p)) * ruinWinProb(i, N, p);
}

export const rms = (xs: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i] * xs[i];
  return xs.length ? Math.sqrt(s / xs.length) : 0;
};
