import { describe, expect, it } from "vitest";
import {
  ballArea, eigvals2, fourierCoeffs, fourierErrorSq, geomNormSq, laplacian1D, laplacianEig, laplacianMode, lpNorm,
  matVec, parallelogramGap, rampDistL2, rampDistSup, rightShift, singular2, spectralRadius, unitBall, wave, waveCoeffs,
} from "@/lib/math/functional";

describe("ℓᵖ norms", () => {
  it("known values", () => {
    expect(lpNorm([3, -4], 1)).toBe(7);
    expect(lpNorm([3, -4], 2)).toBeCloseTo(5, 12);
    expect(lpNorm([3, -4], Infinity)).toBe(4);
    expect(lpNorm([1, 1], 3)).toBeCloseTo(2 ** (1 / 3), 12);
    expect(lpNorm([3, -4], 200)).toBeCloseTo(4, 1);
    expect(lpNorm([0, 0], 2)).toBe(0);
  });
  it("norm decreases in p; unit-ball boundary has norm 1", () => {
    const x = [0.3, -1.2];
    expect(lpNorm(x, 1)).toBeGreaterThan(lpNorm(x, 2));
    expect(lpNorm(x, 2)).toBeGreaterThan(lpNorm(x, 5));
    expect(lpNorm(x, 5)).toBeGreaterThan(lpNorm(x, Infinity));
    for (const p of [1, 1.5, 2, 4]) for (const q of unitBall(p, 24)) expect(lpNorm(q, p)).toBeCloseTo(1, 12);
  });
  it("ball areas and the parallelogram law (only p = 2)", () => {
    expect(ballArea(1)).toBeCloseTo(2, 10);
    expect(ballArea(2)).toBeCloseTo(Math.PI, 10);
    expect(ballArea(1e6)).toBeCloseTo(4, 4);
    expect(parallelogramGap([1, 0.3], [-0.4, 2], 2)).toBeCloseTo(0, 12);
    expect(Math.abs(parallelogramGap([1, 0], [0, 1], 1))).toBeCloseTo(4, 12); // 1+1... (2² + 2²) − 2 − 2 = 4
    expect(Math.abs(parallelogramGap([1, 0], [0, 1], Infinity))).toBeCloseTo(2, 12);
  });
});

describe("Cauchy sequences of functions", () => {
  it("ramps are Cauchy in L² but not in the sup norm", () => {
    expect(rampDistL2(10, 20)).toBeLessThan(0.1);
    expect(rampDistL2(100, 200)).toBeLessThan(rampDistL2(10, 20) / 3);
    expect(rampDistSup(10, 20)).toBeCloseTo(0.25, 2);
    expect(rampDistSup(100, 200)).toBeCloseTo(0.25, 2);
  });
});

describe("Fourier coordinates", () => {
  it("square wave b_k = 4/(πk) for odd k; numerical agrees", () => {
    const c = waveCoeffs("square", 5), n = fourierCoeffs(wave("square"), 5);
    expect(c.b[1]).toBeCloseTo(4 / Math.PI, 12);
    expect(c.b[2]).toBe(0);
    for (const k of [1, 2, 3, 5]) expect(n.b[k]).toBeCloseTo(c.b[k], 3);
    const t = waveCoeffs("triangle", 3), tn = fourierCoeffs(wave("triangle"), 3);
    for (const k of [1, 2, 3]) expect(tn.a[k]).toBeCloseTo(t.a[k], 4);
    const s = waveCoeffs("sawtooth", 3), sn = fourierCoeffs(wave("sawtooth"), 3);
    for (const k of [1, 2, 3]) expect(sn.b[k]).toBeCloseTo(s.b[k], 3);
  });
  it("Parseval: the L² error shrinks to 0", () => {
    expect(fourierErrorSq("square", 1)).toBeCloseTo(2 * Math.PI - 16 / Math.PI, 10);
    expect(fourierErrorSq("square", 1000)).toBeLessThan(0.005);
    expect(fourierErrorSq("triangle", 50)).toBeLessThan(1e-5);
  });
});

describe("operators & spectra", () => {
  it("2×2 eigenvalues, singular values, spectral radius ≤ norm", () => {
    expect(eigvals2([[2, 1], [1, 2]])).toEqual([[3, 0], [1, 0]]);
    const r = eigvals2([[0, -1], [1, 0]]);
    expect(r[0]).toEqual([0, 1]);
    const [s1, s2] = singular2([[1, 1], [0, 1]]);
    expect(s1 * s2).toBeCloseTo(1, 12); // |det|
    expect(s1).toBeCloseTo((1 + Math.sqrt(5)) / 2, 12);
    expect(spectralRadius(eigvals2([[1, 1], [0, 1]]))).toBeLessThan(s1);
  });
  it("shift: finite sections are nilpotent; geometric vector has norm² 1/(1 − λ²)", () => {
    const S = rightShift(4);
    let x = [1, 2, 3, 4];
    for (let i = 0; i < 4; i++) x = matVec(S, x);
    expect(x).toEqual([0, 0, 0, 0]);
    expect(geomNormSq(0.5)).toBeCloseTo(4 / 3, 12);
    expect(geomNormSq(1)).toBe(Infinity);
  });
  it("discrete Laplacian: sin modes are eigenvectors, λ_k → k²", () => {
    const n = 20, A = laplacian1D(n);
    for (const k of [1, 3, 7]) {
      const v = laplacianMode(n, k), Av = matVec(A, v), l = laplacianEig(n, k);
      Av.forEach((y, j) => expect(y).toBeCloseTo(l * v[j], 8));
    }
    expect(laplacianEig(2000, 3)).toBeCloseTo(9, 3);
    expect(laplacianEig(10, 1)).toBeLessThan(1);
  });
});
