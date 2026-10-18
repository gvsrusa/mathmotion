import { describe, expect, it } from "vitest";
import { makeRng } from "@/lib/math/probability";
import { distAfter, isStochastic, matPow, normalizeRows, rms, ruinDuration, ruinWinProb, sampleRow, stationary, step1D, step2D, stepDist, tvDistance } from "@/lib/math/stochastic";

const WEATHER = [
  [0.9, 0.1],
  [0.5, 0.5],
];

describe("Markov chains", () => {
  it("one step and many steps", () => {
    expect(stepDist(WEATHER, [1, 0])).toEqual([0.9, 0.1]);
    const v = distAfter(WEATHER, [0, 1], 200);
    expect(v[0]).toBeCloseTo(5 / 6, 9);
  });
  it("stationary distribution solves πP = π", () => {
    const pi = stationary(WEATHER);
    expect(pi[0]).toBeCloseTo(5 / 6, 12);
    const P3 = [
      [0.5, 0.3, 0.2],
      [0.2, 0.6, 0.2],
      [0.1, 0.4, 0.5],
    ];
    const s = stationary(P3);
    const sP = stepDist(P3, s);
    s.forEach((x, i) => expect(sP[i]).toBeCloseTo(x, 12));
    expect(s.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(tvDistance(distAfter(P3, [1, 0, 0], 60), s)).toBeLessThan(1e-9);
  });
  it("matrix powers rows converge to π", () => {
    const M = matPow(WEATHER, 64);
    expect(M[1][0]).toBeCloseTo(5 / 6, 9);
  });
  it("stochastic checks", () => {
    expect(isStochastic(WEATHER)).toBe(true);
    expect(isStochastic(normalizeRows([[2, 2], [0, 0]]))).toBe(true);
    expect(sampleRow([0.2, 0.5, 0.3], 0.1)).toBe(0);
    expect(sampleRow([0.2, 0.5, 0.3], 0.69)).toBe(1);
    expect(sampleRow([0.2, 0.5, 0.3], 0.99)).toBe(2);
  });
});

describe("random walks", () => {
  it("rms distance ≈ √n", () => {
    const rng = makeRng(7);
    const W = 4000;
    const n = 100;
    const xs = new Float64Array(W);
    const d2 = new Float64Array(W);
    for (let w = 0; w < W; w++) {
      let x = 0;
      let a = 0;
      let b = 0;
      for (let k = 0; k < n; k++) {
        x += step1D(rng);
        const [dx, dy] = step2D(rng);
        a += dx;
        b += dy;
      }
      xs[w] = x;
      d2[w] = Math.hypot(a, b);
    }
    expect(rms(xs)).toBeGreaterThan(9.5);
    expect(rms(xs)).toBeLessThan(10.5);
    expect(rms(d2)).toBeGreaterThan(9.5);
    expect(rms(d2)).toBeLessThan(10.5);
  });
  it("gambler's ruin", () => {
    expect(ruinWinProb(3, 10)).toBeCloseTo(0.3, 12);
    expect(ruinDuration(3, 10)).toBe(21);
    // red/black roulette p = 18/38
    const p = 18 / 38;
    expect(ruinWinProb(10, 20, p)).toBeLessThan(0.5);
    expect(ruinWinProb(10, 20, p)).toBeCloseTo((1 - (20 / 18) ** 10) / (1 - (20 / 18) ** 20), 12);
    expect(ruinDuration(5, 10, 0.6)).toBeGreaterThan(0);
    // simulation agrees with formula
    const rng = makeRng(11);
    let wins = 0;
    for (let t = 0; t < 4000; t++) {
      let m = 3;
      while (m > 0 && m < 10) m += step1D(rng, 0.5);
      if (m === 10) wins++;
    }
    expect(wins / 4000).toBeGreaterThan(0.27);
    expect(wins / 4000).toBeLessThan(0.33);
  });
});
