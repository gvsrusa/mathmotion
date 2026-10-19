import { describe, expect, it } from "vitest";
import {
  POPULATIONS,
  binomialPmf,
  choose,
  galtonBall,
  histogram,
  leastSquares,
  makeRng,
  mean,
  meanCI,
  montyHallGame,
  mulberry32,
  normalCdf,
  normalInv,
  normalPdf,
  posterior,
  pValue,
  tCdf,
  tCritical,
  variance,
  zCritical,
} from "@/lib/math/probability";

describe("seeded PRNG", () => {
  it("same seed → identical stream; different seed → different stream", () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    const c = mulberry32(43);
    const sa = Array.from({ length: 20 }, a);
    expect(Array.from({ length: 20 }, b)).toEqual(sa);
    expect(Array.from({ length: 20 }, c)).not.toEqual(sa);
    for (const v of sa) expect(v >= 0 && v < 1).toBe(true);
  });
  it("is roughly uniform and its normals are standard", () => {
    const r = makeRng(7);
    const u = Array.from({ length: 50000 }, () => r.next());
    expect(mean(u)).toBeCloseTo(0.5, 2);
    expect(variance(u)).toBeCloseTo(1 / 12, 2);
    const z = Array.from({ length: 50000 }, () => r.normal());
    expect(Math.abs(mean(z))).toBeLessThan(0.02);
    expect(Math.abs(variance(z) - 1)).toBeLessThan(0.03);
    const counts = histogram(Array.from({ length: 60000 }, () => r.int(6)), 0, 6, 6);
    for (const k of counts) expect(Math.abs(k - 10000)).toBeLessThan(400);
  });
});

describe("binomial", () => {
  it("pmf matches C(n,k) p^k q^(n−k) and sums to 1", () => {
    expect(choose(10, 3)).toBe(120);
    expect(binomialPmf(10, 3, 0.5)).toBeCloseTo(120 / 1024, 12);
    expect(binomialPmf(4, 2, 0.3)).toBeCloseTo(6 * 0.09 * 0.49, 12);
    let s = 0;
    for (let k = 0; k <= 50; k++) s += binomialPmf(50, k, 0.37);
    expect(s).toBeCloseTo(1, 12);
    expect(binomialPmf(5, 0, 0)).toBe(1);
    expect(binomialPmf(5, 6, 0.5)).toBe(0);
  });
  it("Galton balls follow Binomial(rows, p)", () => {
    const r = makeRng(1);
    const xs = Array.from({ length: 40000 }, () => galtonBall(r, 12, 0.5));
    expect(mean(xs)).toBeCloseTo(6, 1);
    expect(variance(xs)).toBeCloseTo(3, 1);
  });
});

describe("normal", () => {
  it("pdf and cdf known values", () => {
    expect(normalPdf(0)).toBeCloseTo(1 / Math.sqrt(2 * Math.PI), 14);
    expect(normalCdf(0)).toBeCloseTo(0.5, 14);
    expect(normalCdf(1.96)).toBeCloseTo(0.9750021048517795, 10);
    expect(normalCdf(-1)).toBeCloseTo(0.15865525393145707, 10);
    expect(normalCdf(3)).toBeCloseTo(0.9986501019683699, 10);
    expect(normalCdf(-5)).toBeCloseTo(2.866515718791939e-7, 14);
    expect(normalCdf(110, 100, 10)).toBeCloseTo(normalCdf(1), 14);
  });
  it("inverse cdf round-trips", () => {
    for (const p of [0.001, 0.025, 0.3, 0.5, 0.8, 0.975, 0.9999]) expect(normalCdf(normalInv(p))).toBeCloseTo(p, 12);
  });
});

describe("critical values", () => {
  it("z", () => {
    expect(zCritical(0.95)).toBeCloseTo(1.959964, 5);
    expect(zCritical(0.9)).toBeCloseTo(1.644854, 5);
    expect(zCritical(0.99)).toBeCloseTo(2.575829, 5);
  });
  it("t", () => {
    expect(tCritical(0.95, 1)).toBeCloseTo(12.7062, 3);
    expect(tCritical(0.95, 10)).toBeCloseTo(2.2281, 3);
    expect(tCritical(0.99, 5)).toBeCloseTo(4.0321, 3);
    expect(tCritical(0.95, 1000)).toBeCloseTo(1.9623, 3);
    expect(tCdf(0, 7)).toBeCloseTo(0.5, 12);
  });
  it("p-values", () => {
    expect(pValue(1.96, "two")).toBeCloseTo(0.05, 4);
    expect(pValue(1.645, "right")).toBeCloseTo(0.05, 3);
    expect(pValue(-2, "left")).toBeCloseTo(0.02275, 4);
  });
});

describe("descriptive & intervals", () => {
  it("sample mean and variance (n − 1)", () => {
    const xs = [2, 4, 4, 4, 5, 5, 7, 9];
    expect(mean(xs)).toBe(5);
    expect(variance(xs)).toBeCloseTo(32 / 7, 12);
  });
  it("95% z-intervals cover the true mean about 95% of the time", () => {
    const r = makeRng(2024);
    let hit = 0;
    const N = 4000;
    for (let i = 0; i < N; i++) {
      const xs = Array.from({ length: 25 }, () => 10 + 3 * r.normal());
      const ci = meanCI(xs, 0.95, 3);
      if (ci.lo <= 10 && 10 <= ci.hi) hit++;
    }
    expect(Math.abs(hit / N - 0.95)).toBeLessThan(0.015);
  });
  it("population constants match simulation", () => {
    const r = makeRng(3);
    for (const p of Object.values(POPULATIONS)) {
      const xs = Array.from({ length: 80000 }, () => p.draw(r));
      expect(Math.abs(mean(xs) - p.mean)).toBeLessThan(0.05);
      expect(Math.abs(Math.sqrt(variance(xs)) - p.sd)).toBeLessThan(0.05);
    }
  });
});

describe("least squares", () => {
  it("recovers an exact line with r = 1", () => {
    const f = leastSquares([[0, 1], [1, 3], [2, 5], [3, 7]]);
    expect(f.slope).toBeCloseTo(2, 12);
    expect(f.intercept).toBeCloseTo(1, 12);
    expect(f.r).toBeCloseTo(1, 12);
    expect(f.sse).toBeCloseTo(0, 12);
  });
  it("textbook example", () => {
    const f = leastSquares([[1, 2], [2, 4], [3, 5], [4, 4], [5, 5]]);
    expect(f.slope).toBeCloseTo(0.6, 12);
    expect(f.intercept).toBeCloseTo(2.2, 12);
    expect(f.r2).toBeCloseTo(0.6, 12);
    expect(f.residuals.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 12);
  });
});

describe("experiments", () => {
  it("Monty Hall: switching wins ≈ 2/3", () => {
    const r = makeRng(9);
    let sw = 0, st = 0;
    for (let i = 0; i < 30000; i++) {
      if (montyHallGame(r, true)) sw++;
      if (montyHallGame(r, false)) st++;
    }
    expect(sw / 30000).toBeCloseTo(2 / 3, 1);
    expect(st / 30000).toBeCloseTo(1 / 3, 1);
  });
  it("Monty Hall with 10 doors: switching wins ≈ 9/10, sticking ≈ 1/10", () => {
    const r = makeRng(4);
    let sw = 0, st = 0;
    for (let i = 0; i < 40000; i++) {
      if (montyHallGame(r, true, 10)) sw++;
      if (montyHallGame(r, false, 10)) st++;
    }
    expect(Math.abs(sw / 40000 - 0.9)).toBeLessThan(0.01);
    expect(Math.abs(st / 40000 - 0.1)).toBeLessThan(0.01);
  });
  it("Bayes medical test: 1% prevalence, 90% sensitivity, 9% false positive", () => {
    expect(posterior(0.01, 0.9, 0.09)).toBeCloseTo(0.009 / (0.009 + 0.0891), 12);
  });
});
