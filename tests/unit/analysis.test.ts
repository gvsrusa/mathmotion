import { describe, expect, it } from "vitest";
import {
  babylonian, bisectSqrt, coverMembers, decimalTruncations, enumerateRationals, firstUniformN, fracValue, gapLength, greedySubcover,
  isExactRoot, lebesgueSum, rationalCoverLength, riemannSum, SEQUENCES, simpson, supCheck, supDistance, superlevel, tailSpread, uncovered,
} from "@/lib/math/analysis";

describe("completeness", () => {
  it("bisection nests close on √2", () => {
    const iv = bisectSqrt(2, 30);
    iv.forEach(([a, b], k) => {
      expect(a * a).toBeLessThan(2);
      expect(b * b).toBeGreaterThanOrEqual(2);
      expect(b - a).toBeCloseTo(2 ** -k, 12);
      if (k) {
        expect(a).toBeGreaterThanOrEqual(iv[k - 1][0]);
        expect(b).toBeLessThanOrEqual(iv[k - 1][1]);
      }
    });
    expect(iv[30][0]).toBeCloseTo(Math.SQRT2, 8);
    expect(iv[3]).toEqual([1.375, 1.5]);
  });
  it("Babylonian iterates are rational, Cauchy, and never exactly √2", () => {
    const b = babylonian(5);
    expect(b.map(([p, q]) => `${p}/${q}`)).toEqual(["1/1", "3/2", "17/12", "577/408", "665857/470832"]);
    b.forEach((f) => expect(isExactRoot(f)).toBe(false));
    const xs = b.map(fracValue);
    expect(tailSpread(xs, 3)).toBeLessThan(3e-6);
    expect(Math.abs(xs[4] - Math.SQRT2)).toBeLessThan(1e-11);
    expect(decimalTruncations(4)).toEqual([1, 1.4, 1.41, 1.414]);
  });
  it("sup of {x : x² < 2}", () => {
    expect(supCheck(1.4)).toMatchObject({ upper: false });
    expect(supCheck(1.4).witness).toBe(1.41);
    expect(supCheck(1.5)).toMatchObject({ upper: true });
    expect(supCheck(1.5).smaller!).toBeLessThan(1.5);
    expect(supCheck(1.5).smaller!).toBeGreaterThan(Math.SQRT2);
  });
});

describe("compactness", () => {
  it("finds gaps in a family of open intervals", () => {
    expect(uncovered([[-0.1, 0.5], [0.4, 1.1]], 0, 1)).toEqual([]);
    expect(uncovered([[-0.1, 0.5], [0.5, 1.1]], 0, 1)).toEqual([[0.5, 0.5]]); // shared open endpoint
    expect(gapLength(uncovered([[0.2, 1.1]], 0, 1, false))).toBeCloseTo(0.2, 12);
    expect(uncovered([[0, 1]], 0, 1, false)).toEqual([]);
    expect(uncovered([[0, 1]], 0, 1, true)).toEqual([[0, 0], [1, 1]]);
  });
  it("finitely many members of (1/(n+1), 1.1) never cover (0, 1)", () => {
    for (const N of [5, 50, 500]) {
      const g = uncovered(coverMembers("shrink", N, false, 0), 0, 1, false);
      expect(gapLength(g)).toBeCloseTo(1 / (N + 1), 12);
    }
  });
  it("Heine–Borel: greedy extraction terminates on [0, 1] only", () => {
    for (const kind of ["shrink", "local"] as const) {
      const { chosen, covers } = greedySubcover(kind, true, 0.05);
      expect(covers).toBe(true);
      expect(uncovered(chosen, 0, 1, true)).toEqual([]);
      const open = greedySubcover(kind, false, 0.05, 40);
      expect(open.covers).toBe(false);
      expect(gapLength(uncovered(open.chosen, 0, 1, false))).toBeGreaterThan(0);
    }
    expect(greedySubcover("shrink", true, 0.05).chosen).toHaveLength(2);
    expect(greedySubcover("local", true, 0.01).chosen.length).toBe(6); // 0.01·(2.985)^k > 1 at k = 5
  });
});

describe("uniform convergence", () => {
  it("xⁿ on [0,1] keeps sup distance 1; on [0, 0.9] it shrinks like 0.9ⁿ", () => {
    expect(supDistance(SEQUENCES.pow, 30).sup).toBe(1);
    expect(supDistance(SEQUENCES.powc, 10).sup).toBeCloseTo(0.9 ** 10, 12);
    expect(firstUniformN(SEQUENCES.pow, 0.1)).toBeNull();
    expect(firstUniformN(SEQUENCES.powc, 0.1)).toBe(22); // 0.9^22 ≈ 0.098
  });
  it("the travelling bump n·x·e^(−nx) has sup 1/e at x = 1/n", () => {
    const r = supDistance(SEQUENCES.bump, 20, 6001);
    expect(r.sup).toBeCloseTo(Math.exp(-1), 6);
    expect(r.at).toBeCloseTo(1 / 20, 3);
  });
  it("Taylor polynomials of eˣ on [−2, 2]: sup at x = 2", () => {
    const r = supDistance(SEQUENCES.taylor, 5);
    expect(r.at).toBe(2);
    expect(r.sup).toBeCloseTo(Math.exp(2) - (1 + 2 + 2 + 8 / 6 + 16 / 24 + 32 / 120), 10);
    expect(firstUniformN(SEQUENCES.sinn, 0.05)).toBe(21);
  });
});

describe("Lebesgue", () => {
  const f = (x: number) => x * x; // ∫₀¹ = 1/3
  it("Riemann and Lebesgue sums agree on a nice function", () => {
    expect(simpson(f, 0, 1)).toBeCloseTo(1 / 3, 12);
    expect(riemannSum(f, 0, 1, 1000, "mid")).toBeCloseTo(1 / 3, 6);
    const lo = lebesgueSum(f, 0, 1, 200, 1, "lower");
    const hi = lebesgueSum(f, 0, 1, 200, 1, "upper");
    expect(lo).toBeLessThan(1 / 3);
    expect(hi).toBeGreaterThan(1 / 3);
    expect(hi - lo).toBeCloseTo(1 / 200, 6);
  });
  it("superlevel sets and their measure", () => {
    expect(superlevel(f, 0, 1, 0.25).measure).toBeCloseTo(0.5, 9); // x > 1/2
    const g = (x: number) => Math.sin(Math.PI * x);
    const s = superlevel(g, 0, 2, 0.5); // two pieces of length 2/3 (sin > 1/2 on (1/6, 5/6))
    expect(s.pieces).toHaveLength(1);
    expect(s.measure).toBeCloseTo(2 / 3, 8);
    const h = (x: number) => Math.abs(Math.sin(Math.PI * x));
    expect(superlevel(h, 0, 2, 0.5).pieces).toHaveLength(2);
    expect(superlevel(h, 0, 2, 0.5).measure).toBeCloseTo(4 / 3, 8);
  });
  it("rationals: enumeration and a cover of total length < ε", () => {
    expect(enumerateRationals(7).map(([p, q]) => `${p}/${q}`)).toEqual(["0/1", "1/1", "1/2", "1/3", "2/3", "1/4", "3/4"]);
    expect(rationalCoverLength(0.1, 50)).toBeLessThan(0.1);
  });
});
