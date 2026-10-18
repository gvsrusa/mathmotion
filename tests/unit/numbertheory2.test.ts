import { describe, expect, it } from "vitest";
import {
  explicitWaves,
  gDiv,
  gFactor,
  gMul,
  gNorm,
  isGaussianPrime,
  li,
  Li,
  mobius,
  piExplicit,
  primePiTable,
  primeType,
  r2,
  riemannR,
  splitPrime,
  twoSquares,
  ZETA_ZEROS,
  type G,
} from "@/lib/math/numbertheory2";

describe("Gaussian integers", () => {
  it("norm is multiplicative", () => {
    const z: G = [3, -2];
    const w: G = [1, 4];
    expect(gNorm(gMul(z, w))).toBe(gNorm(z) * gNorm(w));
  });
  it("Gaussian primes", () => {
    expect(isGaussianPrime([1, 1])).toBe(true); // norm 2
    expect(isGaussianPrime([2, 1])).toBe(true); // norm 5
    expect(isGaussianPrime([3, 0])).toBe(true); // 3 ≡ 3 mod 4: inert
    expect(isGaussianPrime([0, -7])).toBe(true);
    expect(isGaussianPrime([5, 0])).toBe(false); // 5 = (2+i)(2−i)
    expect(isGaussianPrime([2, 0])).toBe(false); // 2 = −i(1+i)²
    expect(isGaussianPrime([3, 4])).toBe(false); // norm 25
    expect(isGaussianPrime([1, 0])).toBe(false); // unit
  });
  it("factors 5 = (2 + i)(2 − i) and 2 = −i(1 + i)²", () => {
    expect(gFactor([5, 0])).toEqual({ unit: [1, 0], primes: [[2, 1], [2, -1]] });
    expect(gFactor([2, 0])).toEqual({ unit: [0, -1], primes: [[1, 1], [1, 1]] });
  });
  it("factorisations multiply back", () => {
    for (let a = -9; a <= 9; a++)
      for (let b = -9; b <= 9; b++) {
        if (!a && !b) continue;
        const { unit, primes } = gFactor([a, b]);
        expect(gNorm(unit)).toBe(1);
        for (const p of primes) expect(isGaussianPrime(p)).toBe(true);
        expect(primes.reduce<G>((acc, p) => gMul(acc, p), unit)).toEqual([a, b]);
      }
  });
  it("exact division", () => {
    expect(gDiv([5, 0], [2, 1])).toEqual([2, -1]);
    expect(gDiv([3, 0], [2, 1])).toBeNull();
  });
  it("splitting of rational primes", () => {
    expect([2, 3, 5, 7, 13].map(primeType)).toEqual(["ramified", "inert", "split", "inert", "split"]);
    expect(splitPrime(13)).toEqual([3, 2]);
    expect(splitPrime(7)).toBeNull();
  });
  it("sums of two squares: r₂(n) = 4(d₁(n) − d₃(n))", () => {
    expect(r2(5)).toBe(8);
    expect(r2(25)).toBe(12);
    expect(r2(3)).toBe(0);
    expect(r2(65)).toBe(16);
    for (let n = 1; n < 200; n++) {
      let d1 = 0;
      let d3 = 0;
      for (let d = 1; d <= n; d++) {
        if (n % d !== 0) continue;
        if (d % 4 === 1) d1++;
        else if (d % 4 === 3) d3++;
      }
      expect(r2(n)).toBe(4 * (d1 - d3));
    }
    expect(twoSquares(5)).toContainEqual([1, 2]);
  });
});

describe("prime counting", () => {
  const T = primePiTable(100000);
  it("π(x) table", () => {
    expect([T[10], T[100], T[1000], T[10000], T[100000]]).toEqual([4, 25, 168, 1229, 9592]);
  });
  it("li, Li and R", () => {
    expect(li(2)).toBeCloseTo(1.0451637801, 8);
    expect(li(100)).toBeCloseTo(30.1261415840796, 8);
    expect(Li(1000)).toBeCloseTo(176.5644942, 5);
    expect(riemannR(100)).toBeCloseTo(25.6616332669, 6);
    expect(riemannR(1000)).toBeCloseTo(168.359446, 4);
  });
  it("Möbius", () => {
    expect([1, 2, 3, 4, 5, 6, 30, 12].map(mobius)).toEqual([1, -1, -1, 0, -1, 1, -1, 0]);
  });
  it("50 zeta zeros, increasing, first one 14.1347…", () => {
    expect(ZETA_ZEROS).toHaveLength(50);
    expect(ZETA_ZEROS[0]).toBeCloseTo(14.134725, 6);
    for (let i = 1; i < 50; i++) expect(ZETA_ZEROS[i]).toBeGreaterThan(ZETA_ZEROS[i - 1]);
  });
  it("explicit formula with 50 zeros tracks π(x) between primes", () => {
    for (const x of [10.5, 20.5, 50.5, 100.5, 500.5]) expect(Math.abs(piExplicit(x, 50) - T[Math.floor(x)])).toBeLessThan(0.5);
  });
  it("more zeros means a better fit on average (x ≤ 60)", () => {
    const xs = Array.from({ length: 116 }, (_, i) => 2.25 + i * 0.5);
    const { base, waves } = explicitWaves(xs);
    const err = (N: number) =>
      xs.reduce((s, x, i) => {
        let v = base[i];
        for (let k = 0; k < N; k++) v += waves[k][i];
        return s + Math.abs(v - T[Math.floor(x)]);
      }, 0) / xs.length;
    expect(err(50)).toBeLessThan(err(5));
    expect(err(5)).toBeLessThan(err(0));
    expect(base[0] + waves.reduce((s, w) => s + w[0], 0)).toBeCloseTo(piExplicit(xs[0], 50), 9);
  });
});
