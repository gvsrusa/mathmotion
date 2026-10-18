import { describe, expect, it } from "vitest";
import { c } from "@/lib/math/complex";
import {
  cabs, cdiv, cexp, closedSpline, circleCurve, contourIntegral, correctedPartialSum, criticalZeros, csub, dirichletPartialSums,
  domainColor, eulerProducts, hardyZ, KNOWN_ZEROS, logGamma, primesUpTo, residue, rsTheta, windingNumber, zerosPoles, zeta, zetaViaEta,
  type Complex,
} from "@/lib/math/complexfn";
import { toComplexFn } from "@/lib/math/complexexpr";

const near = (a: Complex, b: Complex, tol = 1e-9) => cabs(csub(a, b)) < tol;

describe("complex expressions", () => {
  it("compiles mathjs syntax with complex arithmetic", () => {
    const f = toComplexFn("(z^2 - 1)/(z^2 + 1)")!;
    expect(near(f(c(0, 0)), c(-1, 0))).toBe(true);
    expect(near(toComplexFn("exp(i*pi)")!(c(0, 0)), c(-1, 0), 1e-12)).toBe(true);
    expect(near(toComplexFn("2z + i")!(c(1, 1)), c(2, 3))).toBe(true);
    expect(near(toComplexFn("sin(z)")!(c(0, 1)), c(0, Math.sinh(1)))).toBe(true);
    expect(near(toComplexFn("z²")!(c(0, 1)), c(-1, 0))).toBe(true);
  });
  it("rejects unknown input", () => {
    expect(toComplexFn("q + z")).toBeNull();
    expect(toComplexFn("(z")).toBeNull();
  });
});

describe("domain colouring", () => {
  it("is black at zeros and white at poles; red on the positive axis", () => {
    expect(domainColor(c(0, 0))).toEqual([0, 0, 0]);
    expect(domainColor(c(Infinity, 0))).toEqual([255, 255, 255]);
    const [r, g, b] = domainColor(c(1, 0), false);
    expect(r).toBeGreaterThan(200);
    expect(g).toBeLessThan(10);
    expect(b).toBeLessThan(10);
  });
});

describe("zeros & poles by the argument principle", () => {
  it("finds the zeros ±1 and poles ±i of (z²−1)/(z²+1)", () => {
    const f = toComplexFn("(z^2 - 1)/(z^2 + 1)")!;
    const s = zerosPoles(f, { x: [-2, 2], y: [-2, 2] });
    const zeros = s.filter((p) => p.order > 0).map((p) => p.z.re).sort();
    const poles = s.filter((p) => p.order < 0).map((p) => p.z.im).sort();
    expect(zeros).toHaveLength(2);
    expect(zeros[0]).toBeCloseTo(-1, 8);
    expect(zeros[1]).toBeCloseTo(1, 8);
    expect(poles[0]).toBeCloseTo(-1, 8);
    expect(poles[1]).toBeCloseTo(1, 8);
  });
  it("reports multiplicity", () => {
    const s = zerosPoles(toComplexFn("z^2/(z-1)^3")!, { x: [-2, 2], y: [-2, 2] });
    expect(s.find((p) => p.order === 2)!.z.re).toBeCloseTo(0, 6);
    expect(s.find((p) => p.order === -3)!.z.re).toBeCloseTo(1, 6);
  });
});

describe("contour integrals", () => {
  const unit = circleCurve(c(0, 0), 1);
  it("∮ dz/z = 2πi and ∮ z dz = 0", () => {
    expect(near(contourIntegral((z) => cdiv(c(1, 0), z), unit), c(0, 2 * Math.PI))).toBe(true);
    expect(near(contourIntegral((z) => z, unit), c(0, 0))).toBe(true);
  });
  it("spline loops: winding numbers and Cauchy's formula", () => {
    const sq = closedSpline([c(1, 0), c(0, 1), c(-1, 0), c(0, -1)], 800);
    expect(windingNumber(sq.z, c(0, 0))).toBe(1);
    expect(windingNumber(sq.z, c(3, 0))).toBe(0);
    const rev = closedSpline([c(0, -1), c(-1, 0), c(0, 1), c(1, 0)], 800);
    expect(windingNumber(rev.z, c(0.1, 0))).toBe(-1);
    // (1/2πi) ∮ e^z/(z − a) dz = e^a
    const a = c(0.2, 0.1);
    const I = cdiv(contourIntegral((z) => cdiv(cexp(z), csub(z, a)), sq), c(0, 2 * Math.PI));
    expect(near(I, cexp(a), 1e-6)).toBe(true);
  });
  it("residues", () => {
    // 1/(z² + 1): Res at i is 1/(2i) = −i/2
    const f = (z: Complex) => cdiv(c(1, 0), c(z.re * z.re - z.im * z.im + 1, 2 * z.re * z.im));
    expect(near(residue(f, c(0, 1)), c(0, -0.5), 1e-9)).toBe(true);
    // e^z / z³: Res at 0 is 1/2
    const g = toComplexFn("exp(z)/z^3")!;
    expect(near(residue(g, c(0, 0)), c(0.5, 0), 1e-9)).toBe(true);
  });
});

describe("Riemann zeta", () => {
  it("matches classical values", () => {
    expect(zeta(c(2, 0)).re).toBeCloseTo(Math.PI ** 2 / 6, 12);
    expect(zeta(c(4, 0)).re).toBeCloseTo(Math.PI ** 4 / 90, 12);
    expect(zeta(c(3, 0)).re).toBeCloseTo(1.2020569031595942, 12);
    expect(zeta(c(0, 0)).re).toBeCloseTo(-0.5, 12);
    expect(zeta(c(-1, 0)).re).toBeCloseTo(-1 / 12, 12);
    expect(zeta(c(0.5, 0)).re).toBeCloseTo(-1.4603545088095868, 10);
    expect(cabs(zeta(c(-2, 0)))).toBeLessThan(1e-12); // trivial zero
  });
  it("agrees with Borwein's eta series off the real axis", () => {
    for (const s of [c(0.5, 3), c(0.3, 10), c(2, 15), c(-0.5, 7), c(0.5, 20)]) expect(near(zeta(s), zetaViaEta(s), 1e-8)).toBe(true);
  });
  it("θ(t) and Z(t) are consistent: Z real, |Z| = |ζ(1/2+it)|", () => {
    // θ(t) ~ t/2 log(t/2π) − t/2 − π/8 + 1/(48t)
    const t = 50;
    expect(rsTheta(t)).toBeCloseTo((t / 2) * Math.log(t / (2 * Math.PI)) - t / 2 - Math.PI / 8 + 1 / (48 * t) + 7 / (5760 * t ** 3), 9);
    expect(Math.abs(hardyZ(t))).toBeCloseTo(cabs(zeta(c(0.5, t))), 10);
    expect(logGamma(c(5, 0)).re).toBeCloseTo(Math.log(24), 12);
  });
  it("finds the first 13 nontrivial zeros to 1e-6", () => {
    const zs = criticalZeros(60);
    expect(zs).toHaveLength(KNOWN_ZEROS.length);
    zs.forEach((z, k) => expect(Math.abs(z - KNOWN_ZEROS[k])).toBeLessThan(1e-6));
    for (const g of KNOWN_ZEROS) expect(cabs(zeta(c(0.5, g)))).toBeLessThan(1e-9);
  });
  it("partial sums: converge for Re s > 1, need the correction inside the strip", () => {
    const s2 = dirichletPartialSums(c(2, 0), 2000);
    expect(s2[1999].re).toBeCloseTo(Math.PI ** 2 / 6, 3);
    const s = c(0.5, 14.134725141734693);
    expect(cabs(dirichletPartialSums(s, 2000)[1999])).toBeGreaterThan(1);
    expect(cabs(correctedPartialSum(s, 2000))).toBeLessThan(0.05);
  });
  it("Euler product", () => {
    expect(primesUpTo(30)).toEqual([2, 3, 5, 7, 11, 13, 17, 19, 23, 29]);
    const e = eulerProducts(c(2, 0), 2000);
    expect(e[e.length - 1].value.re).toBeCloseTo(Math.PI ** 2 / 6, 3);
  });
});
