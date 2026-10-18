import { describe, expect, it } from "vitest";
import { abs, arg, c, expI, mul } from "@/lib/math/complex";
import { expPartialSums, factorial, maclaurin } from "@/lib/math/series";
import { derivative, riemannSum, secantSlope } from "@/lib/math/calculus";
import { gcd, hypotenuse, lineThrough, simplify } from "@/lib/math/numbers";
import { freeSymbols, latexToMath, toFn } from "@/lib/math/expr";

describe("complex", () => {
  it("i·i = −1 and multiplying by i rotates 90°", () => {
    expect(mul(c(0, 1), c(0, 1))).toEqual({ re: -1, im: 0 });
    const z = c(2, 1);
    expect(arg(mul(z, c(0, 1))) - arg(z)).toBeCloseTo(Math.PI / 2, 12);
    expect(abs(mul(z, c(0, 1)))).toBeCloseTo(abs(z), 12);
  });
  it("e^{iθ} lies on the unit circle", () => {
    for (const t of [0, 1, 2, Math.PI, 5]) expect(abs(expI(t))).toBeCloseTo(1, 14);
  });
});

describe("series", () => {
  it("Taylor sum of e^{iπ} → −1 within 1e-9", () => {
    const sums = expPartialSums(c(0, Math.PI), 40);
    const last = sums[sums.length - 1];
    expect(Math.abs(last.re + 1)).toBeLessThan(1e-9);
    expect(Math.abs(last.im)).toBeLessThan(1e-9);
  });
  it("first partial sums of e^{iπ} are 1, 1+iπ, 1+iπ−π²/2", () => {
    const [s0, s1, s2] = expPartialSums(c(0, Math.PI), 3);
    expect(s0).toEqual({ re: 1, im: 0 });
    expect(s1.im).toBeCloseTo(Math.PI, 14);
    expect(s2.re).toBeCloseTo(1 - Math.PI ** 2 / 2, 12);
  });
  it("Maclaurin polynomials approach sin, cos, exp", () => {
    expect(factorial(5)).toBe(120);
    expect(maclaurin("sin", 15, 1.2)).toBeCloseTo(Math.sin(1.2), 10);
    expect(maclaurin("cos", 16, 2)).toBeCloseTo(Math.cos(2), 10);
    expect(maclaurin("exp", 20, 1)).toBeCloseTo(Math.E, 10);
    expect(maclaurin("sin", 1, 0.5)).toBe(0.5);
  });
});

describe("calculus", () => {
  const sq = (x: number) => x * x;
  it("Riemann sums converge to ∫₀¹ x² = 1/3", () => {
    expect(riemannSum(sq, 0, 1, 4, "left")).toBeCloseTo(0.21875, 12);
    expect(riemannSum(sq, 0, 1, 4, "right")).toBeCloseTo(0.46875, 12);
    expect(Math.abs(riemannSum(sq, 0, 1, 2000, "mid") - 1 / 3)).toBeLessThan(1e-7);
  });
  it("secant slope → derivative", () => {
    expect(secantSlope(sq, 1, 1)).toBe(3);
    expect(derivative(sq, 3)).toBeCloseTo(6, 6);
    expect(derivative(Math.sin, 0)).toBeCloseTo(1, 8);
  });
});

describe("numbers", () => {
  it("gcd / simplify", () => {
    expect(gcd(12, 18)).toBe(6);
    expect(simplify(6, 8)).toEqual([3, 4]);
    expect(simplify(2, -4)).toEqual([-1, 2]);
  });
  it("lines and Pythagoras", () => {
    expect(lineThrough([0, 1], [2, 5])).toEqual({ m: 2, b: 1 });
    expect(lineThrough([1, 0], [1, 3])).toBeNull();
    expect(hypotenuse(3, 4)).toBe(5);
  });
});

describe("expr", () => {
  it("converts LaTeX to mathjs", () => {
    expect(latexToMath("\\frac{1}{2}x^{2}")).toBe("((1)/(2))x^(2)");
    expect(latexToMath("y = \\sin(\\pi x)")).toBe("sin(pi x)");
  });
  it("compiles to functions with scope", () => {
    expect(toFn("x^2 + a", { a: 1 })!(3)).toBe(10);
    expect(toFn("\\sin(x)")!(0)).toBe(0);
    expect(toFn("x +* 2")).toBeNull();
    expect(toFn("q*x")).toBeNull();
  });
  it("finds free symbols", () => {
    expect(freeSymbols("a*sin(x)+b").sort()).toEqual(["a", "b", "x"]);
  });
});

import { parseFrame } from "@/components/visuals/FormulaMorph";
import { expandLinks } from "@/components/visuals/LinkedFormula";

describe("formula helpers", () => {
  it("parses morph frames into keyed tokens", () => {
    expect(parseFrame("\\pi | + | \\pi | x::y")).toEqual([
      { key: "\\pi#0", tex: "\\pi" },
      { key: "+#0", tex: "+" },
      { key: "\\pi#1", tex: "\\pi" },
      { key: "x#0", tex: "y" },
    ]);
  });
  it("expands [[id: tex]] link tags", () => {
    expect(expandLinks("[[theta: \\theta]] = [[s: s]]/r")).toBe("\\htmlData{link=theta}{\\theta} = \\htmlData{link=s}{s}/r");
  });
});

import { fmt } from "@/components/visuals/shared";
it("fmt keeps whole-number zeros", () => {
  expect(fmt(60, 0)).toBe("60");
  expect(fmt(2.5)).toBe("2.5");
  expect(fmt(-1.2)).toBe("−1.2");
  expect(fmt(100)).toBe("100");
});
