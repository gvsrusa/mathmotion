import { describe, expect, it } from "vitest";
import {
  absSolutions, allSteps, bestWithDenominator, evalExpr, exprToString, flip, holds, intersect, isPerfectCube,
  isPerfectSquare, isqrt, leftToRight, mean, median, modes, nextStep, parseExpr, pieAngles, quadrant, range,
  simplestRatio, solve2x2, solveLinear, solveLinearIneq, solveProportion, toScientific, torque, unitRate,
} from "@/lib/math/prealgebra";

describe("order of operations", () => {
  it("evaluates with standard precedence", () => {
    expect(evalExpr(parseExpr("2 + 3 × 4"))).toBe(14);
    expect(evalExpr(parseExpr("(2 + 3) × 4"))).toBe(20);
    expect(evalExpr(parseExpr("2^3^2"))).toBe(512); // right-associative
    expect(evalExpr(parseExpr("10 - 4 - 3"))).toBe(3); // left to right
    expect(evalExpr(parseExpr("8 ÷ 4 × 2"))).toBe(4);
    expect(evalExpr(parseExpr("-3^2"))).toBe(-9);
    expect(evalExpr(parseExpr("6 + 18 ÷ 3^2 × (5 - 1)"))).toBe(14);
  });
  it("steps parentheses, then powers, then × ÷, then + −", () => {
    const steps = allSteps(parseExpr("2 + (3 + 1)^2 × 5")).map(exprToString);
    expect(steps).toEqual(["2 + (3 + 1) ^ 2 × 5", "2 + 4 ^ 2 × 5", "2 + 16 × 5", "2 + 80", "82"]);
  });
  it("ties go left to right", () => {
    expect(allSteps(parseExpr("12 ÷ 3 × 2")).map(exprToString)).toEqual(["12 ÷ 3 × 2", "4 × 2", "8"]);
    expect(nextStep(parseExpr("1 × 2 + 3 × 4"))).toBe("L");
  });
  it("left-to-right mistake differs", () => {
    expect(leftToRight("2 + 3 × 4")).toBe(20);
  });
  it("rejects malformed input", () => {
    expect(() => parseExpr("2 +")).toThrow();
    expect(() => parseExpr("(2 + 3")).toThrow();
  });
});

describe("ratios", () => {
  it("simplifies and solves proportions", () => {
    expect(simplestRatio(12, 18)).toEqual([2, 3]);
    expect(solveProportion(3, 5, 12)).toBe(20);
    expect(unitRate(150, 3)).toBe(50);
  });
});

describe("powers and scientific notation", () => {
  it("normalises the mantissa into [1, 10)", () => {
    expect(toScientific(299_792_458)).toEqual({ m: 3, e: 8 });
    expect(toScientific(0.000_000_1)).toEqual({ m: 1, e: -7 });
    expect(toScientific(9.996, 3)).toEqual({ m: 1, e: 1 });
  });
  it("detects squares and cubes", () => {
    expect(isqrt(50)).toBe(7);
    expect(isPerfectSquare(49)).toBe(true);
    expect(isPerfectSquare(50)).toBe(false);
    expect(isPerfectCube(27)).toBe(true);
    expect(isPerfectCube(28)).toBe(false);
  });
  it("approximates √2 ever better but never exactly", () => {
    const e5 = bestWithDenominator(Math.SQRT2, 5);
    expect(e5.p).toBe(7);
    const e12 = bestWithDenominator(Math.SQRT2, 12);
    expect(e12.p).toBe(17);
    expect(e12.error).toBeLessThan(e5.error);
    expect(e12.error).toBeGreaterThan(0);
  });
});

describe("statistics", () => {
  const xs = [2, 3, 3, 5, 7];
  it("mean, median, mode, range", () => {
    expect(mean(xs)).toBe(4);
    expect(median(xs)).toBe(3);
    expect(median([1, 2, 3, 10])).toBe(2.5);
    expect(modes(xs)).toEqual([3]);
    expect(modes([1, 2, 3])).toEqual([]);
    expect(modes([1, 1, 2, 2])).toEqual([1, 2]);
    expect(range(xs)).toBe(5);
  });
  it("the mean is the balance point", () => {
    expect(torque(xs, mean(xs))).toBeCloseTo(0, 12);
    expect(torque(xs, 3)).toBeGreaterThan(0);
  });
  it("pie slices cover the full turn", () => {
    const s = pieAngles([1, 1, 2]);
    expect(s[2].end).toBeCloseTo(2 * Math.PI, 12);
    expect(s[2].share).toBe(0.5);
  });
});

describe("equations, systems and inequalities", () => {
  it("solves ax + b = cx + d", () => {
    expect(solveLinear(3, 4, 1, 10)).toBe(3);
    expect(solveLinear(2, 1, 2, 1)).toBe("all");
    expect(solveLinear(2, 1, 2, 5)).toBe("none");
  });
  it("intersects lines", () => {
    expect(intersect(1, 1, -1, 5)).toEqual({ x: 2, y: 3 });
    expect(intersect(2, 1, 2, 3)).toBe("parallel");
    expect(intersect(2, 1, 2, 1)).toBe("same");
    expect(solve2x2(1, 1, 10, 1, -1, 2)).toEqual({ x: 6, y: 4 });
    expect(solve2x2(1, 2, 3, 2, 4, 6)).toBeNull();
  });
  it("flips the inequality when dividing by a negative", () => {
    expect(solveLinearIneq(-2, 1, "<", 7)).toEqual({ bound: -3, rel: ">" });
    expect(solveLinearIneq(3, -1, ">=", 8)).toEqual({ bound: 3, rel: ">=" });
    expect(flip("<=")).toBe(">=");
    expect(holds(-2, "<", -1)).toBe(true);
    expect(holds(3, "<=", 3)).toBe(true);
  });
});

describe("absolute value and quadrants", () => {
  it("|x − c| = r has two, one or no solutions", () => {
    expect(absSolutions(1, 3)).toEqual([-2, 4]);
    expect(absSolutions(1, 0)).toEqual([1]);
    expect(absSolutions(1, -1)).toEqual([]);
  });
  it("quadrants", () => {
    expect([quadrant(1, 1), quadrant(-1, 1), quadrant(-1, -1), quadrant(1, -1), quadrant(0, 4)]).toEqual([1, 2, 3, 4, 0]);
  });
});

describe("expandDecimal", () => {
  it("writes scientific notation out in full", async () => {
    const { expandDecimal } = await import("@/lib/math/prealgebra");
    expect(expandDecimal(3, 8)).toBe("300 000 000");
    expect(expandDecimal(1.2, -6)).toBe("0.000 001 2");
    expect(expandDecimal(6.02, 2)).toBe("602");
    expect(expandDecimal(4.5, 0)).toBe("4.5");
  });
});
