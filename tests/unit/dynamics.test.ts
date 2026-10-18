import { describe, expect, it } from "vitest";
import {
  bisection,
  classify,
  dampingRegime,
  eig2,
  finalSize,
  gradientDescent,
  harvestEquilibria,
  herdThreshold,
  jacobian2,
  logistic,
  lotkaVolterra,
  lpSolve,
  lpVertices,
  lvEquilibrium,
  lvInvariant,
  newton,
  pendulumRHS,
  responseAmplitude,
  simulateSIR,
  solve1,
  solveN,
  springEnergy,
  springRHS,
  step1,
} from "@/lib/math/dynamics";

describe("ODE solvers", () => {
  const f = (_t: number, y: number) => y; // y' = y, y(0) = 1 → e^t
  it("Euler one step is y + h f", () => {
    expect(step1(f, 0, 1, 0.5, "euler")).toBe(1.5);
  });
  it("Euler with h = 1 on [0,1] gives 2; RK4 gets e to 3 digits", () => {
    expect(solve1(f, 0, 1, 1, 1, "euler").at(-1)![1]).toBe(2);
    expect(solve1(f, 0, 1, 1, 1, "rk4").at(-1)![1]).toBeCloseTo(2.708333, 6);
  });
  it("Euler error is first order, RK4 fourth order", () => {
    const err = (h: number, m: "euler" | "rk4") => Math.abs(solve1(f, 0, 1, 1, h, m).at(-1)![1] - Math.E);
    const rE = err(0.1, "euler") / err(0.05, "euler");
    const rR = err(0.1, "rk4") / err(0.05, "rk4");
    expect(rE).toBeGreaterThan(1.8);
    expect(rE).toBeLessThan(2.2);
    expect(rR).toBeGreaterThan(14);
    expect(rR).toBeLessThan(18);
  });
  it("Euler h = 0.25 on y' = y gives 1.25^4", () => {
    expect(solve1(f, 0, 1, 1, 0.25, "euler").at(-1)![1]).toBeCloseTo(2.44140625, 10);
  });
  it("system solver keeps spring energy with RK4", () => {
    const s = solveN(springRHS(2, 0), 0, [1, 0], 0.01, 1000);
    const [x, v] = s.at(-1)!;
    expect(springEnergy(2, x, v)).toBeCloseTo(springEnergy(2, 1, 0), 5);
    expect(x).toBeCloseTo(Math.cos(20), 4);
  });
  it("Euler spirals outward on an undamped spring", () => {
    const s = solveN(springRHS(1, 0), 0, [1, 0], 0.1, 100, "euler");
    const [x, v] = s.at(-1)!;
    expect(springEnergy(1, x, v)).toBeCloseTo(0.5 * 1.01 ** 100, 6);
  });
});

describe("growth", () => {
  it("logistic solution matches RK4 and approaches K", () => {
    const r = 0.8;
    const K = 100;
    const num = solve1((_t, P) => r * P * (1 - P / K), 0, 5, 10, 0.01).at(-1)![1];
    expect(num).toBeCloseTo(logistic(5, r, K, 10), 6);
    expect(logistic(5, r, K, 100)).toBeCloseTo(K, 6);
    expect(logistic(5, r, K, 0)).toBeCloseTo(5, 10);
  });
  it("harvesting equilibria and maximum sustainable yield", () => {
    expect(harvestEquilibria(1, 100, 0)).toEqual([0, 100]);
    const [a, b] = harvestEquilibria(1, 100, 16);
    expect(a).toBeCloseTo(20, 10);
    expect(b).toBeCloseTo(80, 10);
    expect(harvestEquilibria(1, 100, 25)).toEqual([50]);
    expect(harvestEquilibria(1, 100, 26)).toEqual([]);
  });
});

describe("oscillators", () => {
  it("resonance peak near ω0 for light damping", () => {
    expect(responseAmplitude(2, 0.05, 1, 2)).toBeCloseTo(1 / (2 * 0.05 * 4), 10);
    expect(responseAmplitude(2, 0.05, 1, 2)).toBeGreaterThan(responseAmplitude(2, 0.05, 1, 1));
    expect(responseAmplitude(2, 0, 1, 0)).toBeCloseTo(0.25, 10);
  });
  it("damping regimes", () => {
    expect(dampingRegime(0)).toBe("undamped");
    expect(dampingRegime(0.3)).toBe("underdamped");
    expect(dampingRegime(1)).toBe("critically damped");
    expect(dampingRegime(2)).toBe("overdamped");
  });
  it("small-angle pendulum ≈ spring", () => {
    const a = solveN(pendulumRHS(1, 0), 0, [0.05, 0], 0.01, 300).at(-1)!;
    expect(a[0]).toBeCloseTo(0.05 * Math.cos(3), 4);
  });
});

describe("stability", () => {
  it("eigenvalues", () => {
    const e = eig2(0, 1, -1, 0);
    expect(e.re).toEqual([0, 0]);
    expect(e.im[1]).toBeCloseTo(1, 12);
    const s = eig2(1, 0, 0, -2);
    expect(s.re).toEqual([-2, 1]);
  });
  it("classify by trace and determinant", () => {
    expect(classify(-3, 2)).toBe("stable node");
    expect(classify(3, 2)).toBe("unstable node");
    expect(classify(0, -1)).toBe("saddle");
    expect(classify(-1, 5)).toBe("stable spiral");
    expect(classify(1, 5)).toBe("unstable spiral");
    expect(classify(0, 1)).toBe("centre");
    expect(classify(1, 0)).toBe("degenerate");
  });
  it("numerical Jacobian of a nonlinear field", () => {
    const J = jacobian2((x, y) => [x * x - y, Math.sin(x) + 3 * y], 1, 2);
    expect(J[0]).toBeCloseTo(2, 6);
    expect(J[1]).toBeCloseTo(-1, 6);
    expect(J[2]).toBeCloseTo(Math.cos(1), 6);
    expect(J[3]).toBeCloseTo(3, 6);
  });
});

describe("Lotka–Volterra", () => {
  it("equilibrium and conserved quantity", () => {
    const [al, be, ga, de] = [1, 0.5, 0.75, 0.25];
    expect(lvEquilibrium(al, be, ga, de)).toEqual([3, 2]);
    const F = lotkaVolterra(al, be, ga, de);
    expect(F(0, [3, 2])).toEqual([0, 0]);
    const s = solveN(F, 0, [5, 1], 0.005, 4000);
    const V0 = lvInvariant(al, be, ga, de, 5, 1);
    for (const st of s.filter((_, i) => i % 500 === 0)) expect(lvInvariant(al, be, ga, de, st[0], st[1])).toBeCloseTo(V0, 6);
  });
});

describe("SIR", () => {
  it("herd immunity threshold", () => {
    expect(herdThreshold(3)).toBeCloseTo(2 / 3, 12);
    expect(herdThreshold(0.8)).toBe(0);
  });
  it("final size for R0 = 2 is ≈ 0.797", () => {
    expect(finalSize(2)).toBeCloseTo(0.7968, 4);
    expect(finalSize(0.9)).toBe(0);
  });
  it("simulation conserves S + I + R and matches the final size", () => {
    const rows = simulateSIR(2, 0.1, 0, 1e-4, 600, 0.1);
    for (const [, S, I, R] of rows) expect(S + I + R).toBeCloseTo(1, 9);
    expect(rows.at(-1)![3]).toBeCloseTo(finalSize(2), 2);
  });
  it("vaccinating above the threshold stops the outbreak", () => {
    const rows = simulateSIR(3, 0.1, 0.7, 1e-3, 300);
    const peak = Math.max(...rows.map((r) => r[2]));
    expect(peak).toBeLessThanOrEqual(1e-3 + 1e-12);
  });
});

describe("root finding", () => {
  const f = (x: number) => x * x - 2;
  it("Newton for √2 from 1 doubles digits", () => {
    const s = newton(f, 1, 5, (x) => 2 * x);
    expect(s[0].next).toBe(1.5);
    expect(s[1].next).toBeCloseTo(17 / 12, 14);
    expect(s[2].next).toBeCloseTo(577 / 408, 14);
    expect(s.at(-1)!.next).toBeCloseTo(Math.SQRT2, 14);
  });
  it("Newton stops on a flat tangent", () => {
    expect(newton(f, 0, 5, (x) => 2 * x)).toEqual([]);
  });
  it("bisection halves the bracket", () => {
    const s = bisection(f, 1, 2, 30);
    expect(s[0].m).toBe(1.5);
    expect(s[1].m).toBe(1.25);
    expect(s.at(-1)!.m).toBeCloseTo(Math.SQRT2, 8);
    expect(bisection(f, 2, 3)).toEqual([]);
  });
});

describe("gradient descent", () => {
  it("converges on a bowl and diverges when lr is too big", () => {
    const g = (x: number, y: number): [number, number] => [2 * x, 4 * y];
    const ok = gradientDescent(g, [2, 1], 0.1, 100).at(-1)!;
    expect(Math.hypot(ok[0], ok[1])).toBeLessThan(1e-6);
    const bad = gradientDescent(g, [2, 1], 0.6, 20).at(-1)!;
    expect(Math.abs(bad[1])).toBeGreaterThan(100);
    expect(gradientDescent(g, [2, 1], 0.25, 1)[1]).toEqual([1, 0]);
  });
});

describe("linear programming", () => {
  // classic: max 3x + 5y s.t. x ≤ 4, 2y ≤ 12, 3x + 2y ≤ 18, x, y ≥ 0  → (2, 6), 36
  const cs = [
    { a: 1, b: 0, c: 4 },
    { a: 0, b: 2, c: 12 },
    { a: 3, b: 2, c: 18 },
    { a: -1, b: 0, c: 0 },
    { a: 0, b: -1, c: 0 },
  ];
  it("enumerates the five vertices", () => {
    const v = lpVertices(cs);
    expect(v).toHaveLength(5);
    for (const p of [[0, 0], [4, 0], [4, 3], [2, 6], [0, 6]]) expect(v.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-9)).toBe(true);
  });
  it("finds the optimum at a vertex", () => {
    const r = lpSolve(cs, 3, 5);
    expect(r.value).toBeCloseTo(36, 10);
    expect(r.best![0]).toBeCloseTo(2, 10);
    expect(r.best![1]).toBeCloseTo(6, 10);
  });
  it("detects empty and unbounded regions", () => {
    expect(lpSolve([{ a: 1, b: 0, c: -1 }, { a: -1, b: 0, c: 0 }, { a: 0, b: -1, c: 0 }], 1, 1).vertices).toEqual([]);
    const open = lpSolve([{ a: -1, b: 0, c: 0 }, { a: 0, b: -1, c: 0 }, { a: -1, b: -1, c: -2 }], 1, 1);
    expect(open.bounded).toBe(false);
  });
});
