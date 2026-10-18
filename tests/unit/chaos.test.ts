import { describe, expect, it } from "vitest";
import {
  DOUBLINGS,
  FEIGENBAUM,
  LORENZ,
  bifurcation,
  cobweb,
  dist3,
  escapeCount,
  feigenbaumRatios,
  fractalRows,
  juliaCount,
  logistic,
  logisticOrbit,
  logisticPeriod,
  lorenzDeriv,
  lorenzEquilibria,
  lorenzTrajectory,
  lyapunov,
  mandelbrotCount,
  orbit,
  pixelToComplex,
  smoothEscape,
} from "@/lib/math/chaos";

describe("logistic map", () => {
  it("iterates x ↦ r x (1 − x)", () => {
    expect(logistic(2, 0.5)).toBe(0.5);
    expect(logisticOrbit(4, 0.25, 2)).toEqual([0.25, 0.75, 0.75]);
  });
  it("settles on the fixed point 1 − 1/r for 1 < r < 3", () => {
    const xs = logisticOrbit(2.5, 0.1, 500);
    expect(xs[500]).toBeCloseTo(1 - 1 / 2.5, 9);
    expect(logisticPeriod(2.8)).toBe(1);
  });
  it("period doubles: 2 at r = 3.2, 4 at r = 3.5, 8 at r = 3.55; chaos at r = 3.9", () => {
    expect(logisticPeriod(3.2)).toBe(2);
    expect(logisticPeriod(3.5)).toBe(4);
    expect(logisticPeriod(3.55)).toBe(8);
    expect(logisticPeriod(3.9)).toBe(0);
    // period-3 window
    expect(logisticPeriod(3.835)).toBe(3);
  });
  it("cobweb alternates parabola and diagonal", () => {
    const c = cobweb(3, 0.2, 2);
    expect(c[0]).toEqual([0.2, 0]);
    expect(c[1][1]).toBeCloseTo(0.48, 12);
    expect(c[2]).toEqual([c[1][1], c[1][1]]);
    expect(c).toHaveLength(5);
  });
  it("bifurcation columns hold 1 value below r = 3 and 2 values at r = 3.2", () => {
    const b = bifurcation(2.9, 3.2, 2, 2000, 10);
    const col0 = new Set(Array.from(b.slice(0, 10), (v) => v.toFixed(4)));
    const col1 = new Set(Array.from(b.slice(10, 20), (v) => v.toFixed(4)));
    expect(col0.size).toBe(1);
    expect(col1.size).toBe(2);
  });
  it("Lyapunov exponent: negative when periodic, positive in chaos, ln 2 at r = 4", () => {
    expect(lyapunov(3.2)).toBeLessThan(0);
    expect(lyapunov(3.9)).toBeGreaterThan(0);
    expect(lyapunov(4, 200000)).toBeCloseTo(Math.log(2), 1);
  });
  it("Feigenbaum ratios approach δ ≈ 4.669", () => {
    expect(DOUBLINGS[1]).toBeCloseTo(3.449490, 6);
    const r = feigenbaumRatios();
    expect(r[0]).toBeCloseTo(4.751, 2);
    expect(Math.abs(r[r.length - 1] - FEIGENBAUM)).toBeLessThan(0.01);
  });
});

describe("Lorenz system", () => {
  it("C± are equilibria for ρ > 1", () => {
    const eq = lorenzEquilibria(LORENZ);
    expect(eq).toHaveLength(2);
    for (const e of eq) for (const d of lorenzDeriv(e, LORENZ)) expect(Math.abs(d)).toBeLessThan(1e-12);
    expect(eq[0][2]).toBe(27);
    expect(lorenzEquilibria({ ...LORENZ, rho: 0.5 })).toHaveLength(0);
  });
  it("for ρ < 1 everything decays to the origin", () => {
    const t = lorenzTrajectory([1, 1, 1], 4000, 0.01, { ...LORENZ, rho: 0.5 });
    expect(Math.hypot(t[12000], t[12001], t[12002])).toBeLessThan(1e-3);
  });
  it("stays on a bounded attractor and amplifies a 1e-6 nudge", () => {
    const n = 3000;
    const a = lorenzTrajectory([1, 1, 1], n, 0.01, LORENZ);
    const b = lorenzTrajectory([1 + 1e-6, 1, 1], n, 0.01, LORENZ);
    let maxR = 0;
    for (let i = 0; i < a.length; i += 3) maxR = Math.max(maxR, Math.hypot(a[i], a[i + 1], a[i + 2] - 27));
    expect(maxR).toBeLessThan(50);
    expect(dist3(a, b, 3 * 100)).toBeLessThan(1e-4);
    expect(dist3(a, b, 3 * n)).toBeGreaterThan(1);
  });
});

describe("Mandelbrot & Julia escape counts", () => {
  it("c = 0, −1, −2, i never escape", () => {
    for (const [x, y] of [[0, 0], [-1, 0], [-2, 0], [0, 1]]) expect(mandelbrotCount(x, y, 200)).toBe(200);
  });
  it("c = 1 escapes at step 3 (0 → 1 → 2 → 5)", () => {
    expect(mandelbrotCount(1, 0, 100)).toBe(3);
    expect(mandelbrotCount(0.5, 0, 100)).toBe(5);
    expect(mandelbrotCount(2.5, 0, 100)).toBe(1);
  });
  it("the cusp at c = 1/4: 0.25 stays, 0.26 escapes", () => {
    expect(mandelbrotCount(0.25, 0, 2000)).toBe(2000);
    expect(mandelbrotCount(0.26, 0, 2000)).toBeLessThan(100);
  });
  it("Julia sets: c = 0 gives the unit disc", () => {
    expect(juliaCount(0.99, 0, 0, 0, 300)).toBe(300);
    expect(juliaCount(1.01, 0, 0, 0, 300)).toBeLessThan(300);
    expect(escapeCount(0, 0, 1, 0, 100)).toBe(3);
  });
  it("smooth escape is −1 inside and grows near the boundary", () => {
    expect(smoothEscape(0, 0, -1, 0, 200)).toBe(-1);
    expect(smoothEscape(0, 0, 0.3, 0, 500)).toBeGreaterThan(smoothEscape(0, 0, 1, 0, 500));
  });
  it("orbit of c = i is pre-periodic: 0, i, −1+i, −i, −1+i", () => {
    const o = orbit([0, 0], [0, 1], 4);
    expect(o.map(([x, y]) => [Math.round(x), Math.round(y)])).toEqual([[0, 0], [0, 1], [-1, 1], [0, -1], [-1, 1]]);
  });
  it("fractalRows maps pixels to the plane and fills blocks", () => {
    const s = { kind: "mandelbrot" as const, cx: -0.5, cy: 0, scale: 0.01, w: 8, h: 4, maxIter: 50, c: [0, 0] as [number, number] };
    expect(pixelToComplex(s, 4, 2)).toEqual([-0.5, 0]);
    const rows = fractalRows(s, 0, 4, 2);
    expect(rows).toHaveLength(32);
    expect(rows[0]).toBe(rows[1]);
    expect(rows[0]).toBe(rows[8]);
    expect(rows[2 * 8 + 4]).toBe(-1);
  });
});
