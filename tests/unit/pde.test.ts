import { describe, expect, it } from "vitest";
import {
  dAlembert,
  frameGrid,
  heatRun2D,
  heatStep1D,
  heatStep2D,
  laplacianResidual,
  modeEnergy,
  modeSum,
  oddExtension,
  pluckShape,
  relaxSweep,
  sineCoefficients,
  stringModes,
  total,
} from "@/lib/math/pde";

describe("heat equation (explicit finite differences)", () => {
  it("insulated rod conserves total heat", () => {
    let u = Float64Array.from({ length: 50 }, (_, i) => (i > 10 && i < 20 ? 10 : 0));
    const S = total(u);
    for (let s = 0; s < 3000; s++) u = heatStep1D(u, 0.45, "insulated");
    expect(total(u)).toBeCloseTo(S, 9);
    // and it flattens out towards the average
    expect(Math.max(...u) - Math.min(...u)).toBeLessThan(1);
  });
  it("insulated / periodic plate conserves total heat", () => {
    const w = 20;
    const h = 15;
    const u0 = new Float64Array(w * h);
    u0[7 * w + 9] = 100;
    u0[2 * w + 3] = -40;
    for (const bc of ["insulated", "periodic"] as const) expect(total(heatRun2D(u0, w, h, 0.24, 300, bc))).toBeCloseTo(60, 8);
  });
  it("Dirichlet ends drain heat; one step matches the stencil", () => {
    const u = Float64Array.from([0, 0, 1, 0, 0]);
    const v = heatStep1D(u, 0.25, "dirichlet");
    expect(Array.from(v)).toEqual([0, 0.25, 0.5, 0.25, 0]);
    let w = u;
    for (let s = 0; s < 400; s++) w = heatStep1D(w, 0.5, "dirichlet");
    expect(total(w)).toBeLessThan(1e-3);
  });
  it("a sine mode decays like e^{-π²t} (κ = 1, L = 1)", () => {
    const n = 101;
    const dx = 1 / (n - 1);
    const r = 0.25;
    const dt = r * dx * dx;
    let u = Float64Array.from({ length: n }, (_, i) => Math.sin(Math.PI * i * dx));
    const steps = Math.round(0.05 / dt);
    for (let s = 0; s < steps; s++) u = heatStep1D(u, r, "dirichlet");
    expect(u[50]).toBeCloseTo(Math.exp(-Math.PI * Math.PI * steps * dt), 3);
  });
  it("fixed cells hold their value", () => {
    const u = new Float64Array(9);
    const f = new Uint8Array(9);
    u[4] = 5;
    f[4] = 1;
    const v = heatStep2D(u, 3, 3, 0.2, "insulated", 0, f);
    expect(v[4]).toBe(5);
    expect(v[1]).toBeCloseTo(1, 12);
  });
});

describe("vibrating string", () => {
  it("sine coefficients of sin(2πx) are b₂ = 1", () => {
    const M = 401;
    const s = Float64Array.from({ length: M }, (_, j) => Math.sin((2 * Math.PI * j) / (M - 1)));
    const b = sineCoefficients(s, 4);
    expect(b[2]).toBeCloseTo(1, 6);
    expect(b[1]).toBeCloseTo(0, 6);
  });
  it("pluck in the middle: bₙ = 8a sin(nπ/2)/(n²π²)", () => {
    const b = sineCoefficients(pluckShape(0.5, 1, 801), 5);
    for (let n = 1; n <= 5; n++) expect(b[n]).toBeCloseTo((8 * Math.sin((n * Math.PI) / 2)) / (n * n * Math.PI * Math.PI), 4);
  });
  it("mode sum and d'Alembert agree", () => {
    const f = pluckShape(0.3, 0.5, 801);
    const b = sineCoefficients(f, 120);
    for (const [x, t] of [[0.2, 0.13], [0.7, 0.55], [0.45, 1.3]]) {
      const [r, l] = dAlembert(f, x, t);
      expect(stringModes(b, x, t)).toBeCloseTo(r + l, 2);
    }
  });
  it("odd extension is odd and 2L-periodic; energy fractions sum to 1", () => {
    const f = pluckShape(0.4, 1, 101);
    expect(oddExtension(f, -0.2)).toBeCloseTo(-oddExtension(f, 0.2), 12);
    expect(oddExtension(f, 2.3)).toBeCloseTo(oddExtension(f, 0.3), 12);
    const e = modeEnergy(sineCoefficients(f, 10));
    expect(e.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 12);
  });
});

describe("Laplace relaxation", () => {
  it("converges to the harmonic surface u = x (linear edges)", () => {
    const n = 17;
    const { u, fixed } = frameGrid(n, (side, s) => (side === 0 || side === 2 ? s : side === 1 ? 1 : 0));
    let d = 1;
    for (let k = 0; k < 2000 && d > 1e-12; k++) d = relaxSweep(u, n, n, fixed, 1.8);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) expect(u[y * n + x]).toBeCloseTo(x / (n - 1), 8);
    expect(laplacianResidual(u, n, n, fixed)).toBeLessThan(1e-9);
  });
  it("maximum principle: interior stays between edge extremes", () => {
    const n = 21;
    const { u, fixed } = frameGrid(n, (side, s) => (side === 2 ? Math.sin(Math.PI * s) : 0));
    for (let k = 0; k < 600; k++) relaxSweep(u, n, n, fixed, 1.7);
    const inner = Array.from(u).filter((_, i) => !fixed[i]);
    expect(Math.max(...inner)).toBeLessThan(1);
    expect(Math.min(...inner)).toBeGreaterThan(0);
    // centre value of the exact solution sin(πx) sinh(πy)/sinh(π) at (½, ½)
    expect(u[10 * n + 10]).toBeCloseTo(Math.sinh(Math.PI / 2) / Math.sinh(Math.PI), 2);
  });
});

describe("separation of variables", () => {
  it("mode sums match their formulas", () => {
    expect(modeSum("heat", [1, 0.5], 1, 0.2)).toBeCloseTo(Math.sin(1) * Math.exp(-0.2) + 0.5 * Math.sin(2) * Math.exp(-0.8), 12);
    expect(modeSum("wave", [0, 1], 0.7, Math.PI)).toBeCloseTo(Math.sin(1.4), 12);
  });
});
