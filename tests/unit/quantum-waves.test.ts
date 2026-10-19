import { describe, expect, it } from "vitest";
import {
  barrierPotential,
  barrierTransmission,
  boxCoefficients,
  boxEnergy,
  boxEvolve,
  boxWaves,
  energyExpectation,
  expectation,
  gaussianPacket,
  globalPhase,
  hermitian2Eig,
  inner,
  ket2,
  makeBoxBasis,
  makeGrid,
  momentumDensity,
  makeStepper,
  momentumStats,
  normSq,
  normalizeKet,
  packetTransmission,
  planeWaves,
  positionStats,
  probabilityBeyond,
  projectionProbs,
  rotatedBasis,
  sampleOutcome,
  splitStep,
  boxMode,
} from "@/lib/math/quantum-waves";
import { c } from "@/lib/math/complex";

describe("kets and inner products", () => {
  it("⟨a|b⟩ is conjugate-symmetric and ⟨a|a⟩ = ‖a‖²", () => {
    const a = [c(1, 2), c(-0.5, 0.3)];
    const b = [c(0.2, -1), c(2, 1)];
    const ab = inner(a, b);
    const ba = inner(b, a);
    expect(ab.re).toBeCloseTo(ba.re, 12);
    expect(ab.im).toBeCloseTo(-ba.im, 12);
    expect(inner(a, a).re).toBeCloseTo(1 + 4 + 0.25 + 0.09, 12);
    expect(inner(a, a).im).toBeCloseTo(0, 12);
  });
  it("a global phase leaves every |⟨φ|ψ⟩|² unchanged", () => {
    const psi = normalizeKet(ket2(0.6, 0.3, 0.8, 1.9));
    const phi = normalizeKet(ket2(1, 0, 1, 0.5));
    const z1 = inner(phi, psi);
    const z2 = inner(phi, globalPhase(psi, 2.2));
    expect(Math.hypot(z1.re, z1.im)).toBeCloseTo(Math.hypot(z2.re, z2.im), 12);
  });
});

describe("measurement as projection", () => {
  it("projection probabilities sum to 1 in any orthonormal basis", () => {
    const psi = ket2(0.3, 0.1, -1.2, 2.0);
    for (const alpha of [0, 0.4, 1.1, 2.9]) {
      const p = projectionProbs(psi, rotatedBasis(alpha));
      expect(p[0] + p[1]).toBeCloseTo(1, 12);
    }
    // a complex (Hermitian-eigen) basis too
    const { vectors } = hermitian2Eig(0.5, c(0.3, -0.7), -1.2);
    const p = projectionProbs(psi, vectors);
    expect(p[0] + p[1]).toBeCloseTo(1, 12);
  });
  it("real state at angle θ in basis α gives cos²(θ − α)", () => {
    const th = 0.9;
    const p = projectionProbs([c(Math.cos(th)), c(Math.sin(th))], rotatedBasis(0.3));
    expect(p[0]).toBeCloseTo(Math.cos(0.6) ** 2, 12);
  });
  it("Hermitian eigenvectors are orthonormal and Av = λv", () => {
    const a = 0.5;
    const b = c(0.3, -0.7);
    const d = -1.2;
    const { values, vectors } = hermitian2Eig(a, b, d);
    const [v1, v2] = vectors;
    const o = inner(v1, v2);
    expect(Math.hypot(o.re, o.im)).toBeCloseTo(0, 12);
    for (let i = 0; i < 2; i++) {
      const v = vectors[i];
      // (A v)_0 = a v0 + b v1 ; (A v)_1 = b̄ v0 + d v1
      const av0 = c(a * v[0].re + b.re * v[1].re - b.im * v[1].im, a * v[0].im + b.re * v[1].im + b.im * v[1].re);
      const av1 = c(b.re * v[0].re + b.im * v[0].im + d * v[1].re, b.re * v[0].im - b.im * v[0].re + d * v[1].im);
      expect(av0.re).toBeCloseTo(values[i] * v[0].re, 10);
      expect(av0.im).toBeCloseTo(values[i] * v[0].im, 10);
      expect(av1.re).toBeCloseTo(values[i] * v[1].re, 10);
      expect(av1.im).toBeCloseTo(values[i] * v[1].im, 10);
    }
    expect(values[0] + values[1]).toBeCloseTo(a + d, 12);
  });
  it("⟨A⟩ and sampling follow the Born probabilities", () => {
    expect(expectation([0.25, 0.75], [1, -1])).toBeCloseTo(-0.5, 12);
    expect(sampleOutcome([0.25, 0.75], 0.1)).toBe(0);
    expect(sampleOutcome([0.25, 0.75], 0.3)).toBe(1);
  });
});

describe("superposed waves", () => {
  it("equal plane waves e^{±ikx} make a standing wave with nodes", () => {
    const w = [
      { k: 2, amp: 0.5, phase: 0 },
      { k: -2, amp: 0.5, phase: 0 },
    ];
    const z = planeWaves(w, Math.PI / 4, 0); // cos(2x) = 0 there
    expect(Math.hypot(z.re, z.im)).toBeCloseTo(0, 12);
  });
  it("a box eigenstate's density does not change in time, a 1+2 mix does", () => {
    const L = 1;
    const one = [{ k: 1, amp: 1, phase: 0 }];
    const mix = [
      { k: 1, amp: Math.SQRT1_2, phase: 0 },
      { k: 2, amp: Math.SQRT1_2, phase: 0 },
    ];
    const d = (ts: typeof one, t: number) => {
      const z = boxWaves(ts, 0.3, t, L);
      return z.re ** 2 + z.im ** 2;
    };
    expect(d(one, 0)).toBeCloseTo(d(one, 0.37), 12);
    expect(Math.abs(d(mix, 0) - d(mix, 0.1))).toBeGreaterThan(0.1);
  });
});

describe("Schrödinger evolution (split-step Fourier)", () => {
  const g = makeGrid(1024, 200);

  it("Gaussian packet has Δx·Δp = ħ/2 at t = 0", () => {
    for (const sigma of [0.8, 2, 4]) {
      const psi = gaussianPacket(g.x, -10, sigma, 1.5, g.dx);
      const px = positionStats(psi, g.x, g.dx);
      const pp = momentumStats(psi, g.k);
      expect(px.sd).toBeCloseTo(sigma, 6);
      expect(pp.sd).toBeCloseTo(1 / (2 * sigma), 6);
      expect(pp.mean).toBeCloseTo(1.5, 6);
      expect(px.sd * pp.sd).toBeCloseTo(0.5, 6);
    }
  });

  it("norm is conserved by the evolution (free and barrier)", () => {
    const psi0 = gaussianPacket(g.x, -20, 2, 2, g.dx);
    for (const V of [new Float64Array(g.N), barrierPotential(g.x, 3, 1)]) {
      const psi = splitStep(psi0, makeStepper(V, g.k, 0.02), 500);
      expect(normSq(psi, g.dx)).toBeCloseTo(1, 10);
    }
  });

  it("free packet spreads as σ(t) = σ√(1 + (t/2σ²)²) while Δp stays put", () => {
    const sigma = 1;
    const psi0 = gaussianPacket(g.x, 0, sigma, 0, g.dx);
    const t = 4;
    const psi = splitStep(psi0, makeStepper(new Float64Array(g.N), g.k, 0.01), 400);
    expect(positionStats(psi, g.x, g.dx).sd).toBeCloseTo(sigma * Math.sqrt(1 + (t / (2 * sigma * sigma)) ** 2), 4);
    expect(momentumStats(psi, g.k).sd).toBeCloseTo(0.5, 6);
  });

  it("tunnelling transmission matches the rectangular-barrier formula", () => {
    const G = makeGrid(4096, 400);
    const V0 = 1.2;
    const a = 1;
    const psi0 = gaussianPacket(G.x, -60, 8, 1.5, G.dx);
    const psi = splitStep(psi0, makeStepper(barrierPotential(G.x, V0, a), G.k, 0.05), 1600); // t = 80
    const T = probabilityBeyond(psi, G.x, a, G.dx);
    expect(Math.abs(T - packetTransmission(psi0, G.k, V0, a))).toBeLessThan(0.01);
    // the packet is narrow in k, so even the single-energy formula is close
    expect(Math.abs(T - barrierTransmission(1.125, V0, a))).toBeLessThan(0.02);
  });

  it("barrier formula: limits and continuity at E = V₀", () => {
    expect(barrierTransmission(1, 0, 1)).toBe(1);
    expect(barrierTransmission(0.5, 50, 2)).toBeLessThan(1e-10);
    const at = barrierTransmission(1, 1, 1);
    expect(barrierTransmission(1 - 1e-6, 1, 1)).toBeCloseTo(at, 5);
    expect(barrierTransmission(1 + 1e-6, 1, 1)).toBeCloseTo(at, 5);
    // resonance: q a = π gives T = 1
    const V0 = 1;
    const E = V0 + (Math.PI * Math.PI) / 2;
    expect(barrierTransmission(E, V0, 1)).toBeCloseTo(1, 12);
  });
});

describe("infinite square well", () => {
  const L = 10;
  it("eigenenergies grow like n² (checked spectrally on a grid)", () => {
    const g = makeGrid(4096, 40);
    const E: number[] = [];
    for (const n of [1, 2, 3, 4]) {
      const re = Float64Array.from(g.x, (x) => boxMode(n, x + L / 2, L));
      const psi = { re, im: new Float64Array(g.N) };
      E.push(energyExpectation(psi, new Float64Array(g.N), g.k, g.dx));
    }
    expect(E[0]).toBeCloseTo(boxEnergy(1, L), 3);
    for (let i = 1; i < 4; i++) expect(E[i] / E[0]).toBeCloseTo((i + 1) ** 2, 1);
  });
  it("mode expansion conserves norm and keeps eigenstates stationary", () => {
    const b = makeBoxBasis(L, 801, 120);
    const g = gaussianPacket(b.x, 3, 0.8, 2, b.dx);
    const coef = boxCoefficients(b, g);
    const s = coef.reduce((acc, z) => acc + z.re ** 2 + z.im ** 2, 0);
    expect(s).toBeCloseTo(1, 4);
    for (const t of [0, 1.3, 17]) expect(normSq(boxEvolve(b, coef, t), b.dx)).toBeCloseTo(s, 4);
    const eig = [c(0), c(0), c(1)];
    const d0 = boxEvolve(b, eig, 0);
    const d1 = boxEvolve(b, eig, 2.7);
    for (const j of [100, 333, 600]) expect(d1.re[j] ** 2 + d1.im[j] ** 2).toBeCloseTo(d0.re[j] ** 2 + d0.im[j] ** 2, 12);
  });
});

describe("WavePacket barrier defaults", () => {
  it("the default packet (k₀ = 1.5, σ = 4) sits below the default wall V₀ = 1.6, so what gets through tunnels", () => {
    const g = makeGrid(1024, 200);
    const p = momentumDensity(gaussianPacket(g.x, -25, 4, 1.5, g.dx));
    let over = 0;
    for (let j = 0; j < p.length; j++) if (0.5 * g.k[j] ** 2 > 1.6) over += p[j];
    expect(over).toBeLessThan(0.02);
  });
});
