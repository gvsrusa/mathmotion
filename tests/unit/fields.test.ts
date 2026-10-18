import { describe, expect, it } from "vitest";
import {
  ISING_KC, effectiveK, ellipticK, isingNNCorrelation, SYMMETRIES, angularMomentum, blockSpin, chainDisplacement, chainEnergy, chainFrequencies, chainMatrix, chainModeShape,
  classicalPath, decimate1D, drift, energy2, fibreDir, fixedPoint, fockEnergy, fockKet, gaugeTransform, isingSample, jacobiEigen,
  magnetization, migdalKadanoff, modeCoordinates, modeEnergies, momentumX, neighbourAgreement, pathAction, phasorSum, relaxPath,
  ribbonHolonomy, rgFlow, samplePaths, simulate, transportPhase, wigglePath, wilsonLoop, wrapAngle, type PotentialName,
} from "@/lib/math/fields";

describe("coupled-oscillator chain", () => {
  it("ω_n = 2√(k/m)|sin(nπ/2(N+1))| matches a numerical eigen-solve", () => {
    for (const [N, k, m] of [[3, 1, 1], [8, 2, 0.5], [12, 1, 3]] as const) {
      const w = chainFrequencies(N, k, m);
      const { values } = jacobiEigen(chainMatrix(N, k, m));
      values.forEach((lam, i) => expect(Math.sqrt(lam)).toBeCloseTo(w[i], 10));
    }
  });
  it("mode shapes are orthonormal eigenvectors", () => {
    const N = 7;
    const D = chainMatrix(N);
    const w = chainFrequencies(N);
    for (let a = 1; a <= N; a++) {
      const pa = chainModeShape(N, a);
      const Dp = D.map((r) => r.reduce((s, x, j) => s + x * pa[j], 0));
      Dp.forEach((v, j) => expect(v).toBeCloseTo(w[a - 1] ** 2 * pa[j], 12));
      for (let b = 1; b <= N; b++) {
        const dot = pa.reduce((s, x, j) => s + x * chainModeShape(N, b)[j], 0);
        expect(dot).toBeCloseTo(a === b ? 1 : 0, 12);
      }
    }
  });
  it("mode energies add up to the chain energy, and are constant in time", () => {
    const N = 6;
    const w = chainFrequencies(N);
    const u = [0, 0.8, 0, 0, -0.3, 0], v = [0.2, 0, 0, 0.1, 0, 0];
    const { q, p } = modeCoordinates(u, v);
    const E = modeEnergies(q, p, w);
    expect(E.reduce((a, b) => a + b, 0)).toBeCloseTo(chainEnergy(u, v), 12);
    // at t = 0 the evolution reproduces u
    chainDisplacement(q, p, w, 0).forEach((x, j) => expect(x).toBeCloseTo(u[j], 12));
    // a pure mode oscillates at exactly its own frequency
    const q1 = new Array(N).fill(0); q1[2] = 1;
    const T = (2 * Math.PI) / w[2];
    chainDisplacement(q1, new Array(N).fill(0), w, T).forEach((x, j) => expect(x).toBeCloseTo(chainModeShape(N, 3)[j], 10));
  });
  it("Fock energy Σħω(n+½) and ket label", () => {
    const w = chainFrequencies(3);
    expect(fockEnergy([0, 0, 0], w)).toBeCloseTo(0.5 * w.reduce((a, b) => a + b, 0), 12);
    expect(fockEnergy([2, 0, 1], w) - fockEnergy([0, 0, 0], w)).toBeCloseTo(2 * w[0] + w[2], 12);
    expect(fockKet([2, 0, 1])).toBe("|2,0,1⟩");
    // N = 3: ω₁ = 2 sin(π/8) ≈ 0.765, ω₂ = √2, ω₃ = 2 sin(3π/8) ≈ 1.848
    expect(w[1]).toBeCloseTo(Math.SQRT2, 12);
  });
});

describe("actions and the sum over paths", () => {
  it("the straight line minimises the free-particle action", () => {
    const base = classicalPath(0, 2, 1, 40);
    const S0 = pathAction(base, 1);
    expect(S0).toBeCloseTo(2, 10); // m(Δx)²/(2T) = 4/2
    for (const c of [[0.1], [-0.3], [0, 0.2], [0.05, -0.1, 0.2]]) expect(pathAction(wigglePath(base, c), 1)).toBeGreaterThan(S0);
    // S(α) = S_cl + α²π²/(4T)·(discretisation ≈ 1) for the sin(πt/T) bump
    const a = 0.3;
    expect(pathAction(wigglePath(base, [a]), 1) - S0).toBeCloseTo((a * a * Math.PI ** 2) / 4, 2);
  });
  it("relaxing any path with fixed ends converges to the classical path (free and in gravity)", () => {
    for (const g of [0, 9.8]) {
      const start = wigglePath(classicalPath(0, 1, 1, 30), [0.7, -0.4, 0.3]);
      const relaxed = relaxPath(start, 1, g, 6000);
      const cl = classicalPath(0, 1, 1, 30, g);
      relaxed.forEach((x, j) => expect(x).toBeCloseTo(cl[j], 6));
    }
  });
  it("phasors: a stationary family adds up, a fast-varying one cancels; small ħ concentrates on the classical path", () => {
    const { paths } = samplePaths({ xa: 0, xb: 1, T: 1, count: 201, spread: 1.5 });
    const S = paths.map((p) => pathAction(p, 1));
    const S0 = Math.min(...S);
    const big = phasorSum(S, 1e3, S0).partial.at(-1)!;
    expect(Math.hypot(big[0], big[1])).toBeGreaterThan(0.99);
    const tiny = phasorSum(S, 0.01, S0).partial.at(-1)!;
    expect(Math.hypot(tiny[0], tiny[1])).toBeLessThan(0.2);
    // the classical path (α = 0) has the least action in the family
    expect(S.indexOf(S0)).toBe(100);
  });
});

describe("block-spin renormalisation", () => {
  it("majority rule on a hand-made 6×6 lattice", () => {
    const L = 6;
    const s = new Int8Array(L * L).fill(-1);
    // top-left 3×3 block: 5 up, 4 down → up; top-right: 4 up → down; bottom-left: all up; bottom-right: 7 up → up
    [[0, 0], [0, 1], [1, 1], [2, 0], [2, 2]].forEach(([i, j]) => (s[i * L + j] = 1));
    [[0, 3], [1, 4], [2, 5], [0, 5]].forEach(([i, j]) => (s[i * L + j] = 1));
    for (let i = 3; i < 6; i++) for (let j = 0; j < 3; j++) s[i * L + j] = 1;
    for (let i = 3; i < 6; i++) for (let j = 3; j < 6; j++) s[i * L + j] = 1;
    s[3 * L + 3] = -1; s[5 * L + 5] = -1;
    expect(Array.from(blockSpin(s, L, 3))).toEqual([1, -1, 1, 1]);
  });
  it("coarse-graining an all-up lattice stays all up; size shrinks by b", () => {
    const s = new Int8Array(81).fill(1);
    const c = blockSpin(s, 9, 3);
    expect(c.length).toBe(9);
    expect(magnetization(c)).toBe(1);
    expect(neighbourAgreement(c, 3)).toBe(1);
  });
  it("hot lattices look more random after blocking, cold ones more ordered", () => {
    const L = 81;
    const hot = isingSample(L, 0.25, 3), cold = isingSample(L, 0.65, 3);
    const hot1 = blockSpin(hot, L), cold1 = blockSpin(cold, L);
    expect(neighbourAgreement(hot1, 27)).toBeLessThan(neighbourAgreement(hot, L));
    expect(neighbourAgreement(cold1, 27)).toBeGreaterThan(neighbourAgreement(cold, L) - 1e-9);
    expect(Math.abs(magnetization(cold))).toBeGreaterThan(0.8);
  });
  it("RG recursions: 1D flows to 0; Migdal–Kadanoff has an unstable fixed point near Onsager's K_c", () => {
    expect(rgFlow(1.5, 30, decimate1D).at(-1)!).toBeLessThan(0.01);
    const Ks = fixedPoint(migdalKadanoff);
    expect(migdalKadanoff(Ks)).toBeCloseTo(Ks, 10);
    expect(Ks).toBeCloseTo(0.3047, 3);
    expect(rgFlow(Ks - 0.01, 20).at(-1)!).toBeLessThan(0.01);
    expect(rgFlow(Ks + 0.01, 20).at(-1)!).toBe(5);
    expect(ISING_KC).toBeCloseTo(0.4407, 4);
  });
});

describe("exact Ising correlations (Onsager)", () => {
  it("K(0) = π/2, K(1/√2) ≈ 1.8541; ⟨ss⟩ = √2/2 at K_c, ≈ tanh K when hot, → 1 when cold", () => {
    expect(ellipticK(0)).toBeCloseTo(Math.PI / 2, 12);
    expect(ellipticK(Math.SQRT1_2)).toBeCloseTo(1.854075, 5);
    expect(isingNNCorrelation(ISING_KC)).toBeCloseTo(Math.SQRT1_2, 4);
    expect(isingNNCorrelation(0.05)).toBeCloseTo(Math.tanh(0.05), 3);
    expect(isingNNCorrelation(1.2)).toBeGreaterThan(0.999);
    for (const K of [0.1, 0.3, 0.44, 0.6]) expect(effectiveK(isingNNCorrelation(K))).toBeCloseTo(K, 6);
  });
  it("measured couplings of sampled lattices are near the true K", () => {
    for (const K of [0.25, 0.35]) {
      const s = isingSample(81, K, 5);
      expect(effectiveK(2 * neighbourAgreement(s, 81) - 1)).toBeCloseTo(K, 1);
    }
  });
});

describe("Noether: symmetry ⇒ conservation", () => {
  const s0 = { x: 1, y: 0.2, vx: 0.3, vy: 0.9 };
  const runs = Object.fromEntries((Object.keys(SYMMETRIES) as PotentialName[]).map((n) => {
    const r = simulate(n, s0, 20);
    return [n, {
      E: drift(r.states.map((s, i) => energy2(n, s, r.t[i]))),
      p: drift(r.states.map(momentumX)),
      L: drift(r.states.map(angularMomentum)),
    }];
  })) as Record<PotentialName, { E: number; p: number; L: number }>;
  it("each symmetry gives its conserved quantity", () => {
    for (const n of Object.keys(SYMMETRIES) as PotentialName[]) {
      const [time, shift, rot] = SYMMETRIES[n];
      if (time) expect(runs[n].E).toBeLessThan(1e-4);
      if (shift) expect(runs[n].p).toBeLessThan(1e-12);
      if (rot) expect(runs[n].L).toBeLessThan(1e-12);
    }
  });
  it("a broken symmetry means the quantity is not conserved", () => {
    for (const n of Object.keys(SYMMETRIES) as PotentialName[]) {
      const [time, shift, rot] = SYMMETRIES[n];
      if (!time) expect(runs[n].E).toBeGreaterThan(0.05);
      if (!shift) expect(runs[n].p).toBeGreaterThan(0.05);
      if (!rot) expect(runs[n].L).toBeGreaterThan(0.05);
    }
  });
});

describe("bundles over a circle", () => {
  it("fibre directions are unit vectors; Möbius holonomy −1, cylinder +1", () => {
    for (const h of [0, 1, 2, 3]) for (const t of [0, 1, 4]) expect(Math.hypot(...fibreDir(t, h))).toBeCloseTo(1, 12);
    expect(ribbonHolonomy(0)).toBe(1);
    expect(ribbonHolonomy(1)).toBe(-1);
    expect(ribbonHolonomy(2)).toBe(1);
    expect(ribbonHolonomy(3)).toBe(-1);
  });
  it("U(1) holonomy e^{i∮A} = e^{iΦ}, unchanged by a periodic gauge transformation", () => {
    const Phi = 2.3;
    const A = (th: number) => (Phi / (2 * Math.PI)) * (1 + 0.8 * Math.cos(th));
    const p = transportPhase(A);
    expect(p.at(-1)!).toBeCloseTo(Phi, 6);
    const W = wilsonLoop(A);
    const A2 = gaugeTransform(A, (th) => 1.7 * Math.sin(2 * th) + 0.4 * Math.cos(th));
    const W2 = wilsonLoop(A2);
    expect(W2[0]).toBeCloseTo(W[0], 6);
    expect(W2[1]).toBeCloseTo(W[1], 6);
    expect(wrapAngle(Phi + 4 * Math.PI)).toBeCloseTo(Phi, 12);
    expect(wrapAngle(-Math.PI)).toBe(Math.PI);
  });
});
