import { describe, expect, it } from "vitest";
import {
  BELL, CHSH_OPT, GATES, GATE_ROTATION, apply, blochFromRho, blochVector, chsh, classicalE, cx, dagger, density,
  entropyBits, identity, isUnitary, kronVec, matMul, maxDiff, partialTraceA, partialTraceB, probAlong, probabilities,
  purity, quantumE, rhoEigen, rhoFromBloch, rotateVec, rotation, sampleShots, shotCorrelation, stateFromAngles,
  type GateName, type Mat, type V3,
} from "@/lib/math/qubit";

const close3 = (a: V3, b: V3, d = 12) => a.forEach((x, i) => expect(x).toBeCloseTo(b[i], d));
const zero = [cx(1), cx(0)];
const half = [[cx(0.5), cx(0)], [cx(0), cx(0.5)]] as Mat;

describe("gates", () => {
  it("all gates are unitary", () => {
    for (const g of Object.values(GATES)) expect(isUnitary(g)).toBe(true);
    expect(isUnitary(rotation([0.6, 0, 0.8], 1.3))).toBe(true);
  });
  it("H·H = I, X² = Y² = Z² = I, S² = Z, T² = S", () => {
    expect(maxDiff(matMul(GATES.H, GATES.H), identity(2))).toBeLessThan(1e-12);
    for (const g of [GATES.X, GATES.Y, GATES.Z]) expect(maxDiff(matMul(g, g), identity(2))).toBeLessThan(1e-12);
    expect(maxDiff(matMul(GATES.S, GATES.S), GATES.Z)).toBeLessThan(1e-12);
    expect(maxDiff(matMul(GATES.T, GATES.T), GATES.S)).toBeLessThan(1e-12);
  });
  it("Pauli matrices anticommute: XY = iZ", () => {
    const iZ = GATES.Z.map((r) => r.map(([a, b]) => cx(-b, a)));
    expect(maxDiff(matMul(GATES.X, GATES.Y), iZ)).toBeLessThan(1e-12);
  });
  it("each gate acts on the Bloch vector as its listed rotation", () => {
    const psi = stateFromAngles(1.1, 0.7);
    const r = blochVector(psi);
    for (const g of Object.keys(GATE_ROTATION) as GateName[]) {
      const { axis, angle } = GATE_ROTATION[g];
      close3(blochVector(apply(GATES[g], psi)), rotateVec(r, axis, angle));
      close3(blochVector(apply(rotation(axis, angle), psi)), rotateVec(r, axis, angle));
    }
  });
});

describe("Bloch sphere", () => {
  it("|0⟩ is the north pole, |+⟩ = H|0⟩ is (1,0,0), S|+⟩ is (0,1,0)", () => {
    close3(blochVector(zero), [0, 0, 1]);
    const plus = apply(GATES.H, zero);
    close3(blochVector(plus), [1, 0, 0]);
    close3(blochVector(apply(GATES.S, plus)), [0, 1, 0]);
  });
  it("angles map to the expected point and probabilities", () => {
    const psi = stateFromAngles(Math.PI / 3, 0);
    close3(blochVector(psi), [Math.sin(Math.PI / 3), 0, 0.5]);
    expect(probabilities(psi)[0]).toBeCloseTo(0.75, 12);
    expect(probAlong(blochVector(psi), [0, 0, 1])).toBeCloseTo(0.75, 12);
  });
});

describe("density matrices", () => {
  it("purity is 1 for pure states and 1/2 for the maximally mixed state", () => {
    expect(purity(density(stateFromAngles(0.9, 2.1)))).toBeCloseTo(1, 12);
    expect(purity(half)).toBeCloseTo(0.5, 12);
    expect(purity(rhoFromBloch([0, 0, 0]))).toBeCloseTo(0.5, 12);
    // purity = (1 + |r|²)/2
    expect(purity(rhoFromBloch([0.3, 0.4, 0]))).toBeCloseTo((1 + 0.25) / 2, 12);
  });
  it("Bloch ↔ ρ round trip and |ψ⟩⟨ψ| = (I + r·σ)/2", () => {
    const psi = stateFromAngles(2.0, -0.4);
    const r = blochVector(psi);
    expect(maxDiff(density(psi), rhoFromBloch(r))).toBeLessThan(1e-12);
    close3(blochFromRho(rhoFromBloch([0.1, -0.2, 0.3])), [0.1, -0.2, 0.3]);
  });
  it("eigenvalues and entropy", () => {
    expect(rhoEigen([0, 0, 0])).toEqual([0.5, 0.5]);
    expect(entropyBits(rhoEigen([0, 0, 0]))).toBeCloseTo(1, 12);
    expect(entropyBits(rhoEigen([0, 0, 1]))).toBeCloseTo(0, 12);
  });
});

describe("entanglement", () => {
  it("Bell states are normalised and not product states", () => {
    for (const v of Object.values(BELL)) expect(v.reduce((s, a) => s + a[0] ** 2 + a[1] ** 2, 0)).toBeCloseTo(1, 12);
    // product state has ρ_A pure
    const prod = kronVec(stateFromAngles(1, 0), stateFromAngles(2, 1));
    expect(purity(partialTraceB(density(prod)))).toBeCloseTo(1, 12);
  });
  it("partial trace of a Bell state is I/2 (on either side)", () => {
    for (const v of Object.values(BELL)) {
      expect(maxDiff(partialTraceB(density(v)), half)).toBeLessThan(1e-12);
      expect(maxDiff(partialTraceA(density(v)), half)).toBeLessThan(1e-12);
    }
  });
  it("Bell state CHSH = 2√2 at optimal angles; classical model reaches only 2", () => {
    const { a, a2, b, b2 } = CHSH_OPT;
    expect(quantumE(0.3, 1.0)).toBeCloseTo(Math.cos(0.7), 12);
    expect(chsh(quantumE, a, a2, b, b2)).toBeCloseTo(2 * Math.SQRT2, 12);
    expect(chsh(classicalE, a, a2, b, b2)).toBeCloseTo(2, 12);
    // classical never exceeds 2 on a grid of settings
    let max = 0;
    for (let i = 0; i < 12; i++) for (let j = 0; j < 12; j++)
      max = Math.max(max, Math.abs(chsh(classicalE, 0, (i * Math.PI) / 6, (j * Math.PI) / 12, -(j * Math.PI) / 12)));
    expect(max).toBeLessThanOrEqual(2 + 1e-12);
  });
  it("sampled correlations approach the exact ones", () => {
    const q = shotCorrelation(sampleShots("quantum", 0, Math.PI / 4, 20000, 7));
    const c = shotCorrelation(sampleShots("classical", 0, Math.PI / 4, 20000, 7));
    expect(q).toBeCloseTo(Math.SQRT1_2, 1);
    expect(c).toBeCloseTo(0.5, 1);
  });
  it("dagger is an involution", () => {
    expect(maxDiff(dagger(dagger(GATES.T)), GATES.T)).toBe(0);
  });
});
