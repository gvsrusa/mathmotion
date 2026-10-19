import { describe, expect, it } from "vitest";
import {
  I3, Lx, Ly, Lz, axisAngle, beltFrame, bracket, characterOf, characterTable, compose, decompose, det3, expm3,
  groupElements, hat, maxDiff3, mul2, mul3, permMatrix, qmul, quatAxisAngle, quatToMat, stdMatrix, toAxisAngle,
  transpose3, type GroupName,
} from "@/lib/math/lie";

const X: [number, number, number] = [1, 0, 0], Y: [number, number, number] = [0, 1, 0], Z: [number, number, number] = [0, 0, 1];

describe("SO(3)", () => {
  it("rotations are orthogonal with det 1", () => {
    const R = axisAngle([1, 2, 2], 1.1);
    expect(maxDiff3(mul3(R, transpose3(R)), I3)).toBeLessThan(1e-12);
    expect(det3(R)).toBeCloseTo(1, 12);
  });
  it("composition of rotations does not commute", () => {
    const A = axisAngle(X, Math.PI / 2), B = axisAngle(Y, Math.PI / 2);
    expect(maxDiff3(mul3(A, B), mul3(B, A))).toBeGreaterThan(0.5);
    // same axis commutes and angles add
    expect(maxDiff3(mul3(axisAngle(Z, 0.3), axisAngle(Z, 0.5)), axisAngle(Z, 0.8))).toBeLessThan(1e-12);
    // Rx(90°)·Ry(90°) is a 120° rotation about (1, 1, 1)/√3
    const aa = toAxisAngle(mul3(A, B));
    expect(aa.angle).toBeCloseTo((2 * Math.PI) / 3, 10);
    aa.axis.forEach((c) => expect(c).toBeCloseTo(1 / Math.sqrt(3), 10));
    // "x first, then y" = Ry·Rx (the lie-groups exercise): 120° about (1, 1, −1)/√3
    const ba = toAxisAngle(mul3(B, A));
    expect(ba.angle).toBeCloseTo((2 * Math.PI) / 3, 10);
    ba.axis.forEach((c, i) => expect(c).toBeCloseTo((i === 2 ? -1 : 1) / Math.sqrt(3), 10));
  });
  it("exp(θ[n]ₓ) = Rodrigues rotation; [Lx, Ly] = Lz", () => {
    const n: [number, number, number] = [0.6, 0, 0.8];
    expect(maxDiff3(expm3(hat([0.6 * 2, 0, 0.8 * 2])), axisAngle(n, 2))).toBeLessThan(1e-10);
    expect(maxDiff3(bracket(Lx, Ly), Lz)).toBe(0);
    expect(maxDiff3(bracket(Ly, Lz), Lx)).toBe(0);
  });
  it("toAxisAngle inverts axisAngle, including θ = π", () => {
    const r = toAxisAngle(axisAngle([0, 0.6, 0.8], 1.2));
    expect(r.angle).toBeCloseTo(1.2, 10);
    expect(r.axis[2]).toBeCloseTo(0.8, 10);
    const p = toAxisAngle(axisAngle([0, 0.6, 0.8], Math.PI));
    expect(p.angle).toBeCloseTo(Math.PI, 10);
    expect(Math.abs(p.axis[1])).toBeCloseTo(0.6, 6);
  });
});

describe("SU(2) double cover", () => {
  it("q and −q give the same rotation; 2π gives q = −1, 4π gives q = 1", () => {
    const q = quatAxisAngle([1, 1, 0], 0.9);
    expect(maxDiff3(quatToMat(q), axisAngle([1, 1, 0], 0.9))).toBeLessThan(1e-12);
    expect(maxDiff3(quatToMat(q.map((x) => -x) as typeof q), quatToMat(q))).toBeLessThan(1e-12);
    expect(quatAxisAngle(Z, 2 * Math.PI)[0]).toBeCloseTo(-1, 12);
    expect(quatAxisAngle(Z, 4 * Math.PI)[0]).toBeCloseTo(1, 12);
  });
  it("quaternion product covers matrix product", () => {
    const a = quatAxisAngle(X, 0.7), b = quatAxisAngle([0, 1, 1], 1.9);
    expect(maxDiff3(quatToMat(qmul(a, b)), mul3(quatToMat(a), quatToMat(b)))).toBeLessThan(1e-12);
  });
  it("belt: ends fixed for every deformation of the 4π loop, and μ = 1 untwists completely", () => {
    for (const [lam, mu] of [[0, 0], [0.5, 0], [1, 0], [1, 0.5], [1, 1]]) {
      expect(maxDiff3(beltFrame(4 * Math.PI, 0, lam, mu), I3)).toBeLessThan(1e-9);
      expect(maxDiff3(beltFrame(4 * Math.PI, 1, lam, mu), I3)).toBeLessThan(1e-9);
    }
    for (const s of [0.1, 0.4, 0.7]) expect(maxDiff3(beltFrame(4 * Math.PI, s, 1, 1), I3)).toBeLessThan(1e-9);
    // continuity in λ at λ = 1, μ = 0
    expect(maxDiff3(beltFrame(4 * Math.PI, 0.8, 0.999999, 0), beltFrame(4 * Math.PI, 0.8, 1, 0))).toBeLessThan(1e-4);
  });
});

describe("finite groups as matrices", () => {
  const groups: GroupName[] = ["D3", "C4", "D4"];
  it("the standard 2D matrices form a homomorphism", () => {
    for (const g of groups)
      for (const x of groupElements(g))
        for (const y of groupElements(g)) {
          const P = mul2(stdMatrix(g, x), stdMatrix(g, y)), Q = stdMatrix(g, compose(g, x, y));
          P.forEach((r, i) => r.forEach((v, j) => expect(v).toBeCloseTo(Q[i][j], 12)));
        }
  });
  it("orders and character orthogonality", () => {
    expect(groupElements("D3")).toHaveLength(6);
    expect(groupElements("C4")).toHaveLength(4);
    expect(groupElements("D4")).toHaveLength(8);
    // Σ dim² = |G|
    for (const g of groups) expect(characterTable(g).irreps.reduce((s, r) => s + r.chi[0][0] ** 2, 0)).toBe(groupElements(g).length);
  });
  it("D3: standard rep is irreducible, permutation rep = trivial ⊕ standard", () => {
    const std = characterOf("D3", (e) => stdMatrix("D3", e));
    expect(std.map((x) => Math.round(x * 1e9) / 1e9 + 0)).toEqual([2, -1, -1, 0, 0, 0]);
    expect(decompose("D3", std)).toEqual([0, 0, 1]);
    const perm = characterOf("D3", (e) => permMatrix("D3", e));
    expect(perm).toEqual([3, 0, 0, 1, 1, 1]);
    expect(decompose("D3", perm)).toEqual([1, 0, 1]);
  });
  it("C4: the real rotation rep splits over ℂ into χ₁ ⊕ χ₃; D4 square vertices = trivial ⊕ B ⊕ standard", () => {
    expect(decompose("C4", characterOf("C4", (e) => stdMatrix("C4", e)))).toEqual([0, 1, 0, 1]);
    const d = decompose("D4", characterOf("D4", (e) => permMatrix("D4", e)));
    expect(d.reduce((s, x) => s + x, 0)).toBe(3);
    expect(d[0]).toBe(1);
    expect(d[4]).toBe(1);
  });
});
