import { describe, expect, it } from "vitest";
import {
  burau, clockShift, cmatMul, commutator, components, cyEuler, frob, frobenius, genusPieces, glue, identity, jones, jonesAt,
  kauffmanBracket, kkTower, matMul, mirrorHodge, MOVES, nameOf, normalOrder, polyTex, qInt, QUINTIC, rot2, rotX, rotZ,
  stringLevel, stringSpectrum, tDual, thenMat, visibleModes, wordOnBead, writhe, kron, type MoveId,
} from "@/lib/math/strings";

describe("Kaluza–Klein tower", () => {
  it("masses are |n|/R, spacing 1/R", () => {
    const t = kkTower(0.5, 3);
    expect(t.find((x) => x.n === 2)!.m).toBeCloseTo(4);
    expect(t.find((x) => x.n === -1)!.m).toBeCloseTo(2);
    expect(visibleModes(0.5, 4)).toBe(5);
    expect(visibleModes(0.01, 4)).toBe(1); // tiny circle: only n = 0 is light
  });
});

describe("T-duality", () => {
  it("M²(n,w;R) = M²(w,n;1/R)", () => {
    for (const R of [0.3, 0.7, 1, 2.5])
      for (let n = -3; n <= 3; n++) for (let w = -3; w <= 3; w++) expect(stringLevel(n, w, R)).toBeCloseTo(stringLevel(w, n, 1 / R), 10);
  });
  it("the whole spectrum at R equals the spectrum at 1/R with n ↔ w", () => {
    const a = stringSpectrum(1.7, 3).map((l) => l.E);
    const b = stringSpectrum(1 / 1.7, 3).map((l) => l.E);
    a.forEach((e, i) => expect(e).toBeCloseTo(b[i], 10));
    const l = { n: 2, w: 1, E: stringLevel(2, 1, 1.7) };
    expect(tDual(l).E).toBeCloseTo(stringLevel(tDual(l).n, tDual(l).w, 1 / 1.7));
  });
  it("self-dual radius R = 1: (1,1) has M² = 2", () => expect(stringLevel(1, 1, 1)).toBe(2));
});

describe("noncommuting moves", () => {
  it("2D rotations commute, 3D rotations about x and z do not", () => {
    expect(frob(commutator(rot2(0.4), rot2(1.1)))).toBeLessThan(1e-12);
    expect(frob(commutator(rotX(Math.PI / 2), rotZ(Math.PI / 2)))).toBeGreaterThan(0.5);
  });
  it("translations commute; rotation and translation do not; rotation and scaling do", () => {
    const c = (a: MoveId, b: MoveId) => frob(commutator(MOVES[a].m, MOVES[b].m));
    expect(c("right", "up")).toBe(0);
    expect(c("rot", "right")).toBeGreaterThan(0);
    expect(c("rot", "scale")).toBe(0);
    expect(c("shear", "flip")).toBeGreaterThan(0);
    expect(thenMat("right", "rot")).toEqual(matMul(MOVES.rot.m, MOVES.right.m));
  });
  it("clock and shift: UV = q VU", () => {
    for (const n of [3, 5]) {
      const { U, V, q } = clockShift(n);
      const UV = cmatMul(U, V);
      const VU = cmatMul(V, U);
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) {
          const qVU = [q[0] * VU[i][j][0] - q[1] * VU[i][j][1], q[0] * VU[i][j][1] + q[1] * VU[i][j][0]];
          expect(UV[i][j][0]).toBeCloseTo(qVU[0], 12);
          expect(UV[i][j][1]).toBeCloseTo(qVU[1], 12);
        }
    }
  });
  it("quantum plane normal ordering: yx = q⁻¹ xy", () => {
    expect(normalOrder("yx")).toEqual({ power: -1, a: 1, b: 1 });
    expect(normalOrder("xy")).toEqual({ power: 0, a: 1, b: 1 });
    expect(normalOrder("yyxx")).toEqual({ power: -4, a: 2, b: 2 });
    // the clock/shift picture agrees: word phase − sorted-word phase = power (mod n)
    for (const w of ["yx", "yxy", "yyx", "xyyx"]) {
      const n = 7;
      const sorted = "x".repeat(normalOrder(w).a) + "y".repeat(normalOrder(w).b);
      const d = (wordOnBead(w, n).phase - wordOnBead(sorted, n).phase + n) % n;
      expect(d).toBe(((normalOrder(w).power % n) + n) % n);
    }
  });
});

describe("2D TQFT from C[Z/n]", () => {
  it("Frobenius axioms", () => {
    for (const n of [2, 3]) {
      const F = frobenius(n);
      const I = identity(n);
      expect(matMul(F.merge, kron(F.merge, I))).toEqual(matMul(F.merge, kron(I, F.merge))); // associativity
      expect(matMul(F.merge, kron(F.birth, I))).toEqual(I); // unit
      expect(matMul(kron(I, F.merge), kron(F.split, I))).toEqual(matMul(F.split, F.merge)); // Frobenius relation
      expect(matMul(kron(F.death, I), F.split)).toEqual(I); // counit
    }
  });
  it("Z(sphere) = 1, Z(torus) = dim A, Z(genus g) = nᵍ", () => {
    for (const n of [1, 2, 3]) for (let g = 0; g <= 3; g++) expect(glue(genusPieces(g), n).Z[0][0]).toBe(n ** g);
    expect(glue(genusPieces(2), 2).chi).toBe(-2);
  });
  it("reports pieces that do not fit", () => {
    expect(glue(["merge"], 2, 1).error).toMatch(/needs 2/);
  });
  it("q-integers", () => {
    expect(qInt(3, 1)).toBe(3);
    expect(qInt(2, 1.5)).toBeCloseTo(1.5 + 1 / 1.5);
    expect(qInt(4, 1.0001)).toBeCloseTo(4, 3);
  });
});

describe("braids, Kauffman bracket and Jones", () => {
  it("unknot: bracket = 1, Jones = 1", () => {
    expect([...kauffmanBracket([], 1)]).toEqual([[0, 1]]);
    expect(polyTex(jones([1], 2))).toBe("1");
    expect(polyTex(jones([1, 2], 3))).toBe("1"); // Markov stabilisation
    expect(polyTex(jones([-1, 2, -3], 4))).toBe("1");
  });
  it("trefoil: −t⁻⁴ + t⁻³ + t⁻¹ (or its mirror)", () => {
    const a = polyTex(jones([1, 1, 1], 2));
    const b = polyTex(jones([-1, -1, -1], 2));
    expect([a, b].sort()).toEqual(["-t^{-4}+t^{-3}+t^{-1}", "t+t^{3}-t^{4}"].sort());
    expect(nameOf(jones([1, 1, 1], 2))).toMatch(/trefoil/);
  });
  it("figure-eight is amphichiral; Hopf link has half-integer powers", () => {
    expect(polyTex(jones([1, -2, 1, -2], 3))).toBe("t^{-2}-t^{-1}+1-t+t^{2}");
    expect(polyTex(jones([1, 1], 2))).toMatch(/t\^\{(-?)1\/2\}/);
    expect(polyTex(jones([], 2))).toBe("-t^{-1/2}-t^{1/2}");
  });
  it("Jones at t = 1 equals (−2)^(components − 1)", () => {
    for (const [w, s] of [[[1, 1, 1], 2], [[1, 1], 2], [[1, -2, 1, -2, 1, -2], 3], [[], 3]] as [number[], number][]) {
      expect(jonesAt(jones(w, s), 0)[0]).toBeCloseTo((-2) ** (components(w, s) - 1));
    }
  });
  it("braid relations hold: σ1σ2σ1 = σ2σ1σ2, σ1σ3 = σ3σ1, σσ⁻¹ = 1", () => {
    for (const t of [0.6, 2.3]) {
      const A = burau([1, 2, 1], 3, t);
      const B = burau([2, 1, 2], 3, t);
      A.forEach((r, i) => r.forEach((v, j) => expect(v).toBeCloseTo(B[i][j], 12)));
      const C = burau([1, 3], 4, t);
      const D = burau([3, 1], 4, t);
      C.forEach((r, i) => r.forEach((v, j) => expect(v).toBeCloseTo(D[i][j], 12)));
      burau([2, -2], 3, t).forEach((r, i) => r.forEach((v, j) => expect(v).toBeCloseTo(i === j ? 1 : 0, 12)));
    }
    expect(polyTex(jones([1, 2, 1, 1], 3))).toBe(polyTex(jones([2, 1, 2, 1], 3)));
  });
  it("writhe and components", () => {
    expect(writhe([1, -2, 1])).toBe(1);
    expect(components([1, 1, 1], 2)).toBe(1);
    expect(components([1, 1], 2)).toBe(2);
  });
});

describe("mirror symmetry", () => {
  it("quintic h¹¹ = 1, h²¹ = 101; mirror swaps them and flips χ", () => {
    expect(cyEuler(QUINTIC)).toBe(-200);
    expect(cyEuler(mirrorHodge(QUINTIC))).toBe(200);
  });
});
