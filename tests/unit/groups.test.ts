import { describe, expect, it } from "vitest";
import {
  addTable, allPerms, cayleyTable, checkGroupAxioms, commutator, composePerm, cycleString, dihedralCompose, dihedralElements,
  dihedralMatrix, dihedralName, dihedralOrder, dihedralPerm, dihedralSubgroup, dihedralTable, GALOIS_PRESETS, galoisGroup,
  generate, GF_PRESETS, gfInverse, gfIsField, gfMul, gfMulTable, gfOrder, gfPowers, gfPrimitive, inversePerm, isIrreducible,
  isLatinSquare, isSolved, applyToStickers, makeGF, modInverse, modPow, movesPerm, mulTable, permOrder, permSign, phi,
  polyEval, realPoly, solvedStickers, units, zeroDivisors, STICKERS, netCell, monodromy, QUINTIC_BRANCH, followRoots, lasso,
} from "@/lib/math/groups";

describe("permutations", () => {
  it("compose, invert, order, cycle notation", () => {
    const p = [1, 2, 0, 3]; // (1 2 3)
    expect(cycleString(p)).toBe("(1 2 3)");
    expect(permOrder(p)).toBe(3);
    expect(composePerm(p, inversePerm(p))).toEqual([0, 1, 2, 3]);
    expect(permOrder([1, 0, 3, 4, 2])).toBe(6); // (1 2)(3 4 5)
    expect(permSign([1, 0, 2])).toBe(-1);
    expect(allPerms(4)).toHaveLength(24);
    expect(generate([[1, 2, 3, 0], [3, 2, 1, 0]], 4)).toHaveLength(8); // D4 inside S4
  });
});

describe("dihedral groups and Cayley tables", () => {
  it("Dₙ has 2n elements and satisfies the group axioms; Cₙ is abelian, Dₙ (n ≥ 3) is not", () => {
    for (const n of [3, 4, 6]) {
      const t = dihedralTable(n);
      expect(t).toHaveLength(2 * n);
      const ax = checkGroupAxioms(t);
      expect(ax).toMatchObject({ closure: true, identity: 0, inverses: true, associative: true, abelian: false, isGroup: true });
      expect(isLatinSquare(t)).toBe(true);
      expect(checkGroupAxioms(dihedralTable(n, true))).toMatchObject({ isGroup: true, abelian: true });
    }
  });
  it("relations rⁿ = e, s² = e, s r s = r⁻¹", () => {
    const n = 5;
    const r = { k: 1, f: 0 as const };
    const s = { k: 0, f: 1 as const };
    let g = { k: 0, f: 0 as 0 | 1 };
    for (let i = 0; i < n; i++) g = dihedralCompose(r, g, n);
    expect(g).toEqual({ k: 0, f: 0 });
    expect(dihedralCompose(s, s, n)).toEqual({ k: 0, f: 0 });
    expect(dihedralCompose(s, dihedralCompose(r, s, n), n)).toEqual({ k: n - 1, f: 0 });
  });
  it("matrices and vertex permutations agree with composition", () => {
    const n = 4;
    const els = dihedralElements(n);
    for (const a of els)
      for (const b of els) {
        const ab = dihedralCompose(a, b, n);
        expect(composePerm(dihedralPerm(a, n), dihedralPerm(b, n))).toEqual(dihedralPerm(ab, n));
        const [A, B] = [dihedralMatrix(a, n), dihedralMatrix(b, n)];
        const M = [A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3], A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3]];
        dihedralMatrix(ab, n).forEach((x, i) => expect(x).toBeCloseTo(M[i], 12));
      }
  });
  it("names, orders and subgroups", () => {
    expect(dihedralName({ k: 0, f: 0 })).toBe("e");
    expect(dihedralName({ k: 2, f: 1 })).toBe("r²s");
    expect(dihedralOrder({ k: 2, f: 0 }, 6)).toBe(3);
    expect(dihedralOrder({ k: 3, f: 1 }, 6)).toBe(2);
    expect(dihedralSubgroup([{ k: 1, f: 0 }], 6).size).toBe(6);
    expect(dihedralSubgroup([{ k: 2, f: 0 }, { k: 0, f: 1 }], 6).size).toBe(6); // ⟨r², s⟩ ≅ D₃
    expect(dihedralSubgroup([{ k: 1, f: 0 }, { k: 0, f: 1 }], 4).size).toBe(8);
  });
  it("a non-associative table is rejected", () => {
    // a ∘ b = a − b mod 3 is closed, has no two-sided identity and is not associative
    const els = [0, 1, 2];
    const t = cayleyTable(els, (a, b) => (((a - b) % 3) + 3) % 3, (a, b) => a === b);
    expect(checkGroupAxioms(t)).toMatchObject({ closure: true, identity: null, associative: false, isGroup: false });
  });
});

describe("ℤ/n", () => {
  it("units, zero divisors and fields", () => {
    expect(units(12)).toEqual([1, 5, 7, 11]);
    expect(zeroDivisors(12)).toEqual([2, 3, 4, 6, 8, 9, 10]);
    expect(zeroDivisors(7)).toEqual([]);
    expect(phi(10)).toBe(4);
    expect(mulTable(6)[2][3]).toBe(0);
    expect(addTable(5)[3][4]).toBe(2);
    expect(modInverse(3, 7)).toBe(5);
    expect(modInverse(4, 12)).toBeNull();
    expect(modPow(3, 6, 7)).toBe(1); // Fermat
    // every non-zero element is a unit or a zero divisor in ℤ/n
    for (const n of [6, 8, 9, 10, 12, 15]) expect(units(n).length + zeroDivisors(n).length).toBe(n - 1);
  });
});

describe("finite fields", () => {
  it("GF(4) = 𝔽₂[x]/(x²+x+1): x·x = x+1, x·(x+1) = 1", () => {
    const F = GF_PRESETS["4"];
    // encoding: 0, 1, x = 2, x+1 = 3
    expect(gfMul(F, 2, 2)).toBe(3);
    expect(gfMul(F, 2, 3)).toBe(1);
    expect(F.label(3)).toBe("x+1");
    expect(gfIsField(F)).toBe(true);
    expect(checkGroupAxioms(gfMulTable(F).slice(1).map((r) => r.slice(1).map((x) => x - 1)))).toMatchObject({ isGroup: true, abelian: true });
  });
  it("GF(8) via x³+x+1: x⁷ = 1 and every non-zero non-identity element is a generator", () => {
    const F = GF_PRESETS["8"];
    expect(gfPowers(F, 2)).toHaveLength(7);
    expect(gfPrimitive(F)).toHaveLength(6); // φ(7)
    expect(gfMul(F, 4, 2)).toBe(3); // x²·x = x³ = x + 1
  });
  it("GF(9), GF(16), prime fields", () => {
    expect(gfPrimitive(GF_PRESETS["9"])).toHaveLength(4); // φ(8)
    expect(gfPrimitive(GF_PRESETS["16"])).toHaveLength(8); // φ(15)
    expect(gfPrimitive(GF_PRESETS["7"])).toEqual([3, 5]);
    expect(gfOrder(GF_PRESETS["7"], 2)).toBe(3);
    expect(gfInverse(GF_PRESETS["13"], 5)).toBe(8);
    for (const k of Object.keys(GF_PRESETS)) expect(gfIsField(GF_PRESETS[k])).toBe(true);
  });
  it("reducible moduli do not give fields", () => {
    expect(isIrreducible(2, [1, 1, 1])).toBe(true);
    expect(isIrreducible(2, [1, 0, 1])).toBe(false); // x²+1 = (x+1)²
    expect(isIrreducible(3, [1, 0, 1])).toBe(true);
    expect(isIrreducible(2, [1, 1, 0, 1])).toBe(true);
    expect(isIrreducible(2, [1, 0, 1, 0, 1])).toBe(false); // (x²+x+1)²
    expect(gfIsField(makeGF(2, [1, 0, 1]))).toBe(false);
  });
});

describe("3×3 face-turn puzzle", () => {
  it("54 stickers on a 12×9 net with no collisions", () => {
    expect(STICKERS).toHaveLength(54);
    expect(new Set(STICKERS.map((s) => netCell(s).join(","))).size).toBe(54);
  });
  it("orders: R = 4, R U R' U' = 6, R U = 105", () => {
    expect(permOrder(movesPerm("R"))).toBe(4);
    expect(permOrder(movesPerm("R U R' U'"))).toBe(6);
    expect(permOrder(movesPerm("R U"))).toBe(105);
    expect(permOrder(movesPerm("R2"))).toBe(2);
  });
  it("sexy move ×6 returns to solved; a move then its inverse is the identity", () => {
    let st = solvedStickers();
    const p = movesPerm(commutator("R", "U"));
    for (let i = 0; i < 6; i++) {
      st = applyToStickers(st, p);
      expect(isSolved(st)).toBe(i === 5);
    }
    expect(movesPerm("F F'")).toEqual(movesPerm(""));
    expect(movesPerm("U2 U2")).toEqual(movesPerm(""));
  });
  it("each face turn moves 20 stickers (8 on the face, 12 on the sides)", () => {
    for (const f of ["U", "D", "L", "R", "F", "B"]) expect(movesPerm(f).filter((x, i) => x !== i).length).toBe(20);
  });
});

describe("Galois groups by root relations", () => {
  it("presets: roots are roots and groups have the right orders", () => {
    const orders: Record<string, number> = { "x2-2": 2, "x3-3x+1": 3, "x3-2": 6, "x4-2": 8, cyclo5: 4, "x5-x-1": 120 };
    for (const p of GALOIS_PRESETS) {
      for (const r of p.roots) {
        const v = polyEval(realPoly(p.coef), r);
        expect(Math.hypot(v[0], v[1])).toBeLessThan(1e-9);
      }
      const G = galoisGroup(p);
      expect(G).toHaveLength(orders[p.id]);
      expect(checkGroupAxioms(cayleyTable(G, composePerm, (a, b) => a.every((x, i) => x === b[i]))).isGroup).toBe(true);
    }
  });
  it("monodromy around a branch point swaps two roots of x² − c", () => {
    // x² + c with c going once round 0 (where the two roots collide): √ changes sign
    expect(monodromy([1, 0, 0], 1).perm).toEqual([1, 0]);
    // x⁵ − x + c: a small loop round one branch point swaps two roots; a big loop round all four is a 5-cycle
    const small = monodromy([1, 0, 0, 0, -1, 0], 0.15, QUINTIC_BRANCH[0]).perm;
    expect(small.filter((x, i) => x !== i)).toHaveLength(2);
    expect(permOrder(monodromy([1, 0, 0, 0, -1, 0], 1.2).perm)).toBe(5);
    // lassos from c = −1 (x⁵ − x − 1) round the four branch points: four transpositions generating S₅
    const ts = QUINTIC_BRANCH.map((b) => followRoots([1, 0, 0, 0, -1, -1], lasso(b)).perm);
    ts.forEach((t) => expect(t.filter((x, i) => x !== i)).toHaveLength(2));
    expect(generate(ts, 5)).toHaveLength(120);
  });
});
