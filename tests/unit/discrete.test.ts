import { describe, expect, it } from "vitest";
import {
  applyRule, birthdayProb, bits, binomialTex, circuitClosed, combinations, counterexample, diagonalFlip, equivalent,
  evalProp, factorial, functionKind, hotelMove, isTautology, nCk, parseProp, pascalRow, pascalRowsMod, perm,
  permutationsOf, pigeonMin, regionsOf, relationProps, show, toCircuit, triangular, tryParse, varsOf, assignments,
} from "@/lib/math/discrete";

const P = parseProp;

describe("logic parser", () => {
  it("respects precedence and associativity", () => {
    expect(show(P("p & q | r"))).toBe("p ∧ q ∨ r");
    expect(show(P("p & (q | r)"))).toBe("p ∧ (q ∨ r)");
    expect(show(P("p -> q -> r"))).toBe("p → q → r");
    expect(show(P("(p -> q) -> r"))).toBe("(p → q) → r");
    expect(show(P("¬(p∧q)"))).toBe("¬(p ∧ q)");
    expect(show(P("A ∪ B ∩ C"), "set")).toBe("A ∪ B ∩ C");
    expect(show(P("(A ∪ B)'"), "set")).toBe("(A ∪ B)ᶜ");
  });
  it("round-trips through show", () => {
    for (const s of ["p→(q→r)", "(p↔q)↔r", "¬¬p", "p∨q∧¬r→p", "(p∨q)∧r"]) expect(show(P(show(P(s))))).toBe(show(P(s)));
  });
  it("reports errors", () => {
    expect(tryParse("p ∧").ok).toBe(false);
    expect(tryParse("(p").ok).toBe(false);
    expect(tryParse("p q").ok).toBe(false);
  });
});

describe("truth tables", () => {
  it("textbook row order", () => {
    expect(assignments(["p", "q"])).toEqual([{ p: true, q: true }, { p: true, q: false }, { p: false, q: true }, { p: false, q: false }]);
  });
  it("connectives", () => {
    expect(bits(P("p∧q"), ["p", "q"])).toBe("1000");
    expect(bits(P("p∨q"), ["p", "q"])).toBe("1110");
    expect(bits(P("p→q"), ["p", "q"])).toBe("1011");
    expect(bits(P("p↔q"), ["p", "q"])).toBe("1001");
    expect(bits(P("¬p"), ["p"])).toBe("01");
  });
  it("laws", () => {
    expect(equivalent(P("¬(p∧q)"), P("¬p∨¬q"))).toBe(true);
    expect(equivalent(P("p→q"), P("¬q→¬p"))).toBe(true);
    expect(equivalent(P("p→q"), P("q→p"))).toBe(false);
    expect(isTautology(P("p∨¬p"))).toBe(true);
    expect(isTautology(P("(p→q)∧p→q"))).toBe(true);
    expect(varsOf(P("r∧p∨q"))).toEqual(["p", "q", "r"]);
  });
});

describe("circuits", () => {
  it("series/parallel agrees with evaluation for every formula and row", () => {
    for (const s of ["p∧q", "p∨q", "p→q", "p↔q", "¬(p∧q)∨r", "(p→q)∧(q→r)", "p\\q"]) {
      const f = P(s);
      const c = toCircuit(f);
      const vs = ["p", "q", "r"];
      for (const e of assignments(vs)) expect(circuitClosed(c, e)).toBe(evalProp(f, e));
    }
  });
  it("flattens", () => {
    expect(toCircuit(P("p∧q∧r"))).toEqual({ k: "ser", parts: ["p", "q", "r"].map((v) => ({ k: "sw", v, neg: false })) });
  });
});

describe("proofs", () => {
  it("valid rules", () => {
    const r = applyRule("MP", [P("p→q"), P("p")]);
    expect(r.ok && show(r.out[0])).toBe("q");
    const t = applyRule("MT", [P("p→q"), P("¬q")]);
    expect(t.ok && show(t.out[0])).toBe("¬p");
    const h = applyRule("HS", [P("q→r"), P("p→q")]);
    expect(h.ok && show(h.out[0])).toBe("p → r");
    const d = applyRule("DS", [P("p∨q"), P("¬p")]);
    expect(d.ok && show(d.out[0])).toBe("q");
    const e = applyRule("AndE", [P("p∧q")]);
    expect(e.ok && e.out.map((x) => show(x))).toEqual(["p", "q"]);
    expect(applyRule("MP", [P("p→q"), P("q")]).ok).toBe(false);
  });
  it("fallacies have counterexamples, valid rules don't", () => {
    const ac = applyRule("AC", [P("p→q"), P("q")]);
    expect(ac.ok).toBe(true);
    if (ac.ok) expect(counterexample([P("p→q"), P("q")], ac.out[0])).toEqual({ p: false, q: true });
    expect(counterexample([P("p→q"), P("p")], P("q"))).toBeNull();
    expect(counterexample([P("p→q"), P("¬p")], P("¬q"))).toEqual({ p: false, q: true });
  });
});

describe("sets", () => {
  it("regions", () => {
    const L = ["A", "B"];
    expect(regionsOf(P("A∩B"), L)).toEqual([3]);
    expect(regionsOf(P("A∪B"), L)).toEqual([1, 2, 3]);
    expect(regionsOf(P("A\\B"), L)).toEqual([1]);
    expect(regionsOf(P("A'"), L)).toEqual([0, 2]);
    expect(regionsOf(P("(A∪B)'"), L)).toEqual(regionsOf(P("A'∩B'"), L));
    expect(regionsOf(P("A∩(B∪C)"), ["A", "B", "C"])).toEqual(regionsOf(P("A∩B∪A∩C"), ["A", "B", "C"]));
  });
});

describe("relations", () => {
  it("function kinds", () => {
    expect(functionKind(3, 3, [[0, 1], [1, 2], [2, 0]]).bijective).toBe(true);
    const k = functionKind(3, 2, [[0, 0], [1, 0], [2, 1]]);
    expect([k.isFunction, k.injective, k.surjective]).toEqual([true, false, true]);
    expect(functionKind(2, 2, [[0, 0], [0, 1]]).isFunction).toBe(false);
  });
  it("relation properties", () => {
    const eq: [number, number][] = [[0, 0], [1, 1], [2, 2], [0, 1], [1, 0]];
    const r = relationProps(3, eq);
    expect(r.equivalence).toBe(true);
    expect(r.classes).toEqual([[0, 1], [2]]);
    const lt = relationProps(3, [[0, 1], [1, 2]]);
    expect(lt.transitive).toBe(false);
    expect(lt.missing).toEqual([0, 2]);
    expect(lt.antisymmetric).toBe(true);
  });
});

describe("combinatorics", () => {
  it("counts", () => {
    expect(factorial(5)).toBe(120);
    expect(perm(5, 3)).toBe(60);
    expect(nCk(5, 2)).toBe(10);
    expect(nCk(52, 5)).toBe(2598960);
    expect(nCk(4, 7)).toBe(0);
    expect(combinations(4, 2).length).toBe(6);
    expect(permutationsOf([1, 2, 3]).length).toBe(6);
    expect(pascalRow(4)).toEqual([1, 4, 6, 4, 1]);
    expect(binomialTex(2)).toBe("a^{2} + 2ab + b^{2}");
    const m = pascalRowsMod(8, 2);
    expect(m[7]).toEqual([1, 1, 1, 1, 1, 1, 1, 1]);
    expect(m[4]).toEqual([1, 0, 0, 0, 1]);
  });
  it("pigeonhole & birthdays", () => {
    expect(pigeonMin(10, 3)).toBe(4);
    expect(pigeonMin(9, 3)).toBe(3);
    expect(birthdayProb(23)).toBeCloseTo(0.5073, 4);
    expect(birthdayProb(366)).toBe(1);
  });
  it("induction & infinity helpers", () => {
    expect(triangular(100)).toBe(5050);
    expect(diagonalFlip([[0, 1], [1, 1]])).toEqual([1, 0]);
    expect(hotelMove("bus", 3)).toBe(6);
    expect(hotelMove("k", 3, 4)).toBe(7);
  });
});
