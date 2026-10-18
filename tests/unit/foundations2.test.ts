import { describe, expect, it } from "vitest";
import {
  distFromIdentity,
  fInverse,
  fMul,
  freeReduce,
  OMEGA,
  ord,
  ordAdd,
  ordCmp,
  ordinalSticks,
  ordMul,
  ordToString,
  piece,
  reducedWords,
  translatePiece,
  vnEmptyCount,
  vonNeumann,
  wordMatrix,
} from "@/lib/math/foundations2";
import {
  checkCategory,
  compose,
  cyclicCategory,
  functorProblems,
  naturalitySquare,
  LIST_COMPONENTS,
  LIST_MAPS,
  pathComposite,
  squareCategory,
  triangleCategory,
} from "@/lib/math/categories";
import { PUZZLES, runTactics, startProof, step, truthTable, type Tactic } from "@/lib/math/prooflogic";

describe("ordinals", () => {
  const one = ord(1);
  it("1 + ω = ω but ω + 1 > ω", () => {
    expect(ordAdd(one, OMEGA)).toEqual(OMEGA);
    expect(ordCmp(ordAdd(OMEGA, one), OMEGA)).toBeGreaterThan(0);
  });
  it("2·ω = ω but ω·2 = ω + ω", () => {
    expect(ordMul(ord(2), OMEGA)).toEqual(OMEGA);
    expect(ordMul(OMEGA, ord(2))).toEqual(ordAdd(OMEGA, OMEGA));
    expect(ordToString(ordMul(OMEGA, ord(2)))).toBe("ω·2");
  });
  it("(ω + 1)·2 = ω·2 + 1 and ω·ω = ω²", () => {
    expect(ordMul(ordAdd(OMEGA, one), ord(2))).toEqual(ord(2, 1));
    expect(ordToString(ordMul(OMEGA, OMEGA))).toBe("ω²");
    expect(ordToString(ord(2, 1, 3))).toBe("ω²·2 + ω + 3");
  });
  it("addition is associative, not commutative", () => {
    const a = ord(1, 2);
    const b = ord(3);
    const c = ord(1, 0, 1);
    expect(ordAdd(ordAdd(a, b), c)).toEqual(ordAdd(a, ordAdd(b, c)));
    expect(ordAdd(ord(1, 0, 0), ord(1, 0))).toEqual(ord(1, 1, 0));
    expect(ordAdd(ord(1, 0), ord(1, 0, 0))).toEqual(ord(1, 0, 0));
  });
  it("matchsticks: ω + 3 has the ω-block then 3 sticks; first stick is 0", () => {
    const s = ordinalSticks(ord(1, 3));
    expect(s[0].o).toEqual([]);
    expect(s.slice(-3).map((x) => ordToString(x.o))).toEqual(["ω", "ω + 1", "ω + 2"]);
    expect(s.find((x) => x.limit)!.o).toEqual(OMEGA);
    for (let i = 1; i < s.length; i++) expect(ordCmp(s[i].o, s[i - 1].o)).toBeGreaterThan(0);
  });
  it("von Neumann naturals", () => {
    expect(vonNeumann(0)).toBe("∅");
    expect(vonNeumann(2)).toBe("{∅, {∅}}");
    expect(vonNeumann(3)).toBe("{∅, {∅}, {∅, {∅}}}");
    expect([1, 2, 3, 4, 5].map(vnEmptyCount)).toEqual([1, 2, 4, 8, 16]);
  });
});

describe("free group F₂ and Banach–Tarski pieces", () => {
  it("reduces words", () => {
    expect(freeReduce("abBA")).toBe("");
    expect(freeReduce("aabBb")).toBe("aab");
    expect(fMul("ab", fInverse("ab"))).toBe("");
  });
  it("counts reduced words: 4·3^(n−1) of length n", () => {
    const w = reducedWords(5);
    for (let n = 1; n <= 5; n++) expect(w.filter((x) => x.length === n)).toHaveLength(4 * 3 ** (n - 1));
  });
  it("a · S(A) = F₂ ∖ S(a), so F₂ = S(a) ∪ a·S(A)", () => {
    const W = reducedWords(6);
    const SA = W.filter((w) => piece(w) === "A");
    const moved = new Set(translatePiece("a", SA));
    // every word of length ≤ 5 not starting with a is hit; nothing starting with a is
    for (const w of reducedWords(5)) expect(moved.has(w)).toBe(piece(w) !== "a");
    for (const w of moved) expect(piece(w)).not.toBe("a");
  });
  it("the rotations a, b (angle arccos 1/3) satisfy no relation up to length 8", () => {
    for (const w of reducedWords(8)) if (w) expect(distFromIdentity(wordMatrix(w))).toBeGreaterThan(1e-6);
    expect(distFromIdentity(wordMatrix("aA"))).toBeLessThan(1e-12);
  });
});

describe("categories", () => {
  it("the presets satisfy the category axioms", () => {
    for (const C of [squareCategory(true), squareCategory(false), triangleCategory(), cyclicCategory(3), cyclicCategory(5)]) expect(checkCategory(C)).toEqual([]);
  });
  it("composition and commuting squares", () => {
    const Sq = squareCategory(true);
    expect(pathComposite(Sq, ["f", "g"])).toBe("d");
    expect(pathComposite(Sq, ["h", "k"])).toBe("d");
    expect(compose(Sq, "f", "g")).toBeNull(); // not composable
    const N = squareCategory(false);
    expect(pathComposite(N, ["f", "g"])).not.toBe(pathComposite(N, ["h", "k"]));
    expect(pathComposite(cyclicCategory(3), ["r1", "r1", "r1"])).toBe("id_•");
  });
  it("functor check", () => {
    const C = triangleCategory();
    const good = { obj: { X: "A", Y: "B", Z: "D" }, arr: { u: "f", v: "g", w: "d" } };
    expect(functorProblems(C, squareCategory(false), good)).toEqual([]);
    expect(functorProblems(C, squareCategory(false), { ...good, arr: { ...good.arr, w: "e" } })).toHaveLength(1);
    expect(functorProblems(C, squareCategory(true), { ...good, arr: { ...good.arr, u: "h" } }).length).toBeGreaterThan(0);
    // constant functor at A
    expect(functorProblems(C, squareCategory(true), { obj: { X: "A", Y: "A", Z: "A" }, arr: { u: "id_A", v: "id_A", w: "id_A" } })).toEqual([]);
  });
  it("naturality: reverse is natural, sort is not", () => {
    const xs = [3, 1, 2, 1];
    for (const f of Object.keys(LIST_MAPS)) {
      expect(naturalitySquare("reverse", f, xs).commutes).toBe(true);
      expect(naturalitySquare("take2", f, xs).commutes).toBe(true);
      expect(naturalitySquare("twice", f, xs).commutes).toBe(true);
    }
    expect(naturalitySquare("sort", "neg", xs).commutes).toBe(false);
    expect(naturalitySquare("sort", "inc", xs).commutes).toBe(true);
    expect(naturalitySquare("dedupe", "mod3", [1, 4, 2]).commutes).toBe(false);
    expect(Object.keys(LIST_COMPONENTS)).toContain("dedupe");
  });
});

describe("proof checker", () => {
  const solve = (id: string, tacs: Tactic[]) => {
    const P = PUZZLES.find((p) => p.id === id)!;
    const r = runTactics(startProof(P.target, P.vars), tacs);
    expect(r.error).toBeUndefined();
    return r.state;
  };
  it("p → p", () => {
    const s = solve("id", [{ t: "intro" }, { t: "exact", h: "hp" }]);
    expect(s.goals).toHaveLength(0);
  });
  it("modus ponens and the proof term", () => {
    const s = solve("mp", [{ t: "intro" }, { t: "intro" }, { t: "apply", h: "himp" }, { t: "exact", h: "hp" }]);
    expect(s.goals).toHaveLength(0);
    expect(s.term).toEqual({ k: "lam", x: "hp", body: { k: "lam", x: "himp", body: { k: "app", f: "himp", args: [{ k: "name", s: "hp" }] } } });
  });
  it("p ∧ q → q ∧ p and p → p ∨ q and transitivity", () => {
    expect(solve("swap", [{ t: "intro" }, { t: "cases", h: "hand" }, { t: "constructor" }, { t: "exact", h: "hq" }, { t: "exact", h: "hp" }]).goals).toHaveLength(0);
    expect(solve("orl", [{ t: "intro" }, { t: "left" }, { t: "exact", h: "hp" }]).goals).toHaveLength(0);
    expect(
      solve("trans", [{ t: "intro" }, { t: "intro" }, { t: "intro" }, { t: "apply", h: "himp2" }, { t: "apply", h: "himp" }, { t: "exact", h: "hp" }]).goals,
    ).toHaveLength(0);
  });
  it("n + 0 = n by rfl; 0 + n = n needs induction", () => {
    expect(solve("add0", [{ t: "rfl" }]).goals).toHaveLength(0);
    const P = PUZZLES.find((p) => p.id === "zeroadd")!;
    expect(step(startProof(P.target, P.vars), { t: "rfl" }).ok).toBe(false);
    expect(solve("zeroadd", [{ t: "induction", n: "n" }, { t: "rfl" }, { t: "unfold" }, { t: "rw", h: "ih" }]).goals).toHaveLength(0);
  });
  it("rejects wrong tactics with a message", () => {
    const P = PUZZLES[0];
    const r = step(startProof(P.target), { t: "constructor" });
    expect(r.ok).toBe(false);
    const s = runTactics(startProof(PUZZLES[1].target), [{ t: "intro" }, { t: "exact", h: "hp" }]);
    expect(s.error).toMatch(/not/);
  });
  it("truth tables: the propositional puzzles are tautologies; p → q is not", () => {
    for (const P of PUZZLES.filter((p) => !p.vars)) expect(truthTable(P.target).every((r) => r.value)).toBe(true);
    expect(truthTable({ k: "imp", a: { k: "var", n: "p" }, b: { k: "var", n: "q" } }).filter((r) => !r.value)).toHaveLength(1);
  });
});
