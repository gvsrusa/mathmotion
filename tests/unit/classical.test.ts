import { describe, expect, it } from "vitest";
import {
  SUDOKUS,
  ac3,
  applyMove,
  blockFacts,
  blocksStateCount,
  bruteSat,
  countSolutions,
  dpll,
  forecastPosterior,
  forecastTree,
  forwardChain,
  gambleTree,
  goalFromBlocks,
  holds,
  initialDomains,
  inverseUtility,
  lemonadeTree,
  legalMoves,
  parseGrid,
  parseQuery,
  parseTerm,
  peers,
  phasePoint,
  planBlocks,
  planOneGoalAtATime,
  queryTriples,
  randomKSat,
  rollback,
  sampleOutcome,
  rng,
  showTerm,
  single,
  solveSudoku,
  applySubst,
  unifySteps,
  unfold,
  valueOfInformation,
  type Triple,
} from "@/lib/ml/classical";

describe("sudoku CSP", () => {
  it("peers: 20 per cell on 9×9, 7 on 4×4", () => {
    expect(peers(9).every((p) => p.length === 20)).toBe(true);
    expect(peers(4).every((p) => p.length === 7)).toBe(true);
  });
  it("every puzzle has exactly one solution", () => {
    for (const [id, s] of Object.entries(SUDOKUS)) {
      const g = parseGrid(s);
      const n = Math.sqrt(g.length);
      expect(countSolutions(g, n), id).toBe(1);
    }
  });
  it("AC-3 alone solves mini and easy, but not medium or hard", () => {
    const solvedBy = (id: keyof typeof SUDOKUS) => {
      const g = parseGrid(SUDOKUS[id]);
      const n = Math.sqrt(g.length);
      return ac3(initialDomains(g, n), n).domains.every((d) => single(d) > 0);
    };
    expect(solvedBy("mini")).toBe(true);
    expect(solvedBy("easy")).toBe(true);
    expect(solvedBy("medium")).toBe(false);
    expect(solvedBy("hard")).toBe(false);
  });
  it("AC-3 detects a contradiction as an empty domain", () => {
    const g = parseGrid(SUDOKUS.mini);
    g[0] = 1; // row 0 already has a 1 at column 2
    const r = ac3(initialDomains(g, 4), 4);
    expect(r.consistent).toBe(false);
  });
  it("MAC needs far fewer guesses than forward checking, which beats plain backtracking", () => {
    const g = parseGrid(SUDOKUS.hard);
    const mac = solveSudoku(g, 9, "mac");
    const fc = solveSudoku(g, 9, "forward");
    const plain = solveSudoku(g, 9, "plain", { maxNodes: 200000 });
    expect(mac.solved && fc.solved).toBe(true);
    expect(mac.solution).toEqual(fc.solution);
    expect(mac.nodes).toBeLessThan(fc.nodes);
    expect(plain.gaveUp).toBe(true);
    // the solution obeys every constraint
    const P = peers(9);
    expect(
      mac.solution!.every((v, i) => P[i].every((k) => mac.solution![k] !== v)),
    ).toBe(true);
    // and keeps the givens
    g.forEach((v, i) => v && expect(mac.solution![i]).toBe(v));
  });
  it("plain backtracking solves the mini puzzle and records frames", () => {
    const r = solveSudoku(parseGrid(SUDOKUS.mini), 4, "plain");
    expect(r.solved).toBe(true);
    expect(r.frames[r.frames.length - 1].kind).toBe("solved");
  });
});

describe("SAT / DPLL", () => {
  it("agrees with brute force on random small instances", () => {
    for (let s = 0; s < 60; s++) {
      const f = randomKSat(10, 30 + (s % 30), s);
      const r = dpll(f);
      expect(r.sat).toBe(bruteSat(f));
      if (r.sat)
        expect(
          f.clauses.every((c) =>
            c.some((l) => r.model![Math.abs(l)] > 0 === l > 0),
          ),
        ).toBe(true);
    }
  });
  it("pure-literal and no-unit variants stay correct", () => {
    for (let s = 0; s < 20; s++) {
      const f = randomKSat(8, 34, 100 + s);
      expect(dpll(f, { pure: true }).sat).toBe(bruteSat(f));
      expect(dpll(f, { unit: false }).sat).toBe(bruteSat(f));
    }
  });
  it("unit propagation on a chain needs no guesses", () => {
    // x1, x1→x2, x2→x3, x3→x4  (as clauses)
    const r = dpll({ n: 4, clauses: [[1], [-1, 2], [-2, 3], [-3, 4]] });
    expect(r.sat).toBe(true);
    expect(r.decisions).toBe(0);
    expect(r.propagations).toBe(4);
  });
  it("an unsatisfiable core is refuted", () => {
    const r = dpll({
      n: 2,
      clauses: [
        [1, 2],
        [1, -2],
        [-1, 2],
        [-1, -2],
      ],
    });
    expect(r.sat).toBe(false);
    expect(r.nodes.some((n) => n.status === "conflict")).toBe(true);
  });
  it("phase transition: almost always SAT at 3, almost never at 6, hardest near 4.3", () => {
    const lo = phasePoint(20, 3, 40, 1);
    const mid = phasePoint(20, 4.3, 40, 1);
    const hi = phasePoint(20, 6, 40, 1);
    expect(lo.pSat).toBeGreaterThan(0.85);
    expect(hi.pSat).toBeLessThan(0.15);
    expect(mid.medianDecisions).toBeGreaterThan(lo.medianDecisions);
    expect(mid.medianDecisions).toBeGreaterThan(hi.medianDecisions * 0.8);
  });
});

describe("unification", () => {
  const T = (s: string) => parseTerm(s)!;
  it("parses and prints terms", () => {
    expect(showTerm(T("Likes( x , Cake(Ann))"))).toBe("Likes(x, Cake(Ann))");
    expect(parseTerm("Likes(x,")).toBeNull();
    expect(parseTerm("x(Ann)")).toBeNull();
  });
  it("finds the most general unifier", () => {
    const a = T("Feeds(Mia, x)");
    const b = T("Feeds(y, Pet(y))");
    const r = unifySteps(a, b);
    expect(r.ok).toBe(true);
    expect(showTerm(applySubst(a, r.subst))).toBe("Feeds(Mia, Pet(Mia))");
    expect(showTerm(applySubst(a, r.subst))).toBe(
      showTerm(applySubst(b, r.subst)),
    );
    expect(r.steps.map((s) => s.rule)).toEqual([
      "decompose",
      "swap",
      "eliminate",
      "eliminate",
      "done",
    ]);
  });
  it("fails on a clash and on the occurs check", () => {
    expect(unifySteps(T("Owns(Ann, x)"), T("Owns(Bo, y)")).ok).toBe(false);
    const oc = unifySteps(T("x"), T("Box(x)"));
    expect(oc.ok).toBe(false);
    expect(oc.steps[oc.steps.length - 1].rule).toBe("occurs");
    const noOc = unifySteps(T("x"), T("Box(x)"), { occursCheck: false });
    expect(noOc.ok && noOc.cyclic).toBe(true);
    expect(unfold("x", T("Box(x)"), 3)).toBe("Box(Box(Box(…)))");
  });
  it("chains bindings through earlier answers", () => {
    const a = T("P(x, y, z)");
    const b = T("P(y, z, Ann)");
    const r = unifySteps(a, b);
    expect(showTerm(applySubst(a, r.subst))).toBe("P(Ann, Ann, Ann)");
  });
});

describe("blocks world", () => {
  const sussman = [["A", "C"], ["B"]];
  const goal = ["On(A, B)", "On(B, C)"];
  it("STRIPS facts and moves", () => {
    expect(blockFacts(sussman)).toEqual([
      "Clear(B)",
      "Clear(C)",
      "On(A, Table)",
      "On(B, Table)",
      "On(C, A)",
    ]);
    expect(legalMoves(sussman)).toHaveLength(3);
    expect(applyMove(sussman, { block: "C", from: "A", to: "Table" })).toEqual([
      ["A"],
      ["B"],
      ["C"],
    ]);
  });
  it("A* and BFS find the optimal 3-step plan for the Sussman anomaly; A* expands fewer", () => {
    const bfs = planBlocks(sussman, goal, "bfs");
    const ast = planBlocks(sussman, goal, "astar");
    expect(bfs.plan).toHaveLength(3);
    expect(ast.plan).toHaveLength(3);
    let s = sussman;
    for (const m of ast.plan!) s = applyMove(s, m);
    expect(holds(s, goal)).toBe(true);
    expect(ast.expanded).toBeLessThanOrEqual(bfs.expanded);
  });
  it("one goal at a time fails the Sussman anomaly in either order", () => {
    for (const g of [goal, [...goal].reverse()]) {
      const r = planOneGoalAtATime(sussman, g);
      expect(r.holding.every(Boolean)).toBe(false);
    }
  });
  it("counts states: 1, 3, 13, 73, 501", () => {
    expect([1, 2, 3, 4, 5].map(blocksStateCount)).toEqual([1, 3, 13, 73, 501]);
  });
  it("reverses a 4-tower in 4 moves", () => {
    const r = planBlocks(
      [["A", "B", "C", "D"]],
      goalFromBlocks([["D", "C", "B", "A"]]),
      "astar",
    );
    expect(r.plan).toHaveLength(4);
  });
});

describe("knowledge graph", () => {
  const kb: Triple[] = [
    ["Pip", "isA", "Penguin"],
    ["Penguin", "isA", "Bird"],
    ["Bird", "isA", "Animal"],
    ["Bird", "can", "fly"],
    ["Penguin", "cannot", "fly"],
    ["Animal", "has", "heart"],
    ["Ziggy", "isA", "Bird"],
  ];
  it("forward chaining derives transitive isA and inherited properties", () => {
    const r = forwardChain(kb);
    const ks = new Set(r.facts.map((f) => f.t.join(" ")));
    expect(ks.has("Pip isA Animal")).toBe(true);
    expect(ks.has("Pip has heart")).toBe(true);
    expect(ks.has("Ziggy can fly")).toBe(true);
    expect(ks.has("Pip cannot fly")).toBe(true);
    expect(ks.has("Pip can fly")).toBe(false);
    expect(r.conflicts).toEqual([]);
    expect(r.rounds).toBe(2);
  });
  it("without defaults the exception causes a contradiction", () => {
    const r = forwardChain(kb, { defaults: false });
    expect(r.conflicts).toContainEqual(["Pip", "fly"]);
  });
  it("queries join patterns", () => {
    const all = forwardChain(kb).facts.map((f) => f.t);
    const q = parseQuery("?x isA Bird; ?x can fly")!;
    expect(queryTriples(all, q)).toEqual([{ "?x": "Ziggy" }]);
    expect(
      queryTriples(all, parseQuery("?x isA Animal")!)
        .map((b) => b["?x"])
        .sort(),
    ).toEqual(["Bird", "Penguin", "Pip", "Ziggy"]);
    expect(parseQuery("?x isA")).toBeNull();
  });
});

describe("decision theory", () => {
  it("lemonade: park when rain is unlikely, hall when likely; break-even at 5/9", () => {
    expect(rollback(lemonadeTree(0.3)).best).toBe(0);
    expect(rollback(lemonadeTree(0.3)).value).toBeCloseTo(73, 10);
    expect(rollback(lemonadeTree(0.7)).best).toBe(1);
    // 100 − 90p = 50 ⇔ p = 5/9
    const p = 5 / 9;
    expect(rollback(lemonadeTree(p)).children![0].value).toBeCloseTo(50, 10);
  });
  it("forecast posterior and value of information", () => {
    const post = forecastPosterior(0.5, 0.8);
    expect(post.pSaysRain).toBeCloseTo(0.5);
    expect(post.rainIfSaysRain).toBeCloseTo(0.8);
    expect(post.rainIfSaysSun).toBeCloseTo(0.2);
    // decide now at p = .5: park 55. With forecast: says sun (.5) → park at p=.2 → 82; says rain → hall 50 → 66
    expect(valueOfInformation(0.5, 0.8)).toBeCloseTo(11, 10);
    expect(rollback(forecastTree(0.5, 0.8, 0)).value).toBeCloseTo(66, 10);
    // information never has negative value
    for (const p of [0.05, 0.3, 0.5, 0.8])
      for (const a of [0.5, 0.7, 0.95])
        expect(valueOfInformation(p, a)).toBeGreaterThanOrEqual(-1e-9);
    // a coin-flip forecaster is worthless
    expect(valueOfInformation(0.4, 0.5)).toBeCloseTo(0, 10);
  });
  it("risk attitude flips the gamble choice; certainty equivalent", () => {
    const t = gambleTree(40);
    expect(rollback(t, "neutral").best).toBe(1);
    expect(rollback(t, "averse").best).toBe(0);
    expect(
      inverseUtility(rollback(t, "averse").children![1].value, "averse"),
    ).toBeCloseTo(25, 10);
    expect(rollback(gambleTree(60), "seeking").best).toBe(1);
  });
  it("sampled outcomes average to the expected value", () => {
    const r = rng(7);
    let s = 0;
    const N = 200000;
    for (let i = 0; i < N; i++) s += sampleOutcome(lemonadeTree(0.3), r);
    // standard error 90·√0.21/√N ≈ 0.09
    expect(Math.abs(s / N - 73)).toBeLessThan(0.4);
  });
});
