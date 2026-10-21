import { describe, expect, it } from "vitest";
import {
  MAZES, countPositions, evalBoard, gameTree, gridSearch, heuristicFn, makeMaze, mctsBest, mctsCreate, mctsRootStats, mctsRun,
  moveValues, openLines, parseMaze, prior, searchMove, solve, terminalScore, valueGuess,
} from "@/lib/ml/search";

describe("weighted A* and heuristics", () => {
  const m = parseMaze(MAZES.terrain);
  it("default options leave gridSearch unchanged (w = 1, Manhattan)", () => {
    expect(gridSearch(m, "astar").trace).toEqual(gridSearch(m, "astar", 10000, { w: 1, heuristic: "manhattan" }).trace);
  });
  it("w = 0 behaves like UCS (optimal cost)", () => {
    expect(gridSearch(m, "astar", 10000, { w: 0 }).cost).toBe(gridSearch(m, "ucs").cost);
  });
  it("weighted A* cost stays within w × optimal and expands fewer cells as w grows", () => {
    const g = parseMaze(makeMaze(15, 21, 4, 0.3));
    const opt = gridSearch(g, "ucs").cost;
    let prev = Infinity;
    for (const w of [1, 1.5, 2, 3, 5]) {
      const r = gridSearch(g, "astar", 10000, { w });
      expect(r.cost).toBeLessThanOrEqual(w * opt + 1e-9);
      expect(r.expanded.length).toBeLessThanOrEqual(prev + 5);
      prev = r.expanded.length;
    }
    expect(gridSearch(g, "astar", 10000, { w: 1 }).cost).toBe(opt);
  });
  it("Euclidean ≤ Manhattan (both admissible); the better-informed one expands fewer here (dominance holds up to ties)", () => {
    const g = parseMaze(makeMaze(15, 21, 4, 0.3));
    const e = heuristicFn(g, "euclid");
    const mh = heuristicFn(g, "manhattan");
    for (let s = 0; s < g.cells.length; s++) expect(e(s)).toBeLessThanOrEqual(mh(s) + 1e-12);
    const re = gridSearch(g, "astar", 10000, { heuristic: "euclid" });
    const rm = gridSearch(g, "astar");
    expect(re.cost).toBe(rm.cost);
    expect([rm.expanded.length, re.expanded.length]).toEqual([119, 161]);
  });
});

describe("maze generator", () => {
  it("is seeded, has S and G and a path", () => {
    const a = makeMaze(9, 13, 1);
    expect(a).toEqual(makeMaze(9, 13, 1));
    expect(a.join("")).toContain("S");
    expect(a.join("")).toContain("G");
    expect(gridSearch(parseMaze(a), "bfs").path.length).toBeGreaterThan(1);
  });
  it("without braiding it is a perfect maze: BFS and DFS find the same (unique) path", () => {
    const m = parseMaze(makeMaze(11, 15, 7, 0));
    expect(gridSearch(m, "dfs").path).toEqual(gridSearch(m, "bfs").path);
  });
});

describe("tic-tac-toe game search", () => {
  it("the full game tree: 549,946 positions visited, 255,168 games, 5,478 distinct positions", () => {
    expect(gameTree()).toEqual({ nodes: 549946, games: 255168 });
    expect(countPositions()).toBe(5478);
  });
  it("perfect play is a draw; alpha-beta and move ordering keep the value and cut the work", () => {
    expect(solve(".........")).toBe(0);
    const mm = searchMove(".........", { alphaBeta: false });
    const ab = searchMove(".........", { alphaBeta: true });
    const abo = searchMove(".........", { alphaBeta: true, ordering: true });
    expect([mm.nodes, ab.nodes, abo.nodes]).toEqual([549946, 20866, 7865]);
    expect(mm.value).toBe(0);
    expect(ab.value).toBe(0);
    expect(abo.value).toBe(0);
    expect(searchMove("x........", { alphaBeta: false }).nodes).toBe(59705);
  });
  it("scores: faster wins are worth more, evaluations never beat a win", () => {
    expect(terminalScore("xxxoo....")).toBeCloseTo(0.5);
    expect(terminalScore("xoxxoxoxo")).toBe(0);
    expect(terminalScore("xo.......")).toBeNull();
    expect(openLines(".........", "x")).toBe(8);
    expect(Math.abs(evalBoard("x...o....")) ).toBeLessThan(0.1);
  });
  it("depth 1 cannot see a threat; full depth blocks it", () => {
    // X threatens 0-3-6; O must block at 6 (and then O even wins with best play)
    const b = "x..x...o.";
    expect(moveValues(b)[6]).toBe(-1);
    expect(moveValues(b)[2]).toBe(1);
    expect(searchMove(b, { depth: 9 }).move).toBe(6);
    expect(searchMove(b, { depth: 2 }).move).toBe(6);
    expect(searchMove(b, { depth: 1 }).move).not.toBe(6);
  });
});

describe("MCTS", () => {
  it("UCT finds the winning move and its visits concentrate there", () => {
    const t = mctsRun(mctsCreate("xo..x.o..", { seed: 1 }), 2000);
    expect(mctsBest(t)).toBe(8);
    const s = mctsRootStats(t);
    expect(s.reduce((a, b) => a + b.N, 0)).toBe(2000);
    expect(s.find((x) => x.move === 8)!.Q).toBe(1);
  });
  it("break it: with c = 0 and 300 playouts (seed 1) UCT fails to block; c = 1.4 blocks", () => {
    const b = "x..x...o.";
    expect(mctsBest(mctsRun(mctsCreate(b, { c: 0, seed: 1 }), 300))).not.toBe(6);
    expect(mctsBest(mctsRun(mctsCreate(b, { c: 1.4, seed: 1 }), 300))).toBe(6);
  });
  it("PUCT with hand-made priors needs far fewer simulations", () => {
    const b = "x..x...o.";
    const t = mctsRun(mctsCreate(b, { mode: "puct", c: 1.5 }), 50);
    expect(mctsBest(t)).toBe(6);
    const p = prior(b);
    expect(p.reduce((a, x) => a + x, 0)).toBeCloseTo(1);
    expect(p[6]).toBeGreaterThan(p[4]);
    expect(valueGuess("xx.o.o...")).toBeGreaterThanOrEqual(0);
  });
  it("visit counts and values are consistent after back-up", () => {
    const t = mctsRun(mctsCreate(".........", { seed: 2 }), 500);
    expect(t.N[0]).toBe(500);
    for (let n = 0; n < t.board.length; n++) {
      const kidsN = t.kids[n].reduce((a, k) => a + t.N[k], 0);
      // a node's visits = its children's visits + the one visit that created it (UCT), unless terminal
      if (t.kids[n].length) expect(t.N[n] - kidsN).toBeLessThanOrEqual(1);
      expect(t.W[n]).toBeLessThanOrEqual(t.N[n]);
    }
  });
});
