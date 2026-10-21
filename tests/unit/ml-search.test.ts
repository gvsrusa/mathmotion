import { describe, expect, it } from "vitest";
import { BOARDS, MAZES, gridSearch, minimax, moves, parseMaze, play, replay, toMove, treeLayout, winner, type GridAlgo } from "@/lib/ml/search";

describe("grid search", () => {
  const m = parseMaze(MAZES.small);
  it("parses the maze", () => {
    expect([m.rows, m.cols, m.start]).toEqual([5, 8, 0]);
    expect(m.cells[m.goal]).toBe("G");
  });
  it("BFS, UCS and A* find the same shortest path on unit costs; A* expands no more than UCS", () => {
    const bfs = gridSearch(m, "bfs");
    const ucs = gridSearch(m, "ucs");
    const astar = gridSearch(m, "astar");
    expect(bfs.path.length).toBeGreaterThan(1);
    expect(ucs.cost).toBe(bfs.path.length - 1);
    expect(astar.cost).toBe(ucs.cost);
    expect(astar.expanded.length).toBeLessThanOrEqual(ucs.expanded.length);
    for (const r of [bfs, ucs, astar]) {
      expect(r.path[0]).toBe(m.start);
      expect(r.path.at(-1)).toBe(m.goal);
    }
  });
  it("every path step is a legal move", () => {
    for (const a of ["bfs", "dfs", "ucs", "greedy", "astar"] as GridAlgo[]) {
      const r = gridSearch(m, a);
      expect(r.path.at(-1), a).toBe(m.goal);
      for (let i = 1; i < r.path.length; i++) {
        const [p, q] = [r.path[i - 1], r.path[i]];
        const d = Math.abs(Math.floor(p / m.cols) - Math.floor(q / m.cols)) + Math.abs((p % m.cols) - (q % m.cols));
        expect(d).toBe(1);
        expect(m.cells[q]).not.toBe("#");
      }
    }
  });
  it("DFS may find a longer path than BFS", () => {
    const o = parseMaze(MAZES.trap);
    expect(gridSearch(o, "dfs").path.length - 1).toBe(25);
    expect(gridSearch(o, "bfs").path.length - 1).toBe(11);
  });
  it("UCS and A* respect terrain costs; BFS does not", () => {
    const t = parseMaze(MAZES.terrain);
    const bfs = gridSearch(t, "bfs");
    const ucs = gridSearch(t, "ucs");
    const astar = gridSearch(t, "astar");
    const costOf = (p: number[]) => p.slice(1).reduce((s, c) => s + (/[2-9]/.test(t.cells[c]) ? Number(t.cells[c]) : 1), 0);
    expect(costOf(ucs.path)).toBe(ucs.cost);
    expect(astar.cost).toBe(ucs.cost);
    expect(ucs.cost).toBe(14);
    expect(costOf(bfs.path)).toBe(28);
    expect(astar.expanded.length).toBeLessThan(ucs.expanded.length);
  });
  it("greedy can be fooled by a trap; A* stays optimal", () => {
    const t = parseMaze(MAZES.trap);
    const g = gridSearch(t, "greedy");
    const a = gridSearch(t, "astar");
    expect(g.path.length - 1).toBe(25);
    expect(a.cost).toBe(11);
    expect(a.cost).toBe(gridSearch(t, "bfs").path.length - 1);
  });
  it("no path → empty result", () => {
    const r = gridSearch(parseMaze(["S#G"]), "bfs");
    expect(r.path).toEqual([]);
    expect(r.cost).toBe(Infinity);
  });
  it("trace replays to the final expansion and path", () => {
    const r = gridSearch(m, "astar");
    const end = replay(r.trace, r.trace.length);
    expect(end.expandedOrder).toHaveLength(r.expanded.length);
    expect(end.path).toHaveLength(r.path.length);
    const lay = treeLayout(r.trace);
    expect(lay.nodes.size).toBe(r.trace.filter((e) => e.op === "add").length);
  });
});

describe("tic-tac-toe minimax", () => {
  it("rules", () => {
    expect(winner("xxx......")).toBe("x");
    expect(winner("o..o..o..")).toBe("o");
    expect(winner("xoxxoxoxo")).toBe("draw");
    expect(winner("x........")).toBeNull();
    expect(toMove(".........")).toBe("x");
    expect(toMove("x........")).toBe("o");
    expect(play(".........", 4)).toBe("....x....");
    expect(moves("xo.......")).toHaveLength(7);
  });
  it("the empty board is a draw; plain minimax visits all 549,946 game-tree nodes", () => {
    const r = minimax(".........", false, false);
    expect(r.value).toBe(0);
    expect(r.nodes).toBe(549946);
  });
  it("alpha-beta gives the same value with far fewer nodes", () => {
    const ab = minimax(".........", true, false);
    expect(ab.value).toBe(0);
    expect(ab.nodes).toBeLessThan(549946 / 10);
    for (const b of Object.values(BOARDS)) {
      const a = minimax(b, false, false);
      const c = minimax(b, true, false);
      expect(c.value).toBe(a.value);
      expect(c.nodes).toBeLessThanOrEqual(a.nodes);
    }
  });
  it("finds the winning move and the forced block", () => {
    // X: 0, 3 → X wins at 6
    const r = minimax(BOARDS.sharp, true);
    expect(r.value).toBe(1);
    expect(r.best).toBe(6);
    // O to move must block X's row 0-1-2
    expect(minimax("xx.o.....", false, false).best).toBe(2);
  });
  it("the recorded trace is a valid tree with a principal variation", () => {
    const r = minimax(BOARDS.midgame, true);
    const lay = treeLayout(r.trace);
    expect(lay.nodes.size).toBe(r.nodes);
    expect(r.nodes).toBeLessThan(400);
    const end = replay(r.trace, r.trace.length);
    expect(end.path[0]).toBe("t0");
    expect(end.pruned.size).toBeGreaterThan(0);
    // every node on the principal variation carries the root's value
    for (const id of end.path) expect(end.values.get(id)!.value).toBe(r.value);
  });
});
