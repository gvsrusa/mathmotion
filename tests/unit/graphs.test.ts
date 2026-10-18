import { describe, expect, it } from "vitest";
import {
  algoFrames,
  bfs,
  chromaticNumber,
  components,
  cycleRank,
  degrees,
  dfs,
  dijkstra,
  eulerInfo,
  eulerTrail,
  greedyColoring,
  isProperColoring,
  isTree,
  kruskal,
  nextNodeId,
  pathTo,
  preset,
  shortestDistance,
  type Graph,
} from "@/lib/math/graphs";

describe("degrees & Euler", () => {
  it("Königsberg: all four land masses odd → no walk", () => {
    const g = preset("konigsberg");
    const d = degrees(g);
    expect([...d.values()].sort()).toEqual([3, 3, 3, 5]);
    expect(eulerInfo(g).kind).toBe("none");
    expect(eulerInfo(g).odd).toHaveLength(4);
    expect(eulerTrail(g)).toBeNull();
  });
  it("envelope (Haus vom Nikolaus) has an Euler path from an odd corner", () => {
    const g = preset("envelope");
    const info = eulerInfo(g);
    expect(info.kind).toBe("path");
    expect(info.odd.sort()).toEqual(["A", "B"]);
    const t = eulerTrail(g)!;
    expect(t.edges).toHaveLength(8);
    expect(new Set(t.edges).size).toBe(8);
    expect(["A", "B"]).toContain(t.nodes[0]);
    // consecutive nodes are joined by the listed edge
    t.edges.forEach((e, k) => expect([g.edges[e].a, g.edges[e].b].sort()).toEqual([t.nodes[k], t.nodes[k + 1]].sort()));
  });
  it("K5 (all degree 4) has an Euler circuit", () => {
    const g = preset("k5");
    expect(eulerInfo(g).kind).toBe("circuit");
    const t = eulerTrail(g)!;
    expect(t.nodes[0]).toBe(t.nodes[t.nodes.length - 1]);
    expect(t.edges).toHaveLength(10);
  });
  it("disconnected edges → none", () => {
    const g: Graph = { nodes: [{ id: "A", x: 0, y: 0 }, { id: "B", x: 0, y: 0 }, { id: "C", x: 0, y: 0 }, { id: "D", x: 0, y: 0 }], edges: [{ a: "A", b: "B" }, { a: "C", b: "D" }] };
    expect(eulerInfo(g).kind).toBe("none");
    expect(components(g)).toHaveLength(2);
  });
  it("directed: balanced cycle is a circuit, a chain is a path", () => {
    const n = ["A", "B", "C"].map((id) => ({ id, x: 0, y: 0 }));
    expect(eulerInfo({ nodes: n, directed: true, edges: [{ a: "A", b: "B" }, { a: "B", b: "C" }, { a: "C", b: "A" }] }).kind).toBe("circuit");
    const p = eulerInfo({ nodes: n, directed: true, edges: [{ a: "A", b: "B" }, { a: "B", b: "C" }] });
    expect(p.kind).toBe("path");
    expect(p.start).toBe("A");
    expect(eulerInfo({ nodes: n, directed: true, edges: [{ a: "A", b: "B" }, { a: "C", b: "B" }] }).kind).toBe("none");
  });
});

describe("search", () => {
  it("BFS depths on the tree preset", () => {
    const r = bfs(preset("tree"), "A");
    expect(r.order[0]).toBe("A");
    expect(r.depth.get("H")).toBe(3);
    expect(r.depth.get("C")).toBe(1);
    expect(r.order).toHaveLength(10);
  });
  it("DFS dives before it spreads", () => {
    const r = dfs(preset("tree"), "A");
    expect(r.order.slice(0, 3)).toEqual(["A", "B", "D"]);
    expect(r.order).toHaveLength(10);
  });
});

describe("Dijkstra", () => {
  it("city: Home → School is 13 via C, B, D, F", () => {
    const g = preset("city");
    // A-C 2, C-B 1, B-D 5, D-F 2, F-G 3 = 13 ; A-B 4, B-D 5 ... = 14 ; A-C-B-D-E-G = 2+1+5+2+6 = 16
    expect(shortestDistance(g, "A", "G")).toBe(13);
    const r = dijkstra(g, "A");
    expect(pathTo(r.prev, "A", "G")).toEqual(["A", "C", "B", "D", "F", "G"]);
    expect(r.dist.get("B")).toBe(3);
    // settled in non-decreasing order
    for (let i = 1; i < r.settled.length; i++) expect(r.settled[i].dist).toBeGreaterThanOrEqual(r.settled[i - 1].dist);
  });
  it("unreachable stays infinite", () => {
    const g: Graph = { nodes: [{ id: "A", x: 0, y: 0 }, { id: "B", x: 0, y: 0 }], edges: [] };
    expect(shortestDistance(g, "A", "B")).toBe(Infinity);
    expect(pathTo(dijkstra(g, "A").prev, "A", "B")).toEqual([]);
  });
  it("directed edges are one-way", () => {
    const n = ["A", "B"].map((id) => ({ id, x: 0, y: 0 }));
    expect(shortestDistance({ nodes: n, directed: true, edges: [{ a: "B", b: "A", w: 1 }] }, "A", "B")).toBe(Infinity);
  });
});

describe("MST & trees", () => {
  it("Kruskal on the city graph", () => {
    const r = kruskal(preset("city"));
    expect(r.tree).toHaveLength(6);
    // brute: edges 1(B-C),2(A-C),2(D-E),2(D-F),3(F-G),5(B-D) = 15
    expect(r.total).toBe(15);
  });
  it("tree tests", () => {
    expect(isTree(preset("tree"))).toBe(true);
    expect(isTree(preset("k5"))).toBe(false);
    expect(cycleRank(preset("k5"))).toBe(6);
    expect(cycleRank(preset("tree"))).toBe(0);
  });
});

describe("colouring", () => {
  it("chromatic numbers", () => {
    expect(chromaticNumber(preset("k5"))).toBe(5);
    expect(chromaticNumber(preset("petersen"))).toBe(3);
    expect(chromaticNumber(preset("tree"))).toBe(2);
    expect(chromaticNumber(preset("map"))).toBe(4);
    expect(chromaticNumber(preset("grid"))).toBe(2);
  });
  it("greedy is proper and ≥ χ", () => {
    for (const id of ["k5", "petersen", "tree", "map", "grid", "city"] as const) {
      const g = preset(id);
      const r = greedyColoring(g, "largest-first");
      expect(isProperColoring(g, Object.fromEntries(r.color))).toBe(true);
      expect(r.count).toBeGreaterThanOrEqual(chromaticNumber(g));
    }
  });
  it("improper colouring detected", () => {
    const g = preset("k5");
    expect(isProperColoring(g, { A: 0, B: 1, C: 2, D: 3, E: 0 })).toBe(false);
    expect(isProperColoring(g, { A: 0, B: 1, C: 2, D: 3 })).toBe(false);
  });
});

describe("frames", () => {
  it("every algorithm yields frames ending in a summary", () => {
    for (const a of ["euler", "bfs", "dfs", "dijkstra", "mst", "color"] as const) {
      const f = algoFrames(preset("city"), a, "A");
      expect(f.length).toBeGreaterThan(1);
      expect(f[f.length - 1].caption.length).toBeGreaterThan(5);
    }
  });
  it("Euler frames on the envelope number 8 edges", () => {
    const f = algoFrames(preset("envelope"), "euler");
    expect(f).toHaveLength(9);
    expect(Object.keys(f[8].edgeLabels!)).toHaveLength(8);
  });
  it("Dijkstra frame t is non-decreasing", () => {
    const f = algoFrames(preset("grid"), "dijkstra", "A");
    for (let i = 1; i < f.length; i++) expect(f[i].t!).toBeGreaterThanOrEqual(f[i - 1].t!);
  });
  it("next node id skips used letters", () => {
    expect(nextNodeId(preset("envelope"))).toBe("F");
  });
});
