import { describe, expect, it } from "vitest";
import { dirichlet, gcnForward, gcnGrads, gcnInit, gcnStep, hopsFrom, makeGraph, normAdj, spread, spreadLayers, wlColours } from "@/lib/ml/graphs-ml";

describe("message passing", () => {
  it("mean adjacency rows sum to 1; gcn is symmetric", () => {
    const g = makeGraph("friends");
    for (const r of normAdj(g, "mean")) expect(r.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    const S = normAdj(g, "gcn");
    expect(S[3][10]).toBeCloseTo(S[10][3], 12);
  });
  it("one layer = average of self and neighbours", () => {
    const g = makeGraph("ring");
    const L = spreadLayers(g, g.x0, 1);
    // node 2 (index 1) averages nodes 0, 1, 2: orange share 1/3
    expect(L[1][1][1]).toBeCloseTo(1 / 3, 12);
    expect(L[1][4][1]).toBe(0);
  });
  it("signal reaches exactly the k-hop neighbourhood", () => {
    const g = makeGraph("friends");
    const d = hopsFrom(g, 0);
    const L = spreadLayers(g, g.x0, 4);
    for (let k = 0; k <= 4; k++) for (let i = 0; i < g.n; i++) expect(L[k][i][1] > 1e-12).toBe(d[i] <= k);
  });
  it("over-smoothing: spread and Dirichlet energy decay towards 0", () => {
    const g = makeGraph("friends");
    const L = spreadLayers(g, g.x0, 400);
    expect(spread(L[400])).toBeLessThan(spread(L[0]) * 1e-4);
    expect(dirichlet(g, L[30])).toBeLessThan(dirichlet(g, L[1]));
    // fixed point of D̃⁻¹(A+I): every node equals the degree-weighted average of X
    const deg = normAdj(g, "mean").map((r) => 1 / r.find((v) => v > 0)!);
    const tot = deg.reduce((a, b) => a + b, 0);
    const want = g.x0.reduce((s, r, i) => s + (r[1] * deg[i]) / tot, 0);
    expect(L[400][7][1]).toBeCloseTo(want, 3);
    expect(L[400][0][1]).toBeCloseTo(want, 3);
  });
  it("1-WL cannot tell the ring's nodes apart; molecule atom types refine", () => {
    expect(wlColours(makeGraph("ring"))).toBe(1);
    const m = makeGraph("molecule");
    expect(wlColours(m, m.group)).toBeGreaterThanOrEqual(5);
  });
});

describe("GCN", () => {
  it("gradients match finite differences", () => {
    const g = makeGraph("friends");
    const A = normAdj(g, "gcn");
    const s = gcnInit(g.n, 4, 2);
    const labels = new Array(g.n).fill(-1);
    labels[0] = 0; labels[13] = 1; labels[5] = 0;
    const { dW1, dW2 } = gcnGrads(A, s, labels, 0);
    const h = 1e-5;
    const L = () => gcnGrads(A, s, labels, 0).loss;
    for (const [W, G, i, j] of [[s.W1, dW1, 0, 1], [s.W1, dW1, 9, 2], [s.W2, dW2, 1, 0], [s.W2, dW2, 3, 1]] as const) {
      const old = W[i][j];
      W[i][j] = old + h; const up = L();
      W[i][j] = old - h; const dn = L();
      W[i][j] = old;
      expect(G[i][j]).toBeCloseTo((up - dn) / (2 * h), 5);
    }
  });
  it("two labels classify both friend groups", () => {
    const g = makeGraph("friends");
    const A = normAdj(g, "gcn");
    const s = gcnInit(g.n, 4, 1);
    const labels = new Array(g.n).fill(-1);
    labels[0] = 0; labels[13] = 1;
    for (let e = 0; e < 200; e++) gcnStep(A, s, labels);
    const Y = gcnForward(A, s).Y;
    const acc = Y.filter((p, i) => (p[1] > 0.5 ? 1 : 0) === g.group[i]).length / g.n;
    expect(acc).toBeGreaterThanOrEqual(12 / 14);
  });
});
