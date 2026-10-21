import { describe, expect, it } from "vitest";
import { makeRng } from "@/lib/ml/nn";
import {
  agglomerate, assign, badInit, bestInertia, cutAt, cutK, dbscan, dendroLayout, eStep, ellipseOf, em, gaussAt, inertia, kmeansPP, labelsAfter, lloyd, logGauss, logLik,
  makeClusters, mStep, pairAgreement, randomInit, silhouette, update, type Gauss,
} from "@/lib/ml/cluster";

const pts = [
  { x: 0, y: 0 }, { x: 0.1, y: 0 }, { x: 0, y: 0.1 },
  { x: 1, y: 1 }, { x: 0.9, y: 1 }, { x: 1, y: 0.9 },
];

describe("k-means", () => {
  it("assign / update / inertia by hand", () => {
    const c = [{ x: 0, y: 0 }, { x: 1, y: 1 }];
    const l = assign(pts, c);
    expect(l).toEqual([0, 0, 0, 1, 1, 1]);
    const u = update(pts, l, c);
    expect(u[0].x).toBeCloseTo(0.1 / 3);
    expect(u[1].y).toBeCloseTo(2.9 / 3);
    // inertia at the means: each triangle contributes 2·(0.1/3)²·… computed directly
    const I = inertia(pts, l, u);
    const tri = [{ x: 0, y: 0 }, { x: 0.1, y: 0 }, { x: 0, y: 0.1 }].reduce((s, p) => s + (p.x - 0.1 / 3) ** 2 + (p.y - 0.1 / 3) ** 2, 0);
    expect(I).toBeCloseTo(2 * tri);
  });
  it("empty cluster keeps its centre", () => {
    const c = [{ x: 0, y: 0 }, { x: 5, y: 5 }, { x: -5, y: -5 }];
    const u = update(pts, assign(pts, c), c);
    expect(u[2]).toEqual({ x: -5, y: -5 });
  });
  it("Lloyd never increases inertia and converges", () => {
    const data = makeClusters("blobs", 90, 2);
    for (let s = 1; s < 6; s++) {
      const r = lloyd(data, randomInit(data, 3, makeRng(s)));
      for (let i = 1; i < r.history.length; i++) expect(r.history[i]).toBeLessThanOrEqual(r.history[i - 1] + 1e-12);
      expect(r.iters).toBeLessThan(100);
    }
  });
  it("k-means++ finds the 3 blobs", () => {
    const data = makeClusters("blobs", 90, 2);
    const r = lloyd(data, kmeansPP(data, 3, makeRng(4)));
    expect(pairAgreement(r.labels, data.map((p) => p.label))).toBeGreaterThan(0.97);
  });
  it("a bad start gets stuck in a worse local minimum", () => {
    const data = makeClusters("blobs", 90, 2);
    // two centres inside the bottom blob, one in the middle of the top two
    const bad = lloyd(data, [{ x: -0.05, y: -0.5 }, { x: 0.05, y: -0.5 }, { x: 0, y: 0.45 }]);
    const good = bestInertia(data, 3, 5, 1);
    expect(inertia(data, bad.labels, bad.cents)).toBeGreaterThan(good * 2);
  });
  it("badInit is a trap for Lloyd on blobs", () => {
    for (const name of ["blobs", "four"] as const) {
      const data = makeClusters(name, 90, 2);
      const k = name === "blobs" ? 3 : 4;
      const init = badInit(data, k, 2);
      expect(init.length).toBe(k);
      const r = lloyd(data, init);
      expect(inertia(data, r.labels, r.cents)).toBeGreaterThan(bestInertia(data, k, 5, 2) * 1.5);
    }
  });
  it("elbow: inertia falls with k", () => {
    const data = makeClusters("four", 80, 3);
    const v = [1, 2, 3, 4, 5].map((k) => bestInertia(data, k, 4, 2));
    for (let i = 1; i < v.length; i++) expect(v[i]).toBeLessThan(v[i - 1]);
    expect(v[3] / v[2]).toBeLessThan(0.6); // big drop at the true k = 4
    expect(v[4] / v[3]).toBeGreaterThan(0.6);
  });
  it("silhouette is high for separated blobs", () => {
    const data = makeClusters("blobs", 60, 2);
    expect(silhouette(data, data.map((p) => p.label))).toBeGreaterThan(0.6);
  });
});

describe("Gaussian mixtures", () => {
  it("logGauss of the standard normal at 0", () => {
    const g: Gauss = { w: 1, mx: 0, my: 0, sxx: 1, sxy: 0, syy: 1 };
    expect(logGauss(g, 0, 0)).toBeCloseTo(-Math.log(2 * Math.PI));
    expect(logGauss(g, 1, 0)).toBeCloseTo(-Math.log(2 * Math.PI) - 0.5);
  });
  it("responsibilities sum to 1", () => {
    const r = eStep(pts, gaussAt([{ x: 0, y: 0 }, { x: 1, y: 1 }]));
    for (const row of r) expect(row[0] + row[1]).toBeCloseTo(1);
    expect(r[0][0]).toBeGreaterThan(0.99);
  });
  it("EM log-likelihood is non-decreasing", () => {
    const data = makeClusters("stretched", 90, 3);
    const { history } = em(data, gaussAt(randomInit(data, 3, makeRng(2))), 40, 1e-4);
    for (let i = 1; i < history.length; i++) expect(history[i]).toBeGreaterThanOrEqual(history[i - 1] - 1e-9);
  });
  it("M-step weights sum to 1 and recover a single Gaussian's moments", () => {
    const data = makeClusters("blobs", 90, 2);
    const one = mStep(data, data.map(() => [1]), gaussAt([{ x: 0, y: 0 }]), 0);
    const mx = data.reduce((s, p) => s + p.x, 0) / data.length;
    expect(one[0].w).toBeCloseTo(1);
    expect(one[0].mx).toBeCloseTo(mx);
    const two = mStep(data, eStep(data, gaussAt([{ x: -0.5, y: 0 }, { x: 0.5, y: 0 }])), gaussAt([{ x: -0.5, y: 0 }, { x: 0.5, y: 0 }]));
    expect(two[0].w + two[1].w).toBeCloseTo(1);
  });
  it("collapse onto one point blows the likelihood up without a variance floor", () => {
    const data = makeClusters("blobs", 60, 2);
    const g: Gauss[] = [...gaussAt([{ x: 0, y: 0 }], 0.6).map((c) => ({ ...c, w: 0.9 })), { w: 0.1, mx: data[0].x, my: data[0].y, sxx: 1e-8, sxy: 0, syy: 1e-8 }];
    expect(logLik(data, g)).toBeGreaterThan(logLik(data, [{ ...g[0], w: 1 }]));
  });
  it("ellipse axes are sqrt of eigenvalues, angle of the main axis", () => {
    const e = ellipseOf({ w: 1, mx: 0, my: 0, sxx: 4, sxy: 0, syy: 1 });
    expect(e.rx).toBeCloseTo(2);
    expect(e.ry).toBeCloseTo(1);
    expect(e.angle).toBeCloseTo(0);
    const d = ellipseOf({ w: 1, mx: 0, my: 0, sxx: 2, sxy: 1, syy: 2 }, 2);
    expect(d.rx).toBeCloseTo(2 * Math.sqrt(3));
    expect(d.ry).toBeCloseTo(2);
    expect(d.angle).toBeCloseTo(Math.PI / 4);
  });
});

describe("hierarchical clustering", () => {
  const line = [{ x: 0, y: 0 }, { x: 0.1, y: 0 }, { x: 0.3, y: 0 }, { x: 1, y: 0 }];
  it("single linkage heights by hand", () => {
    const m = agglomerate(line, "single");
    expect(m.map((v) => +v.h.toFixed(6))).toEqual([0.1, 0.2, 0.7]);
    expect(m[0]).toMatchObject({ a: 0, b: 1, size: 2 });
    expect(m[2].size).toBe(4);
  });
  it("complete and average linkage heights by hand", () => {
    expect(agglomerate(line, "complete").map((v) => +v.h.toFixed(6))).toEqual([0.1, 0.3, 1]);
    // average: {0,1}–2 = (0.3 + 0.2)/2 = 0.25; {0,1,2}–3 = (1 + 0.9 + 0.7)/3
    expect(agglomerate(line, "average").map((v) => +v.h.toFixed(6))).toEqual([0.1, 0.25, +(2.6 / 3).toFixed(6)]);
  });
  it("Ward: h²/2 is the increase in within-cluster SS", () => {
    const m = agglomerate(line, "ward");
    expect(m[0].h).toBeCloseTo(0.1);
    // merge {0, 0.1} with {0.3}: Δ = (2·1/3)(0.3 − 0.05)² = 0.0416667
    expect(m[1].h ** 2 / 2).toBeCloseTo((2 / 3) * 0.25 ** 2);
  });
  it("heights are non-decreasing; cuts give the right counts", () => {
    const data = makeClusters("blobs", 45, 2);
    for (const l of ["single", "complete", "average", "ward"] as const) {
      const m = agglomerate(data, l);
      expect(m.length).toBe(44);
      for (let i = 1; i < m.length; i++) expect(m[i].h).toBeGreaterThanOrEqual(m[i - 1].h - 1e-12);
      expect(new Set(cutK(m, 45, 3)).size).toBe(3);
      expect(new Set(cutAt(m, 45, -1)).size).toBe(45);
      expect(new Set(cutAt(m, 45, 99)).size).toBe(1);
    }
    expect(pairAgreement(cutK(agglomerate(data, "ward"), 45, 3), data.map((p) => p.label))).toBeGreaterThan(0.95);
  });
  it("single linkage chains across a bridge; Ward does not", () => {
    const data = makeClusters("bridge", 80, 2);
    const truth = data.map((p) => (p.label === 2 ? (p.x < 0 ? 0 : 1) : p.label));
    const single = cutK(agglomerate(data, "single"), 80, 2);
    const ward = cutK(agglomerate(data, "ward"), 80, 2);
    expect(pairAgreement(ward, truth)).toBeGreaterThan(pairAgreement(single, truth));
  });
  it("layout puts every leaf once and parents between children", () => {
    const m = agglomerate(line, "average");
    const { order, x } = dendroLayout(m, 4);
    expect(order.slice().sort()).toEqual([0, 1, 2, 3]);
    m.forEach((v, i) => expect(x[4 + i]).toBeCloseTo((x[v.a] + x[v.b]) / 2));
    expect(labelsAfter(m, 4, 1)).toEqual([0, 0, 1, 2]);
  });
});

describe("DBSCAN", () => {
  it("core, border and noise", () => {
    const p = [{ x: 0, y: 0 }, { x: 0.1, y: 0 }, { x: 0.2, y: 0 }, { x: 0.36, y: 0 }, { x: 2, y: 2 }];
    const r = dbscan(p, 0.15, 3);
    expect(r.core).toEqual([false, true, false, false, false]);
    expect(r.labels).toEqual([0, 0, 0, -1, -1]);
  });
  it("finds the two moons that k-means cannot", () => {
    const data = makeClusters("moons", 160, 1);
    const truth = data.map((p) => p.label);
    const d = dbscan(data, 0.18, 4);
    const km = lloyd(data, kmeansPP(data, 2, makeRng(3)));
    expect(pairAgreement(d.labels, truth)).toBeGreaterThan(pairAgreement(km.labels, truth));
  });
  it("ε too small → all noise; ε huge → one cluster", () => {
    const data = makeClusters("blobs", 60, 2);
    expect(dbscan(data, 0.001, 3).labels.every((l) => l === -1)).toBe(true);
    expect(new Set(dbscan(data, 5, 3).labels)).toEqual(new Set([0]));
  });
});
