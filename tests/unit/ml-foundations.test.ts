import { describe, expect, it } from "vitest";
import * as F from "@/lib/ml/foundations";

describe("linear algebra", () => {
  it("solves a pivot-needing system", () => {
    const x = F.solve([[0, 2, 1], [1, 1, 0], [3, 0, 1]], [5, 3, 6]);
    expect(x[0]).toBeCloseTo(1.4, 10);
    expect(x[1]).toBeCloseTo(1.6, 10);
    expect(x[2]).toBeCloseTo(1.8, 10);
  });
});

describe("losses", () => {
  it("regression losses and their pulls", () => {
    expect(F.regLoss("mse", -3)).toBe(9);
    expect(F.regLoss("mae", -3)).toBe(3);
    expect(F.regLoss("huber", 0.5, 1)).toBe(0.125);
    expect(F.regLoss("huber", 3, 1)).toBe(2.5);
    expect(F.regLossGrad("huber", 3, 1)).toBe(1);
    expect(F.regLossGrad("mse", 3)).toBe(6);
    // Huber is continuous and C¹ at |r| = δ
    expect(F.regLoss("huber", 1.0000001, 1)).toBeCloseTo(F.regLoss("huber", 0.9999999, 1), 6);
  });
  it("classification losses on the margin", () => {
    expect(F.clsLoss("zeroOne", -0.1)).toBe(1);
    expect(F.clsLoss("zeroOne", 0.1)).toBe(0);
    expect(F.clsLoss("hinge", 0.25)).toBe(0.75);
    expect(F.clsLoss("hinge", 2)).toBe(0);
    expect(F.clsLoss("log", 0)).toBeCloseTo(Math.LN2, 12);
    expect(F.clsLoss("log", -800)).toBeCloseTo(800, 6); // stable
    // hinge upper-bounds 0-1 loss
    for (const m of [-2, -0.5, 0, 0.5, 2]) expect(F.clsLoss("hinge", m)).toBeGreaterThanOrEqual(F.clsLoss("zeroOne", m));
  });
  it("robust line fits resist an outlier, least squares does not", () => {
    const x = [0, 1, 2, 3, 4, 5];
    const y = x.map((v) => 1 + 0.5 * v);
    y[5] = 30; // outlier
    const ls = F.fitLineMSE(x, y);
    const lad = F.fitLineMAE(x, y);
    const hub = F.fitLineHuber(x, y, 1);
    expect(lad.b).toBeCloseTo(0.5, 9);
    expect(lad.a).toBeCloseTo(1, 9);
    expect(ls.b).toBeGreaterThan(3);
    expect(Math.abs(hub.b - 0.5)).toBeLessThan(Math.abs(ls.b - 0.5));
    // Huber optimality: Σ ψ(r) = 0 and Σ ψ(r) x = 0
    const r = x.map((v, i) => y[i] - (hub.a + hub.b * v));
    expect(r.reduce((s, v) => s + F.regLossGrad("huber", v, 1), 0)).toBeCloseTo(0, 6);
    expect(r.reduce((s, v, i) => s + F.regLossGrad("huber", v, 1) * x[i], 0)).toBeCloseTo(0, 6);
  });
});

describe("polynomials and bias–variance", () => {
  it("Legendre recurrence", () => {
    const p = F.legendre(0.5, 3);
    expect(p[2]).toBeCloseTo(-0.125, 12);
    expect(p[3]).toBeCloseTo(-0.4375, 12);
  });
  it("fits a cubic exactly", () => {
    const x = F.grid(9);
    const f = (v: number) => 1 - 2 * v + 0.5 * v ** 3;
    const c = F.polyFit(x, x.map(f), 3);
    expect(F.polyEval(c, 0.3)).toBeCloseTo(f(0.3), 6);
  });
  it("decomposition: bias falls, variance rises, test error is U-shaped", () => {
    const r = [0, 1, 3, 6, 10].map((d) => F.biasVariance(d, { trials: 60 }));
    expect(r[0].bias2).toBeGreaterThan(r[2].bias2);
    expect(r[4].variance).toBeGreaterThan(r[2].variance);
    expect(r[2].test).toBeLessThan(r[0].test);
    expect(r[2].test).toBeLessThan(r[4].test);
    expect(r[4].train).toBeLessThan(r[2].train); // training error keeps falling
    for (const v of r) expect(v.test).toBeCloseTo(v.bias2 + v.variance + v.noise2, 12);
  });
  it("sampleData is reproducible and stratified", () => {
    const a = F.sampleData(F.makeRng(1), 10, 0.3);
    const b = F.sampleData(F.makeRng(1), 10, 0.3);
    expect(a).toEqual(b);
    a.x.forEach((v, i) => {
      expect(v).toBeGreaterThan(-1 + (2 * i) / 10 - 1e-9);
      expect(v).toBeLessThan(-1 + (2 * (i + 1)) / 10 + 1e-9);
    });
  });
});

describe("cross-validation", () => {
  it("folds are balanced and cover every point once", () => {
    const f = F.foldAssign(10, 3, F.permutation(10, F.makeRng(2)));
    const counts = [0, 1, 2].map((k) => f.filter((v) => v === k).length).sort();
    expect(counts).toEqual([3, 3, 4]);
  });
  it("leave-one-out has n scores", () => {
    const d = F.sampleData(F.makeRng(4), 12, 0.3);
    const cv = F.cvPoly(d.x, d.y, 2, F.foldAssign(12, 12), 12);
    expect(cv.scores.length).toBe(12);
    expect(cv.mean).toBeGreaterThan(0);
  });
});

describe("classification metrics", () => {
  const scores = [0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2];
  const labels = [1, 1, 0, 1, 0, 0, 1, 0];
  it("confusion matrix and rates", () => {
    const c = F.confusion(scores, labels, 0.6);
    expect(c).toEqual({ tp: 3, fp: 1, tn: 3, fn: 1 });
    const r = F.rates(c);
    expect(r.precision).toBe(0.75);
    expect(r.recall).toBe(0.75);
    expect(r.fpr).toBe(0.25);
    expect(r.accuracy).toBe(0.75);
    expect(r.f1).toBe(0.75);
  });
  it("trapezoid ROC area equals the rank (Mann–Whitney) AUC", () => {
    const roc = F.rocCurve(scores, labels);
    expect(roc[0]).toEqual([0, 0]);
    expect(roc[roc.length - 1]).toEqual([1, 1]);
    expect(F.trapezoid(roc)).toBeCloseTo(F.aucRank(scores, labels), 12);
    expect(F.aucRank(scores, labels)).toBe(0.75);
    const g = F.makeScores(F.makeRng(3), 40, 60, 1.2);
    // ties: round scores so many tie
    const s2 = g.scores.map((v) => Math.round(v * 2) / 2);
    expect(F.trapezoid(F.rocCurve(s2, g.labels))).toBeCloseTo(F.aucRank(s2, g.labels), 12);
  });
  it("average precision", () => {
    // ranks: + + − + − − + −  → precisions at hits 1, 1, 3/4, 4/7; each recall step 1/4
    expect(F.averagePrecision(scores, labels)).toBeCloseTo((1 + 1 + 0.75 + 4 / 7) / 4, 12);
  });
});

describe("double descent", () => {
  it("interpolates past p = n and the test error peaks near p = n", () => {
    const tr = F.sampleData(F.makeRng(4), 12, 0.3);
    const banks = [0, 1, 2, 3, 4, 5, 6, 7].map((s) => F.randomWaves(F.makeRng(100 + s), 120, 10));
    const dd = F.ddSweep(tr.x, tr.y, banks, 120, 0, F.grid(100));
    const at = (p: number) => dd[p - 1];
    expect(at(30).train).toBeLessThan(1e-12);
    expect(at(12).test).toBeGreaterThan(10 * at(6).test);
    expect(at(120).test).toBeLessThan(at(6).test); // second descent beats the classical sweet spot here
    const ridge = F.ddSweep(tr.x, tr.y, banks, 20, 0.1, F.grid(100));
    expect(ridge[11].test).toBeLessThan(at(12).test / 10); // ridge removes the spike
  });
  it("min-norm: both branches agree with ridge", () => {
    const Phi = [[1, 2, 0], [0, 1, 1]];
    const y = [1, 2];
    const w = F.minNormFit(Phi, y, 1e-12);
    expect(Phi[0].reduce((s, v, k) => s + v * w[k], 0)).toBeCloseTo(1, 8);
    expect(Phi[1].reduce((s, v, k) => s + v * w[k], 0)).toBeCloseTo(2, 8);
    // min-norm ⇒ w lies in the row space: w ⟂ null(Φ) = span(2, −1, 1)
    expect(2 * w[0] - w[1] + w[2]).toBeCloseTo(0, 8);
  });
});

describe("k-NN and splits", () => {
  it("1-NN memorises its training set", () => {
    const b = F.makeBlobs(F.makeRng(5), 40);
    expect(F.knnAccuracy(b.pts, b.lab, b.pts, b.lab, 1)).toBe(1);
  });
  it("split sizes", () => {
    const s = F.splitIdx(F.permutation(50, F.makeRng(1)), 0.6, 0.2);
    expect([s.train.length, s.val.length, s.test.length]).toEqual([30, 10, 10]);
  });
});

describe("shattering", () => {
  const tri: F.P2[] = [[0, 0], [1, 0], [0.4, 0.9]];
  const square: F.P2[] = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const diamond: F.P2[] = [[0, 1], [1, 0], [0, -1], [-1, 0]];
  it("a line shatters 3 points in general position", () => {
    expect(F.shatter(tri, "line").shattered).toBe(true);
  });
  it("a line cannot shatter 4 points (XOR labelling fails)", () => {
    const s = F.shatter(square, "line");
    expect(s.shattered).toBe(false);
    expect(s.realised).toBe(14); // the two diagonal labellings fail
    expect(F.separateLine([square[0], square[2]], [square[1], square[3]])).toBeNull();
  });
  it("triangle + interior point: interior-alone labelling fails", () => {
    const pts: F.P2[] = [...tri, [0.45, 0.3]];
    const s = F.shatter(pts, "line");
    expect(s.realised).toBe(14);
  });
  it("collinear triples cannot be shattered by a line", () => {
    expect(F.shatter([[0, 0], [1, 0], [2, 0]], "line").realised).toBe(6);
  });
  it("separating half-plane really separates", () => {
    const h = F.separateLine([[0, 0], [0.4, 0.9]], [[1, 0]])!;
    expect(h).not.toBeNull();
    const pr = (p: F.P2) => h.u[0] * p[0] + h.u[1] * p[1] - h.c;
    expect(pr([0, 0])).toBeGreaterThan(0);
    expect(pr([0.4, 0.9])).toBeGreaterThan(0);
    expect(pr([1, 0])).toBeLessThan(0);
  });
  it("rectangles shatter a diamond of 4 but not a square's 4 corners + centre", () => {
    expect(F.shatter(diamond, "rect").shattered).toBe(true);
    expect(F.shatter([...diamond, [0, 0]], "rect").shattered).toBe(false);
    expect(F.shatter(square, "rect").shattered).toBe(false);
  });
  it("Sauer–Shelah and PAC sample size", () => {
    expect(F.sauer(4, 3)).toBe(15);
    expect(F.sauer(3, 3)).toBe(8);
    expect(F.pacFinite(1000, 0.1, 0.05)).toBe(100);
  });
});
