import { describe, expect, it } from "vitest";
import { makeDataset, makeRng, type Pt } from "@/lib/ml/nn";
import {
  bestLeafSplit, bestSplit, boost, boostCurve, boostData, buildTree, ensembleVariance, evalPiecewise, evalSplit, findLeaf, fitRegTree1D, forestAccuracy,
  forestProbs, growForest, growSplits, growTree, impurity, leavesOf, median, oobError, predictBoost, treeAccuracy, treeDepth, treeGrid, weightedLeafImpurity,
} from "@/lib/ml/trees";

const P = (x: number, y: number, label: number): Pt => ({ x, y, label });

describe("impurity", () => {
  it("matches hand values", () => {
    expect(impurity([5, 5], "gini")).toBeCloseTo(0.5);
    expect(impurity([5, 5], "entropy")).toBeCloseTo(1);
    expect(impurity([10, 0], "entropy")).toBe(0);
    expect(impurity([3, 1], "gini")).toBeCloseTo(0.375);
    expect(impurity([3, 1], "entropy")).toBeCloseTo(0.811278, 5);
    expect(impurity([1, 1, 1], "entropy")).toBeCloseTo(Math.log2(3));
    expect(impurity([3, 1], "error")).toBeCloseTo(0.25);
    expect(impurity([0, 0], "gini")).toBe(0);
  });
});

describe("splits", () => {
  const pts = [P(-0.8, 0, 0), P(-0.6, 0.2, 0), P(-0.4, -0.1, 0), P(0.3, 0, 1), P(0.5, 0.3, 1), P(0.7, -0.2, 1)];
  it("finds the perfect split at a midpoint", () => {
    const s = bestSplit(pts, pts.map((_, i) => i), 2, "entropy")!;
    expect(s.f).toBe(0);
    expect(s.t).toBeCloseTo(-0.05);
    expect(s.gain).toBeCloseTo(1);
    expect(s.impL).toBe(0);
    expect(s.impR).toBe(0);
  });
  it("evalSplit gain = parent − weighted children", () => {
    const e = evalSplit(pts, pts.map((_, i) => i), { f: 0, t: -0.5 }, 2, "gini");
    // left {0,0}, right {0,1,1,1}: 0.5 − (4/6)(0.375) = 0.25
    expect(e.gain).toBeCloseTo(0.25);
    expect(e.nL).toBe(2);
    expect(e.nR).toBe(4);
  });
  it("greedy is myopic on XOR: no first split helps much", () => {
    const xor = [P(-0.5, -0.5, 0), P(0.5, 0.5, 0), P(-0.5, 0.5, 1), P(0.5, -0.5, 1)];
    const s = bestSplit(xor, [0, 1, 2, 3], 2, "gini")!;
    expect(s.gain).toBeCloseTo(0);
    // ...but two levels of splits solve it
    const t = buildTree(xor, { "": { f: 0, t: 0 }, L: { f: 1, t: 0 }, R: { f: 1, t: 0 } }, 2);
    expect(treeAccuracy(t, xor)).toBe(1);
  });
});

describe("trees", () => {
  const data = makeDataset("circle", 120, 0.05, 3);
  it("fully grown tree fits the training set and boxes tile the plane", () => {
    const t = growTree(data, 2, { maxDepth: 30 });
    expect(treeAccuracy(t, data)).toBe(1);
    expect(weightedLeafImpurity(t)).toBeCloseTo(0);
    const area = leavesOf(t).reduce((s, l) => s + (l.box[1] - l.box[0]) * (l.box[3] - l.box[2]), 0);
    expect(area).toBeCloseTo(4);
    const n = leavesOf(t).reduce((s, l) => s + l.idx.length, 0);
    expect(n).toBe(data.length);
  });
  it("depth cap is respected and findLeaf lands inside the leaf box", () => {
    const t = growTree(data, 2, { maxDepth: 3 });
    expect(treeDepth(t)).toBeLessThanOrEqual(3);
    const l = findLeaf(t, 0.1, -0.2);
    expect(l.box[0] <= 0.1 && 0.1 < l.box[1] && l.box[2] <= -0.2 && -0.2 < l.box[3]).toBe(true);
  });
  it("best-first step picks a split that lowers the weighted impurity by exactly its weighted gain", () => {
    const t0 = buildTree(data, {}, 2);
    const b = bestLeafSplit(data, t0, 2, "gini")!;
    const t1 = buildTree(data, { [b.path]: { f: b.s.f, t: b.s.t } }, 2);
    expect(weightedLeafImpurity(t0) - weightedLeafImpurity(t1)).toBeCloseTo(b.weighted);
  });
  it("growSplits keys are paths whose parents exist", () => {
    const s = growSplits(data, 2, { maxDepth: 4 });
    for (const k of Object.keys(s)) if (k) expect(s[k.slice(0, -1)]).toBeDefined();
  });
  it("treeGrid paints p(class 1) in [0, 1]", () => {
    const g = treeGrid(growTree(data, 2, { maxDepth: 4 }), 20, 2);
    expect(g.length).toBe(400);
    expect(Math.min(...g)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...g)).toBeLessThanOrEqual(1);
  });
});

describe("random forests", () => {
  const train = makeDataset("spiral", 160, 0.25, 4);
  const test = makeDataset("spiral", 300, 0.25, 9);
  it("is deterministic, votes sum to 1, and beats a single deep tree on noisy spirals", () => {
    const f = growForest(train, 2, { nTrees: 60, seed: 2 });
    const g = growForest(train, 2, { nTrees: 60, seed: 2 });
    expect(forestAccuracy(f.trees, test, 2)).toBe(forestAccuracy(g.trees, test, 2));
    const p = forestProbs(f.trees, 0.2, 0.1, 2);
    expect(p[0] + p[1]).toBeCloseTo(1);
    const single = treeAccuracy(growTree(train, 2, { maxDepth: 30 }), test);
    expect(forestAccuracy(f.trees, test, 2)).toBeGreaterThan(single);
  });
  it("without bootstrap or feature sampling every tree is the same tree", () => {
    const f = growForest(train, 2, { nTrees: 5, bootstrap: false, mtry: 2 });
    expect(f.trees.map((t) => leavesOf(t).length)).toEqual(new Array(5).fill(leavesOf(f.trees[0]).length));
    expect(forestAccuracy(f.trees, test, 2)).toBeCloseTo(treeAccuracy(f.trees[0], test));
  });
  it("OOB error is a sensible estimate (between 0 and 1) and bags leave ~36.8% out", () => {
    const f = growForest(train, 2, { nTrees: 40, seed: 5 });
    const e = oobError(f, train);
    expect(e).toBeGreaterThan(0);
    expect(e).toBeLessThan(0.5);
    const out = f.bags.map((b) => 1 - new Set(b).size / train.length);
    const avg = out.reduce((a, b) => a + b, 0) / out.length;
    expect(avg).toBeGreaterThan(0.33);
    expect(avg).toBeLessThan(0.41);
  });
  it("ensemble variance formula", () => {
    expect(ensembleVariance(1, 0, 4)).toBeCloseTo(0.25);
    expect(ensembleVariance(1, 1, 100)).toBeCloseTo(1);
    expect(ensembleVariance(2, 0.3, 10)).toBeCloseTo(0.6 + 0.14);
  });
});

describe("regression trees and boosting", () => {
  it("stump picks the SSE-optimal cut", () => {
    const xs = [0, 1, 2, 3, 4, 5];
    const ys = [1, 1, 1, 5, 5, 5];
    const s = fitRegTree1D(xs, ys, 1);
    expect(s.cuts).toEqual([2.5]);
    expect(s.values).toEqual([1, 5]);
    expect(evalPiecewise(s, 2.4)).toBe(1);
    expect(evalPiecewise(s, 2.5)).toBe(5);
  });
  it("depth-2 tree has ≤ 4 leaves with sorted cuts", () => {
    const { xs, ys } = boostData(40, 0.1, 2);
    const t = fitRegTree1D(xs, ys, 2, 2);
    expect(t.values.length).toBeLessThanOrEqual(4);
    expect(t.cuts.slice().sort((a, b) => a - b)).toEqual(t.cuts);
  });
  it("median", () => {
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 2, 3])).toBe(2.5);
  });
  it("squared-loss boosting: training error never rises, and stage 0 is the mean", () => {
    const { xs, ys } = boostData(40, 0.15, 3);
    const b = boost(xs, ys, { stages: 30, lr: 0.3, depth: 1 });
    expect(predictBoost(b, 0.3, 0)).toBeCloseTo(ys.reduce((a, c) => a + c, 0) / ys.length);
    const c = boostCurve(b, xs, ys);
    for (let i = 1; i < c.length; i++) expect(c[i]).toBeLessThanOrEqual(c[i - 1] + 1e-12);
    expect(c[30]).toBeLessThan(c[0] * 0.4);
  });
  it("lr = 1 with deep trees overfits: test error ends worse than its best", () => {
    const tr = boostData(30, 0.25, 4);
    const te = boostData(200, 0.25, 8);
    const b = boost(tr.xs, tr.ys, { stages: 60, lr: 1, depth: 3, minLeaf: 1 });
    const train = boostCurve(b, tr.xs, tr.ys);
    const test = boostCurve(b, te.xs, te.ys);
    expect(train[60]).toBeLessThan(0.01);
    expect(test[60]).toBeGreaterThan(Math.min(...test) * 1.2);
  });
  it("absolute loss shrugs off an outlier better than squared loss", () => {
    const { xs, ys } = boostData(40, 0.05, 6);
    const ys2 = ys.slice();
    ys2[20] += 6;
    const sq = boost(xs, ys2, { stages: 40, lr: 0.3, depth: 1, loss: "squared" });
    const ab = boost(xs, ys2, { stages: 40, lr: 0.3, depth: 1, loss: "absolute" });
    const errAt = (m: typeof sq) => Math.abs(predictBoost(m, xs[20]) - ys[20]);
    expect(errAt(ab)).toBeLessThan(errAt(sq));
  });
  it("seeded data is reproducible", () => {
    expect(boostData(10, 0.1, 1)).toEqual(boostData(10, 0.1, 1));
    expect(makeRng(1)()).toBe(makeRng(1)());
  });
});
