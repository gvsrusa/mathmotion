import { describe, expect, it } from "vitest";
import {
  ACTIVATIONS, accuracy, applyUpdate, classify, cloneNet, createNet, featurize, forward, gradCheck, gridEval, gridPoint,
  makeCurve, makeDataset, makeOptimizer, makeRegression, makeRng, meanLoss, paramCount, predict, randn, softmax, splitData,
  trainBatch, trainEpoch, zeroGrads, type ActName, type DatasetName, type LossName,
} from "@/lib/ml/nn";
import { TrainerEngine, snapshotBuffers } from "@/lib/ml/trainer";

const ACTS: ActName[] = ["relu", "leaky", "tanh", "sigmoid", "gelu", "linear"];

describe("rng", () => {
  it("is deterministic per seed and uniform-ish", () => {
    const a = makeRng(42);
    const b = makeRng(42);
    const xs = Array.from({ length: 2000 }, () => a());
    expect(xs.slice(0, 5)).toEqual(Array.from({ length: 5 }, () => b()));
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...xs)).toBeLessThan(1);
    expect(xs.reduce((s, v) => s + v, 0) / xs.length).toBeCloseTo(0.5, 1);
    expect(makeRng(1)()).not.toBe(makeRng(2)());
  });
  it("randn has mean ≈ 0 and variance ≈ 1", () => {
    const r = makeRng(7);
    const xs = Array.from({ length: 20000 }, () => randn(r));
    const m = xs.reduce((s, v) => s + v, 0) / xs.length;
    const v = xs.reduce((s, x) => s + (x - m) ** 2, 0) / xs.length;
    expect(Math.abs(m)).toBeLessThan(0.03);
    expect(v).toBeCloseTo(1, 1);
  });
});

describe("activations", () => {
  it("derivatives match finite differences", () => {
    for (const k of ACTS)
      for (const x of [-2.3, -0.7, 0.4, 1.9]) {
        const { f, df } = ACTIVATIONS[k];
        const num = (f(x + 1e-6) - f(x - 1e-6)) / 2e-6;
        expect(df(x), `${k}'(${x})`).toBeCloseTo(num, 5);
      }
  });
  it("known values", () => {
    expect(ACTIVATIONS.relu.f(-3)).toBe(0);
    expect(ACTIVATIONS.leaky.f(-1)).toBeCloseTo(-0.01);
    expect(ACTIVATIONS.sigmoid.f(0)).toBe(0.5);
    expect(ACTIVATIONS.gelu.f(0)).toBe(0);
    expect(ACTIVATIONS.gelu.f(3)).toBeCloseTo(2.996, 2);
  });
  it("softmax sums to 1 and is shift-invariant", () => {
    const p = softmax([1, 2, 3]);
    expect(p.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 6);
    const q = softmax([1001, 1002, 1003]);
    for (let i = 0; i < 3; i++) expect(q[i]).toBeCloseTo(p[i], 6);
    expect(p[2]).toBeCloseTo(Math.exp(3) / (Math.exp(1) + Math.exp(2) + Math.exp(3)), 6);
  });
});

describe("network", () => {
  it("has the right shapes and parameter count", () => {
    const n = createNet({ inputs: 2, hidden: [4, 3], outputs: 1, seed: 3 });
    expect(n.sizes).toEqual([2, 4, 3, 1]);
    expect(n.W.map((w) => w.length)).toEqual([8, 12, 3]);
    expect(paramCount(n)).toBe(8 + 4 + 12 + 3 + 3 + 1);
    expect(n.acts).toEqual(["tanh", "tanh", "sigmoid"]);
    expect(createNet({ inputs: 2, hidden: [], outputs: 3 }).acts).toEqual(["linear"]);
  });
  it("forward computes a hand-checked 2-2-1 network", () => {
    const n = createNet({ inputs: 2, hidden: [2], outputs: 1, activation: "relu", output: "linear" });
    n.W[0].set([1, -1, 0.5, 0.5]);
    n.b[0].set([0, -0.25]);
    n.W[1].set([2, -3]);
    n.b[1].set([0.1]);
    // h = relu([1·1 − 1·2, 0.5·1 + 0.5·2 − 0.25]) = [0, 1.25]; y = 2·0 − 3·1.25 + 0.1 = −3.65
    expect(predict(n, [1, 2])[0]).toBeCloseTo(-3.65, 6);
  });
  it("is deterministic for a seed", () => {
    const a = createNet({ inputs: 2, hidden: [5], outputs: 1, seed: 9 });
    const b = createNet({ inputs: 2, hidden: [5], outputs: 1, seed: 9 });
    expect(Array.from(a.W[0])).toEqual(Array.from(b.W[0]));
    expect(Array.from(createNet({ inputs: 2, hidden: [5], outputs: 1, seed: 10 }).W[0])).not.toEqual(Array.from(a.W[0]));
  });
  it("He init has variance ≈ 2/fan-in", () => {
    const n = createNet({ inputs: 200, hidden: [200], outputs: 1, activation: "relu", seed: 4 });
    const w = n.W[0];
    const v = w.reduce((s, x) => s + x * x, 0) / w.length;
    expect(v).toBeCloseTo(2 / 200, 3);
  });
});

describe("backprop: gradient check vs central differences", () => {
  const cases: [LossName, ActName, number, number | number[]][] = [
    ["mse", "tanh", 1, 0.7],
    ["bce", "sigmoid", 1, 1],
    ["softmax-ce", "relu", 3, 2],
    ["mse", "gelu", 2, [0.3, -0.4]],
    ["bce", "leaky", 1, 0],
  ];
  for (const [loss, act, outs, y] of cases)
    it(`${loss} with ${act} hidden units`, () => {
      const n = createNet({ inputs: 3, hidden: [5, 4], outputs: outs, activation: act, output: loss === "softmax-ce" ? "linear" : loss === "bce" ? "sigmoid" : "tanh", seed: 11 });
      const err = gradCheck(n, [0.3, -0.8, 0.55], y, loss);
      expect(err).toBeLessThan(2e-2);
    });
  it("every hidden activation passes", () => {
    for (const act of ACTS) {
      const n = createNet({ inputs: 2, hidden: [3], outputs: 1, activation: act, seed: 5 });
      expect(gradCheck(n, [0.4, -0.2], 1, "bce"), act).toBeLessThan(2e-2);
    }
  });
  it("a deliberately wrong gradient fails the check", () => {
    const n = createNet({ inputs: 2, hidden: [3], outputs: 1, seed: 5 });
    // swap in a wrong derivative for tanh: the check must notice
    const real = ACTIVATIONS.tanh.df;
    ACTIVATIONS.tanh.df = () => 1;
    try {
      expect(gradCheck(n, [0.9, -0.7], 1, "bce")).toBeGreaterThan(0.05);
    } finally {
      ACTIVATIONS.tanh.df = real;
    }
  });
  it("dropout masks the gradient of dropped units", () => {
    const n = createNet({ inputs: 2, hidden: [8], outputs: 1, seed: 2 });
    const c = forward(n, [0.5, 0.5], 0.5, makeRng(3));
    const m = c.mask[1]!;
    expect(m.some((v) => v === 0)).toBe(true);
    expect(m.every((v) => v === 0 || v === 2)).toBe(true);
    for (let i = 0; i < 8; i++) if (m[i] === 0) expect(Math.abs(c.a[1][i])).toBe(0);
  });
});

describe("optimizers & regularization", () => {
  it("SGD step equals −lr·g; L2 adds lr·λ·w", () => {
    const n = createNet({ inputs: 1, hidden: [], outputs: 1, output: "linear", seed: 1 });
    n.W[0][0] = 2;
    n.b[0][0] = 0;
    const g = zeroGrads(n);
    g.W[0][0] = 0.5;
    applyUpdate(n, g, makeOptimizer({ kind: "sgd", lr: 0.1 }), { l2: 0.2 });
    expect(n.W[0][0]).toBeCloseTo(2 - 0.1 * (0.5 + 0.2 * 2), 6);
  });
  it("first Adam step moves each parameter by ≈ lr·sign(g)", () => {
    const n = createNet({ inputs: 2, hidden: [], outputs: 1, output: "linear", seed: 1 });
    const before = Array.from(n.W[0]);
    const g = zeroGrads(n);
    g.W[0].set([3, -0.001]);
    applyUpdate(n, g, makeOptimizer({ kind: "adam", lr: 0.01 }));
    expect(n.W[0][0] - before[0]).toBeCloseTo(-0.01, 4);
    expect(n.W[0][1] - before[1]).toBeCloseTo(0.01, 3);
  });
  it("momentum accumulates velocity", () => {
    const n = createNet({ inputs: 1, hidden: [], outputs: 1, output: "linear" });
    n.W[0][0] = 0;
    const o = makeOptimizer({ kind: "momentum", lr: 0.1, beta: 0.9 });
    const g = zeroGrads(n);
    g.W[0][0] = 1;
    applyUpdate(n, g, o);
    applyUpdate(n, g, o);
    expect(n.W[0][0]).toBeCloseTo(-0.1 - 0.19, 6);
  });
  it("L1 drives useless weights to exactly zero", () => {
    const pts = makeDataset("linear", 200, 0, 3);
    const X = pts.map((p) => featurize(p.x, p.y, ["x", "y", "sinx", "x2"]));
    const Y = pts.map((p) => p.label);
    const n = createNet({ inputs: 4, hidden: [], outputs: 1, seed: 1 });
    const o = makeOptimizer({ kind: "sgd", lr: 0.1 });
    const rng = makeRng(1);
    for (let e = 0; e < 150; e++) trainEpoch(n, X, Y, o, { loss: "bce", l1: 0.03, rng });
    expect(Array.from(n.W[0]).filter((w) => w === 0).length).toBeGreaterThanOrEqual(1);
    expect(accuracy(n, X, Y)).toBeGreaterThan(0.9);
  });
});

describe("datasets", () => {
  const names: DatasetName[] = ["circle", "rings", "xor", "spiral", "moons", "gauss", "blobs", "linear"];
  it("are seeded, in range and balanced", () => {
    for (const k of names) {
      const a = makeDataset(k, 120, 0.1, 5);
      expect(a, k).toEqual(makeDataset(k, 120, 0.1, 5));
      expect(a).toHaveLength(120);
      for (const p of a) {
        expect(Math.abs(p.x)).toBeLessThanOrEqual(1);
        expect(Math.abs(p.y)).toBeLessThanOrEqual(1);
      }
      const ones = a.filter((p) => p.label === 1).length;
      expect(ones, k).toBeGreaterThan(25);
    }
    expect(new Set(makeDataset("blobs", 90, 0.1, 1, 3).map((p) => p.label))).toEqual(new Set([0, 1, 2]));
  });
  it("xor labels follow quadrant signs (noise-free)", () => {
    for (const p of makeDataset("xor", 100, 0, 2)) expect(p.label).toBe(p.x * p.y >= 0 ? 0 : 1);
  });
  it("regression & curves", () => {
    const r = makeRegression("plane", 50, 0, 1);
    for (const p of r) expect(p.label).toBeCloseTo(0.6 * p.x + 0.3 * p.y, 6);
    expect(makeCurve("sine", 30)).toHaveLength(30);
  });
  it("split is a partition", () => {
    const pts = makeDataset("circle", 100);
    const { train, test } = splitData(pts, 0.3, 4);
    expect(test).toHaveLength(30);
    expect(train).toHaveLength(70);
    expect(new Set([...train, ...test]).size).toBe(100);
  });
});

describe("learning", () => {
  const fit = (name: DatasetName, hidden: number[], epochs: number, opt: "sgd" | "adam", lr: number, act: ActName = "tanh", seed = 1) => {
    const pts = makeDataset(name, 200, 0, 1);
    const X = pts.map((p) => [p.x, p.y]);
    const Y = pts.map((p) => p.label);
    const n = createNet({ inputs: 2, hidden, outputs: 1, activation: act, seed });
    const o = makeOptimizer({ kind: opt, lr });
    const rng = makeRng(seed);
    const l0 = meanLoss(n, X, Y, "bce");
    for (let e = 0; e < epochs; e++) trainEpoch(n, X, Y, o, { loss: "bce", rng, batch: 10 });
    return { acc: accuracy(n, X, Y), l0, l1: meanLoss(n, X, Y, "bce"), n };
  };
  it("a single perceptron cannot learn XOR (≈ chance)", () => {
    expect(fit("xor", [], 100, "adam", 0.05).acc).toBeLessThan(0.75);
  });
  it("an MLP learns XOR", () => {
    const r = fit("xor", [8], 200, "adam", 0.03);
    expect(r.acc).toBeGreaterThan(0.95);
    expect(r.l1).toBeLessThan(r.l0 / 3);
  });
  it("an MLP learns the two spirals", () => {
    expect(fit("spiral", [12, 12], 400, "adam", 0.01, "relu", 3).acc).toBeGreaterThan(0.95);
  });
  it("training is deterministic for a seed", () => {
    const a = fit("circle", [4], 20, "sgd", 0.1);
    const b = fit("circle", [4], 20, "sgd", 0.1);
    expect(Array.from(a.n.W[0])).toEqual(Array.from(b.n.W[0]));
    expect(a.l1).toBe(b.l1);
  });
  it("softmax regression separates three blobs", () => {
    const pts = makeDataset("blobs", 150, 0, 2, 3);
    const X = pts.map((p) => [p.x, p.y]);
    const Y = pts.map((p) => p.label);
    const n = createNet({ inputs: 2, hidden: [], outputs: 3, seed: 1 });
    const o = makeOptimizer({ kind: "adam", lr: 0.05 });
    const rng = makeRng(1);
    for (let e = 0; e < 60; e++) trainEpoch(n, X, Y, o, { loss: "softmax-ce", rng });
    expect(accuracy(n, X, Y)).toBeGreaterThan(0.95);
    expect(classify(n, [Math.cos(0.4) * 0.55, Math.sin(0.4) * 0.55])).toBe(0);
  });
  it("regression with MSE fits a wave", () => {
    const pts = makeRegression("wave", 200, 0, 1);
    const X = pts.map((p) => [p.x, p.y]);
    const Y = pts.map((p) => p.label);
    const n = createNet({ inputs: 2, hidden: [12], outputs: 1, output: "linear", seed: 2 });
    const o = makeOptimizer({ kind: "adam", lr: 0.02 });
    const rng = makeRng(2);
    const l0 = meanLoss(n, X, Y, "mse");
    for (let e = 0; e < 150; e++) trainEpoch(n, X, Y, o, { loss: "mse", rng });
    expect(meanLoss(n, X, Y, "mse")).toBeLessThan(l0 / 10);
  });
  it("a huge learning rate diverges or stalls (Break it)", () => {
    const pts = makeRegression("plane", 100, 0, 1);
    const n = createNet({ inputs: 2, hidden: [], outputs: 1, output: "linear", seed: 1 });
    const o = makeOptimizer({ kind: "sgd", lr: 50 });
    let l = 0;
    for (let i = 0; i < 20; i++) l = trainBatch(n, pts.map((p) => [p.x, p.y]), pts.map((p) => p.label), o, { loss: "mse" });
    expect(!Number.isFinite(l) || l > 1e3).toBe(true);
  });
});

describe("grids", () => {
  it("grid points cover [−1,1]² with the top row first", () => {
    expect(gridPoint(0, 0, 50)).toEqual([-0.98, 0.98]);
    expect(gridPoint(49, 49, 50)[0]).toBeCloseTo(0.98, 10);
    expect(gridPoint(49, 49, 50)[1]).toBeCloseTo(-0.98, 10);
  });
  it("gridEval matches predict and returns neuron maps", () => {
    const n = createNet({ inputs: 2, hidden: [3], outputs: 1, seed: 1 });
    const { out, maps } = gridEval(n, 10, ["x", "y"], true);
    expect(out).toHaveLength(100);
    expect(maps).toHaveLength(2 + 3 + 1);
    const [x, y] = gridPoint(3, 7, 10);
    expect(out[7 * 10 + 3]).toBeCloseTo(predict(n, [x, y])[0], 6);
    expect(maps[0][7 * 10 + 3]).toBeCloseTo(x, 6);
    expect(maps[5][7 * 10 + 3]).toBeCloseTo(out[7 * 10 + 3], 6);
  });
  it("multi-class grid packs class + confidence", () => {
    const n = createNet({ inputs: 2, hidden: [], outputs: 3, seed: 1 });
    const { out } = gridEval(n, 5, ["x", "y"]);
    for (const v of out) {
      expect(Math.floor(v)).toBeGreaterThanOrEqual(0);
      expect(Math.floor(v)).toBeLessThan(3);
      expect(v - Math.floor(v)).toBeGreaterThan(1 / 3 - 1e-6);
    }
  });
  it("cloneNet is deep", () => {
    const a = createNet({ inputs: 2, hidden: [2], outputs: 1 });
    const b = cloneNet(a);
    b.W[0][0] += 1;
    expect(b.W[0][0]).not.toBe(a.W[0][0]);
  });
});

describe("TrainerEngine", () => {
  const data = () => {
    const s = splitData(makeDataset("circle", 200, 0.05, 1), 0.3, 1);
    return { train: s.train, test: s.test };
  };
  it("trains, records history and snapshots", () => {
    const e = new TrainerEngine({ hidden: [6], optimizer: "adam", lr: 0.03, neuronGrid: 8 }, data());
    const s0 = e.snapshot();
    for (let i = 0; i < 60; i++) e.handle({ cmd: "step", epochs: 1 });
    const s = e.snapshot();
    expect(s.epoch).toBe(60);
    expect(s.trainLoss).toBeLessThan(s0.trainLoss);
    expect(s.testAcc).toBeGreaterThan(0.9);
    expect(s.grid).toHaveLength(2500);
    expect(s.maps).toHaveLength(2 + 6 + 1);
    expect(s.maps[0]).toHaveLength(64);
    expect(s.history.length).toBe(61);
    expect(snapshotBuffers(s).length).toBeGreaterThan(3);
  });
  it("structural config changes rebuild; lr changes keep weights", () => {
    const e = new TrainerEngine({ hidden: [3] }, data());
    e.train(5);
    e.setConfig({ lr: 0.1 });
    expect(e.epoch).toBe(5);
    e.setConfig({ hidden: [3, 2] });
    expect(e.epoch).toBe(0);
    expect(e.net.sizes).toEqual([2, 3, 2, 1]);
  });
  it("same seed → same run; reset restarts", () => {
    const a = new TrainerEngine({ seed: 4 }, data());
    const b = new TrainerEngine({ seed: 4 }, data());
    a.train(10);
    b.train(10);
    expect(a.snapshot().trainLoss).toBe(b.snapshot().trainLoss);
    a.handle({ cmd: "reset" });
    expect(a.epoch).toBe(0);
  });
  it("flags divergence", () => {
    const e = new TrainerEngine({ problem: "regression", hidden: [8], activation: "relu", lr: 40 }, { train: makeRegression("bowl", 100, 0, 1), test: [] });
    e.train(30);
    expect(e.diverged).toBe(true);
  });
  it("history is thinned to ≤ 400 points", () => {
    const e = new TrainerEngine({ hidden: [], grid: 0 }, { train: makeDataset("gauss", 20), test: [] });
    for (let i = 0; i < 900; i++) e.train(1);
    expect(e.history.length).toBeLessThanOrEqual(401);
    expect(e.history[0].epoch).toBe(0);
    expect(e.history.at(-1)!.epoch).toBe(900);
  });
});

describe("k-NN", () => {
  it("votes and grids", async () => {
    const { knnVotes, knnGrid } = await import("@/lib/ml/nn");
    const pts = [{ x: -0.5, y: 0, label: 0 }, { x: -0.6, y: 0.1, label: 0 }, { x: 0.5, y: 0, label: 1 }];
    expect(knnVotes(pts, -0.4, 0, 1)).toEqual([1, 0]);
    expect(knnVotes(pts, 0.4, 0, 3)[1]).toBeCloseTo(1 / 3, 9);
    const g = knnGrid(pts, 10, 1);
    expect(g[5 * 10 + 9]).toBe(1); // right edge → nearest is the orange point
    expect(g[5 * 10 + 0]).toBe(0);
  });
});
