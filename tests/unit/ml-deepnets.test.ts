import { describe, expect, it } from "vitest";
import * as D from "@/lib/ml/deepnets";
import { createNet, makeDataset, makeOptimizer, makeRng, meanLoss, predict, shuffled } from "@/lib/ml/nn";

describe("initialisation & chainStats", () => {
  it("initStd formulas", () => {
    expect(D.initStd("he", 50, 10)).toBeCloseTo(0.2, 10);
    expect(D.initStd("xavier", 30, 70)).toBeCloseTo(Math.sqrt(0.02), 10);
    expect(D.initStd("custom", 16, 16, 2)).toBeCloseTo(0.5, 10);
    expect(D.initStd("zeros", 3, 3)).toBe(0);
  });
  it("histogram sums to one and clamps", () => {
    const h = D.histogram([-5, 0, 0.1, 0.9, 5], -1, 1, 4);
    expect(h.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
    expect(h[0]).toBeCloseTo(0.2);
    expect(h[3]).toBeCloseTo(0.4);
  });
  it("He + ReLU keeps the signal size; tiny init collapses it geometrically", () => {
    const he = D.chainStats({ depth: 10, width: 64, act: "relu", init: "he", samples: 200 });
    expect(he.std[9] / he.std[0]).toBeGreaterThan(0.6);
    expect(he.std[9] / he.std[0]).toBeLessThan(1.6);
    expect(he.back[0]).toBeGreaterThan(0.5);
    const small = D.chainStats({ depth: 10, width: 64, act: "tanh", init: "small", samples: 200 });
    // each tanh layer multiplies the std by about σ√w = 0.01·8 = 0.08
    expect(small.std[5] / small.std[4]).toBeCloseTo(0.08, 1);
    expect(small.std[9]).toBeLessThan(1e-9);
    const big = D.chainStats({ depth: 6, width: 64, act: "tanh", init: "large", samples: 100 });
    expect(big.stuck[5]).toBeGreaterThan(0.6); // saturated
  });
  it("sigmoid gradients vanish layer by layer (σ' ≤ 1/4)", () => {
    const s = D.chainStats({ depth: 10, width: 64, act: "sigmoid", init: "xavier", samples: 200 });
    expect(s.back[0] / s.back[9]).toBeLessThan(1e-4);
    for (let l = 0; l < 9; l++) expect(s.back[l]).toBeLessThan(s.back[l + 1]);
  });
  it("zero init makes every unit identical", () => {
    const z = D.chainStats({ depth: 3, width: 8, act: "sigmoid", init: "zeros", samples: 20 });
    expect(z.std[2]).toBe(0);
    expect(z.mean[2]).toBeCloseTo(0.5, 10);
  });
  it("mean-field recursion matches the He fixed point for ReLU", () => {
    const q = D.meanFieldStd("relu", Math.sqrt(2 / 64), 64, 8);
    // q₁ = σ²w·E[x²] = 2, then q = σ²w·q/2 = q: a fixed point (constant std √2)
    for (const v of q) expect(v).toBeCloseTo(Math.SQRT2, 2);
  });
  it("mean-field prediction matches the measured pre-activation std of a wide tanh chain", () => {
    const sigma = 1.5 / Math.sqrt(64);
    const s = D.chainStats({ depth: 6, width: 64, act: "tanh", init: "custom", gain: 1.5, samples: 400 });
    const q = D.meanFieldStd("tanh", sigma, 64, 6);
    for (let l = 0; l < 6; l++) {
      expect(s.zStd[l] / q[l]).toBeGreaterThan(0.85);
      expect(s.zStd[l] / q[l]).toBeLessThan(1.15);
    }
  });
});

describe("DeepNet engine", () => {
  const data = makeDataset("spiral", 8, 0.05, 1);
  const gc = (net: D.DeepNet) => {
    const { X, y, B } = D.toBatch(data);
    const r = D.deepBackward(net, D.deepForward(net, X, B, "train"), y);
    let worst = 0;
    const lists: [Float32Array[], Float32Array[]][] = [[net.W, r.grads.W], [net.b, r.grads.b], [net.gamma, r.grads.gamma], [net.beta, r.grads.beta]];
    for (const [P, G] of lists)
      P.forEach((p, l) => {
        for (let i = 0; i < p.length; i++) {
          const o = p[i];
          p[i] = o + 1e-2;
          const up = D.bce(D.deepForward(net, X, B, "train").p, y);
          p[i] = o - 1e-2;
          const dn = D.bce(D.deepForward(net, X, B, "train").p, y);
          p[i] = o;
          const num = (up - dn) / 2e-2;
          worst = Math.max(worst, Math.abs(num - G[l][i]) / Math.max(1e-3, Math.abs(num) + Math.abs(G[l][i])));
        }
      });
    return worst;
  };
  for (const norm of ["none", "batch", "layer"] as const)
    for (const residual of [false, true])
      it(`backprop matches finite differences (norm ${norm}, skips ${residual})`, () => {
        expect(gc(D.createDeepNet({ inputs: 2, width: 5, depth: 3, act: "tanh", norm, residual, seed: 3 }))).toBeLessThan(5e-2);
      });
  it("normalize gives zero mean / unit variance along the right axis", () => {
    const x = Float32Array.from({ length: 12 }, (_, i) => (i * 7) % 5 + i);
    const bn = D.normalize(x, 4, 3, "batch");
    for (let j = 0; j < 3; j++) {
      const col = [0, 1, 2, 3].map((i) => bn.xhat[i * 3 + j]);
      expect(D.meanStd(col).mean).toBeCloseTo(0, 5);
      expect(D.meanStd(col).std).toBeCloseTo(1, 3);
    }
    const ln = D.normalize(x, 4, 3, "layer");
    for (let i = 0; i < 4; i++) expect(D.meanStd(ln.xhat.slice(i * 3, i * 3 + 3)).mean).toBeCloseTo(0, 5);
  });
  it("BatchNorm with a batch of one outputs only β", () => {
    const bn = D.normalize(Float32Array.from([3, -2, 7]), 1, 3, "batch");
    expect([...bn.xhat]).toEqual([0, 0, 0]);
  });
  it("sigmoid stacks vanish, ReLU stacks do not", () => {
    const pts = makeDataset("circle", 100, 0.1, 1);
    const sig = D.deepTrainStep(D.createDeepNet({ inputs: 2, width: 12, depth: 12, act: "sigmoid" }), D.makeDeepOpt("sgd", 0.1), pts);
    const relu = D.deepTrainStep(D.createDeepNet({ inputs: 2, width: 12, depth: 12, act: "relu" }), D.makeDeepOpt("sgd", 0.1), pts);
    expect(sig.gradNorm[0] / sig.gradNorm[13]).toBeLessThan(1e-5);
    expect(relu.gradNorm[0] / relu.gradNorm[13]).toBeGreaterThan(1e-2);
  });
  it("skips rescue a 30-layer net that a plain net cannot train", () => {
    const pts = makeDataset("circle", 200, 0.05, 1);
    const run = (residual: boolean) => {
      const net = D.createDeepNet({ inputs: 2, width: 12, depth: 30, act: "relu", residual, seed: 1 });
      const o = D.makeDeepOpt("momentum", 0.01);
      const r = makeRng(3);
      for (let e = 0; e < 150; e++) D.deepTrainEpoch(net, o, pts, 20, r);
      return D.deepAccuracy(net, pts);
    };
    expect(run(false)).toBeLessThan(0.7);
    expect(run(true)).toBeGreaterThan(0.95);
  });
  it("loss slice is the loss at t = 0 and restores the weights", () => {
    const pts = makeDataset("circle", 60, 0.1, 1);
    const net = D.createDeepNet({ inputs: 2, width: 6, depth: 4, act: "relu" });
    const before = net.W.map((w) => w.slice());
    const dir = D.filterDirection(net, makeRng(2));
    const s = D.lossSlice(net, pts, dir, [-0.5, 0, 0.5]);
    expect(s[1]).toBeCloseTo(D.deepLoss(net, pts), 6);
    net.W.forEach((w, l) => expect([...w]).toEqual([...before[l]]));
    expect(D.roughness([3, 2, 1, 2, 3])).toBeCloseTo(1, 10);
    expect(D.roughness([3, 1, 3, 1, 3])).toBeGreaterThan(1.9);
  });
});

describe("dropout", () => {
  it("masks are 0 or 1/(1−p) and forwardMasked with all-keep masks equals predict", () => {
    const net = createNet({ inputs: 2, hidden: [8, 8], outputs: 1, activation: "relu", seed: 2 });
    const m = D.sampleMasks(net, 0.5, makeRng(1));
    expect(m[2]).toBeNull();
    for (const v of m[0]!) expect([0, 2]).toContain(v);
    const ones = net.sizes.slice(1).map((n, l) => (l === 2 ? null : new Float32Array(n).fill(1)));
    expect(D.forwardMasked(net, [0.3, -0.2], ones)[0]).toBeCloseTo(predict(net, [0.3, -0.2])[0], 6);
    expect(D.subnetworkCount(16)).toBe(65536);
  });
  it("dropout narrows the train–test gap on a small noisy set", () => {
    const all = makeDataset("moons", 120, 0.5, 1);
    const ids = shuffled(all.map((_, i) => i), makeRng(1));
    const train = ids.slice(0, 48).map((i) => all[i]);
    const test = ids.slice(48).map((i) => all[i]);
    const run = (p: number) => {
      const net = createNet({ inputs: 2, hidden: [16, 16, 16], outputs: 1, activation: "relu", seed: 4 });
      const opt = makeOptimizer({ kind: "adam", lr: 0.01 });
      const r = makeRng(5);
      const X = train.map((q) => [q.x, q.y]);
      const Y = train.map((q) => q.label);
      for (let e = 0; e < 400; e++) {
        const o = shuffled(X.map((_, i) => i), r);
        for (let i = 0; i < o.length; i += 8) {
          const b = o.slice(i, i + 8);
          D.dropoutStep(net, b.map((k) => X[k]), b.map((k) => Y[k]), opt, p, r);
        }
      }
      return meanLoss(net, test.map((q) => [q.x, q.y]), test.map((q) => q.label), "bce");
    };
    expect(run(0.5)).toBeLessThan(run(0));
  });
});

describe("sharp and flat minima", () => {
  const tr = D.marbleShifts(40, 0, 0.06, 1);
  it("the sharp well is much more curved than the flat one", () => {
    expect(D.marbleCurvature(D.MARBLE.sharp, tr)).toBeGreaterThan(10 * D.marbleCurvature(D.MARBLE.flat, tr));
    const g = D.marbleGrad(0.3, tr);
    expect(g).toBeCloseTo((D.marbleLoss(0.3 + 1e-5, tr) - D.marbleLoss(0.3 - 1e-5, tr)) / 2e-5, 4);
  });
  it("a shifted test set hurts the sharp minimum far more", () => {
    const te = D.marbleShifts(40, 0.1, 0.06, 2);
    const gap = (w: number) => D.marbleLoss(w, te) - D.marbleLoss(w, tr);
    expect(gap(D.MARBLE.sharp)).toBeGreaterThan(10 * gap(D.MARBLE.flat));
    expect(D.marbleSharpness(D.MARBLE.sharp, tr, 0.2)).toBeGreaterThan(D.marbleSharpness(D.MARBLE.flat, tr, 0.2) * 5);
  });
  it("big noisy steps cannot stay in the sharp well; small steps can", () => {
    let escBig = 0;
    let escSmall = 0;
    for (let run = 0; run < 20; run++) {
      let a = D.MARBLE.sharp;
      let b = D.MARBLE.sharp;
      const r1 = makeRng(run + 1);
      const r2 = makeRng(run + 1);
      for (let t = 0; t < 300; t++) {
        a = D.marbleStep(a, tr, 0.1, 1, r1);
        b = D.marbleStep(b, tr, 0.01, 1, r2);
      }
      if (Math.abs(a - D.MARBLE.sharp) > 0.2) escBig++;
      if (Math.abs(b - D.MARBLE.sharp) > 0.2) escSmall++;
    }
    expect(escBig).toBeGreaterThan(15);
    expect(escSmall).toBe(0);
  });
  it("perturbing a network raises its training loss", () => {
    const pts = makeDataset("moons", 60, 0.2, 1);
    const net = createNet({ inputs: 2, hidden: [8], outputs: 1, activation: "tanh", seed: 1 });
    const X = pts.map((q) => [q.x, q.y]);
    const Y = pts.map((q) => q.label);
    const opt = makeOptimizer({ kind: "adam", lr: 0.02 });
    for (let e = 0; e < 200; e++) D.samStep(net, X, Y, opt, 0.05);
    expect(D.netSharpness(net, X, Y, 0.3, 10, 3)).toBeGreaterThan(0);
  });
});

describe("augmentation", () => {
  it("shapes are drawn with ink and flips mirror", () => {
    const ring = D.drawShape("ring", { cx: 6, cy: 6, size: 4, rot: 0, ink: 1 });
    expect(ring.reduce((s, v) => s + v, 0)).toBeGreaterThan(10);
    expect(ring[6 * 12 + 6]).toBe(0); // hole in the middle
    const l = D.drawShape("left", { cx: 6, cy: 6, size: 4, rot: 0, ink: 1 });
    const r = D.drawShape("right", { cx: 6, cy: 6, size: 4, rot: 0, ink: 1 });
    const fl = D.flipImage(l);
    let diff = 0;
    for (let i = 0; i < 144; i++) diff += Math.abs(fl[i] - r[i]);
    expect(diff).toBeLessThan(2);
  });
  it("a pure shift moves pixels and keeps values in [0, 1]", () => {
    const img = D.drawShape("square", { cx: 6, cy: 6, size: 4, rot: 0, ink: 1 });
    const out = D.augment(img, { shift: 2, noise: 0.1 }, makeRng(3));
    for (const v of out) expect(v >= 0 && v <= 1).toBe(true);
    expect(D.augment(img, {}, makeRng(1))).toEqual(img);
  });
  it("shift augmentation beats no augmentation; flips break arrows", () => {
    const train = D.makeShapes("arrows", 6, "narrow", 1);
    const test = D.makeShapes("arrows", 60, "wide", 99);
    const run = (ops: D.AugOps | null) => {
      const net = createNet({ inputs: 144, hidden: [32], outputs: 2, activation: "relu", seed: 3 });
      const opt = makeOptimizer({ kind: "adam", lr: 0.005 });
      const r = makeRng(4);
      for (let e = 0; e < 300; e++) D.imageEpoch(net, train, ops, opt, r);
      return D.imageAccuracy(net, test);
    };
    const none = run(null);
    const shift = run({ shift: 3 });
    const flip = run({ shift: 3, flip: true });
    expect(shift).toBeGreaterThan(none + 0.15);
    expect(flip).toBeLessThan(shift - 0.25);
  });
});
