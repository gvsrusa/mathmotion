import { describe, expect, it } from "vitest";
import { createNet, forward, zeroGrads } from "@/lib/ml/nn";
import {
  EYES, GanEngine, MOUTH, backpropFrom, coalitionValue, gapCurves, gradientPenalty, inputGradient, integratedGradients, jsDivergence,
  mmd2, modeCoverage, optimalD, pathValues, saliency, shapleyExact, shapleyPixels, smileModel, wasserstein1D, EIGHT_MODES,
} from "@/lib/ml/adversarial";

const smile = () => {
  const x = new Array(25).fill(0);
  for (const i of [...EYES, ...MOUTH]) x[i] = 1;
  return x;
};

describe("backprop to the input", () => {
  it("matches finite differences", () => {
    const net = createNet({ inputs: 2, hidden: [5, 4], outputs: 1, activation: "tanh", seed: 3 });
    const x = [0.3, -0.4];
    const g = inputGradient(net, x);
    const h = 1e-3;
    for (let i = 0; i < 2; i++) {
      const up = x.slice(); up[i] += h;
      const dn = x.slice(); dn[i] -= h;
      const num = (forward(net, up).a[3][0] - forward(net, dn).a[3][0]) / (2 * h);
      expect(g[i]).toBeCloseTo(num, 3);
    }
  });
  it("accumulates parameter gradients like nn.ts backward", () => {
    const net = createNet({ inputs: 2, hidden: [3], outputs: 1, activation: "leaky", output: "linear", seed: 2 });
    const c = forward(net, [0.5, 0.1]);
    const g = zeroGrads(net);
    backpropFrom(net, c, [1], g);
    const h = 1e-3;
    const old = net.W[0][0];
    net.W[0][0] = old + h; const up = forward(net, [0.5, 0.1]).a[2][0];
    net.W[0][0] = old - h; const dn = forward(net, [0.5, 0.1]).a[2][0];
    net.W[0][0] = old;
    expect(g.W[0][0]).toBeCloseTo((up - dn) / (2 * h), 3);
  });
});

describe("WGAN-GP penalty gradient", () => {
  it("matches finite differences of (‖∇f‖ − 1)² for a leaky critic", () => {
    const D = createNet({ inputs: 2, hidden: [6, 5], outputs: 1, activation: "leaky", output: "linear", seed: 4 });
    const x = [0.2, -0.3];
    const pen = () => {
      const gx = inputGradient(D, x);
      return (Math.hypot(gx[0], gx[1]) - 1) ** 2;
    };
    const g = zeroGrads(D);
    expect(gradientPenalty(D, x, 1, g)).toBeCloseTo(pen(), 5);
    const h = 1e-3;
    for (const [l, i] of [[0, 0], [0, 7], [1, 3], [2, 2]]) {
      const old = D.W[l][i];
      D.W[l][i] = old + h; const up = pen();
      D.W[l][i] = old - h; const dn = pen();
      D.W[l][i] = old;
      expect(g.W[l][i]).toBeCloseTo((up - dn) / (2 * h), 2);
    }
  });
});

describe("GAN engine", () => {
  it("learns the ring (MMD falls far below its start)", () => {
    const e = new GanEngine({ real: "ring", activation: "leaky", lrG: 0.003, lrD: 0.003 });
    const m0 = e.snapshot().mmd;
    e.train(900);
    const s = e.snapshot();
    expect(s.mmd).toBeLessThan(0.05);
    expect(s.mmd).toBeLessThan(m0 / 3);
    expect(s.dFake).toBeGreaterThan(0.3);
    expect(s.dFake).toBeLessThan(0.7);
    expect(s.grid.length).toBe(40 * 40);
    expect(s.mesh.length).toBe(s.meshLines * s.meshPts * 2);
  }, 30000);
  it("an over-eager generator collapses; WGAN-GP with a trained critic covers the modes", () => {
    const bad = new GanEngine({ real: "eight", activation: "leaky", lrD: 0.003, lrG: 0.01, gSteps: 8 });
    bad.train(600);
    expect(bad.snapshot().modes).toBeLessThanOrEqual(2);
    const good = new GanEngine({ real: "eight", activation: "leaky", lrD: 0.003, lrG: 0.003, loss: "wgan-gp", dSteps: 5 });
    good.train(1000);
    expect(good.snapshot().modes).toBeGreaterThanOrEqual(7);
  }, 60000);
  it("config changes keep or rebuild the nets", () => {
    const e = new GanEngine();
    e.train(5);
    e.configure({ lrG: 0.02 });
    expect(e.round).toBe(5);
    e.configure({ loss: "wgan" });
    expect(e.round).toBe(0);
    e.train(3);
    for (const w of e.D.W) for (const v of w) expect(Math.abs(v)).toBeLessThanOrEqual(0.1 + 1e-6);
  });
});

describe("divergences", () => {
  it("optimal discriminator, JS, W1, MMD", () => {
    expect(optimalD(1, 1)).toBe(0.5);
    expect(optimalD(3, 1)).toBe(0.75);
    expect(jsDivergence([1, 0], [0, 1])).toBeCloseTo(Math.log(2), 10);
    expect(jsDivergence([0.5, 0.5], [0.5, 0.5])).toBe(0);
    expect(wasserstein1D([0, 1, 2], [1, 2, 3])).toBeCloseTo(1, 10);
    const a = new Float32Array([0, 0, 0.5, 0.5]);
    expect(mmd2(a, a)).toBeCloseTo(0, 6);
    expect(mmd2(a, new Float32Array([1, 1, -1, -1]))).toBeGreaterThan(0.5);
  });
  it("JS saturates at ln 2 when supports separate while W1 keeps growing", () => {
    const far = gapCurves(1);
    expect(far.js).toBeCloseTo(Math.log(2), 3);
    expect(far.w).toBe(1);
    expect(gapCurves(0).js).toBeCloseTo(0, 6);
    expect(gapCurves(0.05).js).toBeGreaterThan(0.01);
    expect(gapCurves(0.6).js).toBeCloseTo(gapCurves(1.2).js, 3);
  });
  it("mode coverage counts modes", () => {
    const f = new Float32Array(EIGHT_MODES.flatMap(([x, y]) => [x, y, x, y]));
    expect(modeCoverage(f).modes).toBe(8);
    expect(modeCoverage(new Float32Array([EIGHT_MODES[0][0], EIGHT_MODES[0][1], 0, 0])).modes).toBe(1);
  });
});

describe("attribution on the smile detector", () => {
  const m = smileModel();
  const x = smile();
  const base = new Array(25).fill(0);
  it("the hand-set weights compute the documented formula", () => {
    // h1 = relu(2 − .5) = 1.5, h2 = relu(5 − 1.5) = 3.5, h3 = 0 → σ(4.5 + 8.75 − 3)
    expect(m.f(x)).toBeCloseTo(1 / (1 + Math.exp(-10.25)), 6);
    expect(m.f(base)).toBeCloseTo(1 / (1 + Math.exp(3)), 6);
  });
  it("plain gradients vanish when the output saturates", () => {
    const g = saliency(m, x);
    expect(Math.max(...g.map(Math.abs))).toBeLessThan(1e-3);
  });
  it("integrated gradients satisfy completeness", () => {
    const ig = integratedGradients(m, x, base, 256);
    expect(ig.reduce((a, b) => a + b, 0)).toBeCloseTo(m.f(x) - m.f(base), 2);
    for (let i = 0; i < 25; i++) if (!EYES.includes(i) && !MOUTH.includes(i)) expect(ig[i]).toBe(0);
    const path = pathValues(m, x, base, 11);
    expect(path[0]).toBeCloseTo(m.f(base), 6);
    expect(path[10]).toBeCloseTo(m.f(x), 6);
  });
  it("exact Shapley: efficiency, symmetry, dummy; sampling agrees", () => {
    const sh = shapleyPixels(m, x, base);
    expect(sh.exact).toBe(true);
    expect(sh.calls).toBe(128);
    expect(sh.phi.reduce((a, b) => a + b, 0)).toBeCloseTo(m.f(x) - m.f(base), 6);
    expect(sh.phi[EYES[0]]).toBeCloseTo(sh.phi[EYES[1]], 9);
    expect(sh.phi[0]).toBe(0);
    const est = shapleyPixels(m, x, base, undefined, 3000, 7);
    // force the sampler by using 15 singleton players including painted noise
    const y = x.slice();
    for (const i of [0, 1, 2, 3, 4, 5, 10, 11]) y[i] = 1;
    const big = shapleyPixels(m, y, base, undefined, 4000, 3);
    expect(big.exact).toBe(false);
    expect(big.phi.reduce((a, b) => a + b, 0)).toBeCloseTo(m.f(y) - m.f(base), 6);
    expect(est.phi.reduce((a, b) => a + b, 0)).toBeCloseTo(m.f(x) - m.f(base), 6);
  });
  it("exact Shapley on a 3-player textbook game", () => {
    // v(∅)=0, singles 0, pairs: AB 60, AC 60, BC 0, ABC 120 (masks: A=1, B=2, C=4)
    const v = [0, 0, 0, 60, 0, 60, 0, 120];
    const phi = shapleyExact(v, 3);
    expect(phi[0]).toBeCloseTo(60, 9);
    expect(phi[1]).toBeCloseTo(30, 9);
    expect(phi[2]).toBeCloseTo(30, 9);
    expect(coalitionValue(m, x, base, [EYES, MOUTH], 0)).toBeCloseTo(m.f(base), 9);
  });
});
