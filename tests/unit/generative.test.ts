import { describe, expect, it } from "vitest";
import * as G from "@/lib/ml/generative";
import { makeRng } from "@/lib/math/probability";

const tri = () => G.makeMixture(
  [
    [-1, 0.5],
    [1.2, -0.3],
    [0.2, 1.4],
  ],
  [0.05, 0.12, 0.08],
  [0.5, 0.3, 0.2],
  [0, 1, 0],
);

/** Exact mean and covariance of a 2-D Gaussian mixture. */
function moments(m: G.Mixture) {
  let mx = 0, my = 0;
  const w = Array.from(m.logw, Math.exp);
  for (let i = 0; i < m.n; i++) {
    mx += w[i] * m.mu[2 * i];
    my += w[i] * m.mu[2 * i + 1];
  }
  let cxx = 0, cxy = 0, cyy = 0;
  for (let i = 0; i < m.n; i++) {
    const dx = m.mu[2 * i] - mx, dy = m.mu[2 * i + 1] - my;
    cxx += w[i] * (m.s2[i] + dx * dx);
    cyy += w[i] * (m.s2[i] + dy * dy);
    cxy += w[i] * dx * dy;
  }
  return { mu: [mx, my], cov: [cxx, cxy, cxy, cyy] };
}

describe("noised Gaussian-mixture posterior", () => {
  it("analytic score matches a finite-difference gradient of log p_t", () => {
    const m = tri();
    const o = new Float64Array(5);
    const h = 1e-5;
    for (const [a, b] of [
      [1, 0],
      [0.9, 0.4],
      [0.5, 0.85],
      [0.1, 1],
    ])
      for (const cls of [-1, 0, 1])
        for (const [x, y] of [
          [0.3, -0.2],
          [-1.5, 1.1],
          [2, 2],
        ]) {
          G.posterior(m, x, y, a, b, o, cls);
          const sx = o[2], sy = o[3];
          const lp = (u: number, v: number) => G.posterior(m, u, v, a, b, new Float64Array(5), cls)[4];
          expect(sx).toBeCloseTo((lp(x + h, y) - lp(x - h, y)) / (2 * h), 5);
          expect(sy).toBeCloseTo((lp(x, y + h) - lp(x, y - h)) / (2 * h), 5);
        }
  });

  it("log p integrates to 1 and the denoiser satisfies Tweedie's formula", () => {
    const m = tri();
    const o = new Float64Array(5);
    const [a, b] = [0.8, 0.6];
    let mass = 0;
    const d = 0.05;
    for (let x = -6; x <= 6; x += d) for (let y = -6; y <= 6; y += d) mass += Math.exp(G.posterior(m, x, y, a, b, o)[4]) * d * d;
    expect(mass).toBeCloseTo(1, 3);
    G.posterior(m, 0.4, -0.7, a, b, o);
    // E[x₁ | x] = (x + b² ∇log p(x)) / a
    expect(o[0]).toBeCloseTo((0.4 + b * b * o[2]) / a, 10);
    expect(o[1]).toBeCloseTo((-0.7 + b * b * o[3]) / a, 10);
  });

  it("guidance γ = 0 is unconditional and γ = 1 is the conditional denoiser", () => {
    const m = tri();
    const o = new Float64Array(5), u = new Float64Array(5), c = new Float64Array(5);
    G.posterior(m, 0.1, 0.2, 0.7, 0.7, u, -1);
    G.posterior(m, 0.1, 0.2, 0.7, 0.7, c, 0);
    G.guidedDenoise(m, 0.1, 0.2, 0.7, 0.7, { cls: 0, w: 0 }, o);
    expect(o[0]).toBeCloseTo(u[0], 12);
    G.guidedDenoise(m, 0.1, 0.2, 0.7, 0.7, { cls: 0, w: 1 }, o);
    expect(o[0]).toBeCloseTo(c[0], 12);
    expect(o[1]).toBeCloseTo(c[1], 12);
  });

  it("classifier probability p(c | x) lies in [0, 1] and favours the nearby class", () => {
    const m = tri();
    const near0 = G.classProb(m, [-1, 0.5], 0);
    const near1 = G.classProb(m, [1.2, -0.3], 0);
    expect(near0).toBeGreaterThan(0.95);
    expect(near1).toBeLessThan(0.05);
  });
});

describe("diffusion", () => {
  it("cosine schedule runs from clean (ᾱ = 1) to pure noise (ᾱ ≈ 0), decreasing", () => {
    expect(G.alphaBar(0)).toBe(1);
    expect(G.alphaBar(1)).toBeLessThan(1e-6);
    for (let t = 0; t < 1; t += 0.05) expect(G.alphaBar(t + 0.05)).toBeLessThanOrEqual(G.alphaBar(t));
  });

  it("forward noising at t = 1 gives a standard Gaussian", () => {
    const m = tri();
    const r = makeRng(3);
    const x0 = G.sampleMixture(m, 4000, r);
    const eps = Float64Array.from({ length: x0.length }, () => r.normal());
    const xt = G.noiseTo(x0, eps, 1, new Float64Array(x0.length));
    const { mu, cov } = G.meanCov(xt);
    expect(Math.abs(mu[0])).toBeLessThan(0.06);
    expect(cov[0]).toBeCloseTo(1, 1);
    expect(cov[3]).toBeCloseTo(1, 1);
  });

  it.each([
    ["DDPM (η = 1)", 1],
    ["DDIM (η = 0)", 0],
  ])("%s with the exact score recovers the mixture's mean and covariance", (_, eta) => {
    const m = tri();
    const xs = G.sampleDiffusion(m, 4000, 100, eta, 5);
    const got = G.meanCov(xs);
    const want = moments(m);
    expect(got.mu[0]).toBeCloseTo(want.mu[0], 1);
    expect(got.mu[1]).toBeCloseTo(want.mu[1], 1);
    for (let q = 0; q < 4; q++) expect(Math.abs(got.cov[q] - want.cov[q])).toBeLessThan(0.08);
    // mixture weights are recovered too
    const sh = G.shares(m, xs);
    expect(G.tv(sh, [0.5, 0.3, 0.2])).toBeLessThan(0.04);
  });

  it("one step collapses every sample onto the data mean (the blurry average)", () => {
    const m = tri();
    const xs = G.sampleDiffusion(m, 50, 1, 0, 2);
    const want = moments(m).mu;
    for (let i = 0; i < xs.length; i += 2) {
      expect(xs[i]).toBeCloseTo(want[0], 6);
      expect(xs[i + 1]).toBeCloseTo(want[1], 6);
    }
  });

  it("the exact score of a few unblurred training points memorises them", () => {
    const data = G.makeMixture(G.shapePoints("swiss", 40), 1e-6);
    const xs = G.sampleDiffusion(data, 400, 50, 1, 11);
    expect(G.copyRate(data, xs, 0.02)).toBeGreaterThan(0.9);
  });
});

describe("flow matching", () => {
  it("OT velocity equals (E[x₁|x] − x)/(1 − τ)", () => {
    const m = tri();
    const o = new Float64Array(5), p = new Float64Array(5);
    G.pathVelocity(m, "ot", 0.3, -0.4, 0.6, o);
    G.posterior(m, 0.3, -0.4, 0.6, 0.4, p);
    expect(o[0]).toBeCloseTo((p[0] - 0.3) / 0.4, 10);
    expect(o[1]).toBeCloseTo((p[1] + 0.4) / 0.4, 10);
  });

  it.each(["ot", "vp"] as const)("the %s flow ODE carries N(0, I) to the data distribution", (kind) => {
    const m = tri();
    const r = makeRng(9);
    const x0 = Float64Array.from({ length: 6000 }, () => r.normal());
    const { xs } = G.integrateFlow(m, kind, x0, 200);
    const got = G.meanCov(xs);
    const want = moments(m);
    expect(got.mu[0]).toBeCloseTo(want.mu[0], 1);
    for (let q = 0; q < 4; q++) expect(Math.abs(got.cov[q] - want.cov[q])).toBeLessThan(0.08);
  });

  it("a single Euler step lands on the data mean; a straight path has straightness 1", () => {
    const m = tri();
    const x0 = Float64Array.from([2, -1, 0, 0, -3, 1]);
    const { xs, traj } = G.integrateFlow(m, "ot", x0, 1, true);
    const want = moments(m).mu;
    expect(xs[0]).toBeCloseTo(want[0], 8);
    expect(xs[5]).toBeCloseTo(want[1], 8);
    expect(G.straightness(traj)).toBeCloseTo(1, 10);
  });
});

describe("Langevin dynamics", () => {
  it("samples a single Gaussian with the right mean and variance", () => {
    const m = G.makeMixture([[1, -0.5]], [0.25]);
    const r = makeRng(1);
    const xs = new Float64Array(4000);
    for (let s = 0; s < 400; s++) G.langevinStep(m, xs, 0.01, 1, 0, r);
    const { mu, cov } = G.meanCov(xs);
    expect(mu[0]).toBeCloseTo(1, 1);
    expect(mu[1]).toBeCloseTo(-0.5, 1);
    // ULA has an O(η) bias: variance ≈ s²/(1 − η/(2s²)) = 0.255
    expect(cov[0]).toBeGreaterThan(0.22);
    expect(cov[0]).toBeLessThan(0.29);
  });

  it("plain Langevin is stuck in one of two far valleys; annealing balances them", () => {
    const m = G.makeMixture(
      [
        [-1.8, 0.2],
        [1.8, -0.2],
      ],
      [0.12, 0.12],
    );
    const start = () => {
      const r = makeRng(4);
      return Float64Array.from({ length: 1200 }, (_, i) => (i % 2 ? 0.2 : -1.8) + 0.1 * r.normal());
    };
    const r = makeRng(9);
    let xs = start();
    for (let s = 0; s < 800; s++) G.langevinStep(m, xs, 0.01, 1, 0, r);
    expect(G.tv(G.shares(m, xs), [0.5, 0.5])).toBeGreaterThan(0.45);
    xs = start();
    for (const sg of G.noiseLevels(2.5, 0.02, 12)) for (let s = 0; s < 60; s++) G.langevinStep(m, xs, 0.08 * (sg * sg + 0.12), 1, sg, r);
    expect(G.tv(G.shares(m, xs), [0.5, 0.5])).toBeLessThan(0.08);
  });

  it("with no noise (T = 0) it is gradient ascent and collapses onto the mode", () => {
    const m = G.makeMixture([[0.5, 0.5]], [0.2]);
    const xs = Float64Array.from([2, 2, -1, 0]);
    for (let s = 0; s < 500; s++) G.langevinStep(m, xs, 0.05, 0, 0, makeRng(1));
    expect(xs[0]).toBeCloseTo(0.5, 6);
    expect(xs[3]).toBeCloseTo(0.5, 6);
  });
});

describe("planar normalizing flow", () => {
  const target = G.makeMixture(G.shapePoints("ring", 60), 0.03);

  it("starts at the identity and keeps ûᵀw > −1 (invertible)", () => {
    const L = G.initFlow(8, 3);
    const J = G.flowJacobian(L, [0.4, -0.3]);
    expect(J[0] * J[3] - J[1] * J[2]).toBeCloseTo(1, 1);
    for (const l of [...L, { u: [-5, 0] as G.Pt, w: [1, 0] as G.Pt, b: 0 }]) {
      const uh = G.uHat(l);
      expect(uh[0] * l.w[0] + uh[1] * l.w[1]).toBeGreaterThan(-1);
    }
  });

  it("log-det accumulated layer by layer equals log det of the full Jacobian", () => {
    const L = G.initFlow(5, 7).map((l) => ({ ...l, u: [l.u[0] + 0.8, l.u[1] - 0.6] as G.Pt }));
    for (const z of [
      [0.1, 0.2],
      [-1.3, 0.7],
    ] as G.Pt[]) {
      const J = G.flowJacobian(L, z);
      expect(G.flowForward(L, z).logdet).toBeCloseTo(Math.log(J[0] * J[3] - J[1] * J[2]), 10);
    }
  });

  it("matrix determinant lemma: one layer has det = 1 + ûᵀw·tanh'(a)", () => {
    const l: G.Planar = { u: [1, 0], w: [1, 0], b: 0 };
    const uh = G.uHat(l);
    const J = G.flowJacobian([l], [0, 0]);
    expect(J[0] * J[3] - J[1] * J[2]).toBeCloseTo(1 + (uh[0] * l.w[0] + uh[1] * l.w[1]), 10);
  });

  it("backprop gradient of the reverse KL matches finite differences", () => {
    const L = G.initFlow(4, 5).map((l) => ({ ...l, u: [l.u[0] + 0.5, l.u[1] - 0.4] as G.Pt }));
    const r = makeRng(1);
    const zs = Float64Array.from({ length: 64 }, () => r.normal());
    const { grad } = G.flowKL(L, target, zs);
    const p = G.packFlow(L);
    const h = 1e-6;
    for (let i = 0; i < p.length; i++) {
      const a = Float64Array.from(p), b = Float64Array.from(p);
      a[i] += h;
      b[i] -= h;
      const fd = (G.flowKL(G.unpackFlow(a), target, zs, false).kl - G.flowKL(G.unpackFlow(b), target, zs, false).kl) / (2 * h);
      expect(grad[i]).toBeCloseTo(fd, 5);
    }
  });

  it("training lowers the KL; on two islands reverse KL gets stuck near ln 2", () => {
    const fit = (name: G.ShapeName, steps: number) => {
      const t = G.makeMixture(G.shapePoints(name, 120), 0.03);
      const r = makeRng(2);
      let zs = Float64Array.from({ length: 512 }, () => r.normal());
      let L = G.initFlow(16, 3);
      const opt = G.makeAdam(80);
      const kl0 = G.flowKL(L, t, zs, false).kl;
      for (let s = 0; s < steps; s++) {
        if (s % 20 === 0) zs = Float64Array.from({ length: 512 }, () => r.normal());
        L = G.trainFlowStep(L, t, zs, opt, 0.03).layers;
      }
      const big = Float64Array.from({ length: 8000 }, () => r.normal());
      return { kl0, kl: G.flowKL(L, t, big, false).kl };
    };
    const ring = fit("ring", 600);
    expect(ring.kl).toBeLessThan(0.3);
    expect(ring.kl).toBeLessThan(ring.kl0 / 5);
    const two = fit("two", 1200);
    expect(two.kl).toBeGreaterThan(0.55);
    expect(two.kl).toBeLessThan(0.8);
  }, 30000);
});

describe("FID and precision/recall", () => {
  it("Fréchet distance of known Gaussians", () => {
    // ‖(3,4)‖² + Tr(I + 4I − 2·2I) = 25 + 2
    expect(G.frechet2([0, 0], [1, 0, 0, 1], [3, 4], [4, 0, 0, 4]).fid).toBeCloseTo(27, 10);
    // diagonal: (σ₁ − σ₂)² per axis
    expect(G.frechet2([0, 0], [1, 0, 0, 9], [0, 0], [4, 0, 0, 1]).fid).toBeCloseTo((1 - 2) ** 2 + (3 - 1) ** 2, 10);
    expect(G.frechet2([1, 2], [2, 0.5, 0.5, 1], [1, 2], [2, 0.5, 0.5, 1]).fid).toBeCloseTo(0, 10);
  });

  it("2-D trace shortcut equals Tr((Σ₁^{1/2} Σ₂ Σ₁^{1/2})^{1/2}) computed by eigendecomposition", () => {
    const sqrtSym = (c: number[]) => {
      // symmetric 2×2 square root via (M + √det I)/√(tr + 2√det)
      const det = c[0] * c[3] - c[1] * c[2];
      const s = Math.sqrt(det), t = Math.sqrt(c[0] + c[3] + 2 * s);
      return [(c[0] + s) / t, c[1] / t, c[2] / t, (c[3] + s) / t];
    };
    const mul = (A: number[], B: number[]) => [A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3], A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3]];
    const S1 = [2, 0.7, 0.7, 1.1], S2 = [0.5, -0.2, -0.2, 1.8];
    const R = sqrtSym(S1);
    const inner = sqrtSym(mul(mul(R, S2), R));
    const want = S1[0] + S1[3] + S2[0] + S2[3] - 2 * (inner[0] + inner[3]);
    expect(G.frechet2([0, 0], S1, [0, 0], S2).shape).toBeCloseTo(want, 10);
  });

  it("FID of a set with itself is 0 and is symmetric", () => {
    const r = makeRng(4);
    const a = Float64Array.from({ length: 400 }, () => r.normal());
    const b = Float64Array.from({ length: 400 }, () => r.normal() * 1.5 + 0.3);
    expect(G.fidOf(a, a).fid).toBeCloseTo(0, 10);
    expect(G.fidOf(a, b).fid).toBeCloseTo(G.fidOf(b, a).fid, 10);
  });

  it("precision and recall are 1 for identical sets and 0 for far-apart sets", () => {
    const r = makeRng(5);
    const a = Float64Array.from({ length: 200 }, () => r.normal());
    expect(G.precisionRecall(a, a, 3)).toEqual({ precision: 1, recall: 1 });
    const far = a.map((v) => v + 100);
    expect(G.precisionRecall(a, far, 3)).toEqual({ precision: 0, recall: 0 });
  });
});

describe("toy shapes", () => {
  it.each(["swiss", "smiley", "dot", "heart", "moons", "ring", "two", "eight"] as const)("%s has n points inside the view", (name) => {
    const pts = G.shapePoints(name, 120);
    expect(pts).toHaveLength(120);
    for (const [x, y] of pts) {
      expect(Math.abs(x)).toBeLessThan(2.3);
      expect(Math.abs(y)).toBeLessThan(1.9);
    }
  });

  it("drawn strokes are resampled evenly and capped", () => {
    const pts = G.resampleDrawing(
      [
        [
          [0, 0],
          [3, 0],
        ],
      ],
      300,
      0.1,
    );
    expect(pts).toHaveLength(30);
    expect(G.resampleDrawing([[[0, 0], [100, 0]]], 50)).toHaveLength(50);
  });
});
