import { describe, expect, it } from "vitest";
import {
  AEEngine, FVSBN, TSNE, UMAPLite, VAEEngine, aeFloor, axisSplit, binarize, cov2, gmmFromStrokes, gmmLogPdf, gmmMarginalX,
  gmmSampleAR, gmmScore, independentBits, langevinStep, makeDoodles, makeHighDim, makeVAE, neighbourKept, normCdf, pc1Angle2,
  pca, pcaReconstruct, pcaResidual, powerStep2, rasterize, reverseStep, rowPerplexity, sigmaLadder, sqDists, symEig, TARGETS,
  tsneP, umapAB, umapGraph, vaeExample, type V2,
} from "@/lib/ml/repr";
import { makeRng, randn } from "@/lib/ml/nn";

describe("doodles", () => {
  it("rasterises a stroke with ink only near it", () => {
    const img = rasterize([[[0.1, 0.5], [0.9, 0.5]]], 10);
    expect(img[5 * 10 + 5]).toBeGreaterThan(0.5); // row just below the line centre
    expect(img[0]).toBe(0);
    expect(Math.max(...img)).toBeLessThanOrEqual(1);
  });
  it("is seeded and has the requested size", () => {
    const a = makeDoodles({ size: 12, perKind: 5, kinds: ["0", "1"], seed: 3 });
    const b = makeDoodles({ size: 12, perKind: 5, kinds: ["0", "1"], seed: 3 });
    expect(a.X.length).toBe(10);
    expect(a.X[0].length).toBe(144);
    expect(Array.from(a.X[4])).toEqual(Array.from(b.X[4]));
    expect(new Set(a.y)).toEqual(new Set([0, 1]));
  });
});

describe("PCA", () => {
  it("Jacobi finds the eigenpairs of a symmetric matrix", () => {
    const A = [4, 1, 0, 1, 3, 1, 0, 1, 2];
    const { values, vectors } = symEig(A, 3);
    expect(values.reduce((s, v) => s + v, 0)).toBeCloseTo(9, 10); // trace
    for (let k = 0; k < 3; k++) {
      const v = vectors[k];
      for (let i = 0; i < 3; i++) expect(A[i * 3] * v[0] + A[i * 3 + 1] * v[1] + A[i * 3 + 2] * v[2]).toBeCloseTo(values[k] * v[i], 8);
    }
    expect(values[0]).toBeGreaterThanOrEqual(values[1]);
  });
  it("variance along + residual = total, and PC1 maximises the variance", () => {
    const rng = makeRng(2);
    const pts: V2[] = Array.from({ length: 200 }, () => { const a = 2 * randn(rng); const b = 0.5 * randn(rng); return [a * Math.cos(0.6) - b * Math.sin(0.6), a * Math.sin(0.6) + b * Math.cos(0.6)]; });
    const C = cov2(pts);
    const th = pc1Angle2(C);
    expect(th).toBeCloseTo(0.6, 1);
    const best = axisSplit(pts, th);
    for (const t of [0, 0.3, 1, 2]) {
      const s = axisSplit(pts, t);
      expect(s.along + s.perp).toBeCloseTo(best.total, 10);
      expect(s.along).toBeLessThanOrEqual(best.along + 1e-9);
    }
    // power iteration converges to PC1
    let a = 2.5;
    for (let i = 0; i < 40; i++) a = powerStep2(C, a);
    expect(a).toBeCloseTo(th, 6);
  });
  it("rank-k reconstruction error equals the discarded eigenvalues", () => {
    const { X } = makeDoodles({ size: 8, perKind: 15, kinds: ["0", "1", "7"], seed: 1 });
    const p = pca(X);
    expect(p.total).toBeCloseTo(X[0].length ? p.values.reduce((s, v) => s + v, 0) : 0, 10);
    for (const k of [0, 2, 5]) {
      let err = 0;
      for (const x of X) { const r = pcaReconstruct(p, x, k); for (let i = 0; i < x.length; i++) err += (x[i] - r[i]) ** 2; }
      expect(err / X.length).toBeCloseTo(pcaResidual(p, k), 6);
    }
    expect(pcaResidual(p, 64)).toBeCloseTo(0, 8);
  });
});

describe("t-SNE", () => {
  it("matches the requested perplexity and P sums to 1", () => {
    const { X } = makeHighDim("blobs", 1, 60);
    const D = sqDists(X);
    const { P, Pc } = tsneP(D, X.length, 10);
    expect(P.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 8);
    for (const i of [0, 17, 40]) expect(rowPerplexity(Pc, X.length, i)).toBeCloseTo(10, 2);
  });
  it("gradient matches finite differences of KL", () => {
    const { X } = makeHighDim("blobs", 2, 30);
    const t = new TSNE(X, { perplexity: 8, exaggerationIters: 0 });
    t.step(5);
    const g = t.gradient(1);
    const h = 1e-5;
    for (const k of [0, 7, 31]) {
      const old = t.Y[k];
      t.Y[k] = old + h; const up = t.kl();
      t.Y[k] = old - h; const dn = t.kl();
      t.Y[k] = old;
      expect(g[k]).toBeCloseTo((up - dn) / (2 * h), 4);
    }
  });
  it("separates clusters and keeps neighbours", () => {
    const { X, labels } = makeHighDim("blobs", 3, 90);
    const t = new TSNE(X, { perplexity: 15 });
    const k0 = t.kl();
    t.step(300);
    expect(t.kl()).toBeLessThan(k0);
    expect(neighbourKept(sqDists(X), t.Y, X.length, 5)).toBeGreaterThan(0.5);
    // nearest layout neighbour has the same label for almost everyone
    let same = 0;
    for (let i = 0; i < X.length; i++) {
      let b = -1, bd = Infinity;
      for (let j = 0; j < X.length; j++) if (j !== i) { const d = (t.Y[2 * i] - t.Y[2 * j]) ** 2 + (t.Y[2 * i + 1] - t.Y[2 * j + 1]) ** 2; if (d < bd) { bd = d; b = j; } }
      if (labels[b] === labels[i]) same++;
    }
    expect(same / X.length).toBeGreaterThan(0.95);
  });
});

describe("UMAP", () => {
  it("fits a, b like the reference for min_dist 0.1", () => {
    const { a, b } = umapAB(0.1, 1);
    expect(a).toBeCloseTo(1.58, 1);
    expect(b).toBeCloseTo(0.9, 1);
  });
  it("builds a symmetric fuzzy graph and lays out clusters", () => {
    const { X, labels } = makeHighDim("blobs", 4, 90);
    const D = sqDists(X);
    const e = umapGraph(D, X.length, 10);
    expect(e.every((q) => q.w > 0 && q.w <= 1 && q.i < q.j)).toBe(true);
    const u = new UMAPLite(X, { neighbors: 10, epochs: 200 }, D);
    u.step(200);
    expect(u.epoch).toBe(200);
    let same = 0;
    for (let i = 0; i < X.length; i++) {
      let b = -1, bd = Infinity;
      for (let j = 0; j < X.length; j++) if (j !== i) { const d = (u.Y[2 * i] - u.Y[2 * j]) ** 2 + (u.Y[2 * i + 1] - u.Y[2 * j + 1]) ** 2; if (d < bd) { bd = d; b = j; } }
      if (labels[b] === labels[i]) same++;
    }
    expect(same / X.length).toBeGreaterThan(0.9);
  });
});

describe("autoencoders", () => {
  it("a linear AE approaches the PCA floor", () => {
    const { X } = makeDoodles({ size: 8, perKind: 20, kinds: ["0", "1", "7"], seed: 2 });
    const e = new AEEngine({ k: 2, mode: "linear", lr: 0.01 }, X);
    const floor = aeFloor(pca(X), 2);
    const start = e.history[0];
    e.train(250);
    const end = e.history.at(-1)!;
    expect(end).toBeLessThan(start);
    expect(end).toBeGreaterThanOrEqual(floor - 1e-3);
    expect(end).toBeLessThan(floor * 1.15);
    const s = e.snapshot();
    expect(s.codes.length).toBe(X.length * 2);
  });
  it("VAE gradients match finite differences", () => {
    const { X } = makeDoodles({ size: 6, perKind: 2, kinds: ["0", "1"], seed: 1 });
    const m = makeVAE(36, { beta: 0.7, lr: 0, seed: 2, hidden: 5, batch: 1 });
    const eps: V2 = [0.3, -0.8];
    const gE = { W: m.enc.W.map((w) => new Float32Array(w.length)), b: m.enc.b.map((b) => new Float32Array(b.length)) };
    const gD = { W: m.dec.W.map((w) => new Float32Array(w.length)), b: m.dec.b.map((b) => new Float32Array(b.length)) };
    vaeExample(m, X[0], eps, 0.7, gE, gD);
    const L = () => { const r = vaeExample(m, X[0], eps, 0.7); return r.rec + 0.7 * r.kl; };
    const h = 1e-2;
    let worst = 0;
    for (const [net, g] of [[m.enc, gE], [m.dec, gD]] as const)
      for (let l = 0; l < net.W.length; l++)
        for (const i of [0, 3, net.W[l].length - 1]) {
          const old = net.W[l][i];
          net.W[l][i] = old + h; const up = L();
          net.W[l][i] = old - h; const dn = L();
          net.W[l][i] = old;
          const num = (up - dn) / (2 * h);
          worst = Math.max(worst, Math.abs(num - g.W[l][i]) / Math.max(1e-2, Math.abs(num) + Math.abs(g.W[l][i])));
        }
    expect(worst).toBeLessThan(2e-2);
  });
  it("VAE training lowers the negative ELBO; big beta squeezes KL", () => {
    const { X } = makeDoodles({ size: 8, perKind: 15, kinds: ["0", "1", "7"], seed: 3 });
    const a = new VAEEngine({ beta: 1 }, X, 3);
    const elbo0 = a.history[0].rec + a.history[0].kl;
    a.train(40);
    const h = a.history.at(-1)!;
    expect(h.rec + h.kl).toBeLessThan(elbo0);
    const b = new VAEEngine({ beta: 8 }, X, 3);
    b.train(40);
    expect(b.history.at(-1)!.kl).toBeLessThan(h.kl);
    const s = a.snapshot();
    expect(s.grid.length).toBe(9 * 64);
  });
});

describe("FVSBN", () => {
  it("learns the doodles better than independent pixels and keeps a prompt", () => {
    const { X } = makeDoodles({ size: 8, perKind: 30, kinds: ["0", "1", "7"], seed: 4 });
    const B = X.map(binarize);
    const m = new FVSBN(64);
    const first = m.trainStep(B);
    expect(first).toBeCloseTo(64, 0); // untrained: one bit per pixel
    let last = first;
    for (let i = 0; i < 150; i++) last = m.trainStep(B);
    expect(last).toBeLessThan(independentBits(B));
    const ll = B.reduce((s, x) => s + m.logLik(x), 0) / B.length;
    expect(-ll).toBeCloseTo(last, 0);
    const rng = makeRng(1);
    const s = m.sample(rng, 1, B[0], 20);
    expect(Array.from(s.slice(0, 20))).toEqual(Array.from(B[0].slice(0, 20)));
    // greedy sampling is deterministic
    expect(Array.from(m.sample(makeRng(1), 0))).toEqual(Array.from(m.sample(makeRng(9), 0)));
  });
});

describe("Gaussian-mixture zoo", () => {
  const g = gmmFromStrokes(TARGETS.heart, 30, 0.06);
  it("has K components and a normalised density", () => {
    expect(g.means.length).toBe(30);
    let s = 0;
    const h = 0.02;
    for (let x = -1.5; x < 1.5; x += h) for (let y = -1.5; y < 1.5; y += h) s += Math.exp(gmmLogPdf(g, x, y)) * h * h;
    expect(s).toBeCloseTo(1, 2);
    let m = 0;
    for (let x = -1.5; x < 1.5; x += 0.005) m += gmmMarginalX(g, x) * 0.005;
    expect(m).toBeCloseTo(1, 3);
  });
  it("score is the gradient of the log density (also when noised)", () => {
    for (const nv of [0, 0.3]) {
      const [gx, gy] = gmmScore(g, 0.2, -0.1, nv);
      const h = 1e-5;
      expect(gx).toBeCloseTo((gmmLogPdf(g, 0.2 + h, -0.1, nv) - gmmLogPdf(g, 0.2 - h, -0.1, nv)) / (2 * h), 4);
      expect(gy).toBeCloseTo((gmmLogPdf(g, 0.2, -0.1 + h, nv) - gmmLogPdf(g, 0.2, -0.1 - h, nv)) / (2 * h), 4);
    }
  });
  it("reverse diffusion and the probability-flow ODE land on the target", () => {
    const rng = makeRng(5);
    const sig = sigmaLadder(60, 1.5, 0.01);
    for (const stoch of [true, false]) {
      let pts: V2[] = Array.from({ length: 200 }, () => [1.5 * randn(rng), 1.5 * randn(rng)]);
      for (let i = 0; i + 1 < sig.length; i++) pts = pts.map((p) => reverseStep(g, p, sig[i], sig[i + 1], stoch ? rng : null));
      const ll = pts.reduce((s, p) => s + gmmLogPdf(g, p[0], p[1]), 0) / pts.length;
      // true samples average ≈ −0.19 here; pure noise scores far lower
      expect(ll).toBeGreaterThan(-0.6);
    }
  });
  it("Langevin and AR samplers stay on the target", () => {
    const rng = makeRng(6);
    let pts: V2[] = Array.from({ length: 100 }, () => [rng() * 2 - 1, rng() * 2 - 1]);
    for (let t = 0; t < 300; t++) pts = pts.map((p) => langevinStep(g, p, 0.0005, rng));
    expect(pts.reduce((s, p) => s + gmmLogPdf(g, p[0], p[1]), 0) / pts.length).toBeGreaterThan(-0.6);
    const ar = Array.from({ length: 200 }, () => gmmSampleAR(g, rng));
    expect(ar.reduce((s, r) => s + gmmLogPdf(g, r.x1, r.x2), 0) / ar.length).toBeGreaterThan(-0.6);
    expect(normCdf(0)).toBeCloseTo(0.5, 7);
    expect(normCdf(1.96)).toBeCloseTo(0.975, 3);
  });
});
