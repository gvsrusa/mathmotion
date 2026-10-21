import { describe, expect, it } from "vitest";
import {
  betaPdf, cholesky, coinEstimates, dot, glmGradient, glmIRLS, glmLogLik, gpCov, gpFitEll, gpLogMarginal, gpPosterior, gram, kernel, kktViolation,
  knnLooCurve, knnQuery, knnRegionGrid, lgamma, liftRadial, nbPosterior, nbTrain, nbWordProb, phiQuad, smoInit, smoStep, svmDecision, svmMargin,
  svmObjectives, svmWeights, trainSvm, type LPt,
} from "@/lib/ml/kernels";
import { makeDataset, makeRng, randn } from "@/lib/ml/nn";

const blobs = (n: number, seed: number, sep = 0.5, sd = 0.18) => {
  const r = makeRng(seed);
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2 ? 1 : -1;
    X.push([c * sep + sd * randn(r), c * sep * 0.4 + sd * randn(r)]);
    y.push(c);
  }
  return { X, y };
};

describe("kernels", () => {
  it("degree-2 feature map reproduces the quadratic kernel", () => {
    const k = kernel({ kind: "poly", degree: 2, c: 0 });
    for (const [a, b] of [[[0.3, -0.7], [1.2, 0.4]], [[-1, 2], [0.5, 0.5]]]) expect(dot(phiQuad(a), phiQuad(b))).toBeCloseTo(k(a, b), 12);
  });
  it("RBF Gram matrices are positive definite and have unit diagonal", () => {
    const X = makeDataset("circle", 30, 0.1, 2).map((p) => [p.x, p.y]);
    const K = gram(X, { kind: "rbf", gamma: 3 });
    expect(K.every((r, i) => r[i] === 1)).toBe(true);
    expect(() => cholesky(K, 1e-9)).not.toThrow();
  });
  it("radial lift sends a circle to a level plane", () => {
    expect(liftRadial([0.6, 0.8])[2]).toBeCloseTo(1, 12);
  });
});

describe("SVM by SMO", () => {
  it("two points: hard margin is the perpendicular bisector with margin = distance", () => {
    const m = trainSvm([[-1, 0], [1, 0]], [-1, 1], 1e6, { kind: "linear" }, { tol: 1e-9 });
    const w = svmWeights(m);
    expect(w[0]).toBeCloseTo(1, 6);
    expect(w[1]).toBeCloseTo(0, 6);
    expect(m.b).toBeCloseTo(0, 6);
    expect(svmMargin(m)).toBeCloseTo(2, 6);
    expect(m.alpha[0]).toBeCloseTo(0.5, 6);
  });
  it("known 4-point hard-margin solution", () => {
    // positives (2,2),(3,3); negatives (0,0),(1,0) → SVs (2,2) and (1,0)... check against the analytic answer
    const X = [[2, 2], [3, 3], [0, 0], [1, 0]];
    const y = [1, 1, -1, -1];
    const m = trainSvm(X, y, 1e6, { kind: "linear" }, { tol: 1e-10 });
    // margins: y f(x) = 1 on SVs, > 1 elsewhere
    for (const i of m.sv) expect(y[i] * svmDecision(m, X[i])).toBeCloseTo(1, 5);
    X.forEach((x, i) => expect(y[i] * svmDecision(m, x)).toBeGreaterThanOrEqual(1 - 1e-6));
    // closest-pair geometry: (1,0)–(2,2) segment, w ∥ (1,2), margin = |(1,2)|·… = distance between supporting lines
    const w = svmWeights(m);
    expect(w[1] / w[0]).toBeCloseTo(2, 4);
    expect(svmMargin(m)).toBeCloseTo(Math.sqrt(5), 4);
  });
  it.each([0.1, 1, 10])("KKT conditions and strong duality hold (C = %s)", (C) => {
    const { X, y } = blobs(40, 7, 0.35, 0.25);
    const m = trainSvm(X, y, C, { kind: "linear" }, { tol: 1e-6 });
    expect(m.converged).toBe(true);
    expect(kktViolation(m)).toBeLessThan(1e-3);
    expect(Math.abs(m.alpha.reduce((s, a, i) => s + a * m.y[i], 0))).toBeLessThan(1e-9);
    m.alpha.forEach((a) => {
      expect(a).toBeGreaterThanOrEqual(-1e-12);
      expect(a).toBeLessThanOrEqual(C + 1e-12);
    });
    const o = svmObjectives(m);
    expect(Math.abs(o.primal - o.dual) / Math.max(1, Math.abs(o.primal))).toBeLessThan(1e-3);
  });
  it("RBF kernel separates rings that no line can", () => {
    const pts = makeDataset("circle", 80, 0.05, 3);
    const X = pts.map((p) => [p.x, p.y]);
    const y = pts.map((p) => (p.label ? 1 : -1));
    const rbf = trainSvm(X, y, 10, { kind: "rbf", gamma: 4 }, { tol: 1e-4 });
    const acc = (m: ReturnType<typeof trainSvm>) => X.filter((x, i) => Math.sign(svmDecision(m, x)) === y[i]).length / X.length;
    expect(acc(rbf)).toBeGreaterThan(0.97);
    expect(kktViolation(rbf)).toBeLessThan(1e-3);
    const lin = trainSvm(X, y, 10, { kind: "linear" });
    expect(acc(lin)).toBeLessThan(0.8);
    // lifting with x² + y² makes the rings linearly separable
    const L = X.map(liftRadial);
    const lifted = trainSvm(L, y, 100, { kind: "linear" });
    expect(L.filter((x, i) => Math.sign(svmDecision(lifted, x)) === y[i]).length / L.length).toBeGreaterThan(0.97);
  });
  it("smaller C means a wider street and more support vectors", () => {
    const { X, y } = blobs(40, 11, 0.3, 0.25);
    const a = trainSvm(X, y, 0.05);
    const b = trainSvm(X, y, 50);
    expect(svmMargin(a)).toBeGreaterThan(svmMargin(b));
    expect(a.sv.length).toBeGreaterThanOrEqual(b.sv.length);
  });
  it("each SMO step increases the dual objective", () => {
    const { X, y } = blobs(20, 5);
    const K = gram(X, { kind: "linear" });
    const s = smoInit(y);
    const dual = () => {
      let q = 0;
      for (let i = 0; i < y.length; i++) for (let j = 0; j < y.length; j++) q += s.alpha[i] * s.alpha[j] * y[i] * y[j] * K[i][j];
      return s.alpha.reduce((t, a) => t + a, 0) - q / 2;
    };
    let prev = dual();
    for (let t = 0; t < 30 && !s.done; t++) {
      smoStep(s, K, y, 1, 1e-6);
      const d = dual();
      expect(d).toBeGreaterThanOrEqual(prev - 1e-12);
      prev = d;
    }
  });
});

describe("Gaussian processes", () => {
  const p = { ell: 0.4, sf2: 1, sn2: 0.01 };
  it("one observation matches the closed form", () => {
    const k = gpCov(0.3, 0.1, p);
    const g = gpPosterior([0.1], [2], [0.3], p);
    expect(g.mean[0]).toBeCloseTo((k * 2) / (1 + 0.01), 12);
    expect(g.variance[0]).toBeCloseTo(1 - (k * k) / 1.01, 12);
  });
  it("two observations match the explicit 2×2 inverse", () => {
    const X = [-0.2, 0.5];
    const y = [1, -0.5];
    const q = 0.1;
    const a = 1 + p.sn2;
    const c = gpCov(X[0], X[1], p);
    const det = a * a - c * c;
    const inv = [[a / det, -c / det], [-c / det, a / det]];
    const ks = X.map((x) => gpCov(x, q, p));
    const iy = [inv[0][0] * y[0] + inv[0][1] * y[1], inv[1][0] * y[0] + inv[1][1] * y[1]];
    const ik = [inv[0][0] * ks[0] + inv[0][1] * ks[1], inv[1][0] * ks[0] + inv[1][1] * ks[1]];
    const g = gpPosterior(X, y, [q], p);
    expect(g.mean[0]).toBeCloseTo(ks[0] * iy[0] + ks[1] * iy[1], 12);
    expect(g.variance[0]).toBeCloseTo(1 - (ks[0] * ik[0] + ks[1] * ik[1]), 12);
    const lml = -0.5 * (y[0] * iy[0] + y[1] * iy[1]) - 0.5 * Math.log(det) - Math.log(2 * Math.PI);
    expect(g.lml).toBeCloseTo(lml, 10);
    expect(gpLogMarginal(X, y, p)).toBeCloseTo(lml, 10);
  });
  it("noise-free posterior interpolates and has zero variance at the data", () => {
    const g = gpPosterior([0, 0.5], [1, 2], [0, 0.5, 3], { ell: 0.3, sn2: 1e-10 });
    expect(g.mean[0]).toBeCloseTo(1, 6);
    expect(g.mean[1]).toBeCloseTo(2, 6);
    expect(g.variance[0]).toBeLessThan(1e-6);
    expect(g.variance[2]).toBeCloseTo(1, 6); // far away: back to the prior
    expect(g.mean[2]).toBeCloseTo(0, 6);
  });
  it("posterior covariance is symmetric and Matérn / periodic kernels behave", () => {
    const g = gpPosterior([0, 0.4], [0.3, -0.2], [-0.5, 0, 0.2, 0.9], p);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) expect(g.cov[i][j]).toBeCloseTo(g.cov[j][i], 12);
    expect(gpCov(0, 0.7, { kernel: "periodic", ell: 1, period: 0.7 })).toBeCloseTo(1, 12);
    const r = 0.3;
    const s = (Math.sqrt(3) * r) / 0.5;
    expect(gpCov(0, r, { kernel: "matern32", ell: 0.5 })).toBeCloseTo((1 + s) * Math.exp(-s), 12);
  });
  it("type-II ML recovers a sensible length-scale", () => {
    const X = Array.from({ length: 25 }, (_, i) => -1 + (2 * i) / 24);
    const y = X.map((x) => Math.sin(3 * x));
    const ell = gpFitEll(X, y, { sn2: 1e-4 });
    expect(ell).toBeGreaterThan(0.2);
    expect(ell).toBeLessThan(0.8);
  });
});

describe("MLE, MAP and GLMs", () => {
  it("coin estimates", () => {
    const e = coinEstimates(7, 10, 3, 3);
    expect(e.mle).toBeCloseTo(0.7, 12);
    expect(e.map).toBeCloseTo(9 / 14, 12);
    expect(e.mean).toBeCloseTo(10 / 16, 12);
    expect(coinEstimates(3, 3).map).toBe(1); // flat prior: MAP = MLE
  });
  it("lgamma and the Beta density integrate correctly", () => {
    expect(Math.exp(lgamma(5))).toBeCloseTo(24, 9);
    expect(lgamma(0.5)).toBeCloseTo(0.5 * Math.log(Math.PI), 9);
    let s = 0;
    const N = 20000;
    for (let i = 0; i < N; i++) s += betaPdf((i + 0.5) / N, 3, 5) / N;
    expect(s).toBeCloseTo(1, 4);
  });
  it("Gaussian GLM = least squares; λ > 0 gives ridge in one Newton step", () => {
    const x = [0, 1, 2, 3, 4];
    const y = [1.1, 2.9, 5.2, 7.1, 8.8];
    const { beta, path } = glmIRLS("gaussian", x, y);
    expect(path.length).toBeLessThanOrEqual(3);
    const n = x.length;
    const mx = x.reduce((a, b) => a + b) / n;
    const my = y.reduce((a, b) => a + b) / n;
    const b1 = x.reduce((s, xi, i) => s + (xi - mx) * (y[i] - my), 0) / x.reduce((s, xi) => s + (xi - mx) ** 2, 0);
    expect(beta[1]).toBeCloseTo(b1, 9);
    expect(beta[0]).toBeCloseTo(my - b1 * mx, 9);
    // ridge: (XᵀX + λI)β = Xᵀy
    const lam = 2;
    const r = glmIRLS("gaussian", x, y, lam).beta;
    const A = [[n + lam, x.reduce((a, b) => a + b)], [x.reduce((a, b) => a + b), x.reduce((s, v) => s + v * v, 0) + lam]];
    const rhs = [y.reduce((a, b) => a + b), x.reduce((s, v, i) => s + v * y[i], 0)];
    const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
    expect(r[0]).toBeCloseTo((A[1][1] * rhs[0] - A[0][1] * rhs[1]) / det, 9);
    expect(r[1]).toBeCloseTo((-A[1][0] * rhs[0] + A[0][0] * rhs[1]) / det, 9);
  });
  it.each(["bernoulli", "poisson"] as const)("IRLS for %s reaches a stationary point of the log-likelihood", (f) => {
    const x = [-2, -1.2, -0.5, 0, 0.4, 1, 1.5, 2.2];
    const y = f === "bernoulli" ? [0, 0, 1, 0, 1, 0, 1, 1] : [0, 1, 1, 2, 1, 3, 4, 7];
    const { beta, converged } = glmIRLS(f, x, y);
    expect(converged).toBe(true);
    const g = glmGradient(f, x, y, beta);
    expect(Math.hypot(...g)).toBeLessThan(1e-8);
    const l = glmLogLik(f, x, y, ...beta);
    for (const [d0, d1] of [[0.05, 0], [0, 0.05], [-0.05, 0.03]]) expect(glmLogLik(f, x, y, beta[0] + d0, beta[1] + d1)).toBeLessThan(l);
    // MAP shrinks toward 0
    const map = glmIRLS(f, x, y, 5).beta;
    expect(Math.hypot(...map)).toBeLessThan(Math.hypot(...beta));
  });
  it("separable logistic data: MLE diverges, MAP stays finite", () => {
    const x = [-2, -1, 1, 2];
    const y = [0, 0, 1, 1];
    expect(glmIRLS("bernoulli", x, y).converged).toBe(false);
    const m = glmIRLS("bernoulli", x, y, 0.5);
    expect(m.converged).toBe(true);
    expect(Math.abs(m.beta[1])).toBeLessThan(5);
  });
});

describe("k-nearest neighbours", () => {
  const pts: LPt[] = [
    { x: 0, y: 0, label: 0 },
    { x: 0.1, y: 0, label: 0 },
    { x: 0.5, y: 0.5, label: 1 },
    { x: 0.6, y: 0.4, label: 1 },
    { x: 0.55, y: 0.45, label: 1 },
  ];
  it("queries, votes and metrics", () => {
    const q = knnQuery(pts, 0.05, 0.02, 3);
    expect(q.idx.slice(0, 2).sort()).toEqual([0, 1]);
    expect(q.votes).toEqual([2, 1]);
    expect(q.pred).toBe(0);
    expect(knnQuery(pts, 0.3, 0.3, 5).pred).toBe(1);
    // L1 vs L∞ radius for the same neighbour
    expect(knnQuery([{ x: 0.3, y: 0.4, label: 0 }], 0, 0, 1, "l1").radius).toBeCloseTo(0.7, 12);
    expect(knnQuery([{ x: 0.3, y: 0.4, label: 0 }], 0, 0, 1, "linf").radius).toBeCloseTo(0.4, 12);
    expect(knnQuery([{ x: 0.3, y: 0.4, label: 0 }], 0, 0, 1, "l2").radius).toBeCloseTo(0.5, 12);
  });
  it("leave-one-out curve and region grid", () => {
    const d = makeDataset("moons", 60, 0.15, 4);
    const c = knnLooCurve(d, 15);
    expect(c).toHaveLength(15);
    expect(Math.min(...c)).toBeLessThan(0.2);
    const g = knnRegionGrid(d, 10, 5);
    expect(g.length).toBe(100);
    expect(Math.max(...g)).toBeLessThanOrEqual(1.01);
    // k = all points: every cell predicts the majority
    const all = knnRegionGrid(pts, 6, pts.length);
    expect([...all].every((v) => v > 0.5)).toBe(true);
  });
});

describe("naive Bayes", () => {
  const docs = [
    { tokens: ["free", "money", "now"], label: 1 },
    { tokens: ["free", "prize"], label: 1 },
    { tokens: ["lunch", "now"], label: 0 },
    { tokens: ["meeting", "lunch", "money"], label: 0 },
  ];
  const m = nbTrain(docs, ["ham", "spam"], 1);
  it("Laplace-smoothed word probabilities", () => {
    const V = m.vocab.length; // free money now prize lunch meeting = 6
    expect(V).toBe(6);
    const w = m.vocab.indexOf("free");
    expect(nbWordProb(m, 1, w)).toBeCloseTo(3 / (5 + 6), 12);
    expect(nbWordProb(m, 0, w)).toBeCloseTo(1 / (5 + 6), 12);
    for (const c of [0, 1]) expect(m.vocab.reduce((s, _, i) => s + nbWordProb(m, c, i), 0)).toBeCloseTo(1, 12);
  });
  it("posterior matches a hand computation and sums to 1", () => {
    const p = nbPosterior(m, ["free", "lunch"]);
    const spam = 0.5 * (3 / 11) * (1 / 11);
    const ham = 0.5 * (1 / 11) * (3 / 11);
    expect(p.posterior[1]).toBeCloseTo(spam / (spam + ham), 12);
    expect(p.posterior[0] + p.posterior[1]).toBeCloseTo(1, 12);
    const q = nbPosterior(m, ["free", "free", "prize"]);
    expect(q.posterior[1]).toBeGreaterThan(0.9);
  });
  it("α = 0: one unseen word vetoes a class (the zero-frequency problem)", () => {
    const z = nbTrain(docs, ["ham", "spam"], 0);
    const p = nbPosterior(z, ["money", "now", "lunch"]);
    expect(p.posterior[1]).toBe(0); // "lunch" never appeared in spam
    // both classes vetoed: no information left, the posterior falls back to uniform
    expect(nbPosterior(z, ["free", "lunch"]).posterior).toEqual([0.5, 0.5]);
  });
});
