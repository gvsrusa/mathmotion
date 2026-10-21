import { describe, expect, it } from "vitest";
import {
  NUMBER_RULES, SORT_RULES, crossEntropy, curveAgreement, eig2, entropy, gdPath, gridAgreement, l1, lasso2, lassoKKT,
  lassoLambdaMax, lineData, linearlySeparable, logAccuracy, logGrad, logLoss, mae, mse, mseGrad, mseHessian, ols, quadH,
  quadLoss, quadSteps, quizPoints, ridge2, sampleCat, scaledQuad, sigmoid, softThreshold, softmaxGrad, softmaxT, softplus,
  standardize, stepsToTol, twoBlobs, type Quad, type XY,
} from "@/lib/ml/supervised";
import { gridPoint } from "@/lib/ml/nn";

const num = (f: (v: number) => number, x: number, h = 1e-6) => (f(x + h) - f(x - h)) / (2 * h);

describe("TeachDot rules and scores", () => {
  it("rules give the documented colours", () => {
    expect(SORT_RULES.island.f(0, 0)).toBe(1);
    expect(SORT_RULES.island.f(0.9, 0.9)).toBe(0);
    expect(SORT_RULES.checker.f(0.5, 0.5)).toBe(1);
    expect(SORT_RULES.checker.f(-0.5, 0.5)).toBe(0);
    expect(SORT_RULES.sky.f(0, 0.5)).toBe(1);
    expect(SORT_RULES.wave.f(0.5, -0.9)).toBe(0);
    expect(NUMBER_RULES.hill.f(0)).toBeCloseTo(0.8);
    expect(NUMBER_RULES.ramp.f(1)).toBeCloseTo(0.6);
  });
  it("grid agreement is 1 for the rule itself and about ½ for its opposite on checkerboard", () => {
    const n = 20;
    const g = new Float32Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) g[j * n + i] = SORT_RULES.island.f(...gridPoint(i, j, n));
    expect(gridAgreement(g, n, SORT_RULES.island.f)).toBe(1);
    expect(gridAgreement(g.map((v) => 1 - v), n, SORT_RULES.island.f)).toBe(0);
    expect(gridAgreement(new Float32Array(n * n).fill(1), n, SORT_RULES.checker.f)).toBeCloseTo(0.5, 5);
  });
  it("curve agreement counts samples within the tolerance", () => {
    const n = 10;
    const c = Array.from({ length: n }, (_, i) => NUMBER_RULES.ramp.f(-1 + (2 * (i + 0.5)) / n));
    expect(curveAgreement(c, NUMBER_RULES.ramp.f)).toBe(1);
    expect(curveAgreement(c.map((v) => v + 1), NUMBER_RULES.ramp.f)).toBe(0);
  });
  it("quiz points are seeded and inside the board", () => {
    const a = quizPoints(12, 4);
    expect(a).toEqual(quizPoints(12, 4));
    expect(a.every(([x, y]) => Math.abs(x) < 0.95 && Math.abs(y) < 0.95)).toBe(true);
  });
});

describe("1-D linear regression", () => {
  const d: XY[] = [{ x: 0, y: 1 }, { x: 1, y: 3 }, { x: 2, y: 5 }];
  it("OLS recovers an exact line, and its MSE is 0", () => {
    const [w, b] = ols(d);
    expect(w).toBeCloseTo(2);
    expect(b).toBeCloseTo(1);
    expect(mse(d, w, b)).toBeCloseTo(0);
    expect(mae(d, 0, 0)).toBeCloseTo(3);
  });
  it("gradient matches finite differences, and vanishes at OLS", () => {
    const g = mseGrad(d, 0.3, -0.4);
    expect(g[0]).toBeCloseTo(num((w) => mse(d, w, -0.4), 0.3), 5);
    expect(g[1]).toBeCloseTo(num((b) => mse(d, 0.3, b), -0.4), 5);
    const noisy = lineData(30, 0.8, 0.5, 0.3, 7);
    const [w, b] = ols(noisy);
    const g0 = mseGrad(noisy, w, b);
    expect(Math.abs(g0[0]) + Math.abs(g0[1])).toBeLessThan(1e-10);
  });
  it("Hessian eigenvalues set the stability limit 2/λmax", () => {
    const noisy = lineData(30, 0.8, 0.5, 0.3, 7);
    const H = mseHessian(noisy);
    const { l1: big } = eig2(...H);
    const g = (p: [number, number]) => mseGrad(noisy, p[0], p[1]);
    expect(gdPath(g, [-1, 2], 0.95 * (2 / big), 400).diverged).toBe(false);
    expect(gdPath(g, [-1, 2], 1.05 * (2 / big), 400).diverged).toBe(true);
    const ok = gdPath(g, [-1, 2], 1 / big, 2000).path.at(-1)!;
    const [w, b] = ols(noisy);
    expect(ok[0]).toBeCloseTo(w, 4);
    expect(ok[1]).toBeCloseTo(b, 4);
  });
  it("eig2 returns orthonormal eigenvectors", () => {
    const e = eig2(3, 1, 2);
    const A = [[3, 1], [1, 2]];
    for (const [l, v] of [[e.l1, e.v1], [e.l2, e.v2]] as const) {
      expect(A[0][0] * v[0] + A[0][1] * v[1]).toBeCloseTo(l * v[0]);
      expect(A[1][0] * v[0] + A[1][1] * v[1]).toBeCloseTo(l * v[1]);
    }
    expect(e.v1[0] * e.v2[0] + e.v1[1] * e.v2[1]).toBeCloseTo(0);
    expect(eig2(2, 0, 5).l1).toBe(5);
  });
  it("stepsToTol finds the first step under the tolerance", () => {
    expect(stepsToTol([10, 1, 0.1, 0.005], 0, 1e-3)).toBe(3);
    expect(stepsToTol([10, 9], 0)).toBe(-1);
  });
});

describe("regularization on a 2-D quadratic", () => {
  const q: Quad = { H: quadH(3, 1, 0.5), ws: [1.2, 0.4] };
  it("ridge solves (H + λI) w = H w*, shrinking toward 0", () => {
    expect(ridge2(q, 0)[0]).toBeCloseTo(1.2);
    const w = ridge2(q, 2);
    const [a, b, c] = q.H;
    expect((a + 2) * w[0] + b * w[1]).toBeCloseTo(a * 1.2 + b * 0.4);
    expect(b * w[0] + (c + 2) * w[1]).toBeCloseTo(b * 1.2 + c * 0.4);
    expect(Math.hypot(...w)).toBeLessThan(Math.hypot(1.2, 0.4));
  });
  it("soft-thresholding", () => {
    expect(softThreshold(3, 1)).toBe(2);
    expect(softThreshold(-3, 1)).toBe(-2);
    expect(softThreshold(0.5, 1)).toBe(0);
  });
  it("lasso satisfies KKT, gives exact zeros, and is 0 beyond λmax", () => {
    for (const lam of [0, 0.3, 0.8, 1.5]) expect(lassoKKT(q, lasso2(q, lam), lam)).toBeLessThan(1e-9);
    const lmax = lassoLambdaMax(q);
    expect(lasso2(q, lmax * 1.001)).toEqual([0, 0]);
    // somewhere below λmax exactly one coordinate is zero
    const mid = lasso2(q, lmax * 0.8);
    expect(mid.filter((v) => v === 0).length).toBe(1);
    expect(quadLoss(q, q.ws)).toBe(0);
    expect(l1([1, -2])).toBe(3);
  });
  it("diagonal H: lasso is coordinate-wise soft-thresholding", () => {
    const qd: Quad = { H: [2, 0, 1], ws: [1, 0.3] };
    const w = lasso2(qd, 0.5);
    expect(w[0]).toBeCloseTo(softThreshold(2, 0.5) / 2);
    expect(w[1]).toBe(0);
  });
});

describe("logistic regression", () => {
  it("sigmoid and softplus are stable and consistent", () => {
    expect(sigmoid(0)).toBe(0.5);
    expect(sigmoid(-800)).toBeGreaterThanOrEqual(0);
    expect(sigmoid(800)).toBe(1);
    expect(softplus(1000)).toBeCloseTo(1000);
    expect(softplus(0)).toBeCloseTo(Math.LN2);
    expect(num(softplus, 0.7)).toBeCloseTo(sigmoid(0.7), 6);
  });
  it("log loss at w = 0 is ln 2 and its gradient matches finite differences", () => {
    const d = twoBlobs(40, [0.4, 0.3], 0.3, 2);
    expect(logLoss(d, [0, 0], 0)).toBeCloseTo(Math.LN2);
    const g = logGrad(d, [0.5, -0.2], 0.1);
    expect(g[0]).toBeCloseTo(num((v) => logLoss(d, [v, -0.2], 0.1), 0.5), 6);
    expect(g[1]).toBeCloseTo(num((v) => logLoss(d, [0.5, v], 0.1), -0.2), 6);
    expect(g[2]).toBeCloseTo(num((v) => logLoss(d, [0.5, -0.2], v), 0.1), 6);
  });
  it("separable data: loss keeps falling as the weights grow (no finite MLE)", () => {
    const d = [{ x: -0.5, y: 0, label: 0 }, { x: -0.3, y: 0.2, label: 0 }, { x: 0.4, y: 0, label: 1 }, { x: 0.6, y: -0.1, label: 1 }];
    expect(linearlySeparable(d)).toBe(true);
    expect(logLoss(d, [10, 0], 0)).toBeLessThan(logLoss(d, [5, 0], 0));
    expect(logLoss(d, [40, 0], 0)).toBeLessThan(1e-3);
    expect(logAccuracy(d, [1, 0], 0)).toBe(1);
    const xor = [{ x: 1, y: 1, label: 1 }, { x: -1, y: -1, label: 1 }, { x: 1, y: -1, label: 0 }, { x: -1, y: 1, label: 0 }];
    expect(linearlySeparable(xor)).toBe(false);
  });
});

describe("softmax with temperature", () => {
  it("sums to 1, is shift invariant, sharpens as T → 0 and flattens as T → ∞", () => {
    const z = [2, 1, 0.1];
    const p = softmaxT(z);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
    expect(softmaxT(z.map((v) => v + 100))[0]).toBeCloseTo(p[0]);
    expect(p[0]).toBeCloseTo(0.659, 3);
    expect(softmaxT(z, 0.01)[0]).toBeCloseTo(1, 6);
    const flat = softmaxT(z, 1e6);
    expect(flat[2]).toBeCloseTo(1 / 3, 4);
    expect(entropy(flat, 2)).toBeCloseTo(Math.log2(3), 4);
    expect(entropy([1, 0, 0])).toBe(0);
  });
  it("cross-entropy gradient is (p − y)/T", () => {
    const z = [0.5, -1, 2];
    for (const T of [1, 2.5]) {
      const g = softmaxGrad(softmaxT(z, T), 0, T);
      for (let i = 0; i < 3; i++) {
        const f = (v: number) => crossEntropy(softmaxT(z.map((w, j) => (j === i ? v : w)), T), 0);
        expect(g[i]).toBeCloseTo(num(f, z[i]), 6);
      }
      expect(g.reduce((a, b) => a + b, 0)).toBeCloseTo(0);
    }
  });
  it("categorical sampling follows the CDF", () => {
    expect(sampleCat([0.2, 0.5, 0.3], 0.1)).toBe(0);
    expect(sampleCat([0.2, 0.5, 0.3], 0.69)).toBe(1);
    expect(sampleCat([0.2, 0.5, 0.3], 0.71)).toBe(2);
    expect(sampleCat([0.2, 0.5, 0.3], 0.99999)).toBe(2);
  });
});

describe("feature scaling", () => {
  it("scaledQuad: minimum at (1, 1/s), Hessian 2DCD, condition number grows like s²", () => {
    const q = scaledQuad(6, 0.4);
    expect(q.f(q.wstar)).toBeCloseTo(0);
    const g = q.grad([0.3, 0.2]);
    expect(g[0]).toBeCloseTo(num((v) => q.f([v, 0.2]), 0.3), 5);
    expect(g[1]).toBeCloseTo(num((v) => q.f([0.3, v]), 0.2), 5);
    const q1 = scaledQuad(1, 0.4);
    expect(q1.kappa).toBeCloseTo(1.4 / 0.6); // (1 + ρ)/(1 − ρ)
    expect(q.kappa).toBeGreaterThan(30);
  });
  it("best fixed step converges far faster after scaling", () => {
    const raw = scaledQuad(6, 0.4);
    const sc = scaledQuad(1, 0.4);
    const nRaw = quadSteps(raw.lrBest, [raw.lmax, raw.lmin]);
    const nSc = quadSteps(sc.lrBest, [sc.lmax, sc.lmin]);
    expect(nSc).toBeLessThan(10);
    expect(nRaw).toBeGreaterThan(5 * nSc);
    expect(quadSteps(raw.lrMax * 1.01, [raw.lmax, raw.lmin])).toBe(Infinity);
    // the GD path agrees with the rate bound
    const path = gdPath(sc.grad, [0, 0], sc.lrBest, 60).path;
    expect(Math.hypot(path[nSc][0] - 1, path[nSc][1] - 1)).toBeLessThan(1e-3 * Math.SQRT2 * 1.01);
  });
  it("standardize gives mean 0 and sd 1", () => {
    const s = standardize([[1, 100], [2, 300], [3, 200]]);
    const col = (j: number) => s.rows.map((r) => r[j]);
    expect(col(0).reduce((a, b) => a + b, 0)).toBeCloseTo(0);
    expect(Math.sqrt(col(1).reduce((a, b) => a + b * b, 0) / 3)).toBeCloseTo(1);
    expect(s.mu).toEqual([2, 200]);
  });
});
