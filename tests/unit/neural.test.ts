import { describe, expect, it } from "vitest";
import {
  ACT_INFO, CURVES, backpropExpr, chainGain, countPieces, deadUnits, erf, evalExpr, evalRelu, foldPoint, halfPlanePoly, hat,
  isMistake, layoutExpr, lineInBox, lineInRect, mistakes, mlp1, nextMistake, novikoff, numGradExpr, outputLine, parseExpr,
  percData, percTrain, percUpdate, reluInterp, sampledFn, supError, tent, tentPow, topoOrder, type ActKey,
} from "@/lib/ml/neural";
import { createNet, predict } from "@/lib/ml/nn";

describe("perceptron", () => {
  it("update rule moves w toward a misclassified orange point", () => {
    const m = percUpdate({ w: [0, 0], b: 0 }, { x: 1, y: 2, label: 1 }, 0.5);
    expect(m).toEqual({ w: [0.5, 1], b: 0.5 });
    const n = percUpdate(m, { x: 1, y: 0, label: 0 }, 1);
    expect(n).toEqual({ w: [-0.5, 1], b: -0.5 });
  });
  it("a point on the line counts as a mistake", () => {
    expect(isMistake({ w: [0, 0], b: 0 }, { x: 0.3, y: 0.3, label: 0 })).toBe(true);
  });
  it("nextMistake scans cyclically", () => {
    const pts = [{ x: 1, y: 0, label: 1 }, { x: -1, y: 0, label: 1 }, { x: 0.5, y: 0, label: 1 }];
    const m = { w: [1, 0] as [number, number], b: 0 };
    expect(nextMistake(m, pts, 2)).toBe(1);
    expect(nextMistake({ w: [0, 0], b: 1 }, pts)).toBe(-1);
  });
  it("converges on separable data within Novikoff's bound (from w = 0)", () => {
    for (const seed of [1, 2, 3, 4]) {
      const pts = percData("apart", 24, seed);
      const run = percTrain(pts, { w: [0, 0], b: 0 }, 1, 5000);
      expect(run.converged).toBe(true);
      expect(mistakes(run.models.at(-1)!, pts)).toBe(0);
      const { bound, gamma } = novikoff(pts, { w: [0.5, 1], b: -0.1 });
      expect(gamma).toBeGreaterThan(0.1);
      expect(run.picks.length).toBeLessThanOrEqual(bound);
    }
  });
  it("never converges on XOR (no separating line)", () => {
    const pts = percData("xor", 24, 1);
    const run = percTrain(pts, { w: [0, 0], b: 0 }, 0.2, 2000);
    expect(run.converged).toBe(false);
    expect(Math.min(...run.models.map((m) => mistakes(m, pts)))).toBeGreaterThan(0);
  });
  it("line clipping and half-plane polygon", () => {
    expect(lineInBox({ w: [1, 0], b: 0 })).toEqual([[0, -1], [0, 1]]);
    expect(lineInBox({ w: [1, 0], b: 5 })).toBeNull();
    const seg = lineInRect({ w: [0, 1], b: -2 }, 0, 4, 0, 4)!;
    expect(seg.map((p) => p[1])).toEqual([2, 2]);
    const poly = halfPlanePoly({ w: [1, 0], b: 0 });
    const area = poly.reduce((s, p, i) => { const q = poly[(i + 1) % poly.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0) / 2;
    expect(Math.abs(area)).toBeCloseTo(2, 9);
    expect(halfPlanePoly({ w: [0, 0], b: -1 })).toEqual([]);
  });
});

describe("activations", () => {
  it("erf is accurate", () => {
    expect(erf(0)).toBeCloseTo(0, 6);
    expect(erf(1)).toBeCloseTo(0.8427007929, 6);
    expect(erf(-2)).toBeCloseTo(-0.995322265, 6);
  });
  it("derivatives match finite differences away from kinks", () => {
    for (const k of Object.keys(ACT_INFO) as ActKey[])
      for (const z of [-2.3, -0.7, 0.4, 1.9]) {
        const A = ACT_INFO[k];
        const num = (A.f(z + 1e-5) - A.f(z - 1e-5)) / 2e-5;
        expect(A.df(z)).toBeCloseTo(num, 5);
      }
  });
  it("known values", () => {
    expect(ACT_INFO.sigmoid.df(0)).toBeCloseTo(0.25, 12);
    expect(ACT_INFO.tanh.df(0)).toBe(1);
    expect(ACT_INFO.gelu.f(1)).toBeCloseTo(0.841345, 5);
    expect(ACT_INFO.relu.df(0)).toBe(0);
    expect(chainGain("sigmoid", 0, 10)).toBeCloseTo(0.25 ** 10, 15);
    expect(chainGain("relu", 1, 50)).toBe(1);
    expect(ACT_INFO.tanh.f(0.8)).toBeCloseTo(2 * ACT_INFO.sigmoid.f(1.6) - 1, 12);
  });
  it("dead units: pre-activation ≤ 0 on every input", () => {
    expect(deadUnits([1, -1, 0.5], [-2, -2, 0], [-1, 0, 1])).toEqual([true, true, false]);
  });
});

describe("universal approximation (1D ReLU construction)", () => {
  it("n ReLUs interpolate f at n + 1 knots", () => {
    const f = CURVES.wave.f;
    const m = reluInterp(f, 8);
    expect(m.a.length).toBe(8);
    for (let k = 0; k <= 8; k++) expect(evalRelu(m, -1 + k * 0.25)).toBeCloseTo(f(-1 + k * 0.25), 10);
  });
  it("error on x² is exactly h²/4 and falls like 1/n²", () => {
    const sq = (x: number) => x * x;
    expect(supError(sq, (x) => evalRelu(reluInterp(sq, 4), x), -1, 1, 4001)).toBeCloseTo(0.0625, 6);
    const e8 = supError(sq, (x) => evalRelu(reluInterp(sq, 8), x), -1, 1, 4001);
    expect(e8).toBeCloseTo(0.015625, 6);
  });
  it("a jump never closes in the sup norm", () => {
    const st = CURVES.step.f;
    for (const n of [10, 40, 160]) expect(supError(st, (x) => evalRelu(reluInterp(st, n), x), -1, 1, 8001)).toBeGreaterThan(0.25);
  });
  it("a hat from three ReLUs", () => {
    expect(hat(0.3, 0.3, 0.1)).toBeCloseTo(1, 12);
    expect(hat(0.35, 0.3, 0.1)).toBeCloseTo(0.5, 12);
    expect(hat(0.5, 0.3, 0.1)).toBe(0);
    expect(hat(0.1, 0.3, 0.1)).toBe(0);
  });
  it("sampledFn interpolates", () => {
    const g = sampledFn([0, 1, 0]);
    expect(g(-0.5)).toBeCloseTo(0.5);
    expect(g(0)).toBe(1);
  });
  it("mlp1 agrees with nn.predict", () => {
    const net = createNet({ inputs: 1, hidden: [5, 3], outputs: 1, activation: "relu", output: "linear", seed: 4 });
    for (const x of [-0.8, 0.1, 0.7]) expect(mlp1(net.W, net.b, net.sizes, net.acts, x)).toBeCloseTo(predict(net, [x])[0], 5);
  });
});

describe("space folding", () => {
  const net = createNet({ inputs: 2, hidden: [2, 2], outputs: 1, activation: "tanh", seed: 2 });
  it("integer stages are the hidden activations; stage 0 is the input", () => {
    const p: [number, number] = [0.3, -0.6];
    expect(foldPoint(net, p, 0)).toEqual(p);
    const h1 = predict({ ...net, W: net.W.slice(0, 1), b: net.b.slice(0, 1), sizes: net.sizes.slice(0, 2), acts: net.acts.slice(0, 1) }, p);
    const f1 = foldPoint(net, p, 1);
    expect(f1[0]).toBeCloseTo(h1[0], 5);
    expect(f1[1]).toBeCloseTo(h1[1], 5);
  });
  it("the output line in the last hidden space reproduces the decision", () => {
    const L = outputLine(net);
    for (const p of [[0.2, 0.5], [-0.7, 0.1], [0.9, -0.9]] as [number, number][]) {
      const h = foldPoint(net, p, 2);
      const score = L.w[0] * h[0] + L.w[1] * h[1] + L.b;
      expect(score > 0).toBe(predict(net, p)[0] > 0.5);
    }
  });
  it("stages are continuous", () => {
    const p: [number, number] = [0.4, 0.4];
    for (const t of [0.5, 1, 1.5]) {
      const a = foldPoint(net, p, t - 1e-6);
      const b = foldPoint(net, p, t + 1e-6);
      expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeLessThan(1e-3);
    }
  });
  it("tent map: k compositions have 2^k pieces", () => {
    expect(tent(0.25)).toBeCloseTo(0.5);
    expect(tent(0.75)).toBeCloseTo(0.5);
    for (const k of [1, 2, 3, 4]) expect(countPieces((x) => tentPow(x, k))).toBe(2 ** k);
  });
});

describe("micrograd engine", () => {
  it("parses with precedence and shares variables", () => {
    const g = parseExpr("a*b + a");
    expect(g.vars).toEqual(["a", "b"]);
    expect(topoOrder(g).length).toBe(4);
    const v = evalExpr(g, { a: 2, b: -3 });
    expect(v[g.out]).toBe(-4);
    const bp = backpropExpr(g, v);
    expect(bp.grad[0]).toBe(-2); // ∂/∂a = b + 1
    expect(bp.grad[1]).toBe(2); // ∂/∂b = a
    expect(evalExpr(parseExpr("2^3^2"), {})[parseExpr("2^3^2").out]).toBe(512);
    expect(evalExpr(parseExpr("-x^2"), { x: 3 })[parseExpr("-x^2").out]).toBe(-9);
    expect(evalExpr(parseExpr("8/2/2"), {})[parseExpr("8/2/2").out]).toBe(2);
  });
  it("backprop matches numeric gradients", () => {
    for (const src of ["tanh(w1*x1 + w2*x2 + b)", "(a + b)*(a - b)", "x^3 - 2*x", "sigmoid(w*x + b)", "exp(a)/(1 + exp(a)) * log(b)", "relu(w*x + b)*w"]) {
      const g = parseExpr(src);
      const vals = Object.fromEntries(g.vars.map((k, i) => [k, 0.7 - 0.45 * i]));
      if (src.includes("log")) vals.b = 1.7;
      const v = evalExpr(g, vals);
      const bp = backpropExpr(g, v);
      for (const k of g.vars) {
        const id = g.nodes.findIndex((n) => n.op === "var" && n.name === k);
        expect(bp.grad[id]).toBeCloseTo(numGradExpr(g, vals, k), 6);
      }
    }
  });
  it("rejects bad input", () => {
    expect(() => parseExpr("a +")).toThrow();
    expect(() => parseExpr("x^y")).toThrow(/numbers/);
    expect(() => parseExpr("(a")).toThrow();
    expect(() => parseExpr("a $ b")).toThrow();
  });
  it("layout: ops right of their inputs", () => {
    const g = parseExpr("tanh(w1*x1 + w2*x2 + b)");
    const L = layoutExpr(g);
    for (const n of g.nodes) for (const j of n.inputs) expect(L.col[j]).toBeLessThan(L.col[n.id]);
    // no two used nodes share a cell
    const cells = new Set(topoOrder(g).map((i) => `${L.col[i]},${L.row[i]}`));
    expect(cells.size).toBe(topoOrder(g).length);
  });
});
