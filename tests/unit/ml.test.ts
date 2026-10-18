import { describe, expect, it } from "vitest";
import { GRAPHS, KERNELS_2D, LOSSES, backward, conv1d, conv1dTerms, conv2d, conv2dTerms, forward, lossCurve, numericGrad, sigmoid } from "@/lib/math/ml";
import { descentPath } from "@/lib/math/multivar";

describe("backprop on a computation graph", () => {
  it("classic (x + y)·z: f = −12, ∂f/∂x = ∂f/∂y = −4, ∂f/∂z = 3", () => {
    const g = GRAPHS.classic;
    const v = forward(g);
    expect(v.f).toBe(-12);
    const { grad } = backward(g, v);
    expect(grad).toMatchObject({ x: -4, y: -4, z: 3, q: -4, f: 1 });
  });
  it("neuron gradients match the numeric gradient check", () => {
    const g = GRAPHS.neuron;
    const v = forward(g);
    expect(v.a).toBeCloseTo(sigmoid(0.7), 12);
    const { grad } = backward(g, v);
    const num = numericGrad(g);
    for (const id of Object.keys(g.inputs)) expect(grad[id]).toBeCloseTo(num[id], 7);
    // ∂L/∂w = 2(a − y)·a(1 − a)·x
    expect(grad.w).toBeCloseTo(2 * (v.a - 1) * v.a * (1 - v.a) * 1.5, 12);
  });
  it("edge flows multiply upstream gradient by the local derivative", () => {
    const g = GRAPHS.classic;
    const { edges } = backward(g, forward(g));
    const qz = edges.find((e) => e.from === "z" && e.to === "f")!;
    expect(qz.local).toBe(3);
    expect(qz.flow).toBe(3);
  });
  it("gradients agree at random inputs too", () => {
    const g = GRAPHS.neuron;
    const inputs = { w: -1.3, x: 0.4, b: 2.1, y: 0 };
    const { grad } = backward(g, forward(g, inputs));
    const num = numericGrad(g, inputs);
    for (const id of Object.keys(inputs)) expect(grad[id]).toBeCloseTo(num[id], 7);
  });
});

describe("convolution", () => {
  it("1D full convolution multiplies polynomials", () => {
    // (1 + 2t)(1 + t + t²) = 1 + 3t + 3t² + 2t³
    expect(conv1d([1, 2], [1, 1, 1], "full")).toEqual([1, 3, 3, 2]);
    expect(conv1d([1, 2, 3, 4], [1, 1], "valid")).toEqual([3, 5, 7]);
  });
  it("same-mode moving average and derivative", () => {
    const avg = conv1d([0, 3, 6, 9, 0], [1 / 3, 1 / 3, 1 / 3]);
    expect(avg.map((v) => +v.toFixed(9))).toEqual([1, 3, 6, 5, 3]);
    expect(conv1d([0, 1, 4, 9, 16], [0.5, 0, -0.5])).toEqual([0.5, 2, 4, 6, -4.5]);
  });
  it("terms of one output sum to that output", () => {
    const s = [2, -1, 3, 0, 5];
    const k = [1, 2, -1];
    const y = conv1d(s, k);
    for (let n = 0; n < s.length; n++) expect(conv1dTerms(s, k, n).reduce((a, t) => a + t.product, 0)).toBeCloseTo(y[n], 12);
  });
  it("2D: identity is a no-op, blur conserves a lone bright pixel's mass", () => {
    const img = [[0, 0, 0, 0], [0, 9, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
    expect(conv2d(img, KERNELS_2D.identity.k)).toEqual(img);
    const b = conv2d(img, KERNELS_2D.blur.k);
    expect(b.flat().reduce((a, v) => a + v, 0)).toBeCloseTo(9, 12);
    expect(b[0][0]).toBeCloseTo(1, 12);
  });
  it("edge kernel gives 0 on flat regions; kernel is flipped (true convolution)", () => {
    const flat = [[5, 5, 5], [5, 5, 5], [5, 5, 5]];
    expect(conv2d(flat, KERNELS_2D.edge.k, "edge")[1][1]).toBe(0);
    const ramp = [[0, 1, 2], [0, 1, 2], [0, 1, 2]];
    // Sobel [-1 0 1; -2 0 2; -1 0 1] flipped → left − right weights: 4·(0 − 2) = −8
    expect(conv2d(ramp, KERNELS_2D.sobel.k)[1][1]).toBe(-8);
    const terms = conv2dTerms(ramp, KERNELS_2D.sobel.k, 1, 1);
    expect(terms.reduce((a, t) => a + t.product, 0)).toBe(-8);
  });
});

describe("loss surfaces", () => {
  it("bowl: lr 0.1 shrinks loss, lr 1.1 blows up", () => {
    const L = LOSSES.bowl;
    const good = lossCurve(L.f, L.start, 0.1, 50);
    expect(good[good.length - 1]).toBeLessThan(1e-6);
    const bad = lossCurve(L.f, L.start, 1.1, 30);
    expect(bad[bad.length - 1]).toBeGreaterThan(bad[0]);
  });
  it("momentum reaches the ravine floor faster than plain descent", () => {
    const L = LOSSES.ravine;
    const plain = lossCurve(L.f, L.start, 0.2, 60);
    const mom = lossCurve(L.f, L.start, 0.2, 60, 0.8);
    expect(mom[60]).toBeLessThan(plain[60]);
  });
  it("descentPath with β = 0 is unchanged; β > 0 matches lossCurve", () => {
    const L = LOSSES.ravine;
    const p = descentPath(L.f, L.start, 0.2, 20, 1e3, 0.8);
    const c = lossCurve(L.f, L.start, 0.2, 20, 0.8);
    expect(L.f(...p.pts[20])).toBeCloseTo(c[20], 6);
    const q = descentPath(L.f, L.start, 0.2, 5);
    expect(q.pts).toHaveLength(6);
  });
  it("two valleys: start decides the minimum", () => {
    const L = LOSSES.valleys;
    const a = descentPath(L.f, [-1.6, -1.6], 0.1, 400).pts.at(-1)!;
    const b = descentPath(L.f, [1.6, 1.6], 0.1, 400).pts.at(-1)!;
    expect(a[0]).toBeLessThan(0);
    expect(b[0]).toBeGreaterThan(0);
  });
});
