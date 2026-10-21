import { describe, expect, it } from "vitest";
import { readFileSync, existsSync } from "node:fs";
import path from "node:path";
import {
  avgPool, backward, buildModel, conv2d, convOut, convParams, decodeModel, denseParams, encodeModel, flatParams, forward,
  fromHalf, maxPool, paramCount, pathCounts, receptiveFields, relu, rng32, setParams, softmax, softmaxCE, tinyVGG, toHalf,
  trainExample, zeroGrads, makeAdam, adamStep, argmax, type Shape,
} from "@/lib/ml/cnn";
import { SKETCH_CLASSES, rasterize, sketchExample, sketchStrokes, transformImage } from "@/lib/ml/sketches";

describe("convolution arithmetic", () => {
  it("output size formula", () => {
    expect(convOut(28, 3)).toBe(26);
    expect(convOut(5, 3, 1, 1)).toBe(5); // "same" padding
    expect(convOut(7, 3, 2)).toBe(3);
    expect(convOut(224, 11, 4, 2)).toBe(55); // AlexNet conv1
    expect(convOut(224, 7, 2, 3)).toBe(112); // ResNet stem
    expect(convOut(7, 3, 1, 0, 2)).toBe(3); // dilation 2 → span 5
    expect(convOut(2, 3)).toBe(0);
  });
  it("receptive field recurrences", () => {
    const rf = receptiveFields([{ k: 3 }, { k: 3 }], 28);
    expect(rf.map((r) => r.r)).toEqual([1, 3, 5]); // two 3×3 = one 5×5
    const tv = receptiveFields([{ k: 3 }, { k: 3 }, { k: 2, s: 2 }, { k: 3 }, { k: 3 }, { k: 2, s: 2 }], 28);
    expect(tv.map((r) => r.r)).toEqual([1, 3, 5, 6, 10, 14, 16]);
    expect(tv.map((r) => r.n)).toEqual([28, 26, 24, 12, 10, 8, 4]);
    expect(tv[6].jump).toBe(4);
    expect(receptiveFields([{ k: 3, d: 2 }], 9)[1].r).toBe(5);
    // padding shifts the first unit's centre
    expect(receptiveFields([{ k: 3, p: 1 }], 5)[1].start).toBe(0);
    expect(receptiveFields([{ k: 3 }], 5)[1].start).toBe(1);
  });
  it("path counts: binomial-like centre weighting, summing to the product of kernel sizes", () => {
    expect(pathCounts([{ k: 3 }, { k: 3 }])).toEqual([1, 2, 3, 2, 1]);
    const p = pathCounts([{ k: 3 }, { k: 2, s: 2 }]);
    expect(p.length).toBe(receptiveFields([{ k: 3 }, { k: 2, s: 2 }], 10)[2].r);
    expect(p.reduce((a, b) => a + b, 0)).toBe(6);
  });
  it("parameter counts", () => {
    expect(convParams(3, 64, 3)).toBe(1792);
    expect(denseParams(4096, 1000)).toBe(4097000);
    // VGG-16 (Simonyan & Zisserman 2014), 224×224×3 input, 1000 classes: 138,357,544 parameters
    const vgg = [[3, 64], [64, 64], [64, 128], [128, 128], [128, 256], [256, 256], [256, 256], [256, 512], [512, 512], [512, 512], [512, 512], [512, 512], [512, 512]];
    const total = vgg.reduce((s, [a, b]) => s + convParams(a, b, 3), 0) + denseParams(7 * 7 * 512, 4096) + denseParams(4096, 4096) + denseParams(4096, 1000);
    expect(total).toBe(138357544);
  });
});

describe("layers", () => {
  it("conv2d matches a hand computation, with stride and padding", () => {
    const x = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    const W = Float32Array.from([1, 0, 0, 0, 0, 0, 0, 0, -1]);
    const { y, ys } = conv2d(x, [1, 3, 3], W, Float32Array.from([0.5]), 1, 3, 1, 1);
    expect(ys).toEqual([1, 3, 3]);
    // centre: x(0,0)·1 + x(2,2)·(−1) + b = 1 − 9 + 0.5
    expect(y[4]).toBeCloseTo(-7.5);
    // top-left with padding: only the bottom-right tap hits x(1,1) = 5
    expect(y[0]).toBeCloseTo(-4.5);
    const s2 = conv2d(x, [1, 3, 3], W, Float32Array.from([0]), 1, 3, 2, 1);
    expect(s2.ys).toEqual([1, 2, 2]);
    expect(Array.from(s2.y)).toEqual([-5, 0, 0, 5]);
  });
  it("multi-channel conv sums over input channels", () => {
    const x = Float32Array.from([1, 2, 3, 4, 10, 20, 30, 40]); // 2 channels, 2×2
    const W = Float32Array.from([1, 1, 1, 1, 0.1, 0.1, 0.1, 0.1]); // one 2×2×2 filter
    expect(conv2d(x, [2, 2, 2], W, Float32Array.from([1]), 1, 2).y[0]).toBeCloseTo(10 + 10 + 1);
  });
  it("relu, pooling, softmax", () => {
    expect(Array.from(relu(Float32Array.from([-1, 0, 2])))).toEqual([0, 0, 2]);
    const x = Float32Array.from([1, 3, 2, 0, 4, 2, 1, 5, 0, 1, 9, 8, 2, 3, 7, 6]);
    const mp = maxPool(x, [1, 4, 4]);
    expect(Array.from(mp.y)).toEqual([4, 5, 3, 9]);
    expect(mp.arg[1]).toBe(7);
    expect(Array.from(avgPool(x, [1, 4, 4]).y)).toEqual([2.5, 2, 1.5, 7.5]);
    const p = softmax([1, 2, 3]);
    expect(p[0] + p[1] + p[2]).toBeCloseTo(1, 6);
    expect(softmax([1000, 1000])[0]).toBeCloseTo(0.5);
    expect(softmax([0, 1], 1e-3)[1]).toBeCloseTo(1);
  });
});

describe("model + backprop", () => {
  const input: Shape = [1, 12, 12];
  const specs = [
    { type: "conv" as const, out: 3, k: 3, p: 1 },
    { type: "relu" as const },
    { type: "maxpool" as const, k: 2 },
    { type: "conv" as const, out: 4, k: 3, s: 2 },
    { type: "relu" as const },
    { type: "avgpool" as const, k: 2 },
    { type: "dense" as const, out: 5 },
  ];
  it("shapes and parameter count", () => {
    const m = buildModel(input, specs, 3);
    expect(m.layers.map((L) => L.outShape)).toEqual([[3, 12, 12], [3, 12, 12], [3, 6, 6], [4, 2, 2], [4, 2, 2], [4, 1, 1], [5, 1, 1]]);
    expect(paramCount(m)).toBe(convParams(1, 3, 3) + convParams(3, 4, 3) + denseParams(4, 5));
    const tv = buildModel([1, 28, 28], tinyVGG(10, 10), 1);
    expect(tv.layers.at(-2)!.outShape).toEqual([10, 4, 4]);
    expect(paramCount(tv)).toBe(100 + 3 * 910 + 1610);
  });
  it("gradients match finite differences (every layer type)", () => {
    const m = buildModel(input, specs, 5);
    const r = rng32(9);
    const x = Float32Array.from({ length: 144 }, () => r());
    const y = 2;
    const g = zeroGrads(m);
    trainExample(m, x, y, g);
    const loss = () => softmaxCE(forward(m, x).acts[m.layers.length], y).loss;
    let worst = 0;
    for (const li of [0, 3, 6])
      for (const which of ["W", "b"] as const) {
        const P = m.layers[li][which]!;
        const G = g[which][li]!;
        for (let t = 0; t < 6; t++) {
          const j = Math.floor(r() * P.length);
          const old = P[j];
          const h = 1e-3;
          P[j] = old + h;
          const lp = loss();
          P[j] = old - h;
          const lm = loss();
          P[j] = old;
          const num = (lp - lm) / (2 * h);
          worst = Math.max(worst, Math.abs(num - G[j]) / Math.max(1e-3, Math.abs(num) + Math.abs(G[j])));
        }
      }
    expect(worst).toBeLessThan(0.02);
  });
  it("input gradient matches finite differences", () => {
    const m = buildModel(input, specs, 11);
    const r = rng32(2);
    const x = Float32Array.from({ length: 144 }, () => r());
    const c = forward(m, x);
    const { dz } = softmaxCE(c.acts[m.layers.length], 1);
    const dx = backward(m, c, dz, zeroGrads(m));
    const j = 50;
    const f = (v: number) => {
      const x2 = x.slice();
      x2[j] = v;
      return softmaxCE(forward(m, x2).acts[m.layers.length], 1).loss;
    };
    expect(dx[j]).toBeCloseTo((f(x[j] + 1e-3) - f(x[j] - 1e-3)) / 2e-3, 2);
  });
  it("Adam training drives the loss down on a tiny problem", () => {
    const m = buildModel([1, 8, 8], [{ type: "conv", out: 4, k: 3 }, { type: "relu" }, { type: "maxpool", k: 2 }, { type: "dense", out: 2 }], 4);
    // class 0: vertical bar, class 1: horizontal bar
    const make = (cls: number, off: number) => Float32Array.from({ length: 64 }, (_, i) => ((cls === 0 ? i % 8 : Math.floor(i / 8)) === off ? 1 : 0));
    const data = [0, 1].flatMap((c) => [1, 2, 3, 4, 5, 6].map((o) => ({ x: make(c, o), y: c })));
    const opt = makeAdam(m, 0.02);
    const meanLoss = () => data.reduce((s, d) => s + softmaxCE(forward(m, d.x).acts[4], d.y).loss, 0) / data.length;
    const before = meanLoss();
    for (let it = 0; it < 60; it++) {
      const g = zeroGrads(m);
      for (const d of data) trainExample(m, d.x, d.y, g);
      adamStep(m, g, opt, data.length);
    }
    expect(meanLoss()).toBeLessThan(before * 0.2);
    expect(data.every((d) => argmax(forward(m, d.x).acts[4]) === d.y)).toBe(true);
  });
  it("knock-out mask zeroes a channel", () => {
    const m = buildModel(input, specs, 5);
    const x = Float32Array.from({ length: 144 }, (_, i) => (i % 7) / 7);
    const c = forward(m, x, { 1: [0] });
    expect(c.acts[2].slice(0, 144).every((v) => v === 0)).toBe(true);
  });
});

describe("float16 + model file", () => {
  it("round-trips representative values", () => {
    for (const v of [0, 1, -2, 0.5, 65504, 6.103515625e-5, 5.960464477539063e-8]) expect(fromHalf(toHalf(v))).toBe(v);
    expect(fromHalf(toHalf(0.1))).toBeCloseTo(0.0999755859375, 12);
    expect(fromHalf(toHalf(1e6))).toBe(Infinity);
    expect(Number.isNaN(fromHalf(toHalf(NaN)))).toBe(true);
    expect(toHalf(1 + 2 ** -11)).toBe(0x3c00); // tie → even
    for (const v of [0.3, -1.7, 0.0123, 3.14159]) expect(Math.abs(fromHalf(toHalf(v)) - v) / Math.abs(v)).toBeLessThan(2 ** -11);
  });
  it("encode → decode restores the model within float16 error", () => {
    const m = buildModel([1, 28, 28], tinyVGG(4, 3), 7);
    const bytes = encodeModel(m, { classes: ["a", "b", "c"] });
    const { model, meta } = decodeModel(bytes);
    expect(meta.classes).toEqual(["a", "b", "c"]);
    const a = flatParams(m);
    const b = flatParams(model);
    expect(b.length).toBe(a.length);
    for (let j = 0; j < a.length; j++) expect(Math.abs(a[j] - b[j])).toBeLessThanOrEqual(Math.abs(a[j]) * 2 ** -11 + 1e-7);
    expect(() => setParams(model, new Float32Array(3))).toThrow();
  });
  it("the shipped weights load, are under 1 MB, and classify clean icons", () => {
    const file = path.resolve(__dirname, "../../public/ml/sketch-cnn.bin");
    expect(existsSync(file)).toBe(true);
    const buf = readFileSync(file);
    expect(buf.length).toBeLessThan(1024 * 1024);
    const { model, meta } = decodeModel(new Uint8Array(buf));
    expect(meta.classes).toEqual([...SKETCH_CLASSES]);
    expect(Number(meta.testAccuracy)).toBeGreaterThan(0.9);
    let ok = 0;
    SKETCH_CLASSES.forEach((c, i) => {
      const x = rasterize(sketchStrokes(c, 0, true))!;
      if (argmax(forward(model, x).acts[model.layers.length]) === i) ok++;
    });
    expect(ok).toBeGreaterThanOrEqual(9);
    let held = 0;
    for (let i = 0; i < 200; i++) {
      const { x, y } = sketchExample(i, 4242);
      if (argmax(forward(model, x).acts[model.layers.length]) === y) held++;
    }
    expect(held / 200).toBeGreaterThan(0.88);
  });
});

describe("sketches", () => {
  it("is deterministic and draws ink inside the 20×20 box", () => {
    const a = sketchExample(13, 1);
    const b = sketchExample(13, 1);
    expect(Array.from(a.x)).toEqual(Array.from(b.x));
    expect(a.y).toBe(3);
    let x0 = 28;
    let x1 = 0;
    for (let i = 0; i < 784; i++) if (a.x[i] > 0.5) { x0 = Math.min(x0, i % 28); x1 = Math.max(x1, i % 28); }
    expect(x0).toBeGreaterThanOrEqual(2);
    expect(x1).toBeLessThanOrEqual(25);
  });
  it("is position and scale invariant (bounding-box normalisation)", () => {
    const s = sketchStrokes("house", 3);
    const moved = s.map((st) => st.map(([x, y]) => [x * 37 + 100, y * 37 - 5] as [number, number]));
    const a = rasterize(s)!;
    const b = rasterize(moved)!;
    for (let i = 0; i < 784; i++) expect(b[i]).toBeCloseTo(a[i], 4);
    expect(rasterize([])).toBeNull();
    expect(rasterize([[[5, 5]]])!.some((v) => v > 0)).toBe(true);
  });
  it("transformImage: identity, shift, and 4 quarter turns return the image", () => {
    const { x } = sketchExample(4, 2);
    expect(Array.from(transformImage(x, 28))).toEqual(Array.from(x));
    const sh = transformImage(x, 28, 0, 3, 0);
    expect(sh[10 * 28 + 13]).toBeCloseTo(x[10 * 28 + 10]);
    let y = x;
    for (let k = 0; k < 4; k++) y = transformImage(y, 28, 90);
    for (let i = 0; i < 784; i++) expect(y[i]).toBeCloseTo(x[i], 4);
  });
});
