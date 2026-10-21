import { readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import {
  CLS_LAYOUT, IMG, MAE_LAYOUT, N_PATCH, NOTHING, SEG, anchorsAt, area, argmax, augmentView, boxDeltas, classify, clsAccuracy,
  clsBackward, clsForward, clsLossGrad, conv1, conv1Back, conv3, conv3Back, cropResize, decodeHalf, dream, embedPool, encodeHalf,
  evaluate, fgsm, flipEpsilon, fromHalf, initClassifier, initMAE, initUNet, iou, knnAngleAccuracy, collapseScore, labelAnchors,
  maeForward, maeLossGrad, makeScene, makeSet, makeSimclr, maskedMSE, maxpool2, maxpool2Back, nmsTrace, ntXent, patchOf, pgd,
  randomMask, rng32, segLabels, segScene, segScores, shapeBox, signNoise, simclrStep, slidingWindow, toHalf, unetForward,
  unetLayout, unetLossGrad, unitGradient, upsample2, upsample2Back, viewParams, type Det, type Params,
} from "@/lib/ml/vision2";

const rnd = (n: number, seed: number, s = 1) => { const r = rng32(seed); return Float32Array.from({ length: n }, () => s * (2 * r() - 1)); };
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const load = (name: string, layout: Parameters<typeof viewParams>[0]): Params => viewParams(layout, decodeHalf(new Uint8Array(readFileSync(`public/ml/${name}.bin`))));

describe("layers: backward passes match finite differences", () => {
  it("conv3 (inputs, weights, biases)", () => {
    const cin = 2, cout = 3, H = 5, W = 4;
    const x = rnd(cin * H * W, 1), w = rnd(cout * cin * 9, 2), b = rnd(cout, 3), R = rnd(cout * H * W, 4);
    const f = (xx: Float32Array, ww: Float32Array, bb: Float32Array) => dot(conv3(xx, cin, H, W, ww, bb, cout), R);
    const dw = new Float32Array(w.length), db = new Float32Array(b.length);
    const dx = conv3Back(x, cin, H, W, w, cout, R, dw, db, true)!;
    const h = 1e-2;
    for (const [arr, grad] of [[x, dx], [w, dw], [b, db]] as const)
      for (const i of [0, 1, arr.length - 1]) {
        const p = Float32Array.from(arr), m = Float32Array.from(arr);
        p[i] += h; m[i] -= h;
        const num = arr === x ? (f(p, w, b) - f(m, w, b)) / (2 * h) : arr === w ? (f(x, p, b) - f(x, m, b)) / (2 * h) : (f(x, w, p) - f(x, w, m)) / (2 * h);
        expect(grad[i]).toBeCloseTo(num, 2);
      }
  });
  it("conv1, max-pool and upsample", () => {
    const x = rnd(3 * 16, 5), w = rnd(2 * 3, 6), b = rnd(2, 7), R = rnd(2 * 16, 8);
    const dw = new Float32Array(6);
    const dx = conv1Back(x, 3, 16, w, 2, R, dw, null, true)!;
    const h = 1e-2;
    const p = Float32Array.from(x); p[5] += h;
    const m = Float32Array.from(x); m[5] -= h;
    expect(dx[5]).toBeCloseTo((dot(conv1(p, 3, 16, w, b, 2), R) - dot(conv1(m, 3, 16, w, b, 2), R)) / (2 * h), 2);
    const img = Float32Array.from([1, 2, 5, 3, 0, 4, 1, 1, 7, 0, 2, 2, 0, 0, 9, 3]);
    const { y, idx } = maxpool2(img, 1, 4, 4);
    expect([...y]).toEqual([4, 5, 7, 9]);
    expect([...maxpool2Back(Float32Array.from([1, 1, 1, 1]), idx, 16)].reduce((s, v) => s + v, 0)).toBe(4);
    const u = upsample2(Float32Array.from([1, 2, 3, 4]), 1, 2, 2);
    expect([...u.subarray(0, 4)]).toEqual([1, 1, 2, 2]);
    expect([...upsample2Back(new Float32Array(16).fill(1), 1, 2, 2)]).toEqual([4, 4, 4, 4]);
  });
  it("classifier input and parameter gradients", () => {
    const p = initClassifier(3);
    const x = rnd(IMG * IMG, 11).map((v) => 0.5 + 0.4 * v);
    const g = viewParams(CLS_LAYOUT);
    const { dx } = clsLossGrad(p, x, 2, g);
    const loss = (xx: Float32Array) => -Math.log(clsForward(p, xx).probs[2]);
    const h = 1e-3;
    let checked = 0;
    for (let i = 0; i < IMG * IMG && checked < 6; i += 37) {
      const a = Float32Array.from(x), b = Float32Array.from(x);
      a[i] += h; b[i] -= h;
      expect(dx[i]).toBeCloseTo((loss(a) - loss(b)) / (2 * h), 2);
      checked++;
    }
    for (const i of [0, 100, CLS_LAYOUT[0][1] + 8 + 50, g.flat.length - 1]) {
      const old = p.flat[i];
      p.flat[i] = old + h; const lp = loss(x);
      p.flat[i] = old - h; const lm = loss(x);
      p.flat[i] = old;
      expect(g.flat[i]).toBeCloseTo((lp - lm) / (2 * h), 2);
    }
  });
  it("unit gradients for feature visualization", () => {
    const p = initClassifier(4);
    const x = rnd(IMG * IMG, 12).map((v) => 0.5 + 0.4 * v); // no exact ties (max-pool kinks)
    for (const u of [{ layer: "conv1", index: 2 }, { layer: "conv2", index: 5 }, { layer: "class", index: 1 }] as const) {
      const { act, dx } = unitGradient(p, x, u);
      const i = 210, h = 2e-4;
      const a = Float32Array.from(x); a[i] += h;
      const b = Float32Array.from(x); b[i] -= h;
      const num = (unitGradient(p, a, u).act - unitGradient(p, b, u).act) / (2 * h);
      // a dead (ReLU-off) neuron gets a surrogate gradient (through its pre-activation) so dreams can wake it up
      if (act > 0) expect(dx[i]).toBeCloseTo(num, 3);
      else expect(dx.some((v) => v !== 0)).toBe(true);
      expect(Number.isFinite(act)).toBe(true);
    }
    expect(clsBackward(p, clsForward(p, x), {}, null).every((v) => v === 0)).toBe(true);
  });
  it("U-Net gradients, with and without skips", () => {
    for (const skips of [true, false]) {
      const p = initUNet(skips, 2);
      const sc = segScene(5);
      sc.img = rnd(SEG * SEG, 5).map((v) => 0.5 + 0.4 * v);
      const g = viewParams(unetLayout(skips));
      unetLossGrad(p, sc.img, sc.labels, g);
      const h = 1e-2;
      // deep layers only: finite differences on the first layer are float32-limited
      for (const i of [100, 2000, p.flat.length - 7]) {
        const old = p.flat[i];
        p.flat[i] = old + h; const lp = unetLossGrad(p, sc.img, sc.labels, null);
        p.flat[i] = old - h; const lm = unetLossGrad(p, sc.img, sc.labels, null);
        p.flat[i] = old;
        const num = (lp - lm) / (2 * h);
        expect(Math.abs(g.flat[i] - num)).toBeLessThan(0.04 * Math.abs(num) + 2e-4); // float32 forward
      }
      expect(unetForward(p, sc.img, skips).logits.length).toBe(5 * SEG * SEG);
    }
  });
  it("MAE loss gradient and masking", () => {
    const p = initMAE(5);
    const x = makeSet(1, 13, true).X[0];
    const mask = randomMask(rng32(2), 0.75);
    expect(mask.reduce((s, v) => s + v, 0)).toBe(19);
    expect(patchOf(0)).toBe(0);
    expect(patchOf(IMG * 4 + 4)).toBe(6);
    expect(patchOf(IMG * IMG - 1)).toBe(N_PATCH - 1);
    const g = viewParams(MAE_LAYOUT);
    maeLossGrad(p, x, mask, g);
    const h = 1e-2;
    for (const i of [7, 70000, p.flat.length - 3]) {
      const old = p.flat[i];
      p.flat[i] = old + h; const lp = maeLossGrad(p, x, mask, null);
      p.flat[i] = old - h; const lm = maeLossGrad(p, x, mask, null);
      p.flat[i] = old;
      expect(g.flat[i]).toBeCloseTo((lp - lm) / (2 * h), 4);
    }
    expect(maeLossGrad(p, x, new Uint8Array(N_PATCH), null)).toBe(0);
  });
  it("NT-Xent value and gradient", () => {
    const r = rng32(4);
    const z = Array.from({ length: 6 }, () => { const v = Float32Array.from([2 * r() - 1, 2 * r() - 1, 2 * r() - 1]); const n = Math.hypot(...v); return v.map((t) => t / n); });
    for (const neg of [true, false]) {
      const { dz } = ntXent(z, 0.5, neg);
      const h = 1e-3;
      for (const [i, k] of [[0, 0], [3, 2], [5, 1]]) {
        const a = z.map((v) => Float32Array.from(v)), b = z.map((v) => Float32Array.from(v));
        a[i][k] += h; b[i][k] -= h;
        expect(dz[i][k]).toBeCloseTo((ntXent(a, 0.5, neg).loss - ntXent(b, 0.5, neg).loss) / (2 * h), 3);
      }
    }
    // perfectly aligned pairs, pairs spread far apart: loss below log(2N−1)
    const aligned = [0, 0, Math.PI, Math.PI].map((a) => Float32Array.from([Math.cos(a), Math.sin(a)]));
    expect(ntXent(aligned, 0.2).loss).toBeLessThan(Math.log(3));
  });
});

describe("float16 storage", () => {
  it("round-trips within half precision", () => {
    for (const v of [0, 1, -2.5, 0.1, 65504, 1e-5, -3.14159]) expect(Math.abs(fromHalf(toHalf(v)) - v)).toBeLessThanOrEqual(Math.abs(v) * 1e-3 + 1e-7);
    expect(fromHalf(toHalf(1e6))).toBe(Infinity);
    const a = rnd(100, 9, 3);
    const b = decodeHalf(encodeHalf(a));
    a.forEach((v, i) => expect(b[i]).toBeCloseTo(v, 2));
  });
});

describe("shapes and scenes", () => {
  it("renders strokes in [0,1] with tight boxes", () => {
    const { X, Y } = makeSet(50, 3);
    expect(Y.slice(0, 5)).toEqual([0, 1, 2, 3, 4]);
    for (const x of X) expect(Math.min(...x) >= 0 && Math.max(...x) <= 1).toBe(true);
    const ink = (x: Float32Array) => x.reduce((s, v) => s + (v > 0.5 ? 1 : 0), 0);
    expect(ink(X[0])).toBeGreaterThan(20); // a ring has plenty of ink
    const sc = makeScene(4, 48, 48, 3, 6, 10);
    expect(sc.shapes.length).toBe(3);
    for (const b of sc.boxes) expect(b.x1 - b.x0).toBeGreaterThan(8);
    expect(sc.labels.some((v) => v > 0)).toBe(true);
    const ring = shapeBox({ kind: 0, cx: 10, cy: 10, r: 5, rot: 0, th: 2, ink: 1 });
    expect(ring).toEqual([4, 4, 16, 16]);
  });
  it("crop-resize of the whole scene at its own size is the identity", () => {
    const sc = makeScene(2, 20, 20, 1, 5, 6);
    const c = cropResize(sc.img, 20, 20, 0, 0, 20, 20, 20);
    c.forEach((v, i) => expect(v).toBeCloseTo(sc.img[i], 5));
  });
});

describe("detection geometry", () => {
  it("IoU", () => {
    const a = { x0: 0, y0: 0, x1: 2, y1: 2 }, b = { x0: 1, y0: 1, x1: 3, y1: 3 };
    expect(iou(a, b)).toBeCloseTo(1 / 7, 10);
    expect(iou(a, a)).toBe(1);
    expect(iou(a, { x0: 5, y0: 5, x1: 6, y1: 6 })).toBe(0);
    expect(area({ x0: 0, y0: 0, x1: 0, y1: 0 })).toBe(0);
    expect(iou({ x0: 0, y0: 0, x1: 0, y1: 0 }, { x0: 0, y0: 0, x1: 0, y1: 0 })).toBe(0);
  });
  it("greedy NMS keeps the best of each cluster, per class", () => {
    const d: Det[] = [
      { x0: 0, y0: 0, x1: 10, y1: 10, score: 0.9, cls: 0 },
      { x0: 1, y0: 1, x1: 11, y1: 11, score: 0.8, cls: 0 },
      { x0: 20, y0: 20, x1: 30, y1: 30, score: 0.7, cls: 0 },
      { x0: 1, y0: 0, x1: 11, y1: 10, score: 0.6, cls: 1 },
    ];
    const t = nmsTrace(d, 0.5);
    expect(t.kept).toEqual([0, 2, 3]);
    expect(t.steps[0].suppressed).toEqual([1]);
    expect(nmsTrace(d, 0.5, true).kept).toEqual([0, 2]);
    expect(nmsTrace(d, 0.99).kept.length).toBe(4);
  });
  it("anchors, labels, deltas and AP", () => {
    const an = anchorsAt(16, 16, [8, 16], [0.5, 1, 2]);
    expect(an.length).toBe(6);
    an.forEach((a, i) => expect(area(a)).toBeCloseTo([64, 64, 64, 256, 256, 256][i], 6));
    const gt = { x0: 8, y0: 8, x1: 24, y1: 24 };
    const lab = labelAnchors(an, gt);
    expect(lab[4]).toBe(1); // 16×16 square anchor matches exactly
    expect(lab.filter((v) => v === 1).length).toBeGreaterThanOrEqual(1);
    expect(boxDeltas(an[4], gt)).toEqual([0, 0, 0, 0]);
    const g = [{ ...gt, cls: 0 }];
    const ev = evaluate([{ ...gt, score: 0.9, cls: 0 }, { ...gt, score: 0.8, cls: 0 }], g);
    expect(ev.tp).toEqual([true, false]);
    expect(ev.ap).toBe(1);
    expect(evaluate([{ x0: 40, y0: 40, x1: 50, y1: 50, score: 0.9, cls: 0 }, { ...gt, score: 0.5, cls: 0 }], g).ap).toBeCloseTo(0.5, 10);
  });
});

describe("shipped models (public/ml)", () => {
  let cls: Params, robust: Params;
  const test = makeSet(500, 777);
  beforeAll(() => {
    cls = load("vision2-cls", CLS_LAYOUT);
    robust = load("vision2-cls-robust", CLS_LAYOUT);
  });
  it("the classifier recognises fresh shapes", () => {
    expect(clsAccuracy(cls, test.X, test.Y)).toBeGreaterThan(0.93);
    expect(clsAccuracy(robust, test.X, test.Y)).toBeGreaterThan(0.85);
  });
  it("FGSM fools the standard model, random noise of the same size does not, the robust model resists", () => {
    const shapes = makeSet(200, 778, true);
    const acc = (p: Params, f: (x: Float32Array, y: number) => Float32Array) => shapes.X.filter((x, i) => argmax(classify(p, f(x, shapes.Y[i]))) === shapes.Y[i]).length / shapes.X.length;
    const eps = 0.1, r = rng32(1);
    const clean = acc(cls, (x) => x);
    const adv = acc(cls, (x, y) => fgsm(cls, x, y, eps).adv);
    const noise = acc(cls, (x) => signNoise(x, eps, r));
    expect(adv).toBeLessThan(clean - 0.4);
    expect(noise).toBeGreaterThan(clean - 0.1);
    expect(acc(robust, (x, y) => fgsm(robust, x, y, eps).adv)).toBeGreaterThan(adv + 0.3);
    // PGD is at least as strong as FGSM
    expect(acc(cls, (x, y) => pgd(cls, x, y, eps, 8))).toBeLessThanOrEqual(adv + 0.02);
    const e = flipEpsilon(cls, shapes.X[0], 0);
    expect(e).toBeGreaterThan(0);
    expect(e).toBeLessThan(0.2);
  }, 60000);
  it("targeted FGSM moves toward the target", () => {
    const x = makeSet(1, 21, true).X[0];
    const before = classify(cls, x)[2];
    const after = classify(cls, fgsm(cls, x, 0, 0.08, 2).adv)[2];
    expect(after).toBeGreaterThan(before);
  });
  it("feature visualization raises the unit's activation far above typical images", () => {
    for (const u of [{ layer: "class", index: 0 }, { layer: "conv2", index: 3 }] as const) {
      const d = dream(cls, u, 80, { lr: 0.08, blurEvery: 4, jitter: u.layer === "class" ? 1 : 0, contrast: 0.3, grey: 0.3 }, 3);
      const typical = test.X.slice(0, 50).map((x) => unitGradient(cls, x, u).act).sort((a, b) => a - b)[45];
      expect(d.act).toBeGreaterThan(typical);
    }
    expect(argmax(classify(cls, dream(cls, { layer: "class", index: 1 }, 80, { blurEvery: 4, jitter: 1, contrast: 0.3 }, 2).img))).toBe(1);
  }, 60000);
  it("the sliding-window detector + NMS finds the shapes of a scene", () => {
    let aps = 0;
    for (const seed of [1, 2, 3]) {
      const sc = makeScene(seed, 48, 48, 3, 6, 10);
      const raw = slidingWindow(cls, sc, [16, 22, 28], 3, 0.5);
      const kept = nmsTrace(raw, 0.3).kept.map((i) => raw[i]);
      expect(kept.length).toBeLessThan(raw.length);
      aps += evaluate(kept, sc.boxes, 0.3).ap;
    }
    expect(aps / 3).toBeGreaterThan(0.5);
  }, 60000);
  it("U-Net segments scenes; skips help; context matters", () => {
    const un = load("vision2-unet", unetLayout(true));
    const ns = load("vision2-unet-noskip", unetLayout(false));
    let a = 0, b = 0, m = 0;
    for (let s = 5000; s < 5030; s++) {
      const sc = segScene(s);
      a += segScores(segLabels(unetForward(un, sc.img, true).logits).lab, sc.labels).mIoU;
      b += segScores(segLabels(unetForward(ns, sc.img, false).logits).lab, sc.labels).mIoU;
      m += segScores(new Uint8Array(sc.labels.length), sc.labels).mIoU;
    }
    expect(a / 30).toBeGreaterThan(0.6);
    expect(a).toBeGreaterThan(b);
    expect(a).toBeGreaterThan(m);
  }, 60000);
  it("the masked-patch model beats guessing the average image", () => {
    const mae = load("vision2-mae", MAE_LAYOUT);
    const xs = makeSet(100, 4242, true).X;
    const mean = new Float32Array(IMG * IMG);
    xs.forEach((x) => x.forEach((v, i) => (mean[i] += v / xs.length)));
    const r = rng32(5);
    let model = 0, base = 0;
    for (const x of xs) {
      const mask = randomMask(r, 0.6);
      model += maskedMSE(maeForward(mae, x, mask).out, x, mask);
      base += maskedMSE(mean, x, mask);
    }
    expect(model).toBeLessThan(base * 0.7);
  }, 60000);
});

describe("SimCLR", () => {
  it("contrastive training separates the shapes it never saw labels for; no negatives collapses", () => {
    const st = makeSimclr(120, 3);
    const before = knnAngleAccuracy(embedPool(st), st.labels);
    for (let i = 0; i < 300; i++) simclrStep(st);
    const after = knnAngleAccuracy(embedPool(st), st.labels);
    expect(after).toBeGreaterThan(Math.max(0.6, before));
    const c = makeSimclr(120, 3);
    for (let i = 0; i < 150; i++) simclrStep(c, 24, 0.3, false);
    expect(collapseScore(embedPool(c))).toBeGreaterThan(0.9);
    expect(collapseScore(embedPool(st))).toBeLessThan(0.5);
    expect(augmentView(st.pool[0], rng32(1)).length).toBe(IMG * IMG);
    expect(NOTHING).toBe(4);
  }, 60000);
});
