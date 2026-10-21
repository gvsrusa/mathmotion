import { describe, expect, it } from "vitest";
import {
  FLOATS,
  SURFACES,
  batchNoiseRatio,
  contours,
  decode,
  encode,
  epochBatches,
  gauss,
  gpipe,
  hbOptimal,
  hbRadius,
  hbRate,
  histogram,
  intBits,
  intFromBits,
  lineData,
  lineFit,
  lineGrad,
  lineLoss,
  lrAt,
  maxFinite,
  minSubnormal,
  neighbors,
  newState,
  noiseFloor,
  optPath,
  optStep,
  quantScale,
  quantize,
  ringAllReduce,
  ringBytes,
  rng32,
  roundTo,
  toyRun,
  ulp,
  unitRoundoff,
} from "@/lib/ml/optim";

describe("optimizer update rules match hand-computed steps", () => {
  it("SGD: θ − ηg", () => {
    expect(optStep("sgd", [1, 2], [0.5, -1], newState(2), { lr: 0.1 })).toEqual([0.95, 2.1]);
  });
  it("momentum: v = βv + g, θ −= ηv (two steps with g = 1)", () => {
    const s = newState(1);
    let p = optStep("momentum", [0], [1], s, { lr: 0.1, beta: 0.9 });
    expect(p[0]).toBeCloseTo(-0.1, 12);
    p = optStep("momentum", p, [1], s, { lr: 0.1, beta: 0.9 });
    expect(s.m[0]).toBeCloseTo(1.9, 12);
    expect(p[0]).toBeCloseTo(-0.29, 12);
  });
  it("momentum on x²/2 from 1 with α = β = ½ lands on 0 after two steps", () => {
    const s = newState(1);
    let p = [1];
    p = optStep("momentum", p, [p[0]], s, { lr: 0.5, beta: 0.5 });
    expect(p[0]).toBeCloseTo(0.5, 12);
    p = optStep("momentum", p, [p[0]], s, { lr: 0.5, beta: 0.5 });
    expect(p[0]).toBeCloseTo(0, 12);
  });
  it("Nesterov looks ahead: first step is η(1 + β)g", () => {
    expect(optStep("nesterov", [0], [1], newState(1), { lr: 0.1, beta: 0.9 })[0]).toBeCloseTo(-0.19, 12);
  });
  it("AdaGrad divides by the root of the summed squares", () => {
    const s = newState(1);
    let p = optStep("adagrad", [0], [2], s, { lr: 1 });
    expect(p[0]).toBeCloseTo(-1, 6);
    p = optStep("adagrad", p, [2], s, { lr: 1 });
    expect(p[0]).toBeCloseTo(-1 - 2 / Math.sqrt(8), 6);
  });
  it("RMSProp: first step η g/√((1−ρ)g²)", () => {
    expect(optStep("rmsprop", [0], [1], newState(1), { lr: 0.01, rho: 0.9, eps: 0 })[0]).toBeCloseTo(-0.01 / Math.sqrt(0.1), 12);
  });
  it("Adam's first step has size ≈ η whatever the gradient's size", () => {
    for (const g of [1e-4, 1, 250]) expect(optStep("adam", [0], [g], newState(1), { lr: 0.01, eps: 0 })[0]).toBeCloseTo(-0.01, 12);
  });
  it("Adam second step with bias correction (g = 1 then 3)", () => {
    const s = newState(1);
    let p = optStep("adam", [0], [1], s, { lr: 0.1 });
    p = optStep("adam", p, [3], s, { lr: 0.1 });
    const mh = 0.39 / 0.19;
    const vh = 0.009999 / (1 - 0.999 ** 2);
    expect(p[0]).toBeCloseTo(-0.1 - (0.1 * mh) / Math.sqrt(vh), 7);
  });
  it("optimizers find the minimum of every race surface's well", () => {
    const S = SURFACES.ravine;
    const { path } = optPath("adam", S, S.start, { lr: S.lr.adam }, 400);
    const [x, y] = path.at(-1)!;
    expect(S.f(x, y)).toBeLessThan(1e-3);
    const sad = SURFACES.saddle;
    const r = optPath("sgd", sad, sad.start, { lr: sad.lr.sgd }, 400);
    expect(sad.f(...r.path.at(-1)!)).toBeCloseTo(-1, 3);
  });
  it("surface gradients agree with central differences", () => {
    const h = 1e-6;
    for (const S of Object.values(SURFACES))
      for (const [x, y] of [[0.3, -0.7], [1.2, 0.4], [-0.5, 1.1]]) {
        const [gx, gy] = S.grad(x, y);
        expect(gx).toBeCloseTo((S.f(x + h, y) - S.f(x - h, y)) / (2 * h), 4);
        expect(gy).toBeCloseTo((S.f(x, y + h) - S.f(x, y - h)) / (2 * h), 4);
      }
  });
  it("a too-big step blows up and is flagged", () => {
    expect(optPath("sgd", SURFACES.ravine, [1, 1], { lr: 0.6 }, 200).diverged).toBe(true);
  });
});

describe("heavy-ball momentum on a quadratic", () => {
  it("β = 0 gives plain gradient descent's |1 − αλ|", () => {
    expect(hbRadius(0.2, 0, 4)).toBeCloseTo(0.2, 12);
    expect(hbRate(0.2, 0, [0.1, 4])).toBeCloseTo(0.98, 12);
  });
  it("Polyak's optimum attains (√κ − 1)/(√κ + 1)", () => {
    const o = hbOptimal(0.1, 4);
    expect(o.rate).toBeCloseTo((Math.sqrt(40) - 1) / (Math.sqrt(40) + 1), 12);
    expect(hbRate(o.alpha, o.beta, [0.1, 1, 4])).toBeCloseTo(o.rate, 6);
  });
  it("complex roots have modulus √β", () => {
    expect(hbRadius(0.1, 0.81, 1)).toBeCloseTo(0.9, 12);
  });
});

describe("mini-batch gradients", () => {
  const d = lineData(64, 7);
  it("full-batch gradient vanishes at the least-squares fit", () => {
    const [w, b] = lineFit(d);
    const [gw, gb] = lineGrad(d, w, b);
    expect(Math.abs(gw) + Math.abs(gb)).toBeLessThan(1e-12);
  });
  it("hand example: batch {(1,2),(3,4)} at w = b = 0", () => {
    const pts = [{ x: 1, y: 2 }, { x: 3, y: 4 }];
    expect(lineGrad(pts, 0, 0)).toEqual([-7, -3]);
    expect(lineLoss(pts, 0, 0)).toBe(5);
  });
  it("mini-batch gradients average to the full gradient over an epoch (equal batches)", () => {
    const B = epochBatches(64, 8, rng32(2));
    expect(B).toHaveLength(8);
    const gs = B.map((I) => lineGrad(d, 0.3, -0.2, I));
    const full = lineGrad(d, 0.3, -0.2);
    expect(gs.reduce((a, g) => a + g[0], 0) / 8).toBeCloseTo(full[0], 12);
    expect(gs.reduce((a, g) => a + g[1], 0) / 8).toBeCloseTo(full[1], 12);
  });
  it("noise ratio √((N−B)/(B(N−1))): 1 at B = 1, 0 at B = N", () => {
    expect(batchNoiseRatio(64, 1)).toBe(1);
    expect(batchNoiseRatio(64, 64)).toBe(0);
    expect(batchNoiseRatio(1000, 16)).toBeCloseTo(Math.sqrt(984 / (16 * 999)), 12);
  });
  it("empirical spread of batch means matches the formula", () => {
    const r = rng32(9);
    const xs = Array.from({ length: 50 }, () => gauss(r));
    const mu = xs.reduce((a, v) => a + v, 0) / 50;
    const sd = Math.sqrt(xs.reduce((a, v) => a + (v - mu) ** 2, 0) / 50);
    const means: number[] = [];
    for (let k = 0; k < 4000; k++) for (const I of epochBatches(50, 5, r)) means.push(I.reduce((a, i) => a + xs[i], 0) / 5);
    const m2 = Math.sqrt(means.reduce((a, v) => a + (v - mu) ** 2, 0) / means.length);
    expect(m2 / sd).toBeCloseTo(batchNoiseRatio(50, 5), 1);
  });
});

describe("learning-rate schedules", () => {
  const base = { peak: 0.1, warmup: 0, T: 100 };
  it("cosine is half the peak halfway, linear warmup ramps to the peak", () => {
    expect(lrAt({ ...base, name: "cosine" }, 50)).toBeCloseTo(0.05, 12);
    expect(lrAt({ ...base, name: "cosine" }, 0)).toBeCloseTo(0.1, 12);
    const w = { name: "cosine" as const, peak: 0.002, warmup: 100, T: 1000 };
    expect(lrAt(w, 24)).toBeCloseTo(0.0005, 12);
    expect(lrAt(w, 99)).toBeCloseTo(0.002, 12);
  });
  it("step decay ÷10 at ½ and ¾; WSD holds then decays; linear hits the floor", () => {
    expect(lrAt({ ...base, name: "step" }, 60)).toBeCloseTo(0.01, 12);
    expect(lrAt({ ...base, name: "step" }, 80)).toBeCloseTo(0.001, 12);
    expect(lrAt({ ...base, name: "wsd" }, 79)).toBe(0.1);
    expect(lrAt({ ...base, name: "wsd" }, 90)).toBeCloseTo(0.05, 12);
    expect(lrAt({ ...base, name: "linear" }, 75)).toBeCloseTo(0.025, 12);
  });
  it("toy run: no warmup at peak 0.5 explodes, warmup + cosine beats constant", () => {
    expect(toyRun({ name: "constant", peak: 0.5, warmup: 0, T: 300 }).diverged).toBe(true);
    const tail = (l: number[]) => l.slice(-10).reduce((a, v) => a + v, 0) / 10;
    const c = toyRun({ name: "constant", peak: 0.5, warmup: 20, T: 300 });
    const cos = toyRun({ name: "cosine", peak: 0.5, warmup: 20, T: 300 });
    expect(cos.diverged).toBe(false);
    expect(tail(cos.loss)).toBeLessThan(tail(c.loss) / 2);
  });
  it("noise floor ησ²/(2(2 − ηλ)) matches a long simulation", () => {
    const r = rng32(4);
    const [eta, lam, sig] = [0.3, 1, 0.5];
    let x = 0, acc = 0;
    const n = 200000;
    for (let k = 0; k < n; k++) {
      x -= eta * (lam * x + sig * gauss(r));
      acc += (lam * x * x) / 2;
    }
    expect(acc / n / noiseFloor(eta, lam, sig)).toBeCloseTo(1, 1);
  });
});

describe("floating-point rounding is exact", () => {
  const { fp16, bf16, fp32, fp8 } = FLOATS;
  it("0.1, 1/3 and π in each format", () => {
    expect(roundTo(0.1, fp16)).toBe(0.0999755859375);
    expect(roundTo(0.1, bf16)).toBe(0.10009765625);
    expect(roundTo(0.1, fp8)).toBe(0.1015625);
    expect(roundTo(1 / 3, bf16)).toBe(0.333984375);
    expect(roundTo(1 / 3, fp16)).toBe(0.333251953125);
    expect(roundTo(Math.PI, fp16)).toBe(3.140625);
    expect(roundTo(Math.PI, bf16)).toBe(3.140625);
  });
  it("matches Math.fround for FP32", () => {
    const r = rng32(1);
    for (let i = 0; i < 2000; i++) {
      const x = (r() - 0.5) * 10 ** (Math.floor(r() * 80) - 40);
      expect(roundTo(x, fp32)).toBe(Math.fround(x));
    }
    expect(roundTo(1e-45, fp32)).toBe(Math.fround(1e-45));
  });
  it("range limits: FP16 max 65504, overflow to ∞, subnormals, ties to even", () => {
    expect(maxFinite(fp16)).toBe(65504);
    expect(roundTo(65519, fp16)).toBe(65504);
    expect(roundTo(65520, fp16)).toBe(Infinity);
    expect(minSubnormal(fp16)).toBe(2 ** -24);
    expect(roundTo(2 ** -25, fp16)).toBe(0);
    expect(roundTo(3 * 2 ** -26, fp16)).toBe(2 ** -24);
    expect(roundTo(1 + 2 ** -11, fp16)).toBe(1);
    expect(roundTo(1 + 3 * 2 ** -11, fp16)).toBe(1 + 2 ** -9);
    expect(maxFinite(bf16)).toBeCloseTo(3.3895313892515355e38, -30);
    expect(maxFinite(fp8)).toBe(448);
    expect(roundTo(500, fp8)).toBe(448);
  });
  it("swamping: 1 + 0.0004 is still 1 in FP16, the next number is 1 + 2⁻¹⁰", () => {
    expect(roundTo(1.0004, fp16)).toBe(1);
    expect(roundTo(1.0005, fp16)).toBe(1.0009765625);
    expect(ulp(1, fp16)).toBe(2 ** -10);
    expect(ulp(1, bf16)).toBe(2 ** -7);
    expect(unitRoundoff(fp16)).toBe(2 ** -11);
  });
  it("neighbours of 1 in FP16 are 1 ± one ulp (half an ulp below, across the binade)", () => {
    expect(neighbors(1, FLOATS.fp16, 1)).toEqual([1 - 2 ** -11, 1, 1 + 2 ** -10]);
    expect(neighbors(0, FLOATS.fp16, 1)).toEqual([0, 2 ** -24]);
  });
  it("encode/decode round-trip and known bit patterns", () => {
    expect(encode(1, fp16).join("")).toBe("0011110000000000");
    expect(encode(-2, bf16).join("")).toBe("1100000000000000");
    expect(encode(65504, fp16).join("")).toBe("0111101111111111");
    expect(encode(2 ** -24, fp16).join("")).toBe("0000000000000001");
    expect(decode(encode(Infinity, fp16), fp16)).toBe(Infinity);
    expect(Number.isNaN(decode([0, 1, 1, 1, 1, 1, 1, 1], fp8))).toBe(true);
    expect(decode([0, 1, 1, 1, 1, 1, 1, 0], fp8)).toBe(448);
    const r = rng32(3);
    for (const F of [fp16, bf16, fp8, fp32])
      for (let i = 0; i < 500; i++) {
        const x = (r() - 0.5) * 2 ** (Math.floor(r() * 30) - 15);
        expect(decode(encode(x, F), F)).toBe(roundTo(x, F));
      }
  });
});

describe("integer quantization", () => {
  it("absmax scale and rounding", () => {
    const s = quantScale([0.5, -0.2, 0.1], 8);
    expect(s).toBeCloseTo(0.5 / 127, 15);
    expect(quantize(0.1, s, 8)).toBe(25);
    expect(quantize(-0.5, s, 8)).toBe(-127);
    expect(quantize(0.1, quantScale([0.5], 4), 4)).toBe(1);
  });
  it("two's complement bits", () => {
    expect(intBits(-1, 8).join("")).toBe("11111111");
    expect(intBits(25, 8).join("")).toBe("00011001");
    for (const q of [-128, -7, 0, 5, 127]) expect(intFromBits(intBits(q, 8))).toBe(q);
  });
  it("histogram counts", () => {
    expect(histogram([0, 0.1, 0.5, 0.99, 1, 2], 0, 1, 2)).toEqual([2, 3]);
  });
});

describe("distributed training", () => {
  it("ring all-reduce leaves every GPU with the column sums after 2(N−1) steps", () => {
    for (const N of [2, 3, 4, 7]) {
      const r = rng32(N);
      const g = Array.from({ length: N }, () => Array.from({ length: N }, () => Math.floor(r() * 10)));
      const frames = ringAllReduce(g);
      expect(frames).toHaveLength(2 * N - 1);
      const sums = g[0].map((_, c) => g.reduce((a, row) => a + row[c], 0));
      const last = frames.at(-1)!;
      for (let k = 0; k < N; k++) {
        expect(last.buf[k]).toEqual(sums);
        expect(last.who[k].every((m) => m === (1 << N) - 1)).toBe(true);
      }
      // after reduce-scatter GPU k owns chunk k + 1 in full
      const mid = frames[N - 1];
      for (let k = 0; k < N; k++) expect(mid.buf[k][(k + 1) % N]).toBe(sums[(k + 1) % N]);
    }
  });
  it("each GPU sends 2(N−1)/N of the buffer", () => {
    expect(ringBytes(4, 1)).toBe(1.5);
    expect(ringBytes(8, 1)).toBe(1.75);
  });
  it("GPipe: bubble (p−1)/(m+p−1), no stage double-booked", () => {
    const g = gpipe(4, 12);
    expect(g.bubble).toBeCloseTo(0.2, 12);
    expect(g.T).toBe(30);
    const seen = new Set(g.cells.map((c) => `${c.stage}:${c.t}`));
    expect(seen.size).toBe(g.cells.length);
    for (const c of g.cells) expect(c.t).toBeLessThan(g.T);
  });
});

describe("contour lines", () => {
  it("level 1 of x² + y² lies on the unit circle", () => {
    const [seg] = contours((x, y) => x * x + y * y, [-2, 2], [-2, 2], 40, 40, [1]);
    expect(seg.length).toBeGreaterThan(40);
    for (let i = 0; i < seg.length; i += 2) expect(Math.hypot(seg[i], seg[i + 1])).toBeCloseTo(1, 1);
  });
});
