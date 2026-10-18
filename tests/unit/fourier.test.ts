import { describe, expect, it } from "vitest";
import {
  dft,
  epicycleChain,
  epicycleError,
  epicycles,
  expST,
  fft,
  fourierCoefficients,
  gibbsPeak,
  laplaceNumeric,
  poleResponse,
  resampleClosed,
  shapePath,
  toneSignal,
  wave,
  waveCosCoef,
  wavePartial,
  waveSinCoef,
  windingCentre,
  windingSpectrum,
} from "@/lib/math/fourier";

describe("DFT / FFT", () => {
  it("round-trips a random complex signal (DFT and FFT)", () => {
    const N = 32;
    const re = Array.from({ length: N }, (_, i) => Math.sin(i * 1.3) + 0.1 * i);
    const im = Array.from({ length: N }, (_, i) => Math.cos(i * 0.7));
    for (const T of [dft, fft]) {
      const X = T(re, im);
      const back = T(X.re, X.im, true);
      for (let i = 0; i < N; i++) {
        expect(back.re[i]).toBeCloseTo(re[i], 10);
        expect(back.im[i]).toBeCloseTo(im[i], 10);
      }
    }
  });
  it("FFT agrees with the direct DFT", () => {
    const re = Array.from({ length: 64 }, (_, i) => Math.exp(-((i - 20) ** 2) / 30));
    const A = dft(re);
    const B = fft(re);
    for (let k = 0; k < 64; k++) {
      expect(B.re[k]).toBeCloseTo(A.re[k], 9);
      expect(B.im[k]).toBeCloseTo(A.im[k], 9);
    }
  });
  it("FFT falls back to the DFT for non-powers of two", () => {
    const re = [1, 2, 3, 4, 5, 6];
    const X = fft(re);
    expect(X.re[0]).toBeCloseTo(21, 10);
    const back = fft(X.re, X.im, true);
    expect(back.re[5]).toBeCloseTo(6, 10);
  });
  it("a pure tone lands in one bin", () => {
    const N = 16;
    const X = fft(Array.from({ length: N }, (_, n) => Math.cos((2 * Math.PI * 3 * n) / N)));
    expect(X.re[3]).toBeCloseTo(N / 2, 9);
    expect(X.re[13]).toBeCloseTo(N / 2, 9);
    expect(Math.hypot(X.re[2], X.im[2])).toBeCloseTo(0, 9);
  });
});

describe("Fourier series", () => {
  it("square-wave coefficients are 4/(nπ) for odd n, 0 for even", () => {
    const { a, b } = fourierCoefficients((x) => wave("square", x), 7);
    for (let n = 1; n <= 7; n++) {
      expect(b[n]).toBeCloseTo(waveSinCoef("square", n), 4);
      expect(a[n]).toBeCloseTo(0, 6);
    }
    expect(waveSinCoef("square", 1)).toBeCloseTo(4 / Math.PI, 12);
    expect(waveSinCoef("square", 3)).toBeCloseTo(4 / (3 * Math.PI), 12);
  });
  it("sawtooth and triangle coefficients match the integrals", () => {
    const s = fourierCoefficients((x) => wave("sawtooth", x), 5);
    const t = fourierCoefficients((x) => wave("triangle", x), 5);
    for (let n = 1; n <= 5; n++) {
      expect(s.b[n]).toBeCloseTo(waveSinCoef("sawtooth", n), 3);
      expect(t.a[n]).toBeCloseTo(waveCosCoef("triangle", n), 5);
    }
  });
  it("partial sums converge away from the jump", () => {
    expect(wavePartial("square", Math.PI / 2, 401)).toBeCloseTo(1, 2);
    expect(wavePartial("triangle", 1, 41)).toBeCloseTo(wave("triangle", 1), 3);
  });
  it("Gibbs overshoot tends to ≈ 1.179 (≈ 9 % of the jump) and does not shrink", () => {
    const g20 = gibbsPeak("square", 21);
    const g80 = gibbsPeak("square", 81, 20000);
    expect(g20).toBeGreaterThan(1.17);
    expect(g80).toBeCloseTo(1.179, 2);
  });
});

describe("epicycles", () => {
  it("full set of circles reproduces the sampled path exactly", () => {
    const pts = shapePath("heart", 64);
    const cs = epicycles(pts);
    expect(epicycleError(pts, cs, cs.length)).toBeLessThan(1e-9);
    const end = epicycleChain(cs, 0, cs.length).at(-1)!;
    expect(end[0]).toBeCloseTo(pts[0][0], 9);
    expect(end[1]).toBeCloseTo(pts[0][1], 9);
  });
  it("circles are sorted by radius and error shrinks with more circles", () => {
    const pts = shapePath("star", 128);
    const cs = epicycles(pts);
    for (let i = 1; i < cs.length; i++) expect(cs[i - 1].amp).toBeGreaterThanOrEqual(cs[i].amp);
    expect(epicycleError(pts, cs, 40)).toBeLessThan(epicycleError(pts, cs, 5));
  });
  it("a circle needs exactly one epicycle", () => {
    const cs = epicycles(shapePath("circle", 32));
    expect(cs[0].freq).toBe(1);
    expect(cs[0].amp).toBeCloseTo(0.8, 9);
    expect(cs[1].amp).toBeCloseTo(0, 9);
  });
  it("resampling keeps the point count and spacing", () => {
    const r = resampleClosed([[0, 0], [1, 0], [1, 1], [0, 1]], 8);
    expect(r).toHaveLength(8);
    expect(r[1][0]).toBeCloseTo(0.5, 9);
    expect(r[2]).toEqual([1, 0]);
  });
});

describe("winding machine", () => {
  const g = (t: number) => toneSignal([{ freq: 3, amp: 1 }], t, 1);
  it("centre of mass is near 0 off-frequency and ≈ amp/2 at the frequency", () => {
    const [x, y] = windingCentre(g, 3, 4);
    expect(x).toBeCloseTo(0.5, 3);
    expect(y).toBeCloseTo(0, 3);
    expect(Math.hypot(...windingCentre(g, 1.7, 4))).toBeLessThan(0.1);
    expect(windingCentre(g, 0, 4)[0]).toBeCloseTo(1, 3);
  });
  it("spectrum peaks at the tone frequencies", () => {
    const g2 = (t: number) => toneSignal([{ freq: 2, amp: 1 }, { freq: 5, amp: 0.5 }], t, 1);
    const sp = windingSpectrum(g2, 6, 6, 120);
    const at = (f: number) => sp.find((p) => Math.abs(p.f - f) < 1e-9)!.mag;
    expect(at(2)).toBeCloseTo(0.5, 2);
    expect(at(5)).toBeCloseTo(0.25, 2);
    expect(at(3.5)).toBeLessThan(0.05);
  });
});

describe("Laplace", () => {
  it("L{1} = 1/s and L{e^{-t}} = 1/(s+1)", () => {
    expect(laplaceNumeric(() => 1, 2)).toBeCloseTo(0.5, 4);
    expect(laplaceNumeric((t) => Math.exp(-t), 1)).toBeCloseTo(0.5, 4);
  });
  it("L{e^{σt}cos ωt} = (s−σ)/((s−σ)²+ω²)", () => {
    const s = 1.5;
    const v = laplaceNumeric((t) => poleResponse(-0.5, 2, t), s);
    expect(v).toBeCloseTo((s + 0.5) / ((s + 0.5) ** 2 + 4), 4);
  });
  it("e^{st} has modulus e^{σt}", () => {
    const [x, y] = expST(-0.3, 2, 1.7);
    expect(Math.hypot(x, y)).toBeCloseTo(Math.exp(-0.51), 12);
  });
});
