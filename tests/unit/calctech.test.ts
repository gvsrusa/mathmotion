import { describe, expect, it } from "vitest";
import {
  boxOptimum,
  boxVolume,
  boxVolumeDeriv,
  chainFactors,
  cumulativeIntegral,
  interp,
  ladder,
  motion,
  partialSums,
  partsAreas,
  presetCurve,
  productPieces,
  ratioAt,
  seriesLimit,
  seriesTerm,
  simpson,
  substitution,
  traceCurve,
  velocity,
  zeta,
} from "@/lib/math/calctech";

describe("integration", () => {
  it("simpson is exact for cubics and handles reversed limits", () => {
    expect(simpson((x) => x ** 3 - x, 0, 2, 2)).toBeCloseTo(2, 12);
    expect(simpson(Math.sin, 0, Math.PI)).toBeCloseTo(2, 8);
    expect(simpson((x) => x * x, 2, 0)).toBeCloseTo(-8 / 3, 10);
  });
  it("cumulative integral of cos is sin (FTC)", () => {
    const { xs, As } = cumulativeIntegral(Math.cos, 0, 6, 300);
    for (const x of [0.5, 2, 4.4, 6]) expect(interp(xs, As, x)).toBeCloseTo(Math.sin(x), 3);
  });
});

describe("product and chain rules", () => {
  it("rectangle pieces add up to the change in area", () => {
    const p = productPieces(3, 2, 0.5, 0.25);
    expect(p.vdu + p.udv + p.corner).toBeCloseTo(p.total, 12);
    expect(p.corner).toBe(0.125);
  });
  it("chain factors multiply to (f∘g)'", () => {
    const c = chainFactors(Math.sin, (x) => x * x, 1.2);
    expect(c.total).toBeCloseTo(Math.cos(1.44) * 2.4, 6);
  });
});

describe("optimisation and rates", () => {
  it("box from a 12×12 sheet peaks at x = 2, V = 128", () => {
    expect(boxOptimum(12, 12)).toBeCloseTo(2, 12);
    expect(boxVolume(2, 12, 12)).toBe(128);
    expect(boxVolumeDeriv(2, 12, 12)).toBeCloseTo(0, 12);
    // 8×5 sheet: x = 1, V = 18
    expect(boxOptimum(8, 5)).toBeCloseTo(1, 12);
    expect(boxVolume(1, 8, 5)).toBe(18);
  });
  it("5 m ladder: foot at 3 m moving 1 m/s → top falls 0.75 m/s", () => {
    const l = ladder(5, 3, 1);
    expect(l.y).toBe(4);
    expect(l.dydt).toBeCloseTo(-0.75, 12);
  });
  it("motion of s = t³ − 6t² + 9t", () => {
    const m = motion((t) => t ** 3 - 6 * t ** 2 + 9 * t, 2);
    expect(m.s).toBe(2);
    expect(m.v).toBeCloseTo(-3, 5);
    expect(m.a).toBeCloseTo(0, 3);
  });
});

describe("parts and substitution", () => {
  it("∫v du + ∫u dv = Δ(uv); ∫₁ᵉ ln x dx = 1", () => {
    const r = partsAreas(Math.log, (t) => t, 1, Math.E);
    expect(r.vdu + r.udv).toBeCloseTo(r.boundary, 6);
    expect(r.udv).toBeCloseTo(1, 6);
    expect(r.vdu).toBeCloseTo(Math.E - 1, 6);
  });
  it("∫₀ᵇ 2x cos(x²) dx = sin(b²)", () => {
    const s = substitution(Math.cos, (x) => x * x, 0, 1.5);
    expect(s.xSide).toBeCloseTo(Math.sin(2.25), 6);
    expect(s.uSide).toBeCloseTo(Math.sin(2.25), 6);
  });
});

describe("series", () => {
  it("terms and partial sums", () => {
    expect(seriesTerm("factorial", 1)).toBe(1);
    expect(seriesTerm("factorial", 4)).toBeCloseTo(1 / 6, 14);
    expect(partialSums([1, 2, 3])).toEqual([1, 3, 6]);
    const g = partialSums(Array.from({ length: 60 }, (_, i) => seriesTerm("geometric", i + 1, 2, 0.5)));
    expect(g[59]).toBeCloseTo(2, 12);
  });
  it("limits", () => {
    expect(zeta(2)).toBeCloseTo(Math.PI ** 2 / 6, 10);
    expect(zeta(4)).toBeCloseTo(Math.PI ** 4 / 90, 10);
    expect(seriesLimit("harmonic")).toBe(Infinity);
    expect(seriesLimit("p", 1)).toBe(Infinity);
    expect(seriesLimit("geometric", 2, 0.75)).toBeCloseTo(4, 12);
    expect(seriesLimit("geometric", 2, -0.5)).toBeCloseTo(2 / 3, 12);
    const a = partialSums(Array.from({ length: 20000 }, (_, i) => seriesTerm("alternating", i + 1)));
    expect(a[19999]).toBeCloseTo(seriesLimit("alternating"), 4);
    const f = partialSums(Array.from({ length: 20 }, (_, i) => seriesTerm("factorial", i + 1)));
    expect(f[19]).toBeCloseTo(Math.E, 12);
  });
  it("ratio readout", () => {
    expect(ratioAt("geometric", 5, 2, 0.3)).toBeCloseTo(0.3, 12);
    expect(ratioAt("factorial", 10)).toBeCloseTo(0.1, 12);
    expect(ratioAt("p", 1000, 2)).toBeCloseTo(1, 2);
  });
});

describe("parametric curves", () => {
  it("unit circle has length 2π; cycloid arch has length 8", () => {
    const c = presetCurve("circle");
    expect(traceCurve(c.x, c.y, 0, c.t1).len.at(-1)).toBeCloseTo(2 * Math.PI, 4);
    const k = presetCurve("cycloid");
    expect(traceCurve(k.x, k.y, 0, 2 * Math.PI, 4000).len.at(-1)).toBeCloseTo(8, 4);
  });
  it("speed on the unit circle is 1", () => {
    const c = presetCurve("circle");
    expect(velocity(c.x, c.y, 0.7).speed).toBeCloseTo(1, 8);
  });
});
