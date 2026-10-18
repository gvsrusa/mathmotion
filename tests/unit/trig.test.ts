import { describe, expect, it } from "vitest";
import {
  angleSum,
  cartesianToPolar,
  lawOfCosinesSide,
  polarToCartesian,
  samplePolar,
  ssaSolutions,
  tangent,
  triangleFromPoints,
  triangleFromSides,
} from "@/lib/math/trig";
import { add, angleBetween, cross, cross2, dot, headingDeg, len, proj, scalarProj, scale } from "@/lib/math/vectors";

describe("trig", () => {
  it("tangent is sin/cos and blows up at π/2", () => {
    expect(tangent(Math.PI / 4)).toBeCloseTo(1, 12);
    expect(tangent(Math.PI / 3)).toBeCloseTo(Math.sqrt(3), 12);
    expect(tangent(Math.PI / 2)).toBe(Infinity);
    expect(tangent(-Math.PI / 2)).toBe(-Infinity);
  });

  it("angle-sum identities match sin/cos of the sum", () => {
    for (const [a, b] of [[0.3, 0.5], [1, 2], [-0.7, 2.4]]) {
      const s = angleSum(a, b);
      expect(s.sinSum).toBeCloseTo(Math.sin(a + b), 12);
      expect(s.cosSum).toBeCloseTo(Math.cos(a + b), 12);
    }
  });

  it("3-4-5 triangle has a right angle and R = 2.5", () => {
    const t = triangleFromSides(3, 4, 5);
    expect(t.C).toBeCloseTo(Math.PI / 2, 12);
    expect(t.area).toBeCloseTo(6, 12);
    expect(t.R).toBeCloseTo(2.5, 12);
    expect(t.a / Math.sin(t.A)).toBeCloseTo(2 * t.R, 10);
    expect(t.b / Math.sin(t.B)).toBeCloseTo(2 * t.R, 10);
  });

  it("triangle from points agrees with law of cosines", () => {
    const t = triangleFromPoints([0, 0], [6, 0], [2, 3]);
    expect(t.A + t.B + t.C).toBeCloseTo(Math.PI, 12);
    expect(lawOfCosinesSide(t.a, t.b, t.C)).toBeCloseTo(t.c, 12);
  });

  it("degenerate sides give NaN angles", () => {
    expect(triangleFromSides(1, 2, 3).A).toBeNaN();
  });

  it("SSA: 0, 1 or 2 triangles", () => {
    const A = Math.PI / 6; // 30°, b = 10 → h = 5
    expect(ssaSolutions(A, 10, 4)).toHaveLength(0);
    expect(ssaSolutions(A, 10, 5)).toHaveLength(1);
    const two = ssaSolutions(A, 10, 7);
    expect(two).toHaveLength(2);
    for (const c of two) expect(lawOfCosinesSide(10, c, A)).toBeCloseTo(7, 10);
    expect(ssaSolutions(A, 10, 12)).toHaveLength(1); // a > b: only one
  });

  it("polar round trip", () => {
    const [x, y] = polarToCartesian(2, (3 * Math.PI) / 4);
    const p = cartesianToPolar(x, y);
    expect(p.r).toBeCloseTo(2, 12);
    expect(p.theta).toBeCloseTo((3 * Math.PI) / 4, 12);
    expect(cartesianToPolar(0, -1).theta).toBeCloseTo((3 * Math.PI) / 2, 12);
  });

  it("samples a circle r = 1", () => {
    const pts = samplePolar(() => 1, 2 * Math.PI, 100);
    expect(pts).toHaveLength(101);
    for (const p of pts) expect(Math.hypot(p![0], p![1])).toBeCloseTo(1, 12);
    expect(samplePolar(() => NaN, 1, 2)).toEqual([null, null, null]);
  });
});

describe("vectors", () => {
  it("adds, scales and measures", () => {
    expect(add([1, 2], [3, -1])).toEqual([4, 1]);
    expect(scale(-2, [1, 3])).toEqual([-2, -6]);
    expect(len([3, 4])).toBe(5);
    expect(headingDeg([0, -1])).toBeCloseTo(270, 12);
  });

  it("dot product and angle", () => {
    expect(dot([1, 2], [3, 4])).toBe(11);
    expect(angleBetween([1, 0], [0, 2])).toBeCloseTo(Math.PI / 2, 12);
    expect(angleBetween([1, 0], [0, 0])).toBeNaN();
  });

  it("projection", () => {
    expect(proj([3, 4], [1, 0])).toEqual([3, 0]);
    expect(scalarProj([3, 4], [0, 2])).toBeCloseTo(4, 12);
    expect(proj([1, 1], [0, 0])).toEqual([0, 0]);
  });

  it("cross product is perpendicular, length = parallelogram area", () => {
    const u: [number, number, number] = [1, 2, 0], v: [number, number, number] = [3, 1, 0];
    const w = cross(u, v);
    expect(w).toEqual([0, 0, -5]);
    expect(dot(w, u)).toBe(0);
    expect(cross2([1, 2], [3, 1])).toBe(-5);
    expect(cross([1, 0, 0], [0, 1, 0])).toEqual([0, 0, 1]);
  });
});
