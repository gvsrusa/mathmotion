import { describe, expect, it } from "vitest";
import {
  ecAdd,
  ecAddDetail,
  ecAddMod,
  ecDiscriminant,
  ecMultiplesMod,
  ecNeg,
  ecOrderMod,
  ecPointsMod,
  ecSmoothMod,
  intersections,
  invMod,
  marchingSquares,
  onCurve,
  polyDegree,
  type ECPoint,
} from "@/lib/math/algebraicgeo";

const V = { xmin: -2, xmax: 2, ymin: -2, ymax: 2 };

describe("marching squares", () => {
  it("traces the unit circle: every segment endpoint is near radius 1 and total length ≈ 2π", () => {
    const segs = marchingSquares((x, y) => x * x + y * y - 1, V, 100);
    expect(segs.length).toBeGreaterThan(50);
    let len = 0;
    for (const [a, b, c, d] of segs) {
      expect(Math.abs(Math.hypot(a, b) - 1)).toBeLessThan(0.01);
      expect(Math.abs(Math.hypot(c, d) - 1)).toBeLessThan(0.01);
      len += Math.hypot(c - a, d - b);
    }
    expect(len).toBeCloseTo(2 * Math.PI, 1);
  });
  it("finds nothing for an empty zero set and handles a line", () => {
    expect(marchingSquares((x, y) => x * x + y * y + 1, V, 40)).toHaveLength(0);
    const line = marchingSquares((x, y) => y - x, V, 40);
    for (const [a, b] of line) expect(Math.abs(a - b)).toBeLessThan(1e-9);
  });
});

describe("intersections & Bézout", () => {
  it("circle ∩ line y = x: two points (±1/√2, ±1/√2)", () => {
    const pts = intersections((x, y) => x * x + y * y - 1, (x, y) => y - x, V);
    expect(pts).toHaveLength(2);
    expect(pts[0][0]).toBeCloseTo(-Math.SQRT1_2, 8);
    expect(pts[1][1]).toBeCloseTo(Math.SQRT1_2, 8);
  });
  it("two ellipses meet in 4 = 2·2 points", () => {
    const pts = intersections((x, y) => x * x / 2.25 + y * y - 1, (x, y) => x * x + y * y / 2.25 - 1, V);
    expect(pts).toHaveLength(4);
    for (const [x, y] of pts) expect(Math.abs(Math.abs(x) - Math.abs(y))).toBeLessThan(1e-8);
  });
  it("cubic ∩ line meets in 3 = 3·1 points (y = x³ − x with y = 0)", () => {
    const pts = intersections((x, y) => y - x ** 3 + x, (x, y) => y, V);
    expect(pts.map((p) => +p[0].toFixed(6) + 0)).toEqual([-1, 0, 1]);
  });
  it("numerical degree", () => {
    expect(polyDegree((x, y) => x * x + y * y - 1)).toBe(2);
    expect(polyDegree((x, y) => y * y - x ** 3 - x)).toBe(3);
    expect(polyDegree((x, y) => x * y)).toBe(2);
    expect(polyDegree((x, y) => y - 2 * x + 1)).toBe(1);
    expect(polyDegree((x, y) => (x * x + y * y) ** 2 - 2 * (x * x - y * y))).toBe(4);
    expect(polyDegree((x, y) => Math.sin(x) + y)).toBeNull();
  });
});

describe("elliptic curves over ℝ", () => {
  const a = -1;
  const b = 1; // y² = x³ − x + 1
  const P: ECPoint = [1, 1];
  const Q: ECPoint = [0, 1];
  it("is smooth and the points lie on it", () => {
    expect(ecDiscriminant(a, b)).toBe(-16 * (-4 + 27));
    expect(onCurve(a, b, P) && onCurve(a, b, Q)).toBe(true);
  });
  it("chord: P + Q for P = (1, 1), Q = (0, 1)", () => {
    const { sum, third, slope } = ecAddDetail(a, P, Q);
    expect(slope).toBeCloseTo(0, 12);
    expect(third).toEqual([-1, 1]);
    expect(sum).toEqual([-1, -1]);
    expect(onCurve(a, b, sum)).toBe(true);
  });
  it("doubling uses the tangent: 2P for P = (1, 1)", () => {
    const D = ecAdd(a, P, P)!; // slope (3 − 1)/2 = 1, x = 1 − 2 = −1, y = 1·(1 − (−1)) − 1 = 1
    expect(D).toEqual([-1, 1]);
    expect(onCurve(a, b, D)).toBe(true);
  });
  it("inverse and identity", () => {
    expect(ecAdd(a, P, ecNeg(P))).toBeNull();
    expect(ecAdd(a, P, null)).toEqual(P);
    expect(ecAdd(a, null, null)).toBeNull();
  });
  it("is associative on sample points (numerically)", () => {
    const R: ECPoint = [1, -1];
    const l = ecAdd(a, ecAdd(a, P, Q), R)!;
    const r = ecAdd(a, P, ecAdd(a, Q, R))!;
    expect(l[0]).toBeCloseTo(r[0], 9);
    expect(l[1]).toBeCloseTo(r[1], 9);
  });
  it("2-torsion: a point with y = 0 doubles to O", () => {
    expect(ecAdd(-1, [1, 0], [1, 0])).toBeNull(); // y² = x³ − x
  });
});

describe("elliptic curves over 𝔽_p", () => {
  it("modular inverse", () => {
    for (let n = 1; n < 13; n++) expect((n * invMod(n, 13)) % 13).toBe(1);
  });
  it("point counts: y² = x³ + 2x + 3 over 𝔽₉₇ has #E = 100; y² = x³ + x + 1 over 𝔽₅ has #E = 9", () => {
    expect(ecPointsMod(2, 3, 97).length + 1).toBe(100);
    expect(ecPointsMod(1, 1, 5).length + 1).toBe(9);
    expect(ecPointsMod(1, 1, 5)).toEqual([
      [0, 1], [0, 4], [2, 1], [2, 4], [3, 1], [3, 4], [4, 2], [4, 3],
    ]);
  });
  it("y² = x³ + 7 over 𝔽₁₇ (secp256k1's shape): 18 points; Hasse bound holds for many curves", () => {
    expect(ecPointsMod(0, 7, 17).length + 1).toBe(18);
    for (const p of [5, 7, 11, 13, 17, 19, 23, 29, 31])
      for (let a = 0; a < 4; a++)
        for (let b = 1; b < 4; b++) {
          if (!ecSmoothMod(a, b, p)) continue;
          const N = ecPointsMod(a, b, p).length + 1;
          expect(Math.abs(N - (p + 1))).toBeLessThanOrEqual(2 * Math.sqrt(p));
        }
  });
  it("group law mod p: closure, inverse, order divides #E", () => {
    const [a, b, p] = [1, 1, 5];
    const pts = ecPointsMod(a, b, p);
    const set = new Set(pts.map((x) => x.join(",")));
    for (const P of pts)
      for (const Q of pts) {
        const R = ecAddMod(a, p, P, Q);
        if (R) expect(set.has(R.join(","))).toBe(true);
      }
    expect(ecAddMod(a, p, [0, 1], [0, 4])).toBeNull();
    for (const P of pts) expect(9 % ecOrderMod(a, p, P)).toBe(0);
    expect(ecOrderMod(a, p, [0, 1])).toBe(9); // E(𝔽₅) is cyclic of order 9
    expect(ecMultiplesMod(a, p, [0, 1]).slice(0, 2)).toEqual([[0, 1], [4, 2]]);
  });
});
