import { describe, expect, it } from "vitest";
import {
  cellCirculations,
  contourSegments,
  curl,
  descentPath,
  directional,
  divergence,
  gradient,
  integrate2,
  jacobian,
  lineIntegral,
  partialX,
  partialY,
  pathPoints,
  polarMap,
  polygonArea,
  regionIntegrals,
  riemann2,
  rk4,
  sampleGrid,
  trajectory,
  type Field,
} from "@/lib/math/multivar";
import { toFn2 } from "@/lib/math/expr2";

const bowl = (x: number, y: number) => x * x + y * y;

describe("partials & gradient", () => {
  it("f = x²y has f_x = 2xy, f_y = x²", () => {
    const f = (x: number, y: number) => x * x * y;
    expect(partialX(f, 1, 2)).toBeCloseTo(4, 6);
    expect(partialY(f, 1, 2)).toBeCloseTo(1, 6);
  });
  it("gradient of x² + y² is (2x, 2y); max directional derivative is |∇f| along ∇f", () => {
    const [gx, gy] = gradient(bowl, 1, 2);
    expect(gx).toBeCloseTo(2, 6);
    expect(gy).toBeCloseTo(4, 6);
    expect(directional(bowl, 1, 2, Math.atan2(4, 2))).toBeCloseTo(Math.hypot(2, 4), 6);
    expect(directional(bowl, 1, 2, Math.atan2(4, 2) + Math.PI / 2)).toBeCloseTo(0, 6);
  });
});

describe("div & curl", () => {
  const source: Field = (x, y) => [x, y];
  const spin: Field = (x, y) => [-y, x];
  it("F = (x, y): div 2, curl 0", () => {
    expect(divergence(source, 0.3, -1)).toBeCloseTo(2, 6);
    expect(curl(source, 0.3, -1)).toBeCloseTo(0, 6);
  });
  it("F = (−y, x): div 0, curl 2", () => {
    expect(divergence(spin, 1, 1)).toBeCloseTo(0, 6);
    expect(curl(spin, 1, 1)).toBeCloseTo(2, 6);
  });
});

describe("line integrals & Green", () => {
  const spin: Field = (x, y) => [-y, x];
  it("circulation of (−y, x) round the unit circle is 2π; flux 0", () => {
    const r = lineIntegral(spin, pathPoints({ kind: "circle", c: [0, 0], r: 1 }, 2000));
    expect(r.work).toBeCloseTo(2 * Math.PI, 4);
    expect(r.flux).toBeCloseTo(0, 6);
    expect(r.length).toBeCloseTo(2 * Math.PI, 4);
  });
  it("flux of (x, y) out of a circle of radius 2 = ∬ div = 2·4π", () => {
    const p = { kind: "circle" as const, c: [0, 0] as [number, number], r: 2 };
    const r = lineIntegral((x, y) => [x, y], pathPoints(p, 2000));
    expect(r.flux).toBeCloseTo(8 * Math.PI, 3);
    expect(regionIntegrals((x, y) => [x, y], p).div).toBeCloseTo(8 * Math.PI, 3);
  });
  it("Green: circulation of (xy, x²) equals ∬ curl over a rectangle", () => {
    const F: Field = (x, y) => [x * y, x * x];
    const p = { kind: "rect" as const, c: [0, 0] as [number, number], w: 2, h: 1 };
    const circ = lineIntegral(F, pathPoints(p, 4000)).work;
    // curl = 2x − x = x; ∬_[0,2]×[0,1] x dA = 2
    expect(circ).toBeCloseTo(2, 4);
    expect(regionIntegrals(F, p).curl).toBeCloseTo(2, 3);
  });
  it("small cells' circulations add up to the big loop's", () => {
    const F: Field = (x, y) => [-y * y, x];
    const rect = { c: [-1, -1] as [number, number], w: 2, h: 2 };
    const big = lineIntegral(F, pathPoints({ kind: "rect", ...rect }, 4000)).work;
    const sum = cellCirculations(F, rect, 4, 200).reduce((s, c) => s + c.circ, 0);
    expect(sum).toBeCloseTo(big, 4);
    expect(big).toBeCloseTo(4, 3); // ∬ (1 + 2y) dA over [−1,1]² = 4
  });
  it("work of a gradient field depends only on the endpoints", () => {
    const F: Field = (x, y) => [2 * x, 2 * y]; // ∇(x² + y²)
    const straight = lineIntegral(F, pathPoints({ kind: "line", a: [1, 0], b: [0, 2] })).work;
    const curved = lineIntegral(F, pathPoints({ kind: "arc", c: [0, 0], r: 1, from: 0, to: Math.PI / 2 })).work;
    expect(straight).toBeCloseTo(4 - 1, 6);
    expect(curved).toBeCloseTo(0, 6); // stays on r = 1
  });
});

describe("double integrals", () => {
  it("∬_[0,1]² (x + y) dA = 1; midpoint columns are exact for linear f", () => {
    const f = (x: number, y: number) => x + y;
    expect(integrate2(f, [0, 1], [0, 1], 50)).toBeCloseTo(1, 10);
    expect(riemann2(f, [0, 1], [0, 1], 3).sum).toBeCloseTo(1, 10);
  });
  it("columns converge to the volume under 4 − x² − y² on [−1,1]²", () => {
    const f = (x: number, y: number) => 4 - x * x - y * y;
    const exact = 16 - 8 / 3; // 16 − 2·(2/3·2)
    expect(Math.abs(riemann2(f, [-1, 1], [-1, 1], 40).sum - exact)).toBeLessThan(0.01);
    expect(riemann2(f, [-1, 1], [-1, 1], 4).cells).toHaveLength(16);
  });
  it("area of a disk via mask", () => {
    expect(integrate2(() => 1, [-1, 1], [-1, 1], 400, (x, y) => x * x + y * y <= 1)).toBeCloseTo(Math.PI, 2);
  });
});

describe("jacobian", () => {
  it("polar map has det J = r", () => {
    expect(jacobian(polarMap, 1.5, 0.7).det).toBeCloseTo(1.5, 6);
  });
  it("linear map det = ad − bc and shoelace area", () => {
    expect(jacobian((u, v) => [2 * u + v, u + 3 * v], 0, 0).det).toBeCloseTo(5, 6);
    expect(polygonArea([[0, 0], [2, 0], [2, 1], [0, 1]])).toBeCloseTo(2, 12);
  });
});

describe("descent & ODEs", () => {
  it("gradient descent on a bowl reaches the bottom; too-large lr diverges", () => {
    const ok = descentPath(bowl, [1.5, -1], 0.1, 60);
    const end = ok.pts[ok.pts.length - 1];
    expect(Math.hypot(end[0], end[1])).toBeLessThan(1e-4);
    expect(descentPath(bowl, [1, 1], 1.1, 200).diverged).toBe(true);
  });
  it("RK4 on a rotation field keeps the radius", () => {
    let p: [number, number] = [1, 0];
    for (let i = 0; i < 628; i++) p = rk4((x, y) => [-y, x], p, 0.01);
    expect(Math.hypot(p[0], p[1])).toBeCloseTo(1, 8);
    expect(p[0]).toBeCloseTo(Math.cos(6.28), 6);
  });
  it("trajectory stops when it leaves the box", () => {
    const pts = trajectory((x, y) => [x, y], [0.1, 0], { dt: 0.05, steps: 1000, bounds: { x: [-3, 3], y: [-3, 3] } });
    expect(pts.length).toBeLessThan(1000);
    expect(pts[pts.length - 1][0]).toBeGreaterThan(3);
  });
});

describe("contours & expressions", () => {
  it("contour of x² + y² at level 1 lies on the unit circle", () => {
    const g = sampleGrid(bowl, [-2, 2], [-2, 2], 40);
    const segs = contourSegments(g, [-2, 2], [-2, 2], 1);
    expect(segs.length).toBeGreaterThan(20);
    for (const [x1, y1] of segs) expect(Math.hypot(x1, y1)).toBeCloseTo(1, 1);
  });
  it("toFn2 compiles two-variable expressions with params", () => {
    const f = toFn2("a*x^2 - y", ["x", "y"], { a: 2 })!;
    expect(f(3, 1)).toBe(17);
    expect(toFn2("u*cos(v)", ["u", "v"])!(2, 0)).toBe(2);
    expect(toFn2("x + q")).toBeNull();
  });
});
