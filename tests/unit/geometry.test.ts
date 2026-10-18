import { describe, expect, it } from "vitest";
import {
  applyAll,
  applyTransform,
  archimedesBounds,
  coinStackVolume,
  coneSection,
  conicEccentricity,
  conicType,
  eulerChar,
  interiorAngle,
  midpoint,
  mismatch,
  regularPolygon,
  schlegel,
  sectorOutline,
  sectorPose,
  signedArea,
  solid,
  SOLID_NAMES,
  solidVolume,
  vertexFit,
  type V2,
} from "@/lib/math/geometry";

describe("circles", () => {
  it("Archimedes' polygons squeeze π", () => {
    const { lower, upper } = archimedesBounds(96);
    expect(lower).toBeLessThan(Math.PI);
    expect(upper).toBeGreaterThan(Math.PI);
    expect(lower).toBeGreaterThan(223 / 71);
    expect(upper).toBeLessThan(22 / 7);
    expect(archimedesBounds(6).lower).toBeCloseTo(3, 12);
  });

  it("sectors start as a circle and end in a strip πr wide and 2·(r/2) tall", () => {
    const n = 16;
    const r = 2;
    for (let k = 0; k < n; k++) {
      expect(sectorPose(k, n, r, 0).apex).toEqual([0, 0]);
      const end = sectorPose(k, n, r, 1);
      expect(Math.abs(end.apex[1])).toBeCloseTo(r / 2, 12);
    }
    const xs = Array.from({ length: n }, (_, k) => sectorOutline(k, n, r, 1, 16)).flat().map((p) => p[0]);
    const s = (2 * Math.PI * r) / n;
    expect(Math.max(...xs) - Math.min(...xs)).toBeCloseTo(Math.PI * r + s / 2, 1);
  });
});

describe("Cavalieri", () => {
  it("coin stacks converge to the exact volumes", () => {
    expect(solidVolume("cylinder", 1, 3)).toBeCloseTo(3 * Math.PI, 12);
    expect(solidVolume("cone", 1, 3)).toBeCloseTo(Math.PI, 12);
    expect(solidVolume("pyramid", 3, 4)).toBeCloseTo(12, 12);
    expect(coinStackVolume("cylinder", 1, 3, 5)).toBeCloseTo(3 * Math.PI, 12);
    expect(Math.abs(coinStackVolume("cone", 1, 3, 400) - Math.PI)).toBeLessThan(1e-4);
  });
});

describe("polyhedra", () => {
  const expected: Record<string, [number, number, number]> = {
    tetrahedron: [4, 6, 4],
    cube: [8, 12, 6],
    octahedron: [6, 12, 8],
    dodecahedron: [20, 30, 12],
    icosahedron: [12, 30, 20],
    "triangular prism": [6, 9, 5],
    "square pyramid": [5, 8, 5],
    "pentagonal prism": [10, 15, 7],
    "hexagonal prism": [12, 18, 8],
  };
  for (const name of SOLID_NAMES) {
    it(`${name}: V, E, F and V − E + F = 2`, () => {
      const p = solid(name);
      expect([p.verts.length, p.edges.length, p.faces.length]).toEqual(expected[name]);
      expect(eulerChar(p)).toBe(2);
    });
    it(`${name}: Schlegel diagram is planar (no edges cross)`, () => {
      const p = solid(name);
      for (const fi of [0, p.faces.length - 1]) {
        const q = schlegel(p, fi);
        const cross = (a: V2, b: V2, c: V2, d: V2) => {
          const o = (p1: V2, p2: V2, p3: V2) => Math.sign((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0]));
          return o(a, b, c) * o(a, b, d) < 0 && o(c, d, a) * o(c, d, b) < 0;
        };
        for (const [a, b] of p.edges)
          for (const [c, d] of p.edges) {
            if (new Set([a, b, c, d]).size < 4) continue;
            expect(cross(q[a], q[b], q[c], q[d])).toBe(false);
          }
      }
    });
  }
});

describe("transformations", () => {
  const F: V2[] = [[0, 0], [1, 0], [1, 2], [0, 2]];
  it("rotate 90° about the origin", () => {
    const [x, y] = applyTransform({ type: "rotate", deg: 90 }, [2, 1]);
    expect(x).toBeCloseTo(-1, 12);
    expect(y).toBeCloseTo(2, 12);
  });
  it("two reflections in crossing lines = a rotation", () => {
    const twice = applyAll([{ type: "reflect", axis: "x" }, { type: "reflect", axis: "y=x" }], F);
    const rot = applyAll([{ type: "rotate", deg: 90 }], F);
    expect(mismatch(twice, rot)).toBeCloseTo(0, 12);
  });
  it("reflection flips orientation, dilation scales area by k²", () => {
    expect(Math.sign(signedArea(applyAll([{ type: "reflect", axis: "y" }], F)))).toBe(-Math.sign(signedArea(F)));
    expect(signedArea(applyAll([{ type: "dilate", k: 3, cx: 1, cy: 1 }], F))).toBeCloseTo(9 * signedArea(F), 12);
  });
});

describe("tessellations", () => {
  it("only triangles, squares and hexagons fit exactly around a point", () => {
    const exact = [3, 4, 5, 6, 7, 8, 10, 12].filter((n) => vertexFit(n).exact);
    expect(exact).toEqual([3, 4, 6]);
    expect(vertexFit(5).gap).toBeCloseTo(36, 12);
    expect(interiorAngle(8)).toBe(135);
  });
  it("regular polygons close up", () => {
    const pts = regularPolygon(7, 1, 0, 0, 0.3);
    const last = pts[6];
    const back: V2 = [last[0] + Math.cos(0.3 + (6 * 2 * Math.PI) / 7), last[1] + Math.sin(0.3 + (6 * 2 * Math.PI) / 7)];
    expect(back[0]).toBeCloseTo(0, 12);
    expect(back[1]).toBeCloseTo(0, 12);
  });
});

describe("coordinate geometry & conics", () => {
  it("midpoint", () => expect(midpoint([1, 2], [5, -4])).toEqual([3, -1]));

  it("conic type follows the tilt", () => {
    expect(conicType(30, 0)).toBe("circle");
    expect(conicType(30, 40)).toBe("ellipse");
    expect(conicType(30, 60)).toBe("parabola");
    expect(conicType(30, 75)).toBe("hyperbola");
    expect(conicEccentricity(30, 60)).toBeCloseTo(1, 12);
  });

  it("section points lie on both the cone and the plane", () => {
    const [alpha, beta, z0] = [30, 40, 1];
    const k = Math.tan(Math.PI / 6);
    const { curves3 } = coneSection(alpha, beta, z0, 4);
    expect(curves3.length).toBe(1);
    for (const [x, y, z] of curves3[0]) {
      expect(x * x + y * y).toBeCloseTo((z * k) ** 2, 9);
      expect(z).toBeCloseTo(z0 + y * Math.tan((beta * Math.PI) / 180), 9);
    }
    expect(coneSection(30, 75, 1, 4).curves3.length).toBe(2); // hyperbola: two branches
  });

  it("horizontal cut is a circle of radius z0·tan α", () => {
    const { curves2 } = coneSection(30, 0, 2, 4);
    const r = 2 * Math.tan(Math.PI / 6);
    for (const [u, v] of curves2[0]) expect(Math.hypot(u, v)).toBeCloseTo(r, 9);
  });

  it("in-plane ellipse matches e = sin β / cos α", () => {
    const [alpha, beta] = [30, 40];
    const { curves2 } = coneSection(alpha, beta, 1, 10, 4000);
    const vs = curves2[0].map((p) => p[1]);
    const us = curves2[0].map((p) => p[0]);
    const a = (Math.max(...vs) - Math.min(...vs)) / 2;
    const b = Math.max(...us);
    expect(Math.sqrt(1 - (b / a) ** 2)).toBeCloseTo(conicEccentricity(alpha, beta), 3);
  });
});
