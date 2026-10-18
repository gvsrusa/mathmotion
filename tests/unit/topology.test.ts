import { describe, expect, it } from "vitest";
import {
  circleLoop, countTricolourings, findCrossings, figureEight, glueStep, GLUINGS, isOpenUnion, knotArcs, klein, mobius,
  mobiusNormal, mug, morphTorus, preimage, REAL_PRESETS, sampleCurve, shrinkLoop, torusKnot, unknotCircle, windingNumber,
  wrapSegments, torusLoop, eulerChar, writhe, lerpSurface, strandCrossings, reidemeister, tangledUnknot,
} from "@/lib/math/topology";

describe("winding number", () => {
  it("counts turns around a point, sign = direction", () => {
    expect(windingNumber(circleLoop([0, 0], 1), [0, 0])).toBe(1);
    expect(windingNumber(circleLoop([0, 0], 1, -1), [0, 0])).toBe(-1);
    expect(windingNumber(circleLoop([0, 0], 1, 2), [0.2, 0.1])).toBe(2);
    expect(windingNumber(circleLoop([3, 0], 1), [0, 0])).toBe(0);
  });
  it("a loop around the hole gets stuck when shrunk; one away from it shrinks to a point", () => {
    const hole = { c: [0, 0] as [number, number], r: 0.2 };
    const around = shrinkLoop(circleLoop([0, 0], 1), [1, 0], 1, hole);
    expect(around.stuck).toBe(true);
    const away = shrinkLoop(circleLoop([3, 0], 1), [3, 0], 1, hole);
    expect(away.stuck).toBe(false);
    away.pts.forEach((p) => expect(Math.hypot(p[0] - 3, p[1])).toBeLessThan(1e-9));
  });
  it("torus loops aᵐbⁿ wrap m times across and n times up", () => {
    const segs = wrapSegments(torusLoop(2, 1));
    expect(segs.length).toBeGreaterThanOrEqual(2);
    segs.flat().forEach((p) => p.forEach((x) => expect(x).toBeGreaterThanOrEqual(-1e-9)));
  });
});

describe("open sets and continuity", () => {
  it("preimage of an open interval under a continuous map is open", () => {
    const f = REAL_PRESETS.find((p) => p.id === "fold")!;
    const ivs = preimage(f.f, f.jumps, 1, 0.3, -4, 4);
    expect(ivs).toHaveLength(2); // two pieces, symmetric
    expect(isOpenUnion(ivs)).toBe(true);
    // 2 − x²/4 ∈ (0.7, 1.3) ⇔ x² ∈ (2.8, 5.2)
    expect(ivs[1].a).toBeCloseTo(Math.sqrt(2.8), 6);
    expect(ivs[1].b).toBeCloseTo(Math.sqrt(5.2), 6);
  });
  it("the tear has a half-open preimage [0, 0.6)", () => {
    const f = REAL_PRESETS.find((p) => p.id === "tear")!;
    const ivs = preimage(f.f, f.jumps, 1, 0.2, -4, 4);
    expect(ivs).toHaveLength(1);
    expect(ivs[0].a).toBeCloseTo(0, 9);
    expect(ivs[0].aClosed).toBe(true);
    expect(ivs[0].b).toBeCloseTo(0.6, 6);
    expect(isOpenUnion(ivs)).toBe(false);
  });
});

describe("surfaces", () => {
  it("Möbius strip: going once round brings you to the other side", () => {
    const n0 = mobiusNormal(0);
    const n1 = mobiusNormal(2 * Math.PI);
    n0.forEach((x, i) => expect(x).toBeCloseTo(-n1[i], 9));
    const M = mobius();
    const a = M(0, 0.5);
    const b = M(2 * Math.PI, -0.5);
    a.forEach((x, i) => expect(x).toBeCloseTo(b[i], 9)); // edge s=+½ at u=0 is s=−½ after one lap
  });
  it("Klein bottle closes up with a flip: (0, v) ~ (2π, π − v)", () => {
    for (const v of [0.4, 2, 5]) {
      const a = klein(0, v);
      const b = klein(2 * Math.PI, Math.PI - v);
      a.forEach((x, i) => expect(x).toBeCloseTo(b[i], 9));
    }
  });
  it("mug and torus are closed in u and v", () => {
    for (const S of [mug, morphTorus, lerpSurface(morphTorus, mug, 0.5)])
      for (const u of [0.3, 1.7, 4]) {
        const a = S(u, 0);
        const b = S(u, 2 * Math.PI);
        a.forEach((x, i) => expect(x).toBeCloseTo(b[i], 6));
        const c = S(1e-9, u);
        const d = S(2 * Math.PI - 1e-9, u);
        c.forEach((x, i) => expect(x).toBeCloseTo(d[i], 3));
      }
  });
  it("Euler characteristic", () => {
    expect(eulerChar(0)).toBe(2);
    expect(eulerChar(1)).toBe(0);
    expect(eulerChar(2)).toBe(-2);
  });
});

describe("gluing diagrams", () => {
  const g = (id: string) => GLUINGS.find((x) => x.id === id)!;
  it("torus wraps without flipping, Möbius / Klein flip once across the twisted edge", () => {
    expect(glueStep(g("torus"), [0.95, 0.3], [0.1, 0])).toMatchObject({ flipped: false });
    const m = glueStep(g("mobius"), [0.95, 0.3], [0.1, 0]);
    expect(m.flipped).toBe(true);
    expect(m.p[0]).toBeCloseTo(0.05, 9);
    expect(m.p[1]).toBeCloseTo(0.7, 9);
    expect(glueStep(g("mobius"), [0.5, 0.95], [0, 0.1]).blocked).toBe(true);
    expect(glueStep(g("klein"), [0.3, 0.95], [0, 0.1]).flipped).toBe(false);
    expect(glueStep(g("rp2"), [0.3, 0.95], [0, 0.1])).toMatchObject({ flipped: true });
  });
});

describe("knots", () => {
  const info = (c: Parameters<typeof sampleCurve>[0]) => {
    const pts = sampleCurve(c, 600);
    const cr = findCrossings(pts);
    const { arcs, at } = knotArcs(pts, cr);
    return { crossings: cr.length, arcs: arcs.length, colourings: countTricolourings(arcs.length, at), writhe: writhe(cr) };
  };
  it("trefoil: 3 crossings, 9 tricolourings (tricolourable)", () => {
    expect(info(torusKnot(2, 3))).toMatchObject({ crossings: 3, arcs: 3, colourings: 9 });
    expect(Math.abs(info(torusKnot(2, 3)).writhe)).toBe(3);
  });
  it("figure-eight: 4 crossings, only the 3 trivial colourings", () => {
    expect(info(figureEight)).toMatchObject({ crossings: 4, arcs: 4, colourings: 3, writhe: 0 });
  });
  it("cinquefoil 5 crossings, not tricolourable; unknot 0 crossings", () => {
    expect(info(torusKnot(2, 5))).toMatchObject({ crossings: 5, colourings: 3 });
    expect(info(unknotCircle)).toMatchObject({ crossings: 0, arcs: 1, colourings: 3 });
    expect(info(tangledUnknot)).toMatchObject({ crossings: 1, arcs: 1, colourings: 3 });
  });
});

describe("Reidemeister moves", () => {
  const count = (k: 1 | 2 | 3, s: number) => strandCrossings(reidemeister(k, s)).points.length;
  it("R1 adds one crossing, R2 adds two, R3 keeps three", () => {
    expect(count(1, 0)).toBe(0);
    expect(count(1, 1)).toBe(1);
    expect(count(2, 0)).toBe(0);
    expect(count(2, 1)).toBe(2);
    expect(count(3, 0)).toBe(3);
    expect(count(3, 1)).toBe(3);
  });
});
