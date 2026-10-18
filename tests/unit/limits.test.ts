import { describe, expect, it } from "vitest";
import { classify, epsilonDeltaCheck, epsilonDeltaHolds, largestDelta, limitAt, oneSidedLimit, PEN_CASES, sampleSegments } from "@/lib/math/limits";

const hole = (x: number) => (x * x - 1) / (x - 1);
const jump = (x: number) => (x < 1 ? x + 1 : x - 1);

describe("one-sided limits", () => {
  it("finds the hole's height", () => {
    expect(limitAt(hole, 1)).toMatchObject({ exists: true, value: 2 });
    expect(limitAt((x) => Math.sin(x) / x, 0).value).toBeCloseTo(1, 6);
  });
  it("separates a jump", () => {
    const l = limitAt(jump, 1);
    expect(l.exists).toBe(false);
    expect(l.left).toBeCloseTo(2, 5);
    expect(l.right).toBeCloseTo(0, 5);
  });
  it("reports blow-up and wandering", () => {
    expect(oneSidedLimit((x) => 1 / x, 0, 1)).toBe(Infinity);
    expect(oneSidedLimit((x) => 1 / x, 0, -1)).toBe(-Infinity);
    expect(oneSidedLimit((x) => Math.sin(1 / x), 0, 1)).toBeNaN();
  });
});

describe("epsilon–delta", () => {
  const f = (x: number) => 2 * x + 1; // limit 3 at 1; best δ = ε/2
  it("checks a band", () => {
    expect(epsilonDeltaHolds(f, 1, 3, 0.1, 0.04)).toBe(true);
    expect(epsilonDeltaHolds(f, 1, 3, 0.1, 0.06)).toBe(false);
    expect(epsilonDeltaHolds(f, 1, 3.5, 0.1, 1e-6)).toBe(false); // wrong limit loses
  });
  it("ignores the point a itself", () => {
    expect(epsilonDeltaHolds(hole, 1, 2, 0.01, 0.004)).toBe(true);
  });
  it("finds the largest δ", () => {
    expect(largestDelta(f, 1, 3, 0.1)).toBeCloseTo(0.05, 3);
    expect(largestDelta((x) => x * x, 2, 4, 0.5)).toBeCloseTo(Math.sqrt(4.5) - 2, 3);
    expect(largestDelta(jump, 1, 2, 0.5)).toBe(0);
  });
  it("reports the worst point", () => {
    const r = epsilonDeltaCheck(jump, 1, 2, 0.5, 0.2);
    expect(r.ok).toBe(false);
    expect(r.worstX).toBeGreaterThan(1);
  });
});

describe("classification and sampling", () => {
  it("gallery cases are what they claim", () => {
    for (const c of PEN_CASES) expect(classify(c.f, c.a, c.fa)).toBe(c.kind);
    const rem = PEN_CASES[1];
    expect(classify(rem.f, 1, limitAt(rem.f, 1).value)).toBe("continuous");
  });
  it("breaks polylines at jumps and holes", () => {
    expect(sampleSegments(jump, -1, 3, 400, 0.5)).toHaveLength(2);
    expect(sampleSegments(hole, 0, 2, 200, 0.5)).toHaveLength(2); // x = 1 is sampled exactly
    expect(sampleSegments((x) => x, 0, 1, 10, 0.5)).toHaveLength(1);
  });
});
