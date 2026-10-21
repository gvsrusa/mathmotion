import { describe, expect, it } from "vitest";
import { DIGITS, decode, decodedDistance, resample, toPath, type DecoderSpec } from "@/lib/ml/latent";

const SPECS: DecoderSpec[] = [{ kind: "shape" }, { kind: "digit" }, { kind: "face" }, { kind: "wave" }];

describe("latent decoders", () => {
  it("resample keeps endpoints and spacing", () => {
    const r = resample([[0, 0], [1, 0], [1, 1]], 5);
    expect(r[0]).toEqual([0, 0]);
    expect(r[4][0]).toBeCloseTo(1, 9);
    expect(r[4][1]).toBeCloseTo(1, 9);
    expect(r[2][0]).toBeCloseTo(1, 9);
    expect(r[2][1]).toBeCloseTo(0, 9);
  });
  it("every decoder gives finite points inside the 0–100 box", () => {
    for (const s of SPECS)
      for (const [a, b] of [[-2, -2], [0, 0], [2, 2], [1.3, -0.7], [-5, 5]]) {
        const d = decode(s, a, b);
        for (const p of d.paths) for (const [x, y] of p) {
          expect(Number.isFinite(x) && Number.isFinite(y), s.kind).toBe(true);
          expect(x).toBeGreaterThanOrEqual(-1);
          expect(x).toBeLessThanOrEqual(101);
          expect(y).toBeGreaterThanOrEqual(-1);
          expect(y).toBeLessThanOrEqual(101);
        }
        expect(toPath(d.paths[0])).toMatch(/^M/);
      }
  });
  it("is smooth: a small step in z moves the picture a little", () => {
    for (const s of SPECS) {
      const d = decodedDistance(decode(s, 0.3, -0.4), decode(s, 0.32, -0.4));
      expect(d, s.kind).toBeLessThan(1.5);
      expect(decodedDistance(decode(s, -2, -2), decode(s, 2, 2)), s.kind).toBeGreaterThan(3);
    }
  });
  it("digit corners reproduce the templates", () => {
    const d = decode({ kind: "digit", corners: [3, 4, 5, 8] }, -2, -2);
    const t = resample(DIGITS[3], 48);
    expect(d.paths[0][10][0]).toBeCloseTo(8 + 84 * t[10][0], 6);
    expect(d.paths[0][10][1]).toBeCloseTo(6 + 88 * t[10][1], 6);
  });
  it("face mood flips the mouth", () => {
    const smile = decode({ kind: "face" }, 2, 0).paths[1];
    const frown = decode({ kind: "face" }, -2, 0).paths[1];
    expect(smile[8][1]).toBeGreaterThan(smile[0][1]); // middle lower than corners → smile (y down)
    expect(frown[8][1]).toBeLessThan(frown[0][1]);
  });
});
