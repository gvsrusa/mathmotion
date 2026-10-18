import { describe, expect, it } from "vitest";
import {
  GAMES,
  bestColResponses,
  bestRowResponses,
  binaryEntropy,
  entropy,
  expectedPayoff,
  huffman,
  mixedNash,
  playIterated,
  pureNash,
  questionsNeeded,
  surprisal,
} from "@/lib/math/games";

describe("2×2 games", () => {
  it("prisoner's dilemma: defect is dominant, (D, D) is the only Nash equilibrium", () => {
    const g = GAMES.prisoners;
    expect(bestRowResponses(g, 0)).toEqual([1]);
    expect(bestRowResponses(g, 1)).toEqual([1]);
    expect(bestColResponses(g, 0)).toEqual([1]);
    expect(pureNash(g)).toEqual([[1, 1]]);
    expect(mixedNash(g)).toBeNull();
  });
  it("matching pennies: no pure equilibrium, mixed equilibrium is ½, ½ with value 0", () => {
    const g = GAMES.pennies;
    expect(pureNash(g)).toEqual([]);
    const m = mixedNash(g)!;
    expect(m.p).toBeCloseTo(0.5, 12);
    expect(m.q).toBeCloseTo(0.5, 12);
    const [a, b] = expectedPayoff(g, m.p, m.q);
    expect(a).toBeCloseTo(0, 12);
    expect(b).toBeCloseTo(0, 12);
  });
  it("chicken: two pure equilibria and a mixed one at swerve probability 9/10", () => {
    const g = GAMES.chicken;
    expect(pureNash(g)).toEqual([[0, 1], [1, 0]]);
    const m = mixedNash(g)!;
    expect(m.p).toBeCloseTo(0.9, 12);
    expect(m.q).toBeCloseTo(0.9, 12);
  });
  it("mixed equilibrium makes the opponent indifferent", () => {
    const g = GAMES.stag;
    const m = mixedNash(g)!;
    expect(m.q).toBeCloseTo(0.75, 12);
    // Row is indifferent between rows when Column mixes q
    const r0 = m.q * g.payoff[0][0][0] + (1 - m.q) * g.payoff[0][1][0];
    const r1 = m.q * g.payoff[1][0][0] + (1 - m.q) * g.payoff[1][1][0];
    expect(r0).toBeCloseTo(r1, 12);
    expect(pureNash(g)).toEqual([[0, 0], [1, 1]]);
  });
  it("iterated prisoner's dilemma: tit for tat vs always defect", () => {
    const r = playIterated(GAMES.prisoners, "titForTat", "always1", 10);
    expect(r.row).toEqual([0, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
    expect(r.scores[9]).toEqual([9, 14]);
    const c = playIterated(GAMES.prisoners, "titForTat", "grim", 10);
    expect(c.scores[9]).toEqual([30, 30]);
  });
  it("seeded random play is reproducible", () => {
    expect(playIterated(GAMES.pennies, "random", "random", 20, 7)).toEqual(playIterated(GAMES.pennies, "random", "random", 20, 7));
  });
});

describe("information", () => {
  it("entropy of fair coin = 1 bit, fair die = log₂ 6, certainty = 0", () => {
    expect(entropy([0.5, 0.5])).toBe(1);
    expect(entropy([1, 1, 1, 1, 1, 1])).toBeCloseTo(Math.log2(6), 12);
    expect(entropy([1, 0])).toBe(0);
    expect(entropy([0.5, 0.25, 0.25])).toBeCloseTo(1.5, 12);
  });
  it("binary entropy is symmetric with max 1 at p = ½", () => {
    expect(binaryEntropy(0.9)).toBeCloseTo(0.4689955936, 9);
    expect(binaryEntropy(0.1)).toBeCloseTo(binaryEntropy(0.9), 12);
    expect(binaryEntropy(0.5)).toBe(1);
  });
  it("surprise and twenty questions", () => {
    expect(surprisal(1 / 8)).toBe(3);
    expect(questionsNeeded(100)).toBe(7);
    expect(questionsNeeded(1024)).toBe(10);
    expect(questionsNeeded(1025)).toBe(11);
    expect(questionsNeeded(2 ** 20)).toBe(20);
    expect(questionsNeeded(1)).toBe(0);
  });
  it("Huffman: dyadic frequencies hit the entropy exactly; code is prefix-free", () => {
    const f = { A: 8, B: 4, C: 2, D: 2 };
    const h = huffman(f);
    expect(h.codes.A).toHaveLength(1);
    expect(h.codes.B).toHaveLength(2);
    expect(h.codes.C).toHaveLength(3);
    expect(h.avg).toBeCloseTo(entropy(Object.values(f)), 12);
    const cs = Object.values(h.codes);
    for (const a of cs) for (const b of cs) if (a !== b) expect(b.startsWith(a)).toBe(false);
  });
  it("Huffman average length is within 1 bit of the entropy", () => {
    const f = { e: 12, t: 9, a: 8, o: 7, n: 7, z: 1 };
    const h = huffman(f);
    const H = entropy(Object.values(f));
    expect(h.avg).toBeGreaterThanOrEqual(H - 1e-12);
    expect(h.avg).toBeLessThan(H + 1);
  });
});
