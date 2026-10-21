import { describe, expect, it } from "vitest";
import { HOUSES, bfsFrom, cleanCount, dirtHash, parseHouse, rooms, utilityPlan, vacInit, vacRun, vacStep, type AgentKind } from "@/lib/ml/agents";

const KINDS: AgentKind[] = ["random", "reflex", "model", "goal", "utility"];

describe("vacuum world", () => {
  it("parses houses", () => {
    const { house, dirt } = parseHouse(HOUSES.home);
    expect([house.rows, house.cols, house.start]).toEqual([4, 4, 0]);
    expect(rooms(house)).toBe(14);
    expect(dirt.filter(Boolean).length).toBe(4);
    expect(cleanCount(house, dirt)).toBe(10);
  });
  it("two-room world: Russell & Norvig's reflex rule cleans both rooms", () => {
    const { house, dirt } = parseHouse(HOUSES.two);
    const s = vacRun(house, dirt, "reflex", { ticks: 10 });
    expect(s.dirt.some(Boolean)).toBe(false);
    expect(s.sucked).toBe(2);
  });
  it("dirt arrivals are the same for every agent (hash only of seed, tick, room)", () => {
    expect(dirtHash(3, 5, 2)).toBe(dirtHash(3, 5, 2));
    expect(dirtHash(3, 5, 2)).not.toBe(dirtHash(3, 6, 2));
    const vals = Array.from({ length: 4000 }, (_, i) => dirtHash(1, i, 3));
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    expect(mean).toBeGreaterThan(0.47);
    expect(mean).toBeLessThan(0.53);
  });
  it("lesson default (home, move cost 1, mess 0.02, seed 3): smarter programs score higher", () => {
    const { house, dirt } = parseHouse(HOUSES.home);
    const pts = KINDS.map((k) => vacRun(house, dirt, k, { moveCost: 1, mess: 0.02, seed: 3 }).points);
    expect(pts).toEqual([250, 422, 570, 592, 623]);
  });
  it("no mess: goal and utility agents clean all 4 rooms with 10 moves, scoring 802", () => {
    const { house, dirt } = parseHouse(HOUSES.home);
    for (const k of ["goal", "utility"] as const) {
      const s = vacRun(house, dirt, k, {});
      expect([s.points, s.moves, s.sucked]).toEqual([802, 10, 4]);
    }
  });
  it("a bad measure (points per dirt sucked) makes the score-maximiser dump and re-suck", () => {
    const { house, dirt } = parseHouse(HOUSES.home);
    const u = vacRun(house, dirt, "utility", { measure: "sucked" });
    expect(u.dumps).toBe(30);
    expect(u.points).toBe(30);
    expect(vacRun(house, dirt, "goal", { measure: "sucked" }).points).toBe(4);
  });
  it("utility plan stops when the battery cost outweighs the gain", () => {
    const { house } = parseHouse(["S.........d"]);
    expect(utilityPlan(house, 0, [10], 60, 1)).toEqual([10]);
    // 10 moves × 6 = 60 > (60 − 11) ticks of a clean room
    expect(utilityPlan(house, 0, [10], 60, 6)).toEqual([]);
  });
  it("score bookkeeping: one tick of 'clean' = clean rooms − move cost", () => {
    const { house, dirt } = parseHouse(HOUSES.home);
    const s0 = vacInit(house, dirt);
    const s1 = vacStep(house, s0, "goal", { moveCost: 1 });
    expect(s1.last).not.toBe("suck");
    expect(s1.points).toBe(10 - 1);
    expect(bfsFrom(house, 0).dist[15]).toBe(6);
  });
});
