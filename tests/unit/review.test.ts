import { describe, expect, it } from "vitest";
import { daily, dueQueue, grade, type Ex } from "@/lib/review";
import { badges, levelStats, readyNext } from "@/lib/stats";
import bank from "@/lib/exercises.gen.json";
import { nodes } from "@/lib/curriculum";

const ex = (lesson: string, n: number): Ex => ({ id: `${lesson}#${n}`, lesson, prompt: "?", kind: "number", answer: 1 });

describe("review scheduler", () => {
  it("moves up a box when right, back to box 1 when wrong", () => {
    expect(grade(undefined, true, "2026-01-01")).toEqual({ box: 1, due: "2026-01-02" });
    expect(grade({ box: 3, due: "" }, true, "2026-01-01")).toEqual({ box: 4, due: "2026-01-09" });
    expect(grade({ box: 5, due: "" }, true, "2026-01-31")).toEqual({ box: 5, due: "2026-02-16" });
    expect(grade({ box: 4, due: "" }, false, "2026-01-01")).toEqual({ box: 1, due: "2026-01-02" });
  });
  it("interleaves lessons, skips not-due and not-completed", () => {
    const b = [ex("a", 0), ex("a", 1), ex("a", 2), ex("b", 0), ex("c", 0)];
    const q = dueQueue(b, ["a", "b"], { "b#0": { box: 2, due: "2026-05-01" } }, "2026-01-01");
    expect(q.map((e) => e.id)).toEqual(["a#0", "a#1", "a#2"]);
    const q2 = dueQueue(b, ["a", "b"], { "a#1": { box: 1, due: "2026-01-01" } }, "2026-01-01");
    expect(q2.map((e) => e.id)).toEqual(["a#1", "b#0", "a#0", "a#2"]);
  });
  it("daily pick is stable per day", () => {
    const b = [ex("a", 0), ex("b", 0), ex("c", 0)];
    expect(daily(b, "2026-10-18")).toBe(daily(b, "2026-10-18"));
  });
});

describe("exercise bank", () => {
  it("extracts every lesson's exercises with valid answers", () => {
    const all = bank as Ex[];
    expect(all.length).toBeGreaterThan(600);
    expect(new Set(all.map((e) => e.id)).size).toBe(all.length);
    for (const e of all) {
      expect(typeof e.prompt).toBe("string");
      expect(Number.isFinite(e.answer)).toBe(true);
      if (e.kind === "choice") expect(e.answer).toBeLessThan(e.choices.length);
    }
  });
});

describe("stats", () => {
  it("ready-next starts at the roots and follows prerequisites", () => {
    const first = readyNext(new Set());
    expect(first.length).toBeGreaterThan(0);
    for (const n of first) expect(n.prerequisites).toEqual([]);
    const after = readyNext(new Set(["counting"]), nodes, 50).map((n) => n.id);
    expect(after).toContain("place-value");
    expect(after).not.toContain("counting");
  });
  it("level stats and badges", () => {
    const s = levelStats(new Set(["counting"]));
    expect(s[0]).toMatchObject({ id: "L0", done: 1 });
    expect(s.reduce((a, l) => a + l.total, 0)).toBe(nodes.filter((n) => n.built).length);
    const b = badges({ completed: ["counting"], xp: 60, days: [], review: {}, reviewed: 0 });
    expect(b.find((x) => x.id === "first")?.earned).toBe(true);
    expect(b.find((x) => x.id === "ten")?.earned).toBe(false);
  });
});
