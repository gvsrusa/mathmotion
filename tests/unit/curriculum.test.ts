import { describe, expect, it } from "vitest";
import { BUILT, byId, findCycle, isAiLevel, levels, nodes, pathTo, ringRadius, topics } from "@/lib/curriculum";

describe("curriculum graph", () => {
  it("has unique ids and every prerequisite exists", () => {
    expect(byId.size).toBe(nodes.length);
    for (const n of nodes) for (const p of n.prerequisites) expect(byId.has(p), `${n.id} → ${p}`).toBe(true);
  });
  it("has no cycles", () => {
    expect(findCycle(nodes)).toBeNull();
    expect(findCycle([{ id: "a", prerequisites: ["b"] }, { id: "b", prerequisites: ["a"] }])).toEqual(["a", "b", "a"]);
  });
  it("covers every level and all built lessons", () => {
    expect(new Set(nodes.map((n) => n.level)).size).toBe(levels.length);
    expect(levels.map((l) => l.id)).toEqual(Array.from({ length: 16 }, (_, i) => `L${i}`));
    for (const id of BUILT) expect(byId.get(id)?.built).toBe(true);
    expect(topics.length).toBeGreaterThan(70);
  });
  it("pathTo returns prerequisites before the target, skipping done", () => {
    const p = pathTo("euler-formula");
    expect(p.at(-1)).toBe("euler-formula");
    for (const id of p) for (const pre of byId.get(id)!.prerequisites) expect(p.indexOf(pre)).toBeLessThan(p.indexOf(id));
    expect(pathTo("euler-formula", new Set(["counting"]))).not.toContain("counting");
  });
});

import { search } from "@/lib/search";
import paths from "@/content/paths.json";

describe("search", () => {
  it("∇ finds gradient and divergence/curl", () => {
    const titles = search("∇").map((h) => h.title);
    expect(titles).toContain("The Gradient");
    expect(titles).toContain("Divergence & Curl");
  });
  it("fuzzy matches lesson names", () => {
    expect(search("pythagorus")[0].title).toBe("The Pythagorean Theorem");
    expect(search("euler").map((h) => h.title)).toContain("Euler's Formula: e^{iπ} = −1");
  });
  it("every curated path targets an existing node", () => {
    for (const p of paths) expect(byId.has(p.target), p.id).toBe(true);
  });
});

describe("AI levels", () => {
  it("AI levels L10–L15 hold the 142 planned lessons, each level with a kids lesson", () => {
    const ai = nodes.filter((n) => isAiLevel(n.level));
    expect(ai).toHaveLength(142);
    const per = Object.fromEntries(["L10", "L11", "L12", "L13", "L14", "L15"].map((l) => [l, ai.filter((n) => n.level === l).length]));
    expect(per).toEqual({ L10: 12, L11: 35, L12: 20, L13: 24, L14: 16, L15: 35 });
    for (const l of ["L10", "L11", "L12", "L13", "L14", "L15"]) expect(ai.some((n) => n.level === l && n.tags.includes("kids")), l).toBe(true);
    for (const n of ai) {
      expect(n.visual.length, n.id).toBeGreaterThan(3);
      if (!n.built) expect(n.phase).toBe(5);
    }
    // no topic straddles the math/AI boundary, and no topic has more than 10 lessons
    for (const t of topics.filter((t) => isAiLevel(t.level))) expect(nodes.filter((n) => n.topic === t.id).length).toBeLessThanOrEqual(10);
  });
  it("map rings grow outward and fit the galaxy", () => {
    for (let i = 1; i < levels.length; i++) expect(ringRadius(levels[i].id)).toBeGreaterThan(ringRadius(levels[i - 1].id) + 80);
    expect(ringRadius("L15")).toBeLessThan(2000);
  });
  it("every path extra exists; AI paths reach their targets", () => {
    for (const p of paths as { id: string; extra?: string[] }[]) for (const e of p.extra ?? []) expect(byId.has(e), `${p.id} → ${e}`).toBe(true);
    for (const t of ["transformer-block", "rlhf", "diffusion", "actor-critic-ppo"]) expect(paths.some((p) => p.target === t), t).toBe(true);
  });
});
