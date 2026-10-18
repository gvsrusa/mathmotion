import { describe, expect, it } from "vitest";
import { BUILT, byId, findCycle, nodes, pathTo, topics } from "@/lib/curriculum";

describe("curriculum graph", () => {
  it("has unique ids and every prerequisite exists", () => {
    expect(byId.size).toBe(nodes.length);
    for (const n of nodes) for (const p of n.prerequisites) expect(byId.has(p), `${n.id} → ${p}`).toBe(true);
  });
  it("has no cycles", () => {
    expect(findCycle(nodes)).toBeNull();
    expect(findCycle([{ id: "a", prerequisites: ["b"] }, { id: "b", prerequisites: ["a"] }])).toEqual(["a", "b", "a"]);
  });
  it("covers every level and all 12 built lessons", () => {
    expect(new Set(nodes.map((n) => n.level)).size).toBe(10);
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
