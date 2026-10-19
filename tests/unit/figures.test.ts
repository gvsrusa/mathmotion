import { describe, expect, it } from "vitest";
import bank from "@/lib/exercises.gen.json";
import { toFn } from "@/lib/math/expr";
import type { Ex } from "@/lib/review";

const withFig = (bank as Ex[]).filter((e) => e.figure);

describe("exercise figures", () => {
  it.each(withFig.map((e) => [e.id, e.figure!] as const))("%s has alt text, a sane view and plots that parse", (_, f) => {
    expect(f.alt.length).toBeGreaterThan(8);
    for (const r of [f.x, f.y]) if (r) expect(r[1]).toBeGreaterThan(r[0]);
    for (const p of f.plot ?? []) {
      const fn = typeof p === "string" ? p : p.fn;
      expect(toFn(fn), fn).not.toBeNull();
    }
  });
});
