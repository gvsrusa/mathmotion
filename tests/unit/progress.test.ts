import { expect, it } from "vitest";
import { streak } from "@/lib/progress";

it("counts consecutive days ending today or yesterday", () => {
  expect(streak(["2026-10-16", "2026-10-17", "2026-10-18"], "2026-10-18")).toBe(3);
  expect(streak(["2026-10-16", "2026-10-17"], "2026-10-18")).toBe(2);
  expect(streak(["2026-10-15", "2026-10-17", "2026-10-18"], "2026-10-18")).toBe(2);
  expect(streak(["2026-10-10"], "2026-10-18")).toBe(0);
});

import { taskDone } from "@/components/lesson/Task";

it("task completion rules", () => {
  expect(taskDone({ prompt: "", target: 3 }, 3)).toBe(true);
  expect(taskDone({ prompt: "", target: 3, tolerance: 0.1 }, 3.05)).toBe(true);
  expect(taskDone({ prompt: "", target: 3 }, 3.1)).toBe(false);
  expect(taskDone({ prompt: "", atLeast: 9 }, 8)).toBe(false);
  expect(taskDone({ prompt: "", atLeast: 9 }, 12)).toBe(true);
  expect(taskDone({ prompt: "", atMost: 0.01 }, 0.005)).toBe(true);
  expect(taskDone({ prompt: "", atMost: 0.01 }, NaN)).toBe(false);
});

import { parseAnswer } from "@/components/lesson/Exercise";

it("parses numeric answers including fractions", () => {
  expect(parseAnswer("3/4")).toBe(0.75);
  expect(parseAnswer("−1,5")).toBe(-1.5);
  expect(parseAnswer("-2 1/2")).toBe(-2.5);
  expect(parseAnswer("2.094")).toBe(2.094);
  expect(parseAnswer("")).toBeNaN();
  expect(parseAnswer("abc")).toBeNaN();
});

import { speakable } from "@/components/lesson/Exercise";
it("speakable strips TeX for accessible names", () => {
  expect(speakable("$-1$")).toBe("-1");
  expect(speakable("$2\\pi$")).toBe("2π");
  expect(speakable("$\\frac{1}{2}$ of it")).toBe("1 over 2 of it");
  expect(speakable("$\\tfrac13$")).toBe("1 over 3");
});
