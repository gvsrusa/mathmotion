import { expect, it } from "vitest";
import { explain } from "@/lib/explain";

it("recognises famous formulas", () => {
  expect(explain("e^{i\\pi} = -1").lesson?.id).toBe("euler-formula");
  expect(explain("a^2+b^2=c^2").lesson?.id).toBe("pythagoras");
  expect(explain("\\int_0^1 x^2 dx").lesson?.id).toBe("integrals");
});
it("plots functions of x", () => {
  const e = explain("\\sin(x) + x^2");
  expect(e.plot).toBe("sin(x) + x^2");
  expect(e.lesson?.id).toBe("sine-cosine-waves");
  expect(explain("x^3 - 2x").plot).toBe("x^3 - 2x");
});
it("falls back to the nearest lesson by search", () => {
  expect(explain("eigenvector").lesson?.id).toBe("eigenvectors");
  expect(explain("").lesson).toBeUndefined();
});
