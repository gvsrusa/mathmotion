import { expect, it } from "vitest";
import { trianglePoints } from "@/components/visuals/PythagorasProof";

it("triangle pose places legs a and b at a right angle", () => {
  const [r, A, B] = trianglePoints({ r: [1, 2], phi: Math.PI / 2 }, 3, 4);
  expect(Math.hypot(A[0] - r[0], A[1] - r[1])).toBeCloseTo(3, 12);
  expect(Math.hypot(B[0] - r[0], B[1] - r[1])).toBeCloseTo(4, 12);
  expect((A[0] - r[0]) * (B[0] - r[0]) + (A[1] - r[1]) * (B[1] - r[1])).toBeCloseTo(0, 12);
  expect(Math.hypot(A[0] - B[0], A[1] - B[1])).toBeCloseTo(5, 12);
});
