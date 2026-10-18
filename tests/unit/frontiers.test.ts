import { describe, expect, it } from "vitest";
import {
  ap,
  closestSchool,
  compassPoint,
  concatLoops,
  countPoints,
  curvePoints,
  defEq,
  etaProductCoeffs,
  invLoop,
  K_PUZZLES,
  K_SOLUTIONS,
  kernelVerdict,
  kStep,
  num,
  padicDigits,
  padicDist,
  padicNorm,
  primesUpTo,
  reduceLoop,
  runScript,
  SCHOOLS,
  showT,
  splitDepth,
  startK,
  STATEMENTS,
  transportHelix,
  valuation,
  winding,
  Add,
  V,
  type KTactic,
} from "@/lib/math/frontiers";

const P = (id: string) => K_PUZZLES.find((p) => p.id === id)!;

describe("Langlands: 11a3 ↔ η(q)²η(q¹¹)²", () => {
  it("q-expansion starts q − 2q² − q³ + 2q⁴ + q⁵ + 2q⁶ − 2q⁷", () => {
    expect(etaProductCoeffs(7).slice(1)).toEqual([1, -2, -1, 2, 1, 2, -2]);
  });
  it("point counts by brute force", () => {
    expect(countPoints(2)).toBe(5);
    expect(countPoints(3)).toBe(5);
    expect(countPoints(5)).toBe(5);
    expect(countPoints(7)).toBe(10);
    // every affine point really satisfies the equation
    for (const [x, y] of curvePoints(13)) expect((((y * y + y - x * x * x + x * x) % 13) + 13) % 13).toBe(0);
  });
  it("a_p = p + 1 − #E(F_p) equals the modular-form coefficient for every p ≤ 50 (including p = 11)", () => {
    const c = etaProductCoeffs(50);
    for (const p of primesUpTo(50)) expect(ap(p)).toBe(c[p]);
  });
  it("Hasse bound |a_p| ≤ 2√p", () => {
    for (const p of primesUpTo(97)) expect(Math.abs(ap(p))).toBeLessThanOrEqual(2 * Math.sqrt(p));
  });
});

describe("p-adics", () => {
  it("valuation and norm", () => {
    expect(valuation(24, 2)).toBe(3);
    expect(valuation(24, 3)).toBe(1);
    expect(valuation(0, 5)).toBe(Infinity);
    expect(padicNorm(50, 5)).toBeCloseTo(1 / 25);
    expect(padicNorm(1, 5, 25)).toBe(25);
    expect(padicNorm(0, 3)).toBe(0);
    expect(padicDist(1, 1 + 3 ** 4, 3)).toBeCloseTo(1 / 81);
  });
  it("ultrametric inequality |x + y|_p ≤ max(|x|_p, |y|_p)", () => {
    for (const p of [2, 3, 5, 7])
      for (let x = -60; x <= 60; x++)
        for (let y = -60; y <= 60; y += 7) expect(padicNorm(x + y, p)).toBeLessThanOrEqual(Math.max(padicNorm(x, p), padicNorm(y, p)) + 1e-12);
  });
  it("every triangle is isosceles with the two longest sides equal", () => {
    const p = 3;
    for (const [a, b, c] of [[0, 9, 4], [1, 10, 28], [2, 5, 11]]) {
      const d = [padicDist(a, b, p), padicDist(b, c, p), padicDist(a, c, p)].sort((u, v) => u - v);
      expect(d[1]).toBeCloseTo(d[2]);
    }
  });
  it("digits and tree split depth", () => {
    expect(padicDigits(11, 3, 4)).toEqual([2, 0, 1, 0]);
    expect(padicDigits(-1, 2, 5)).toEqual([1, 1, 1, 1, 1]);
    expect(splitDepth(3, 3 + 8, 2, 6)).toBe(3);
    expect(splitDepth(5, 5, 2, 6)).toBe(6);
  });
});

describe("HoTT loops", () => {
  it("concatenation, inverses and winding", () => {
    const l = [1, 1, -1, 1];
    expect(winding(l)).toBe(2);
    expect(reduceLoop(l)).toEqual([1, 1]);
    expect(winding(concatLoops(l, invLoop(l)))).toBe(0);
    expect(reduceLoop(concatLoops(l, invLoop(l)))).toEqual([]);
    expect(transportHelix([1, 1, 1], 0)).toBe(3);
    expect(transportHelix(invLoop([1, 1]), 5)).toBe(3);
  });
});

describe("tiny Lean kernel", () => {
  it("definitional equality follows + by recursion on the right", () => {
    expect(defEq(Add(V("n"), num(0)), V("n"))).toBe(true);
    expect(defEq(Add(num(0), V("n")), V("n"))).toBe(false);
    expect(showT(Add(num(2), num(2)))).toBe("2 + 2");
  });
  it("accepts valid tactic sequences", () => {
    const ok: [string, KTactic[]][] = [
      ["two", ["decide"]],
      ["two", ["rfl"]],
      ["add_zero", ["rfl"]],
      ["add_zero", ["rw add_zero"]],
      ["zero_add", ["induction", "rfl", "rw add_succ", "rw ih"]],
      ["succ_add", ["induction", "rfl", "rw add_succ", "rw ih", "rw add_succ"]],
      ["succ_add", ["induction", "rfl", "rw add_succ", "rw ih", "rfl"]],
    ];
    for (const [id, s] of ok) expect(runScript(P(id), s)).toMatchObject({ failedAt: null, verdict: "accepted" });
  });
  it("the stored solutions are accepted", () => {
    for (const p of K_PUZZLES) expect(runScript(p, K_SOLUTIONS[p.id]).verdict).toBe("accepted");
  });
  it("rejects invalid ones", () => {
    expect(runScript(P("zero_add"), ["rfl"]).failedAt).toBe(0);
    expect(runScript(P("zero_add"), ["decide"]).failedAt).toBe(0);
    expect(runScript(P("zero_add"), ["induction", "rfl", "rw ih"]).failedAt).toBe(2); // pattern not found before unfolding
    expect(runScript(P("zero_add"), ["induction", "rfl", "rfl"]).failedAt).toBe(2);
    expect(runScript(P("add_zero"), ["rw ih"]).failedAt).toBe(0);
    // incomplete proof stays open; sorry closes goals but the kernel rejects
    expect(runScript(P("zero_add"), ["induction", "rfl"]).verdict).toBe("open");
    expect(runScript(P("zero_add"), ["induction", "rfl", "sorry"]).verdict).toBe("rejected");
  });
  it("step on a finished proof is refused", () => {
    const r = kStep(startK(P("add_zero")), "rfl");
    expect(r.ok).toBe(true);
    if (r.ok) {
      expect(kernelVerdict(r.state)).toBe("accepted");
      expect(kStep(r.state, "rfl").ok).toBe(false);
    }
  });
});

describe("philosophy compass", () => {
  it("every statement has a stance and reason for every school", () => {
    for (const s of STATEMENTS) for (const sc of SCHOOLS) {
      expect([-1, 0, 1]).toContain(s.stance[sc.id]);
      expect(s.why[sc.id].length).toBeGreaterThan(5);
    }
  });
  it("answering like a school puts you in that school", () => {
    for (const sc of SCHOOLS) {
      const ans = Object.fromEntries(STATEMENTS.map((s) => [s.id, s.stance[sc.id]]));
      expect(closestSchool(ans).school).toBe(sc.id);
      const [x, y] = compassPoint(ans);
      expect(Math.abs(x)).toBeLessThanOrEqual(1);
      expect(Math.abs(y)).toBeLessThanOrEqual(1);
    }
  });
});
