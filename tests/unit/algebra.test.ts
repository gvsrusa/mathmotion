import { describe, expect, it } from "vitest";
import {
  angleAt, angleType, arithSum, arithTerm, ccwAngle, congruentSSS, discriminant, doublingTime, expandBinomials,
  factorPairs, failsHorizontalLineTest, fromVertex, geomSum, geomTerm, logBase, mirrorPoint, overtake, partialSums,
  powerSteps, quadRoots, runChain, sampleShadow, tailShadow, scaleAbout, similarityRatio, terms, tileCounts, transversalAngles,
  triAngles, triArea, triSides, vertexOf,
} from "@/lib/math/algebra";

describe("polynomials", () => {
  it("tiles of (x+2)(x+3) are x² + 5x + 6", () => {
    expect(tileCounts(2, 3)).toEqual({ x2: 1, x: 5, unit: 6 });
    expect(expandBinomials(2, 3)).toEqual([1, 5, 6]);
  });
  it("factor pairs", () => {
    expect(factorPairs(5, 6)).toEqual([[2, 3]]);
    expect(factorPairs(7, 12)).toEqual([[3, 4]]);
    expect(factorPairs(-1, -6)).toEqual([[-3, 2]]);
    expect(factorPairs(1, 1)).toEqual([]);
  });
});

describe("quadratics", () => {
  it("roots, discriminant and vertex agree", () => {
    expect(quadRoots(1, -5, 6)).toEqual([2, 3]);
    expect(quadRoots(1, 2, 1)).toEqual([-1]);
    expect(quadRoots(1, 0, 1)).toEqual([]);
    expect(quadRoots(1, 0, -4)).toEqual([-2, 2]);
    expect(quadRoots(2, 3, 0)).toEqual([-1.5, 0]);
    expect(discriminant(1, -5, 6)).toBe(1);
    expect(vertexOf(1, 6, 5)).toEqual([-3, -4]);
    const [b, c] = fromVertex(2, 1, -3);
    expect(vertexOf(2, b, c)).toEqual([1, -3]);
  });
  it("vertex form equals standard form everywhere", () => {
    const [a, h, k] = [-0.5, 2, 3];
    const [b, c] = fromVertex(a, h, k);
    for (const x of [-3, 0, 1.7, 5]) expect(a * x * x + b * x + c).toBeCloseTo(a * (x - h) ** 2 + k, 12);
  });
});

describe("functions", () => {
  it("shadows of sqrt on [−4, 9]", () => {
    const s = sampleShadow(Math.sqrt, -4, 9, 1300);
    expect(s.min).toBeCloseTo(0, 6);
    expect(s.max).toBeCloseTo(3, 6);
    expect(s.pieces).toHaveLength(1);
    expect(s.pieces[0][0]).toBeCloseTo(0, 6);
  });
  it("1/x splits the domain in two", () => {
    expect(sampleShadow((x) => 1 / x, -2, 2, 400).pieces).toHaveLength(2);
  });
  it("machines chain in order", () => {
    expect(runChain([(x) => x + 1, (x) => 2 * x], 3)).toEqual([3, 4, 8]);
    expect(runChain([(x) => 2 * x, (x) => x + 1], 3)).toEqual([3, 6, 7]);
  });
  it("mirror in y = x", () => {
    expect(mirrorPoint([1, 4])).toEqual([4, 1]);
    expect(mirrorPoint([1, 4], 0.5)).toEqual([2.5, 2.5]);
  });
  it("horizontal line test", () => {
    expect(failsHorizontalLineTest((x) => x * x, -2, 2)).toBe(true);
    expect(failsHorizontalLineTest((x) => x ** 3, -2, 2)).toBe(false);
    expect(failsHorizontalLineTest(Math.exp, -2, 2)).toBe(false);
  });
});

describe("exponentials & logs", () => {
  it("doubling and halving times", () => {
    expect(doublingTime(2)).toBeCloseTo(1, 12);
    expect(doublingTime(0.5)).toBeCloseTo(1, 12);
    expect(doublingTime(1.07)).toBeCloseTo(10.24, 2);
  });
  it("doubling overtakes +10 per step", () => {
    // 2^t > 10t first at t = 6 (64 > 60); at t = 5: 32 < 50
    expect(overtake(1, 2, 0, 10)).toBe(6);
  });
  it("logs count multiplications", () => {
    expect(logBase(2, 8)).toBeCloseTo(3, 12);
    expect(logBase(10, 1000)).toBeCloseTo(3, 12);
    expect(logBase(3, 81)).toBeCloseTo(4, 12);
    expect(powerSteps(2, 20)).toEqual([1, 2, 4, 8, 16]);
    expect(powerSteps(10, 1000)).toEqual([1, 10, 100, 1000]);
  });
});

describe("sequences", () => {
  it("terms and sums", () => {
    expect(arithTerm(3, 4, 10)).toBe(39);
    expect(arithSum(1, 1, 100)).toBe(5050);
    expect(geomTerm(2, 3, 4)).toBe(54);
    expect(geomSum(1, 2, 10)).toBe(1023);
    expect(geomSum(1, 0.5, 30)).toBeCloseTo(2, 6);
    expect(geomSum(5, 1, 4)).toBe(20);
    const t = terms("arith", 2, 3, 5);
    expect(t).toEqual([2, 5, 8, 11, 14]);
    expect(partialSums(t)).toEqual([2, 7, 15, 26, 40]);
    expect(partialSums(t).at(-1)).toBe(arithSum(2, 3, 5));
  });
});

describe("angles & triangles", () => {
  it("angles", () => {
    expect(angleAt([0, 0], [1, 0], [0, 1])).toBeCloseTo(90, 9);
    expect(ccwAngle(350, 20)).toBe(30);
    expect(angleType(45)).toBe("acute");
    expect(angleType(90)).toBe("right");
    expect(angleType(120)).toBe("obtuse");
    expect(angleType(180)).toBe("straight");
    expect(angleType(250)).toBe("reflex");
    const t = transversalAngles(65);
    expect(t[0] + t[1]).toBe(180);
    expect(t[0]).toBe(t[4]); // corresponding
    expect(t[2]).toBe(t[4]); // alternate
  });
  it("triangle angle sum is 180°", () => {
    for (const tri of [[[0, 0], [4, 0], [1, 3]], [[-2, -1], [3, 2], [0, 4]]] as [number, number][][]) {
      const [a, b, c] = triAngles(tri[0], tri[1], tri[2]);
      expect(a + b + c).toBeCloseTo(180, 9);
    }
  });
  it("3-4-5 triangle", () => {
    const [A, B, C]: [number, number][] = [[0, 0], [4, 0], [0, 3]];
    expect(triSides(A, B, C).map((s) => +s.toFixed(9))).toEqual([5, 3, 4]);
    expect(triArea(A, B, C)).toBe(6);
  });
  it("congruence and similarity", () => {
    expect(congruentSSS([3, 4, 5], [5, 3, 4])).toBe(true);
    expect(congruentSSS([3, 4, 5], [3, 4, 6])).toBe(false);
    expect(similarityRatio([3, 4, 5], [10, 6, 8])).toBeCloseTo(2, 12);
    expect(similarityRatio([3, 4, 5], [3, 4, 6])).toBeNaN();
    expect(scaleAbout([2, 1], [0, 0], 3)).toEqual([6, 3]);
  });
});

describe("shadow edges", () => {
  it("finds exact domain ends and range holes", () => {
    const s = sampleShadow(Math.sqrt, -3, 5, 500);
    expect(s.pieces[0][0]).toBeCloseTo(0, 9);
    expect(s.min).toBeCloseTo(0, 4);
    const r = sampleShadow((x) => 1 / x, -6, 6.1, 500); // 0 is not a sample point
    expect(r.pieces).toHaveLength(2);
    expect(r.range).toHaveLength(2);
    expect(r.range[0][1]).toBeCloseTo(-1 / 6, 9);
    expect(r.range[1][0]).toBeCloseTo(1 / 6.1, 9);
    expect(sampleShadow((x) => x * x - 2, -6, 6).range).toEqual([[-2, 34]]);
  });
});

describe("shadow tails", () => {
  it("1/x approaches 0 on both tails without reaching it", () => {
    const r = tailShadow((x) => 1 / x, 6, 1)!;
    expect(r.lo).toBe(0);
    expect(r.loOpen).toBe(true);
    expect(r.hi).toBeCloseTo(1 / 6, 9);
    expect(r.hiOpen).toBe(false);
    const l = tailShadow((x) => 1 / x, -6, -1)!;
    expect(l.hi).toBe(0);
    expect(l.hiOpen).toBe(true);
    expect(l.lo).toBeCloseTo(-1 / 6, 9);
  });
  it("x² − 2 just keeps growing (no asymptote)", () => {
    const r = tailShadow((x) => x * x - 2, 6, 1)!;
    expect(r.lo).toBe(34);
    expect(r.loOpen || r.hiOpen).toBe(false);
  });
  it("no outputs → null", () => {
    expect(tailShadow(Math.sqrt, -1, -1)).toBeNull();
  });
});
