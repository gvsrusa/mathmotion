import { describe, expect, it } from "vitest";
import {
  Li,
  backSubstitution,
  decodeNum,
  diophantine,
  egcd,
  encodeText,
  euclidSquares,
  euclidSteps,
  gcd,
  isPrime,
  mod,
  modInverse,
  modPow,
  modPowSteps,
  multiplicativeOrder,
  powerOrbit,
  primePi,
  primePiTable,
  rsaKey,
  timesTable,
  totient,
  ulam,
} from "@/lib/math/numbertheory";

describe("clock arithmetic", () => {
  it("mod handles negatives", () => {
    expect(mod(-3, 12)).toBe(9);
    expect(mod(14, 12)).toBe(2);
    expect(mod(9 + 5, 12)).toBe(2);
  });
  it("times table chords", () => {
    expect(timesTable(10, 2)[7]).toEqual([7, 4]);
  });
});

describe("Euclid", () => {
  it("gcd & steps", () => {
    expect(gcd(1071, 462)).toBe(21);
    expect(euclidSteps(1071, 462).map((r) => r.q)).toEqual([2, 3, 7]);
  });
  it("squares: last side is the gcd; count = sum of quotients", () => {
    const sq = euclidSquares(21, 8);
    expect(sq[sq.length - 1].size).toBe(1);
    expect(sq).toHaveLength(2 + 1 + 1 + 1 + 2); // 21=2·8+5, 8=1·5+3, 5=1·3+2, 3=1·2+1, 2=2·1
    expect(sq.reduce((s, q) => s + q.size ** 2, 0)).toBe(21 * 8);
    const s2 = euclidSquares(12, 8);
    expect(s2[s2.length - 1].size).toBe(4);
  });
  it("extended Euclid", () => {
    const r = egcd(240, 46);
    expect(r.g).toBe(2);
    expect(240 * r.x + 46 * r.y).toBe(2);
    for (const row of r.rows) expect(240 * row.s + 46 * row.t).toBe(row.r);
    const bs = backSubstitution(240, 46);
    expect(bs[bs.length - 1].r).toBe(2);
  });
  it("Diophantine", () => {
    const d = diophantine(12, 33, 9)!;
    expect(12 * d.x0 + 33 * d.y0).toBe(9);
    expect(12 * (d.x0 + d.dx) + 33 * (d.y0 + d.dy)).toBe(9);
    expect(diophantine(6, 9, 4)).toBeNull();
  });
});

describe("primes", () => {
  it("π(x) values", () => {
    expect(primePi(10)).toBe(4);
    expect(primePi(100)).toBe(25);
    expect(primePi(1000)).toBe(168);
    expect(primePiTable(10000)[10000]).toBe(1229);
  });
  it("Li(x)", () => {
    expect(Li(1000)).toBeCloseTo(176.56, 1);
    expect(Li(1e6)).toBeCloseTo(78626.5, 0);
  });
  it("Ulam spiral positions", () => {
    expect(ulam(1)).toEqual([0, 0]);
    expect(ulam(2)).toEqual([1, 0]);
    expect(ulam(3)).toEqual([1, 1]);
    expect(ulam(5)).toEqual([-1, 1]);
    expect(ulam(7)).toEqual([-1, -1]);
    expect(ulam(9)).toEqual([1, -1]);
    expect(ulam(10)).toEqual([2, -1]);
    // all distinct
    const seen = new Set<string>();
    for (let k = 1; k <= 400; k++) seen.add(ulam(k).join(","));
    expect(seen.size).toBe(400);
  });
  it("isPrime & totient", () => {
    expect([2, 3, 5, 7, 11, 13].every(isPrime)).toBe(true);
    expect([0, 1, 4, 9, 91].some(isPrime)).toBe(false);
    expect(totient(36)).toBe(12);
    expect(totient(13)).toBe(12);
  });
});

describe("powers & RSA", () => {
  it("modPow & square-and-multiply", () => {
    expect(modPow(4, 13, 497)).toBe(445);
    const s = modPowSteps(4, 13, 497);
    expect(s.map((x) => x.bit)).toEqual([1, 0, 1, 1]);
    expect(s[s.length - 1].acc).toBe(445);
    expect(modPow(123456, 654321, 99999989)).toBe(Number(modPowBig(123456n, 654321n, 99999989n)));
  });
  it("Fermat's little theorem", () => {
    for (const p of [5, 7, 11, 13]) for (let a = 1; a < p; a++) expect(modPow(a, p - 1, p)).toBe(1);
    expect(modPow(2, 340, 341)).toBe(1); // 341 = 11·31 is a Fermat pseudoprime to base 2
    expect(modPow(3, 340, 341)).not.toBe(1);
  });
  it("orbit & order", () => {
    expect(powerOrbit(3, 7, 6)).toEqual([1, 3, 2, 6, 4, 5, 1]);
    expect(multiplicativeOrder(2, 7)).toBe(3);
    expect(multiplicativeOrder(2, 6)).toBe(0);
  });
  it("modular inverse", () => {
    expect(modInverse(3, 11)).toBe(4);
    expect(modInverse(4, 8)).toBeNull();
  });
  it("RSA classic p=3 q=11 e=3 and p=61 q=53 e=17", () => {
    const k = rsaKey(3, 11, 3);
    expect(k.ok).toBe(true);
    expect(k.n).toBe(33);
    expect(k.phi).toBe(20);
    expect(k.d).toBe(7);
    const k2 = rsaKey(61, 53, 17);
    expect(k2.d).toBe(2753);
    expect(modPow(65, 17, 3233)).toBe(2790);
    expect(modPow(2790, 2753, 3233)).toBe(65);
    for (let m = 0; m < 33; m++) expect(modPow(modPow(m, 3, 33), 7, 33)).toBe(m);
    expect(rsaKey(3, 11, 5).ok).toBe(false);
    expect(rsaKey(4, 11, 3).ok).toBe(false);
  });
  it("text encoding", () => {
    expect(encodeText("Hi a")).toEqual([8, 9, 0, 1]);
    expect(encodeText("HI").map(decodeNum).join("")).toBe("HI");
  });
});

function modPowBig(b: bigint, e: bigint, n: bigint): bigint {
  let r = 1n;
  b %= n;
  while (e > 0n) {
    if (e & 1n) r = (r * b) % n;
    b = (b * b) % n;
    e >>= 1n;
  }
  return r;
}

describe("square bands", () => {
  it("a square leftover stays in the final band", () => {
    const sq = euclidSquares(24, 18);
    const last = sq[sq.length - 1].step;
    expect(sq.filter((q) => q.step === last).map((q) => q.size)).toEqual([6, 6, 6]);
  });
});
