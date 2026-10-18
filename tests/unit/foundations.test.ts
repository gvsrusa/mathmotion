import { describe, expect, it } from "vitest";
import {
  angleSum,
  breakDown,
  clockAngles,
  clockText,
  clockWords,
  commonMultiples,
  divisors,
  divmod,
  factorPairs,
  fewestCoins,
  fromCounts,
  isPrime,
  lcm,
  money,
  multiples,
  normalize,
  pairUp,
  primeFactors,
  regroupUp,
  sieve,
  symmetryOrbit,
  toBaseString,
  toDigits,
} from "@/lib/math/foundations";

describe("place value", () => {
  it("splits into digits in any base", () => {
    expect(toDigits(234, 10, 3)).toEqual([4, 3, 2]);
    expect(toDigits(11, 2, 4)).toEqual([1, 1, 0, 1]);
    expect(toDigits(0, 10, 3)).toEqual([0, 0, 0]);
    expect(toBaseString(11, 2)).toBe("1011");
    expect(toBaseString(255, 16)).toBe("FF");
  });
  it("regrouping keeps the value", () => {
    const c = [13, 2, 0];
    expect(fromCounts(c)).toBe(33);
    expect(regroupUp(c, 0)).toEqual([3, 3, 0]);
    expect(fromCounts(regroupUp(c, 0))).toBe(33);
    expect(breakDown([3, 3, 0], 1)).toEqual([13, 2, 0]);
    expect(normalize([12, 11, 0])).toEqual([2, 2, 1]);
    expect(fromCounts([1, 0, 1, 1], 2)).toBe(13);
  });
});

describe("division & factors", () => {
  it("divmod", () => {
    expect(divmod(14, 3)).toEqual({ q: 4, r: 2 });
    expect(divmod(12, 4)).toEqual({ q: 3, r: 0 });
  });
  it("divisors, pairs, primes", () => {
    expect(divisors(12)).toEqual([1, 2, 3, 4, 6, 12]);
    expect(divisors(36)).toEqual([1, 2, 3, 4, 6, 9, 12, 18, 36]);
    expect(factorPairs(12)).toEqual([
      [1, 12],
      [2, 6],
      [3, 4],
    ]);
    expect(isPrime(1)).toBe(false);
    expect(isPrime(2)).toBe(true);
    expect(isPrime(91)).toBe(false);
    expect(isPrime(97)).toBe(true);
    expect(primeFactors(360)).toEqual([2, 2, 2, 3, 3, 5]);
  });
  it("sieve finds 25 primes below 100", () => {
    const { primes, by } = sieve(100);
    expect(primes.length).toBe(25);
    expect(primes.slice(0, 6)).toEqual([2, 3, 5, 7, 11, 13]);
    expect(by[91]).toBe(7);
    expect(by[49]).toBe(7);
    expect(by[12]).toBe(2);
    expect(by[97]).toBe(0);
  });
  it("lcm and common multiples", () => {
    expect(lcm(4, 6)).toBe(12);
    expect(lcm(3, 5)).toBe(15);
    expect(multiples(4, 20)).toEqual([4, 8, 12, 16, 20]);
    expect(commonMultiples(4, 6, 40)).toEqual([12, 24, 36]);
  });
  it("even and odd", () => {
    expect(pairUp(7)).toEqual({ pairs: 3, leftover: 1 });
    expect(pairUp(10)).toEqual({ pairs: 5, leftover: 0 });
  });
});

describe("measurement", () => {
  it("clock hands", () => {
    expect(clockAngles(3 * 60)).toMatchObject({ hour: 90, minute: 0, h: 3, min: 0 });
    expect(clockAngles(3 * 60 + 30).hour).toBe(105);
    expect(clockAngles(0).h).toBe(12);
    expect(clockText(9 * 60 + 5)).toBe("9:05");
    expect(clockWords(3 * 60 + 45)).toBe("quarter to 4");
    expect(clockWords(12 * 60 - 15)).toBe("quarter to 12");
    expect(clockWords(11 * 60 + 45)).toBe("quarter to 12");
    expect(clockWords(30)).toBe("half past 12");
  });
  it("coins", () => {
    expect(fewestCoins(41)).toEqual([25, 10, 5, 1]);
    expect(fewestCoins(30)).toEqual([25, 5]);
    expect(money(105)).toBe("$1.05");
  });
  it("shapes and symmetry", () => {
    expect(angleSum(3)).toBe(180);
    expect(angleSum(6)).toBe(720);
    expect(symmetryOrbit([0, 0], 4, "v")).toEqual([
      [0, 0],
      [0, 3],
    ]);
    expect(symmetryOrbit([0, 1], 4, "turn4")).toEqual([
      [0, 1],
      [1, 3],
      [3, 2],
      [2, 0],
    ]);
    expect(symmetryOrbit([1, 1], 3, "both")).toEqual([[1, 1]]);
  });
});
