// Pure helpers for the L0 Foundations visuals (place value, division, primes, LCM/GCD, clocks, coins).
import { gcd } from "./numbers";

/** Digits of n ≥ 0 in base b, least significant first, padded to `places`. */
export function toDigits(n: number, base = 10, places = 1): number[] {
  const out: number[] = [];
  let v = Math.max(0, Math.floor(n));
  while (v > 0) {
    out.push(v % base);
    v = Math.floor(v / base);
  }
  while (out.length < places) out.push(0);
  return out;
}

/** Value of per-place counts (least significant first). Counts may exceed base−1 (un-regrouped). */
export const fromCounts = (counts: number[], base = 10) => counts.reduce((s, c, i) => s + c * base ** i, 0);

/** Written numeral in base b (digits above 9 use letters). */
export function toBaseString(n: number, base = 10) {
  return Math.max(0, Math.floor(n)).toString(base).toUpperCase();
}

/** Regroup once at place i: trade `base` pieces for one piece of the next place. */
export function regroupUp(counts: number[], i: number, base = 10): number[] {
  if (i + 1 >= counts.length || counts[i] < base) return counts;
  const c = [...counts];
  c[i] -= base;
  c[i + 1] += 1;
  return c;
}

/** Break one piece at place i into `base` pieces of the place below. */
export function breakDown(counts: number[], i: number, base = 10): number[] {
  if (i <= 0 || counts[i] < 1) return counts;
  const c = [...counts];
  c[i] -= 1;
  c[i - 1] += base;
  return c;
}

/** Fully regroup counts so every place is < base (top place may overflow). */
export function normalize(counts: number[], base = 10): number[] {
  const c = [...counts];
  for (let i = 0; i < c.length - 1; i++) {
    c[i + 1] += Math.floor(c[i] / base);
    c[i] %= base;
  }
  return c;
}

/** Euclidean division: n = d·q + r with 0 ≤ r < d. */
export function divmod(n: number, d: number) {
  const q = Math.floor(n / d);
  return { q, r: n - d * q };
}

/** All positive divisors of n, ascending. */
export function divisors(n: number): number[] {
  const small: number[] = [];
  const big: number[] = [];
  for (let k = 1; k * k <= n; k++) {
    if (n % k === 0) {
      small.push(k);
      if (k * k !== n) big.unshift(n / k);
    }
  }
  return [...small, ...big];
}

/** Factor pairs [a, b] with a ≤ b and a·b = n. */
export const factorPairs = (n: number): [number, number][] =>
  divisors(n)
    .filter((a) => a * a <= n)
    .map((a) => [a, n / a]);

export const isPrime = (n: number) => n >= 2 && divisors(n).length === 2;

/** Prime factorisation as ascending list with repeats, e.g. 12 → [2, 2, 3]. */
export function primeFactors(n: number): number[] {
  const out: number[] = [];
  let v = n;
  for (let p = 2; p * p <= v; p++)
    while (v % p === 0) {
      out.push(p);
      v /= p;
    }
  if (v > 1) out.push(v);
  return out;
}

/**
 * Sieve of Eratosthenes up to n. Returns the primes in order and, for every k in 2..n,
 * the prime that first crossed it out (0 if k is prime).
 */
export function sieve(n: number) {
  const by = new Array<number>(n + 1).fill(0);
  const primes: number[] = [];
  for (let p = 2; p <= n; p++) {
    if (by[p]) continue;
    primes.push(p);
    for (let m = p * p; m <= n; m += p) if (!by[m]) by[m] = p;
  }
  return { primes, by };
}

export const lcm = (a: number, b: number) => (a && b ? Math.abs(a * b) / gcd(a, b) : 0);

/** Multiples of a up to and including max. */
export const multiples = (a: number, max: number) => Array.from({ length: Math.floor(max / a) }, (_, i) => (i + 1) * a);

/** Common multiples of a and b up to max. */
export const commonMultiples = (a: number, b: number, max: number) => multiples(lcm(a, b), max);

/** Clock hand angles in degrees clockwise from 12, for minutes since 12:00. */
export function clockAngles(totalMinutes: number) {
  const m = ((totalMinutes % 720) + 720) % 720;
  return { hour: m / 2, minute: (m % 60) * 6, h: Math.floor(m / 60) || 12, min: m % 60 };
}

/** "3:05" from minutes since 12:00. */
export function clockText(totalMinutes: number) {
  const { h, min } = clockAngles(totalMinutes);
  return `${h}:${String(min).padStart(2, "0")}`;
}

/** Friendly time words: "quarter past 3", "half past 3", "quarter to 4", "3 o'clock". */
export function clockWords(totalMinutes: number) {
  const { h, min } = clockAngles(totalMinutes);
  const next = (h % 12) + 1;
  if (min === 0) return `${h} o'clock`;
  if (min === 15) return `quarter past ${h}`;
  if (min === 30) return `half past ${h}`;
  if (min === 45) return `quarter to ${next}`;
  if (min < 30) return `${min} minute${min === 1 ? "" : "s"} past ${h}`;
  return `${60 - min} minute${60 - min === 1 ? "" : "s"} to ${next}`;
}

/** US coins in cents, largest first. */
export const COINS = [25, 10, 5, 1] as const;

/** Fewest US coins for `cents` (greedy is optimal for 25/10/5/1). */
export function fewestCoins(cents: number, coins: readonly number[] = COINS): number[] {
  const out: number[] = [];
  let left = cents;
  for (const c of coins)
    while (left >= c) {
      out.push(c);
      left -= c;
    }
  return out;
}

/** "$1.05" from cents. */
export const money = (cents: number) => `$${Math.floor(cents / 100)}.${String(cents % 100).padStart(2, "0")}`;

/** Number of mirror lines of a regular n-gon (= n); rotational order (= n). */
export const regularSymmetry = (n: number) => ({ lines: n, order: n });

/** Interior-angle sum of an n-gon in degrees. */
export const angleSum = (n: number) => (n - 2) * 180;

/** Polygon names by number of sides. */
export const POLYGON_NAMES: Record<number, string> = {
  3: "triangle",
  4: "quadrilateral",
  5: "pentagon",
  6: "hexagon",
  7: "heptagon",
  8: "octagon",
  9: "nonagon",
  10: "decagon",
  11: "hendecagon",
  12: "dodecagon",
};

/** Reflect a grid cell [row, col] in an n×n grid. axis "v" = vertical mirror line, "h" = horizontal. */
export const reflectCell = ([r, c]: [number, number], n: number, axis: "v" | "h"): [number, number] =>
  axis === "v" ? [r, n - 1 - c] : [n - 1 - r, c];

/** Rotate a grid cell a quarter turn clockwise about the centre of an n×n grid. */
export const rotateCell = ([r, c]: [number, number], n: number): [number, number] => [c, n - 1 - r];

/** All images of a cell under the chosen symmetry (including itself), de-duplicated. */
export function symmetryOrbit(cell: [number, number], n: number, mode: "v" | "h" | "both" | "turn2" | "turn4" | "none") {
  const out: [number, number][] = [cell];
  if (mode === "v" || mode === "both") out.push(reflectCell(cell, n, "v"));
  if (mode === "h" || mode === "both") out.push(reflectCell(cell, n, "h"));
  if (mode === "both") out.push(reflectCell(reflectCell(cell, n, "v"), n, "h"));
  if (mode === "turn2") out.push(rotateCell(rotateCell(cell, n), n));
  if (mode === "turn4") {
    let p = cell;
    for (let k = 0; k < 3; k++) out.push((p = rotateCell(p, n)));
  }
  const seen = new Set<string>();
  return out.filter((p) => {
    const k = p.join(",");
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
}

/** Even/odd split: n = 2·pairs + leftover. */
export const pairUp = (n: number) => ({ pairs: Math.floor(n / 2), leftover: n % 2 });
