// Pure number-theory core: clock arithmetic, Euclid (with square cutting and back-substitution),
// prime counting and the Ulam spiral, modular powers and toy RSA.
// All arithmetic stays below 2^53: moduli up to ~9·10^7 are exact.

/** Remainder in 0 … n−1 (also for negative a). */
export const mod = (a: number, n: number) => ((a % n) + n) % n;

/** (a·b) mod n without overflow for n < 2^26.5; falls back to BigInt above that. */
export function mulMod(a: number, b: number, n: number): number {
  const p = a * b;
  if (Number.isSafeInteger(p)) return mod(p, n);
  return Number((BigInt(a) * BigInt(b)) % BigInt(n));
}

export function gcd(a: number, b: number): number {
  a = Math.abs(a);
  b = Math.abs(b);
  while (b) [a, b] = [b, a % b];
  return a;
}

export type EuclidRow = { a: number; b: number; q: number; r: number };

/** Euclid's division steps: a = q·b + r until r = 0. */
export function euclidSteps(a: number, b: number): EuclidRow[] {
  const rows: EuclidRow[] = [];
  a = Math.abs(a);
  b = Math.abs(b);
  while (b) {
    const q = Math.floor(a / b);
    const r = a - q * b;
    rows.push({ a, b, q, r });
    [a, b] = [b, r];
  }
  return rows;
}

/** Extended Euclid: g = gcd(a, b) = a·x + b·y. `rows` is the table r_i = a·s_i + b·t_i (with q_i). */
export function egcd(a: number, b: number) {
  let [r0, r1] = [a, b];
  let [s0, s1] = [1, 0];
  let [t0, t1] = [0, 1];
  const rows: { r: number; s: number; t: number; q: number | null }[] = [
    { r: r0, s: s0, t: t0, q: null },
    { r: r1, s: s1, t: t1, q: null },
  ];
  while (r1 !== 0) {
    const q = Math.floor(r0 / r1);
    [r0, r1] = [r1, r0 - q * r1];
    [s0, s1] = [s1, s0 - q * s1];
    [t0, t1] = [t1, t0 - q * t1];
    rows[rows.length - 1].q = q;
    rows.push({ r: r1, s: s1, t: t1, q: null });
  }
  return { g: r0, x: s0, y: t0, rows };
}

/**
 * Back-substitution: the remainders written as combinations of a and b, newest first.
 * Each line says r = a·s + b·t, ending with g = a·x + b·y.
 */
export function backSubstitution(a: number, b: number) {
  const { rows } = egcd(a, b);
  return rows.slice(2, -1).map((row) => ({ r: row.r, s: row.s, t: row.t }));
}

/** All integer solutions of a·x + b·y = c, or null when gcd(a,b) ∤ c. Returns a base solution and the step. */
export function diophantine(a: number, b: number, c: number) {
  const { g, x, y } = egcd(a, b);
  if (g === 0 || c % g !== 0) return null;
  const k = c / g;
  return { x0: x * k, y0: y * k, dx: b / g, dy: -a / g, g };
}

export type Square = { x: number; y: number; size: number; step: number };

/** Cut the largest possible squares off an a × b rectangle until nothing is left. The last square's side is gcd(a, b). */
export function euclidSquares(a: number, b: number): Square[] {
  const out: Square[] = [];
  let [x, y, w, h] = [0, 0, Math.abs(a), Math.abs(b)];
  let step = 0;
  let lastWide: boolean | null = null;
  while (w > 0 && h > 0 && out.length < 500) {
    const wide: boolean = w === h ? (lastWide ?? true) : w > h; // a square leftover finishes the current band
    if (wide !== lastWide) step++;
    lastWide = wide;
    if (wide) {
      out.push({ x, y, size: h, step });
      x += h;
      w -= h;
    } else {
      out.push({ x, y, size: w, step });
      y += w;
      h -= w;
    }
  }
  return out;
}

export function modPow(b: number, e: number, n: number): number {
  if (n === 1) return 0;
  let r = 1;
  b = mod(b, n);
  while (e > 0) {
    if (e & 1) r = mulMod(r, b, n);
    b = mulMod(b, b, n);
    e = Math.floor(e / 2);
  }
  return r;
}

/** Square-and-multiply: for each binary digit of e (lowest first) the square b^(2^k) and the running product. */
export function modPowSteps(b: number, e: number, n: number) {
  const steps: { k: number; bit: number; square: number; acc: number }[] = [];
  let sq = mod(b, n);
  let acc = 1 % n;
  let k = 0;
  while (e > 0) {
    const bit = e & 1;
    if (bit) acc = mulMod(acc, sq, n);
    steps.push({ k, bit, square: sq, acc });
    sq = mulMod(sq, sq, n);
    e = Math.floor(e / 2);
    k++;
  }
  return steps;
}

/** b^0, b^1, … b^len mod n — the "exponent wheel" orbit. */
export const powerOrbit = (b: number, n: number, len = n) => Array.from({ length: len + 1 }, (_, k) => modPow(b, k, n));

/** Smallest k ≥ 1 with b^k ≡ 1 (mod n), or 0 if b shares a factor with n. */
export function multiplicativeOrder(b: number, n: number): number {
  if (gcd(b, n) !== 1) return 0;
  let x = mod(b, n);
  for (let k = 1; k <= n; k++) {
    if (x === 1 % n) return k;
    x = mulMod(x, b, n);
  }
  return 0;
}

export function modInverse(a: number, n: number): number | null {
  const { g, x } = egcd(mod(a, n), n);
  return g === 1 ? mod(x, n) : null;
}

export function isPrime(n: number): boolean {
  if (!Number.isInteger(n) || n < 2) return false;
  if (n % 2 === 0) return n === 2;
  for (let d = 3; d * d <= n; d += 2) if (n % d === 0) return false;
  return true;
}

export function totient(n: number): number {
  let r = n;
  let m = n;
  for (let p = 2; p * p <= m; p++) {
    if (m % p) continue;
    while (m % p === 0) m /= p;
    r -= r / p;
  }
  if (m > 1) r -= r / m;
  return r;
}

/** Sieve of Eratosthenes: flags[k] = 1 when k is prime (0 ≤ k ≤ n). */
export function primeFlags(n: number): Uint8Array {
  const f = new Uint8Array(n + 1).fill(1);
  f[0] = 0;
  if (n >= 1) f[1] = 0;
  for (let p = 2; p * p <= n; p++) if (f[p]) for (let q = p * p; q <= n; q += p) f[q] = 0;
  return f;
}

/** π(k) for every k ≤ n. */
export function primePiTable(n: number): Uint32Array {
  const f = primeFlags(n);
  const t = new Uint32Array(n + 1);
  let c = 0;
  for (let k = 0; k <= n; k++) t[k] = c += f[k];
  return t;
}

export const primePi = (x: number) => (x < 2 ? 0 : primePiTable(Math.floor(x))[Math.floor(x)]);

/** Offset logarithmic integral Li(x) = ∫₂ˣ dt / ln t (Simpson's rule; ≈1e-6 relative accuracy). */
export function Li(x: number): number {
  if (x <= 2) return 0;
  // substitute t = e^u: ∫ e^u / u du from ln 2 to ln x (smooth, few intervals needed)
  const a = Math.log(2);
  const b = Math.log(x);
  const n = 400;
  const h = (b - a) / n;
  let s = Math.exp(a) / a + Math.exp(b) / b;
  for (let i = 1; i < n; i++) {
    const u = a + i * h;
    s += (i % 2 ? 4 : 2) * (Math.exp(u) / u);
  }
  return (s * h) / 3;
}

/** Position of k (k ≥ 1) on the Ulam spiral: 1 at (0,0), 2 to the right, then anticlockwise; y up. */
export function ulam(k: number): [number, number] {
  if (k <= 1) return [0, 0];
  const r = Math.ceil((Math.sqrt(k) - 1) / 2); // ring
  const side = 2 * r;
  const maxK = (2 * r + 1) ** 2;
  let d = maxK - k; // distance back from the ring's last number (bottom-right corner)
  if (d < side) return [r - d, -r]; // bottom edge, moving left from (r, −r)
  d -= side;
  if (d < side) return [-r, -r + d]; // left edge
  d -= side;
  if (d < side) return [-r + d, r]; // top edge
  d -= side;
  return [r, r - d]; // right edge
}

/** Chords of the times-k table mod n: i → k·i mod n. */
export const timesTable = (n: number, k: number) => Array.from({ length: n }, (_, i) => [i, mod(k * i, n)] as const);

export type RsaKey = { p: number; q: number; e: number; n: number; phi: number; d: number | null; ok: boolean; reason: string };

export function rsaKey(p: number, q: number, e: number): RsaKey {
  const n = p * q;
  const phi = (p - 1) * (q - 1);
  const base = { p, q, e, n, phi };
  if (!isPrime(p) || !isPrime(q)) return { ...base, d: null, ok: false, reason: `${!isPrime(p) ? p : q} is not prime.` };
  if (p === q) return { ...base, d: null, ok: false, reason: "p and q must be different primes." };
  if (e <= 1 || e >= phi) return { ...base, d: null, ok: false, reason: `e must be between 1 and φ = ${phi}.` };
  if (gcd(e, phi) !== 1) return { ...base, d: null, ok: false, reason: `e = ${e} shares the factor ${gcd(e, phi)} with φ = ${phi}, so it has no inverse.` };
  return { ...base, d: modInverse(e, phi), ok: true, reason: "Valid key." };
}

/** Letters to numbers for toy RSA: A=1 … Z=26, space = 0 (0 and 1 are fixed points — a reason real RSA pads). */
export const encodeText = (s: string) => [...s.toUpperCase()].filter((c) => c === " " || (c >= "A" && c <= "Z")).map((c) => (c === " " ? 0 : c.charCodeAt(0) - 64));
export const decodeNum = (m: number) => (m === 0 ? " " : m >= 1 && m <= 26 ? String.fromCharCode(64 + m) : "?");
