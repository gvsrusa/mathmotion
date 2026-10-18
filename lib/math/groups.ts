// Abstract algebra: permutations, dihedral groups, Cayley tables, ℤ/n, finite fields GF(pᵏ),
// a 3×3 face-turn puzzle, and polynomial roots / root relations for Galois-group demos.
// Pure functions only — used by components/visuals/algebra2/* and tested in tests/unit/groups.test.ts.

/* ───────────────────────── permutations ───────────────────────── */

/** A permutation of {0..n−1} as an array: p[i] = image of i. */
export type Perm = number[];

export const identityPerm = (n: number): Perm => Array.from({ length: n }, (_, i) => i);
/** (p ∘ q)(i) = p(q(i)) — apply q first, then p. */
export const composePerm = (p: Perm, q: Perm): Perm => q.map((x) => p[x]);
export function inversePerm(p: Perm): Perm {
  const r = new Array<number>(p.length);
  p.forEach((x, i) => (r[x] = i));
  return r;
}
export const permEq = (p: Perm, q: Perm) => p.length === q.length && p.every((x, i) => x === q[i]);
export const isIdentity = (p: Perm) => p.every((x, i) => x === i);

/** Order of a permutation = lcm of its cycle lengths. */
export function permOrder(p: Perm): number {
  return cycles(p).reduce((acc, c) => lcm(acc, c.length), 1);
}

/** Disjoint cycles (including fixed points as 1-cycles). */
export function cycles(p: Perm): number[][] {
  const seen = new Array(p.length).fill(false);
  const out: number[][] = [];
  for (let i = 0; i < p.length; i++) {
    if (seen[i]) continue;
    const c: number[] = [];
    for (let j = i; !seen[j]; j = p[j]) {
      seen[j] = true;
      c.push(j);
    }
    out.push(c);
  }
  return out;
}

/** Cycle notation with 1-based labels, e.g. "(1 2 3)", "(1 2)(3 4)", "e" for the identity. */
export function cycleString(p: Perm, labels?: string[]): string {
  const cs = cycles(p).filter((c) => c.length > 1);
  if (!cs.length) return "e";
  return cs.map((c) => `(${c.map((i) => labels?.[i] ?? String(i + 1)).join(" ")})`).join("");
}

/** Sign of a permutation: +1 even, −1 odd. */
export const permSign = (p: Perm) => (cycles(p).reduce((s, c) => s + c.length - 1, 0) % 2 === 0 ? 1 : -1);

/** All permutations of n items (n ≤ 7), in lexicographic order. */
export function allPerms(n: number): Perm[] {
  const out: Perm[] = [];
  const rec = (pre: number[], rest: number[]) => {
    if (!rest.length) out.push(pre);
    rest.forEach((x, i) => rec([...pre, x], [...rest.slice(0, i), ...rest.slice(i + 1)]));
  };
  rec([], identityPerm(n));
  return out;
}

/** Closure of a set of generators under composition (the generated subgroup). */
export function generate(gens: Perm[], n: number): Perm[] {
  const key = (p: Perm) => p.join(",");
  const id = identityPerm(n);
  const seen = new Map([[key(id), id]]);
  const queue = [id];
  while (queue.length) {
    const g = queue.shift()!;
    for (const s of gens) {
      const h = composePerm(s, g);
      if (!seen.has(key(h))) {
        seen.set(key(h), h);
        queue.push(h);
      }
    }
  }
  return [...seen.values()];
}

/* ───────────────────────── numbers ───────────────────────── */

export const gcd = (a: number, b: number): number => {
  a = Math.abs(a);
  b = Math.abs(b);
  while (b) [a, b] = [b, a % b];
  return a;
};
export const lcm = (a: number, b: number) => (a && b ? Math.abs(a * b) / gcd(a, b) : 0);
export const mod = (a: number, n: number) => ((a % n) + n) % n;
export function isPrime(n: number) {
  if (n < 2 || !Number.isInteger(n)) return false;
  for (let d = 2; d * d <= n; d++) if (n % d === 0) return false;
  return true;
}

/* ───────────────────────── dihedral & cyclic groups ───────────────────────── */

/** Symmetry rᵏsᶠ of a regular n-gon: rotate by k·360°/n after an optional flip s (x ↦ −x). */
export type DihedralEl = { k: number; f: 0 | 1 };

/** Elements of Dₙ (2n of them) or, if `cyclic`, of Cₙ: e, r, …, rⁿ⁻¹, then s, rs, …, rⁿ⁻¹s. */
export function dihedralElements(n: number, cyclic = false): DihedralEl[] {
  const rots = Array.from({ length: n }, (_, k) => ({ k, f: 0 as const }));
  return cyclic ? rots : [...rots, ...Array.from({ length: n }, (_, k) => ({ k, f: 1 as const }))];
}

/** (a ∘ b): do b first, then a.  rᵃsᶠ · rᵇsᵍ = r^(a ± b) s^(f+g). */
export function dihedralCompose(a: DihedralEl, b: DihedralEl, n: number): DihedralEl {
  return { k: mod(a.k + (a.f ? -b.k : b.k), n), f: (a.f ^ b.f) as 0 | 1 };
}
export const dihedralInverse = (a: DihedralEl, n: number): DihedralEl => (a.f ? a : { k: mod(-a.k, n), f: 0 });

const SUP = ["⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"];
const sup = (k: number) => String(k).split("").map((d) => SUP[Number(d)]).join("");
/** "e", "r", "r²", "s", "rs", "r²s" … */
export function dihedralName(a: DihedralEl): string {
  const r = a.k === 0 ? "" : a.k === 1 ? "r" : `r${sup(a.k)}`;
  return a.f ? `${r}s` : r || "e";
}

/** Where vertex i of the n-gon goes under rᵏsᶠ (vertices numbered counter-clockwise from the top). */
export const dihedralPerm = (a: DihedralEl, n: number): Perm => Array.from({ length: n }, (_, i) => mod((a.f ? -i : i) + a.k, n));

/** 2×2 orthogonal matrix [[a, b], [c, d]] of rᵏsᶠ (rotation by 2πk/n, s = reflection x ↦ −x). */
export function dihedralMatrix(a: DihedralEl, n: number): [number, number, number, number] {
  const t = (2 * Math.PI * a.k) / n;
  const c = Math.cos(t);
  const s = Math.sin(t);
  return a.f ? [-c, -s, -s, c] : [c, -s, s, c];
}

export const dihedralIndex = (a: DihedralEl, n: number) => a.f * n + a.k;

/** Order of an element of Dₙ: reflections have order 2, rᵏ has order n / gcd(n, k). */
export const dihedralOrder = (a: DihedralEl, n: number) => (a.f ? 2 : n / gcd(n, a.k));

/** Cyclic subgroup ⟨gens⟩ inside Dₙ as a set of element indices. */
export function dihedralSubgroup(gens: DihedralEl[], n: number): Set<number> {
  const seen = new Map<number, DihedralEl>([[0, { k: 0, f: 0 }]]);
  const queue: DihedralEl[] = [{ k: 0, f: 0 }];
  while (queue.length) {
    const g = queue.shift()!;
    for (const s of gens) {
      const h = dihedralCompose(s, g, n);
      const i = dihedralIndex(h, n);
      if (!seen.has(i)) {
        seen.set(i, h);
        queue.push(h);
      }
    }
  }
  return new Set(seen.keys());
}

/* ───────────────────────── Cayley tables ───────────────────────── */

/** table[i][j] = index of (elᵢ · elⱼ). */
export type CayleyTable = number[][];

export function cayleyTable<T>(els: T[], op: (a: T, b: T) => T, eq: (a: T, b: T) => boolean): CayleyTable {
  return els.map((a) => els.map((b) => els.findIndex((x) => eq(x, op(a, b)))));
}

export const dihedralTable = (n: number, cyclic = false) => {
  const els = dihedralElements(n, cyclic);
  return cayleyTable(els, (a, b) => dihedralCompose(a, b, n), (a, b) => a.k === b.k && a.f === b.f);
};

export type AxiomReport = { closure: boolean; identity: number | null; inverses: boolean; associative: boolean; abelian: boolean; isGroup: boolean };

/** Check the group axioms for a finite Cayley table. */
export function checkGroupAxioms(t: CayleyTable): AxiomReport {
  const n = t.length;
  const closure = t.every((row) => row.length === n && row.every((x) => Number.isInteger(x) && x >= 0 && x < n));
  if (!closure) return { closure, identity: null, inverses: false, associative: false, abelian: false, isGroup: false };
  let identity: number | null = null;
  for (let e = 0; e < n && identity === null; e++) if (t[e].every((x, j) => x === j) && t.every((row, i) => row[e] === i)) identity = e;
  const inverses = identity !== null && t.every((row, i) => row.some((x, j) => x === identity && t[j][i] === identity));
  let associative = true;
  for (let a = 0; a < n && associative; a++)
    for (let b = 0; b < n && associative; b++) for (let c = 0; c < n; c++) if (t[t[a][b]][c] !== t[a][t[b][c]]) { associative = false; break; }
  const abelian = t.every((row, i) => row.every((x, j) => x === t[j][i]));
  return { closure, identity, inverses, associative, abelian, isGroup: closure && identity !== null && inverses && associative };
}

/** Latin-square property: every element appears exactly once in each row and column. */
export const isLatinSquare = (t: CayleyTable) =>
  t.every((row) => new Set(row).size === row.length) && t[0].every((_, j) => new Set(t.map((r) => r[j])).size === t.length);

/* ───────────────────────── ℤ/n ───────────────────────── */

export const addTable = (n: number) => Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) => (a + b) % n));
export const mulTable = (n: number) => Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) => (a * b) % n));
/** Units of ℤ/n: residues with a multiplicative inverse ⇔ gcd(a, n) = 1. */
export const units = (n: number) => Array.from({ length: n }, (_, a) => a).filter((a) => n === 1 || (a > 0 && gcd(a, n) === 1));
/** Non-zero a with a·b ≡ 0 for some non-zero b. */
export const zeroDivisors = (n: number) => Array.from({ length: n }, (_, a) => a).filter((a) => a > 0 && Array.from({ length: n }, (_, b) => b).some((b) => b > 0 && (a * b) % n === 0));
/** Euler's φ(n) = number of units. */
export const phi = (n: number) => units(n).length;
/** ℤ/n is a field exactly when n is prime. */
export const isFieldZn = (n: number) => isPrime(n);
export function modInverse(a: number, n: number): number | null {
  let [r0, r1, s0, s1] = [mod(a, n), n, 1, 0];
  while (r1) {
    const q = Math.floor(r0 / r1);
    [r0, r1] = [r1, r0 - q * r1];
    [s0, s1] = [s1, s0 - q * s1];
  }
  return r0 === 1 ? mod(s0, n) : null;
}
export function modPow(b: number, e: number, n: number): number {
  let r = 1 % n;
  b = mod(b, n);
  while (e > 0) {
    if (e & 1) r = (r * b) % n;
    b = (b * b) % n;
    e >>= 1;
  }
  return r;
}

/* ───────────────────────── finite fields GF(pᵏ) ───────────────────────── */

/**
 * A finite field GF(pᵏ) = 𝔽ₚ[x] / (m(x)) with m irreducible of degree k.
 * Elements are integers 0..q−1 encoding polynomials in base p: c₀ + c₁p + c₂p² ↔ c₀ + c₁x + c₂x².
 */
export type GF = { p: number; k: number; q: number; modulus: number[]; name: string; label: (a: number) => string };

/** Coefficient list (low → high) of element a. */
export const gfCoeffs = (a: number, p: number, k: number) => Array.from({ length: k }, (_, i) => Math.floor(a / p ** i) % p);
const fromCoeffs = (c: number[], p: number) => c.reduce((s, x, i) => s + mod(x, p) * p ** i, 0);

/** Pretty polynomial label: "0", "1", "x", "x+1", "x²+x" … (for k = 1 just the number). */
export function polyLabel(c: number[]): string {
  const terms: string[] = [];
  for (let i = c.length - 1; i >= 0; i--) {
    if (!c[i]) continue;
    const coef = c[i] === 1 && i > 0 ? "" : String(c[i]);
    terms.push(i === 0 ? String(c[i]) : `${coef}x${i > 1 ? sup(i) : ""}`);
  }
  return terms.join("+") || "0";
}

/**
 * Build GF(pᵏ). `modulus` = coefficients (low → high, monic, length k+1) of an irreducible polynomial;
 * for k = 1 use [0, 1] (prime field ℤ/p).
 */
export function makeGF(p: number, modulus: number[] = [0, 1]): GF {
  const k = modulus.length - 1;
  const q = p ** k;
  return { p, k, q, modulus, name: k === 1 ? `GF(${p})` : `GF(${q})`, label: (a) => (k === 1 ? String(a) : polyLabel(gfCoeffs(a, p, k))) };
}

/** Standard irreducible moduli: GF(4) x²+x+1, GF(8) x³+x+1, GF(9) x²+1, GF(16) x⁴+x+1, GF(25) x²+2 (over 𝔽₅). */
export const GF_PRESETS: Record<string, GF> = {
  "2": makeGF(2),
  "3": makeGF(3),
  "5": makeGF(5),
  "7": makeGF(7),
  "11": makeGF(11),
  "13": makeGF(13),
  "4": makeGF(2, [1, 1, 1]),
  "8": makeGF(2, [1, 1, 0, 1]),
  "9": makeGF(3, [1, 0, 1]),
  "16": makeGF(2, [1, 1, 0, 0, 1]),
};

export const gfAdd = (F: GF, a: number, b: number) => {
  const A = gfCoeffs(a, F.p, F.k);
  const B = gfCoeffs(b, F.p, F.k);
  return fromCoeffs(A.map((x, i) => x + B[i]), F.p);
};
export const gfNeg = (F: GF, a: number) => fromCoeffs(gfCoeffs(a, F.p, F.k).map((x) => -x), F.p);

/** Multiply two elements: polynomial product, then reduce mod m(x), coefficients mod p. */
export function gfMul(F: GF, a: number, b: number): number {
  if (F.k === 1) return (a * b) % F.p;
  const A = gfCoeffs(a, F.p, F.k);
  const B = gfCoeffs(b, F.p, F.k);
  const prod = new Array(2 * F.k - 1).fill(0);
  A.forEach((x, i) => B.forEach((y, j) => (prod[i + j] = (prod[i + j] + x * y) % F.p)));
  // reduce: xᵏ ≡ −(m₀ + m₁x + … + m_{k−1}x^{k−1})
  for (let d = prod.length - 1; d >= F.k; d--) {
    const c = prod[d];
    if (!c) continue;
    prod[d] = 0;
    for (let i = 0; i < F.k; i++) prod[d - F.k + i] = mod(prod[d - F.k + i] - c * F.modulus[i], F.p);
  }
  return fromCoeffs(prod.slice(0, F.k), F.p);
}

export const gfMulTable = (F: GF) => Array.from({ length: F.q }, (_, a) => Array.from({ length: F.q }, (_, b) => gfMul(F, a, b)));
export const gfAddTable = (F: GF) => Array.from({ length: F.q }, (_, a) => Array.from({ length: F.q }, (_, b) => gfAdd(F, a, b)));

/** g, g², g³, … until it returns to 1 (empty for 0). */
export function gfPowers(F: GF, g: number): number[] {
  if (g === 0) return [];
  const out = [g];
  while (out[out.length - 1] !== 1 && out.length <= F.q) out.push(gfMul(F, out[out.length - 1], g));
  return out;
}
/** Multiplicative order of g (0 for g = 0). */
export const gfOrder = (F: GF, g: number) => gfPowers(F, g).length;
/** Generators of the cyclic group GF(q)ˣ: elements of order q − 1. */
export const gfPrimitive = (F: GF) => Array.from({ length: F.q }, (_, a) => a).filter((a) => gfOrder(F, a) === F.q - 1);
export function gfInverse(F: GF, a: number): number | null {
  for (let b = 1; b < F.q; b++) if (gfMul(F, a, b) === 1) return b;
  return null;
}
/** Every non-zero element has an inverse (true for an irreducible modulus). */
export const gfIsField = (F: GF) => Array.from({ length: F.q - 1 }, (_, i) => i + 1).every((a) => gfInverse(F, a) !== null);

/** Is the monic polynomial m (low → high) irreducible over 𝔽ₚ? (degree ≤ 4: no factor of degree ≤ k/2.) */
export function isIrreducible(p: number, m: number[]): boolean {
  const k = m.length - 1;
  // try every monic divisor of degree 1..⌊k/2⌋ by polynomial long division
  for (let d = 1; d <= Math.floor(k / 2); d++) {
    for (let code = 0; code < p ** d; code++) {
      const div = [...gfCoeffs(code, p, d), 1];
      const rem = [...m];
      for (let i = k; i >= d; i--) {
        const c = rem[i];
        if (!c) continue;
        for (let j = 0; j <= d; j++) rem[i - d + j] = mod(rem[i - d + j] - c * div[j], p);
      }
      if (rem.slice(0, d).every((x) => x === 0)) return false;
    }
  }
  return true;
}

/* ───────────────────────── 3×3 face-turn puzzle ───────────────────────── */

export type Vec3i = [number, number, number];
/** A sticker: cubie position (coords in −1..1) and outward normal (a unit axis vector). */
export type Sticker = { p: Vec3i; n: Vec3i };
export type Face = "U" | "D" | "L" | "R" | "F" | "B";
/** Outward normals: x right, y up, z towards the viewer (front). */
export const FACE_NORMAL: Record<Face, Vec3i> = { U: [0, 1, 0], D: [0, -1, 0], R: [1, 0, 0], L: [-1, 0, 0], F: [0, 0, 1], B: [0, 0, -1] };
export const FACES: Face[] = ["U", "L", "F", "R", "B", "D"];

const vkey = (s: Sticker) => `${s.p.join(",")}|${s.n.join(",")}`;
const dot3 = (a: Vec3i, b: Vec3i) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The 54 stickers, in a fixed order (face by face as in FACES, row-major on the net). */
export const STICKERS: Sticker[] = (() => {
  const out: Sticker[] = [];
  for (const f of FACES) {
    const n = FACE_NORMAL[f];
    const cells: Sticker[] = [];
    for (let a = -1; a <= 1; a++)
      for (let b = -1; b <= 1; b++) {
        const p: Vec3i = n[0] ? [n[0], a, b] : n[1] ? [a, n[1], b] : [a, b, n[2]];
        cells.push({ p, n });
      }
    cells.sort((s, t) => netCell(s)[1] - netCell(t)[1] || netCell(s)[0] - netCell(t)[0]);
    out.push(...cells);
  }
  return out;
})();
const STICKER_INDEX = new Map(STICKERS.map((s, i) => [vkey(s), i]));

/** Face of a sticker (by its normal). */
export function stickerFace(s: Sticker): Face {
  return (Object.keys(FACE_NORMAL) as Face[]).find((f) => FACE_NORMAL[f].every((x, i) => x === s.n[i]))!;
}

/** Cross-shaped net: [column, row] in a 12 × 9 grid (U on top, L F R B in the middle row, D below). */
export function netCell(s: Sticker): [number, number] {
  const [x, y, z] = s.p;
  switch (stickerFace(s)) {
    case "U": return [4 + x, 1 + z];
    case "D": return [4 + x, 7 - z];
    case "F": return [4 + x, 4 - y];
    case "R": return [7 - z, 4 - y];
    case "B": return [10 - x, 4 - y];
    case "L": return [1 + z, 4 - y];
  }
}

/** Rotate v a quarter-turn clockwise as seen looking at the face with outward normal a (i.e. −90° about a). */
function quarter(v: Vec3i, a: Vec3i): Vec3i {
  // Rodrigues with θ = −90°: v' = v cos θ + (a × v) sin θ + a (a·v)(1 − cos θ) = −(a × v) + a (a·v)
  const cx: Vec3i = [a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0]];
  const d = dot3(a, v);
  return [a[0] * d - cx[0], a[1] * d - cx[1], a[2] * d - cx[2]];
}

/** Sticker permutation of a clockwise face turn: perm[i] = slot that sticker i moves to. */
export function faceTurnPerm(f: Face): Perm {
  const a = FACE_NORMAL[f];
  return STICKERS.map((s, i) => {
    if (dot3(s.p, a) !== 1) return i;
    return STICKER_INDEX.get(vkey({ p: quarter(s.p, a), n: quarter(s.n, a) }))!;
  });
}

const TURN: Record<Face, Perm> = Object.fromEntries((Object.keys(FACE_NORMAL) as Face[]).map((f) => [f, faceTurnPerm(f)])) as Record<Face, Perm>;

/** Permutation of a move sequence such as "R U R' U'" or "R2 F". Tokens apply left to right. */
export function movesPerm(seq: string): Perm {
  let p = identityPerm(STICKERS.length);
  for (const tok of seq.trim().split(/\s+/).filter(Boolean)) {
    const f = tok[0] as Face;
    if (!TURN[f]) throw new Error(`bad move ${tok}`);
    const times = tok.endsWith("'") ? 3 : tok.endsWith("2") ? 2 : 1;
    for (let i = 0; i < times; i++) p = composePerm(TURN[f], p);
  }
  return p;
}

/** Apply a sticker permutation to a colouring: the colour in slot i moves to slot perm[i]. */
export function applyToStickers<T>(state: T[], perm: Perm): T[] {
  const out = state.slice();
  perm.forEach((j, i) => (out[j] = state[i]));
  return out;
}
export const solvedStickers = (): Face[] => STICKERS.map(stickerFace);
export const isSolved = (state: Face[]) => state.every((f, i) => f === stickerFace(STICKERS[i]));
/** Commutator [A, B] = A B A⁻¹ B⁻¹ as a move string. */
export function commutator(a: string, b: string) {
  const inv = (s: string) =>
    s.trim().split(/\s+/).reverse().map((t) => (t.endsWith("'") ? t[0] : t.endsWith("2") ? t : `${t}'`)).join(" ");
  return `${a} ${b} ${inv(a)} ${inv(b)}`;
}

/* ───────────────────────── complex polynomials (Galois demos) ───────────────────────── */

export type C = [number, number];
const cmul = (a: C, b: C): C => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
const cdiv = (a: C, b: C): C => {
  const d = b[0] * b[0] + b[1] * b[1];
  return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d];
};
const csub = (a: C, b: C): C => [a[0] - b[0], a[1] - b[1]];
const cabs = (a: C) => Math.hypot(a[0], a[1]);

/** Evaluate a polynomial with complex coefficients (high → low, monic) at z. */
export function polyEval(coef: C[], z: C): C {
  let r: C = [0, 0];
  for (const c of coef) r = [r[0] * z[0] - r[1] * z[1] + c[0], r[0] * z[1] + r[1] * z[0] + c[1]];
  return r;
}

/** All roots of a monic polynomial (coefficients high → low, complex) by Durand–Kerner. `start` continues from previous roots. */
export function polyRoots(coef: C[], start?: C[], iters = 200): C[] {
  const n = coef.length - 1;
  let z: C[] = start && start.length === n ? start.map((s) => [...s] as C) : Array.from({ length: n }, (_, k) => {
    const a = (2 * Math.PI * k) / n + 0.4;
    return [0.9 * Math.cos(a), 0.9 * Math.sin(a)] as C;
  });
  for (let it = 0; it < iters; it++) {
    let delta = 0;
    z = z.map((zi, i) => {
      let den: C = [1, 0];
      z.forEach((zj, j) => j !== i && (den = cmul(den, csub(zi, zj))));
      const step = cdiv(polyEval(coef, zi), den);
      delta = Math.max(delta, cabs(step));
      return csub(zi, step);
    });
    if (delta < 1e-13) break;
  }
  return z;
}

/** Real-coefficient polynomial helper: [1, 0, 0, −2] ↦ x³ − 2. */
export const realPoly = (c: number[]): C[] => c.map((x) => [x, 0] as C);

/**
 * A polynomial relation among roots with rational coefficients, e.g. r₁ + r₃ = 0. `f` computes the
 * left side minus the right side from the (complex) roots; a relation holds when |f| < 1e−6.
 */
export type RootRelation = { label: string; f: (r: C[]) => C };

export type GaloisPreset = {
  id: string;
  /** TeX of the polynomial. */
  tex: string;
  /** Coefficients high → low. */
  coef: number[];
  /** Roots in a fixed labelled order. */
  roots: C[];
  /** Generating relations: σ is in the Galois group iff it preserves all of them. */
  relations: RootRelation[];
  /** Name of the Galois group. */
  group: string;
  solvable: boolean;
};

const cis = (t: number, r = 1): C => [r * Math.cos(t), r * Math.sin(t)];
const add = (...zs: C[]): C => zs.reduce((s, z) => [s[0] + z[0], s[1] + z[1]], [0, 0] as C);
const sq = (z: C) => cmul(z, z);
const sub2 = (a: C, b: C) => csub(a, b);

/** Sort roots counter-clockwise by angle (then by modulus) for a stable labelling. */
const byAngle = (rs: C[]) => [...rs].sort((a, b) => Math.atan2(a[1], a[0]) - Math.atan2(b[1], b[0]) || cabs(a) - cabs(b));

export const GALOIS_PRESETS: GaloisPreset[] = (() => {
  const c2 = Math.cbrt(2);
  const q2 = 2 ** 0.25;
  const quint = byAngle(polyRoots(realPoly([1, 0, 0, 0, -1, -1])));
  return [
    {
      id: "x2-2", tex: "x^2 - 2", coef: [1, 0, -2], roots: [[Math.SQRT2, 0], [-Math.SQRT2, 0]],
      relations: [{ label: "r₁ + r₂ = 0", f: (r) => add(r[0], r[1]) }], group: "C₂", solvable: true,
    },
    {
      // roots 2cos(2π/9), 2cos(4π/9), 2cos(8π/9) satisfy r² − 2 = next root (doubling the angle)
      id: "x3-3x+1", tex: "x^3 - 3x + 1", coef: [1, 0, -3, 1],
      roots: [[2 * Math.cos((2 * Math.PI) / 9), 0], [2 * Math.cos((4 * Math.PI) / 9), 0], [2 * Math.cos((8 * Math.PI) / 9), 0]],
      relations: [
        { label: "r₁² − 2 = r₂", f: (r) => sub2(add(sq(r[0]), [-2, 0]), r[1]) },
        { label: "r₂² − 2 = r₃", f: (r) => sub2(add(sq(r[1]), [-2, 0]), r[2]) },
      ],
      group: "C₃ = A₃", solvable: true,
    },
    {
      id: "x3-2", tex: "x^3 - 2", coef: [1, 0, 0, -2], roots: [cis(0, c2), cis((2 * Math.PI) / 3, c2), cis((4 * Math.PI) / 3, c2)],
      relations: [{ label: "r₁ + r₂ + r₃ = 0", f: (r) => add(r[0], r[1], r[2]) }], group: "S₃", solvable: true,
    },
    {
      id: "x4-2", tex: "x^4 - 2", coef: [1, 0, 0, 0, -2], roots: [cis(0, q2), cis(Math.PI / 2, q2), cis(Math.PI, q2), cis((3 * Math.PI) / 2, q2)],
      relations: [
        { label: "r₁ + r₃ = 0", f: (r) => add(r[0], r[2]) },
        { label: "r₂ + r₄ = 0", f: (r) => add(r[1], r[3]) },
      ],
      group: "D₄ (order 8)", solvable: true,
    },
    {
      // primitive 5th roots of unity ζ, ζ², ζ³, ζ⁴ : squaring maps ζᵏ ↦ ζ²ᵏ
      id: "cyclo5", tex: "x^4 + x^3 + x^2 + x + 1", coef: [1, 1, 1, 1, 1],
      roots: [cis((2 * Math.PI) / 5), cis((4 * Math.PI) / 5), cis((6 * Math.PI) / 5), cis((8 * Math.PI) / 5)],
      relations: [
        { label: "r₁² = r₂", f: (r) => sub2(sq(r[0]), r[1]) },
        { label: "r₂² = r₄", f: (r) => sub2(sq(r[1]), r[3]) },
        { label: "r₄² = r₃", f: (r) => sub2(sq(r[3]), r[2]) },
      ],
      group: "C₄", solvable: true,
    },
    {
      id: "x5-x-1", tex: "x^5 - x - 1", coef: [1, 0, 0, 0, -1, -1], roots: quint,
      relations: [{ label: "r₁ + r₂ + r₃ + r₄ + r₅ = 0", f: (r) => add(...r) }], group: "S₅ (order 120)", solvable: false,
    },
  ];
})();

/** Does the relabelling σ (root i ↦ root σ(i)) preserve every relation? */
export function preservesRelations(pre: GaloisPreset, sigma: Perm): boolean {
  const moved = sigma.map((j) => pre.roots[j]);
  return pre.relations.every((rel) => cabs(rel.f(moved)) < 1e-6);
}

/** The Galois group as the set of root permutations preserving the preset's relations. */
export const galoisGroup = (pre: GaloisPreset) => allPerms(pre.roots.length).filter((s) => preservesRelations(pre, s));

/**
 * Monodromy: move the constant term c of a monic real polynomial around the circle centre + ρe^{iθ}
 * (starting at θ = 0) and follow the roots continuously. Returns sampled root paths (paths[step][i])
 * and the permutation start-root i ↦ index of the start root it ends on.
 */
export function monodromy(coef: number[], rho: number, centre: C = [0, 0], steps = 360): { paths: C[][]; perm: Perm } {
  const at = (th: number) => {
    const co = realPoly(coef);
    co[co.length - 1] = [centre[0] + rho * Math.cos(th), centre[1] + rho * Math.sin(th)];
    return co;
  };
  let roots = byAngle(polyRoots(at(0)));
  const start = roots;
  const paths: C[][] = [roots];
  for (let s = 1; s <= steps; s++) {
    roots = polyRoots(at((2 * Math.PI * s) / steps), roots, 80);
    paths.push(roots);
  }
  const perm = start.map((_, i) => {
    const end = roots[i];
    let best = 0;
    start.forEach((s, j) => cabs(csub(s, end)) < cabs(csub(start[best], end)) && (best = j));
    return best;
  });
  return { paths, perm };
}

/**
 * Follow the roots of a monic polynomial whose constant term travels along the closed path `cs`
 * (cs[0] = cs[last] = the base value). Returns the root paths and the induced permutation.
 */
export function followRoots(coef: number[], cs: C[]): { paths: C[][]; perm: Perm } {
  const at = (c: C) => {
    const co = realPoly(coef);
    co[co.length - 1] = c;
    return co;
  };
  let roots = byAngle(polyRoots(at(cs[0])));
  const start = roots;
  const paths: C[][] = [roots];
  for (let s = 1; s < cs.length; s++) {
    roots = polyRoots(at(cs[s]), roots, 80);
    paths.push(roots);
  }
  const perm = start.map((_, i) => {
    let best = 0;
    start.forEach((s, j) => cabs(csub(s, roots[i])) < cabs(csub(start[best], roots[i])) && (best = j));
    return best;
  });
  return { paths, perm };
}

/**
 * A lasso based at c₀ = −1 around the branch point b: along the circle |c| = 1 to b's direction,
 * straight in, once round b (radius ρ), and back the same way.
 */
export function lasso(b: C, rho = 0.18, steps = 90): C[] {
  const ang = Math.atan2(b[1], b[0]);
  const rb = cabs(b);
  const a0 = Math.PI;
  let d = ang - a0;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  const out: C[] = [];
  for (let i = 0; i <= steps; i++) out.push(cis(a0 + (d * i) / steps));
  const inS = Math.round(steps / 2);
  for (let i = 1; i <= inS; i++) out.push(cis(ang, 1 - ((1 - rb - rho) * i) / inS));
  for (let i = 1; i <= steps; i++) {
    const t = (2 * Math.PI * i) / steps;
    out.push(add(b, cis(ang + t, rho)));
  }
  const back = out.slice(0, steps + inS + 1).reverse();
  return [...out, ...back.slice(1)];
}

/** Branch points of x⁵ − x + c (where two roots collide): c = (4/5)·5^(−1/4)·iᵏ. */
export const QUINTIC_BRANCH: C[] = [0, 1, 2, 3].map((k) => cis((k * Math.PI) / 2, 0.8 * 5 ** -0.25));
