// Foundations II: ordinals below ω^ω in Cantor normal form, von Neumann naturals, the free group
// F₂ on a, b (A = a⁻¹, B = b⁻¹) and the rotations behind the Banach–Tarski paradox.

/** Ordinal below ω^ω: c[k] is the coefficient of ω^k (Cantor normal form). */
export type Ord = number[];

export const ord = (...hiToLo: number[]): Ord => trim([...hiToLo].reverse());
export const OMEGA: Ord = [0, 1];
const trim = (c: Ord) => {
  const r = [...c];
  while (r.length && r[r.length - 1] === 0) r.pop();
  return r;
};
export const deg = (a: Ord) => trim(a).length - 1; // −1 for 0

export function ordCmp(a: Ord, b: Ord): number {
  const A = trim(a);
  const B = trim(b);
  if (A.length !== B.length) return A.length - B.length;
  for (let k = A.length - 1; k >= 0; k--) if (A[k] !== B[k]) return A[k] - B[k];
  return 0;
}

/** α + β: the terms of α below β's leading exponent are absorbed. */
export function ordAdd(a: Ord, b: Ord): Ord {
  const B = trim(b);
  if (!B.length) return trim(a);
  const m = B.length - 1;
  const out = [...B];
  out[m] = (a[m] ?? 0) + B[m];
  for (let k = m + 1; k < a.length; k++) out[k] = a[k];
  return trim(out);
}

/** α · β (left-distributive: α·(β₁ + β₂) = α·β₁ + α·β₂; α·ω^k = ω^{deg α + k} for k ≥ 1). */
export function ordMul(a: Ord, b: Ord): Ord {
  const A = trim(a);
  const B = trim(b);
  if (!A.length || !B.length) return [];
  const d = A.length - 1;
  let acc: Ord = [];
  for (let k = B.length - 1; k >= 0; k--) {
    const c = B[k];
    if (!c) continue;
    let term: Ord;
    if (k === 0) {
      term = [...A];
      term[d] = A[d] * c; // α·c = ω^d·(a_d c) + lower terms of α
    } else {
      term = Array(d + k + 1).fill(0);
      term[d + k] = c;
    }
    acc = ordAdd(acc, term);
  }
  return acc;
}

const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const sup = (n: number) => String(n).split("").map((d) => SUP[+d]).join("");

export function ordToString(a: Ord): string {
  const A = trim(a);
  if (!A.length) return "0";
  const parts: string[] = [];
  for (let k = A.length - 1; k >= 0; k--) {
    const c = A[k];
    if (!c) continue;
    if (k === 0) parts.push(String(c));
    else parts.push(`ω${k > 1 ? sup(k) : ""}${c > 1 ? `·${c}` : ""}`);
  }
  return parts.join(" + ");
}

/** Is α a limit ordinal (non-zero, no last element)? */
export const isLimit = (a: Ord) => trim(a).length > 1 && !a[0];

/**
 * Matchstick layout of every ordinal β < α (α < ω^ω). A block of type ω^k is drawn as ω sub-blocks
 * of type ω^{k−1} whose widths halve (so infinitely many fit), recursively; a lone stick is β itself.
 * Each full ω^k term of α gets width 1, each finite stick width ½. Returns x ∈ [0, 1], height ∈ (0, 1].
 * Recursion stops once a block is narrower than `minW` (in units of the whole picture).
 */
export function ordinalSticks(alpha: Ord, minW = 0.0015, cap = 5000): { x: number; h: number; o: Ord; limit: boolean }[] {
  const A = trim(alpha);
  let total = 0;
  for (let k = 0; k < A.length; k++) total += (A[k] ?? 0) * (k === 0 ? 0.5 : 1);
  if (!total) return [];
  const out: { x: number; h: number; o: Ord }[] = [];
  const rec = (k: number, x: number, w: number, prefix: Ord) => {
    // ordinals prefix + ω^k·i + (below ω^k), i = 0, 1, 2, …
    for (let i = 0; out.length < cap; i++) {
      const bx = x + w * (1 - 2 ** -i);
      const bw = w * 2 ** (-i - 1);
      if (i > 0 && bw / total < minW) break;
      const o = [...prefix];
      o[k] = (o[k] ?? 0) + i;
      if (k === 0) out.push({ x: bx, h: w * 2 ** -i, o: trim(o) });
      else rec(k - 1, bx, bw, o);
    }
  };
  let x = 0;
  const prefix: Ord = Array(A.length).fill(0);
  for (let k = A.length - 1; k >= 0; k--) {
    for (let j = 0; j < (A[k] ?? 0); j++) {
      if (k === 0) {
        out.push({ x, h: 1, o: trim([...prefix]) });
        x += 0.5;
      } else {
        rec(k - 1, x, 1, [...prefix]);
        x += 1;
      }
      prefix[k] = (prefix[k] ?? 0) + 1;
    }
  }
  return out.map((s) => ({ x: s.x / total, h: Math.min(1, s.h), o: s.o, limit: isLimit(s.o) })).sort((p, q) => p.x - q.x);
}

/** The von Neumann natural n = {0, 1, …, n−1} written with ∅. */
export function vonNeumann(n: number): string {
  if (n === 0) return "∅";
  return `{${Array.from({ length: n }, (_, k) => vonNeumann(k)).join(", ")}}`;
}
/** Number of ∅ symbols in vonNeumann(n): 1 for n = 0, else 2^{n−1}. */
export const vnEmptyCount = (n: number): number => (n === 0 ? 1 : Array.from({ length: n }, (_, k) => vnEmptyCount(k)).reduce((a, b) => a + b, 0));

// ---------- free group F₂ ----------

const INV: Record<string, string> = { a: "A", A: "a", b: "B", B: "b" };
export const LETTERS = ["a", "A", "b", "B"] as const;
export type Letter = (typeof LETTERS)[number];

/** Freely reduce a word: cancel adjacent x x⁻¹. */
export function freeReduce(w: string): string {
  const st: string[] = [];
  for (const c of w) {
    if (st.length && st[st.length - 1] === INV[c]) st.pop();
    else st.push(c);
  }
  return st.join("");
}
export const fInverse = (w: string) => [...w].reverse().map((c) => INV[c]).join("");
export const fMul = (u: string, v: string) => freeReduce(u + v);

/** Which Banach–Tarski piece a reduced word lies in: S(x) = words starting with x, or "e". */
export const piece = (w: string): Letter | "e" => (w ? (w[0] as Letter) : "e");

/** Every reduced word of length ≤ n (there are 1 + Σ 4·3^{k−1}). */
export function reducedWords(n: number): string[] {
  const out = [""];
  let layer = [""];
  for (let k = 1; k <= n; k++) {
    const next: string[] = [];
    for (const w of layer) for (const c of LETTERS) if (!w || w[w.length - 1] !== INV[c]) next.push(w + c);
    out.push(...next);
    layer = next;
  }
  return out;
}

/** x · S(x⁻¹) = F₂ ∖ S(x): left-multiply every word of S(x⁻¹). Returns the set of resulting pieces. */
export const translatePiece = (x: Letter, words: string[]) => words.map((w) => fMul(x, w));

// ---------- rotations of the sphere ----------

export type M3 = number[]; // row-major 3×3
const mm = (A: M3, B: M3): M3 => {
  const C = Array(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) C[i * 3 + j] += A[i * 3 + k] * B[k * 3 + j];
  return C;
};
const c3 = 1 / 3;
const s3 = (2 * Math.SQRT2) / 3;
/** a: rotation by arccos(1/3) about the z-axis; b: the same angle about the x-axis. */
export const ROT: Record<Letter, M3> = {
  a: [c3, -s3, 0, s3, c3, 0, 0, 0, 1],
  A: [c3, s3, 0, -s3, c3, 0, 0, 0, 1],
  b: [1, 0, 0, 0, c3, -s3, 0, s3, c3],
  B: [1, 0, 0, 0, c3, s3, 0, -s3, c3],
};
export const wordMatrix = (w: string): M3 => [...w].reduce<M3>((M, c) => mm(M, ROT[c as Letter]), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
export const distFromIdentity = (M: M3) => Math.hypot(...M.map((v, i) => v - (i % 4 === 0 ? 1 : 0)));
