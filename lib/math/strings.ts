// Pure math for L9 strings & quantum geometry: Kaluza–Klein towers, T-duality spectra,
// noncommuting moves (affine maps, clock & shift, the quantum plane), 2D TQFT from a
// Frobenius algebra (the group algebra C[Z/n]), braids, the Kauffman bracket and the Jones polynomial.

/* ───────────────────────── Kaluza–Klein & T-duality ───────────────────────── */

/** Kaluza–Klein mass of mode n on a circle of radius R (units ħ = c = 1): m = |n| / R. */
export const kkMass = (n: number, R: number) => Math.abs(n) / R;

/** All KK modes n ∈ [−nMax, nMax] with their masses. */
export function kkTower(R: number, nMax: number) {
  const out: { n: number; m: number }[] = [];
  for (let n = -nMax; n <= nMax; n++) out.push({ n, m: kkMass(n, R) });
  return out;
}

/** How many KK modes have mass ≤ E: 2⌊E·R⌋ + 1 (the n = 0 mode is always there). */
export const visibleModes = (R: number, E: number) => 2 * Math.floor(E * R + 1e-9) + 1;

/**
 * Momentum + winding part of a closed string's mass² on a circle of radius R (α′ = 1):
 *   M²(n, w; R) = n²/R² + w²R².
 * n = momentum number (the string's wave fits n times round), w = winding number.
 */
export const stringLevel = (n: number, w: number, R: number) => (n * n) / (R * R) + w * w * R * R;

export type Level = { n: number; w: number; E: number };

/** Every (n, w) with |n|, |w| ≤ max, sorted by M². */
export function stringSpectrum(R: number, max: number): Level[] {
  const out: Level[] = [];
  for (let n = -max; n <= max; n++) for (let w = -max; w <= max; w++) out.push({ n, w, E: stringLevel(n, w, R) });
  return out.sort((a, b) => a.E - b.E || a.n - b.n || a.w - b.w);
}

/** The T-dual description: radius 1/R with momentum and winding swapped. */
export const tDual = (l: Level): Level => ({ n: l.w, w: l.n, E: l.E });

/* ───────────────────────── Matrices & commutators ───────────────────────── */

export type Mat = number[][];

export const matMul = (A: Mat, B: Mat): Mat => A.map((row) => B[0].map((_, j) => row.reduce((s, a, k) => s + a * B[k][j], 0)));
export const matSub = (A: Mat, B: Mat): Mat => A.map((r, i) => r.map((v, j) => v - B[i][j]));
export const identity = (n: number): Mat => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
/** [A, B] = AB − BA. */
export const commutator = (A: Mat, B: Mat): Mat => matSub(matMul(A, B), matMul(B, A));
export const frob = (A: Mat) => Math.sqrt(A.flat().reduce((s, v) => s + v * v, 0));

/** 2D rotation by θ (these all commute with each other). */
export const rot2 = (t: number): Mat => [
  [Math.cos(t), -Math.sin(t)],
  [Math.sin(t), Math.cos(t)],
];
/** 3D rotations about the x and z axes (these do not commute). */
export const rotX = (t: number): Mat => [
  [1, 0, 0],
  [0, Math.cos(t), -Math.sin(t)],
  [0, Math.sin(t), Math.cos(t)],
];
export const rotZ = (t: number): Mat => [
  [Math.cos(t), -Math.sin(t), 0],
  [Math.sin(t), Math.cos(t), 0],
  [0, 0, 1],
];

/** Plane moves as 3×3 affine matrices acting on (x, y, 1). */
export type MoveId = "right" | "up" | "rot" | "flip" | "shear" | "scale";
export const MOVES: Record<MoveId, { label: string; m: Mat }> = {
  right: { label: "slide → 1", m: [[1, 0, 1], [0, 1, 0], [0, 0, 1]] },
  up: { label: "slide ↑ 1", m: [[1, 0, 0], [0, 1, 1], [0, 0, 1]] },
  rot: { label: "turn 90°", m: [[0, -1, 0], [1, 0, 0], [0, 0, 1]] },
  flip: { label: "mirror", m: [[-1, 0, 0], [0, 1, 0], [0, 0, 1]] },
  shear: { label: "shear", m: [[1, 1, 0], [0, 1, 0], [0, 0, 1]] },
  scale: { label: "grow ×2", m: [[2, 0, 0], [0, 2, 0], [0, 0, 1]] },
};
/** Apply an affine 3×3 matrix to a point. */
export const applyAffine = (M: Mat, [x, y]: [number, number]): [number, number] => [M[0][0] * x + M[0][1] * y + M[0][2], M[1][0] * x + M[1][1] * y + M[1][2]];
/** "A then B" is the matrix B·A. */
export const thenMat = (a: MoveId, b: MoveId) => matMul(MOVES[b].m, MOVES[a].m);

/* ───────────────────────── Complex numbers, clock & shift ───────────────────────── */

export type C = [number, number];
export const cmul = (a: C, b: C): C => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
export const cadd = (a: C, b: C): C => [a[0] + b[0], a[1] + b[1]];
export const cexp = (t: number): C => [Math.cos(t), Math.sin(t)];
export type CMat = C[][];
export const cmatMul = (A: CMat, B: CMat): CMat => A.map((row) => B[0].map((_, j) => row.reduce<C>((s, a, k) => cadd(s, cmul(a, B[k][j])), [0, 0])));

/** Clock U = diag(1, q, q², …) and shift V (e_k → e_{k+1}) with q = e^{2πi/n}: UV = q·VU (the noncommutative torus). */
export function clockShift(n: number) {
  const z: C = [0, 0];
  const U: CMat = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? cexp((2 * Math.PI * i) / n) : z)));
  const V: CMat = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === (j + 1) % n ? ([1, 0] as C) : z)));
  return { U, V, q: cexp((2 * Math.PI) / n) };
}

/**
 * Normal-order a word in the quantum plane x·y = q·y·x: push every x to the left.
 * Each time an x jumps left over a y we use y·x = q⁻¹·x·y, so the result is q^power · x^a y^b.
 */
export function normalOrder(word: string) {
  let power = 0;
  let ys = 0;
  for (const ch of word) {
    if (ch === "y") ys++;
    else if (ch === "x") power -= ys; // this x must hop over every y already seen
  }
  const a = [...word].filter((c) => c === "x").length;
  return { power, a, b: ys };
}

/** Act with a word (read left to right as operators, so the RIGHTMOST letter acts first) on e_0, x = U (clock), y = V (shift). */
export function wordOnBead(word: string, n: number) {
  let pos = 0;
  let phase = 0; // in units of 2π/n
  for (const ch of [...word].reverse()) {
    if (ch === "y") pos = (pos + 1) % n;
    else if (ch === "x") phase = (phase + pos) % n;
  }
  return { pos, phase };
}

/* ───────────────────────── 2D TQFT from C[Z/n] ───────────────────────── */

export type Piece = "birth" | "death" | "merge" | "split" | "tube";
/** Circles in / circles out and Euler characteristic of each elementary cobordism. */
export const PIECES: Record<Piece, { label: string; inn: number; out: number; chi: number }> = {
  birth: { label: "cup (birth)", inn: 0, out: 1, chi: 1 },
  death: { label: "cap (death)", inn: 1, out: 0, chi: 1 },
  merge: { label: "pants (merge)", inn: 2, out: 1, chi: -1 },
  split: { label: "pants (split)", inn: 1, out: 2, chi: -1 },
  tube: { label: "cylinder", inn: 1, out: 1, chi: 0 },
};

export const kron = (A: Mat, B: Mat): Mat => {
  const out: Mat = [];
  for (let i = 0; i < A.length; i++)
    for (let k = 0; k < B.length; k++) {
      const row: number[] = [];
      for (let j = 0; j < A[0].length; j++) for (let l = 0; l < B[0].length; l++) row.push(A[i][j] * B[k][l]);
      out.push(row);
    }
  return out;
};

/**
 * The Frobenius algebra A = C[Z/n] (basis g⁰…gⁿ⁻¹): unit η(1) = g⁰, counit ε(gᵃ) = δ_{a,0},
 * multiplication gᵃgᵇ = gᵃ⁺ᵇ, comultiplication Δ(gᵃ) = Σ_h gᵃ⁺ʰ ⊗ g⁻ʰ.
 * Returns the matrix of each elementary piece (rows = output basis, columns = input basis).
 */
export function frobenius(n: number): Record<Piece, Mat> {
  const zeros = (r: number, c: number): Mat => Array.from({ length: r }, () => Array(c).fill(0));
  const eta = zeros(n, 1);
  eta[0][0] = 1;
  const eps = zeros(1, n);
  eps[0][0] = 1;
  const m = zeros(n, n * n);
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) m[(a + b) % n][a * n + b] = 1;
  const d = zeros(n * n, n);
  for (let a = 0; a < n; a++) for (let h = 0; h < n; h++) d[((a + h) % n) * n + ((n - h) % n)][a] = 1;
  return { birth: eta, death: eps, merge: m, split: d, tube: identity(n) };
}

/**
 * Glue a sequence of pieces top-to-bottom, each acting on the RIGHTMOST circles.
 * Returns circle counts at each level, the composite linear map Z(M), χ, and an error if a piece does not fit.
 */
export function glue(pieces: Piece[], n: number, start = 0) {
  const F = frobenius(n);
  const counts = [start];
  let k = start;
  let Z: Mat = identity(n ** k);
  let chi = 0;
  for (const p of pieces) {
    const P = PIECES[p];
    if (k < P.inn) return { counts, Z, chi, error: `${P.label} needs ${P.inn} circle${P.inn > 1 ? "s" : ""}` };
    const layer = kron(identity(n ** (k - P.inn)), F[p]);
    Z = matMul(layer, Z);
    k = k - P.inn + P.out;
    chi += P.chi;
    counts.push(k);
  }
  return { counts, Z, chi, error: null as string | null };
}

/** Closed genus-g surface as pieces: cup, (split, merge)^g, cap. */
export const genusPieces = (g: number): Piece[] => ["birth", ...Array.from({ length: g }, () => ["split", "merge"] as Piece[]).flat(), "death"];

/** q-integer [k]_q = (qᵏ − q⁻ᵏ)/(q − q⁻¹) (real q > 0; tends to k as q → 1). */
export const qInt = (k: number, q: number) => (Math.abs(q - 1) < 1e-9 ? k : (q ** k - q ** -k) / (q - 1 / q));

/* ───────────────────────── Braids, Kauffman bracket, Jones ───────────────────────── */

/** A braid word: ±i means σᵢ^{±1} (strands i and i+1 cross; + = left strand passes over). */
export type Braid = number[];

/** Laurent polynomial: exponent → coefficient. */
export type Poly = Map<number, number>;
const padd = (p: Poly, e: number, c: number) => {
  const v = (p.get(e) ?? 0) + c;
  if (v === 0) p.delete(e);
  else p.set(e, v);
};
export const polyMul = (a: Poly, b: Poly): Poly => {
  const out: Poly = new Map();
  for (const [e1, c1] of a) for (const [e2, c2] of b) padd(out, e1 + e2, c1 * c2);
  return out;
};
export const polyEq = (a: Poly, b: Poly) => a.size === b.size && [...a].every(([e, c]) => b.get(e) === c);

/** Number of loops after smoothing every crossing; state bit 1 = B-smoothing. */
function loopsOf(word: Braid, strands: number, state: number) {
  const c = word.length;
  if (c === 0) return strands;
  const parent = Array.from({ length: strands * c }, (_, i) => i);
  const find = (x: number): number => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  const node = (j: number, t: number) => j + strands * (t % c);
  const join = (a: number, b: number) => {
    parent[find(a)] = find(b);
  };
  word.forEach((g, t) => {
    const i = Math.abs(g) - 1;
    for (let j = 0; j < strands; j++) if (j !== i && j !== i + 1) join(node(j, t), node(j, t + 1));
    const B = ((state >> t) & 1) === 1;
    // σᵢ: A-smoothing is vertical; σᵢ⁻¹: A-smoothing is horizontal.
    const vertical = (g > 0) !== B;
    if (vertical) {
      join(node(i, t), node(i, t + 1));
      join(node(i + 1, t), node(i + 1, t + 1));
    } else {
      join(node(i, t), node(i + 1, t));
      join(node(i, t + 1), node(i + 1, t + 1));
    }
  });
  let roots = 0;
  for (let x = 0; x < parent.length; x++) if (find(x) === x) roots++;
  return roots;
}

/** Kauffman bracket ⟨closure⟩ in A (⟨O⟩ = 1, d = −A² − A⁻²): Σ_states A^{#A − #B} d^{loops − 1}. */
export function kauffmanBracket(word: Braid, strands: number): Poly {
  const c = word.length;
  const d: Poly = new Map([
    [2, -1],
    [-2, -1],
  ]);
  const dPow: Poly[] = [new Map([[0, 1]])];
  const out: Poly = new Map();
  for (let s = 0; s < 1 << c; s++) {
    let b = 0;
    for (let t = 0; t < c; t++) b += (s >> t) & 1;
    const L = loopsOf(word, strands, s);
    while (dPow.length < L) dPow.push(polyMul(dPow[dPow.length - 1], d));
    for (const [e, k] of dPow[L - 1]) padd(out, e + (c - b) - b, k);
  }
  return out;
}

export const writhe = (word: Braid) => word.reduce((s, g) => s + Math.sign(g), 0);

/** Permutation cycles of the braid = number of components of its closure. */
export function components(word: Braid, strands: number) {
  const perm = Array.from({ length: strands }, (_, i) => i);
  for (const g of word) {
    const i = Math.abs(g) - 1;
    [perm[i], perm[i + 1]] = [perm[i + 1], perm[i]];
  }
  const seen = new Set<number>();
  let k = 0;
  for (let i = 0; i < strands; i++) {
    if (seen.has(i)) continue;
    k++;
    for (let j = i; !seen.has(j); j = perm[j]) seen.add(j);
  }
  return k;
}

/**
 * Jones polynomial of the braid closure: V = (−A³)^{−w}⟨D⟩ with A = t^{−1/4}.
 * Returned with exponents of t stored ×4 (key 4k means tᵏ, key 2 means t^{1/2}).
 */
export function jones(word: Braid, strands: number): Poly {
  const w = writhe(word);
  const f = polyMul(kauffmanBracket(word, strands), new Map([[-3 * w, w % 2 === 0 ? 1 : -1]]));
  const out: Poly = new Map();
  for (const [e, c] of f) out.set(-e, c); // A^e = t^{−e/4}
  return out;
}

/** Evaluate a Jones polynomial (exponents ×4) at t = e^{iφ}. */
export function jonesAt(V: Poly, phi: number): C {
  let s: C = [0, 0];
  for (const [e, c] of V) s = cadd(s, [c * Math.cos((phi * e) / 4), c * Math.sin((phi * e) / 4)]);
  return s;
}

const SUP: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "/": "ᐟ" };
/** TeX string for a polynomial in t whose exponents are stored ×4 (or ×1 with scale = 1, variable v). */
export function polyTex(p: Poly, v = "t", scale = 4) {
  const terms = [...p].sort((a, b) => a[0] - b[0]);
  if (!terms.length) return "0";
  return terms
    .map(([e, c], i) => {
      const ex = e / scale;
      const exTex = Number.isInteger(ex) ? String(ex) : `${e / (scale / 2)}/2`;
      const mono = e === 0 ? "" : ex === 1 ? v : `${v}^{${exTex}}`;
      const abs = Math.abs(c);
      const coef = mono && abs === 1 ? "" : String(abs);
      const sign = c < 0 ? "-" : i ? "+" : "";
      return `${sign}${coef}${mono}`;
    })
    .join("");
}
/** Plain-text version (Unicode superscripts) for screen readers and labels. */
export const polyText = (p: Poly, v = "t", scale = 4) =>
  polyTex(p, v, scale)
    .replace(/\^\{([^}]*)\}/g, (_, x: string) => [...x].map((ch) => SUP[ch] ?? ch).join(""))
    .replace(/-/g, " − ")
    .replace(/\+/g, " + ")
    .trim();

/** Named closures, recognised by their Jones polynomial. */
export const NAMED_BRAIDS: { name: string; word: Braid; strands: number }[] = [
  { name: "unknot", word: [], strands: 1 },
  { name: "trefoil", word: [1, 1, 1], strands: 2 },
  { name: "mirror trefoil", word: [-1, -1, -1], strands: 2 },
  { name: "figure-eight knot", word: [1, -2, 1, -2], strands: 3 },
  { name: "cinquefoil", word: [1, 1, 1, 1, 1], strands: 2 },
  { name: "mirror cinquefoil", word: [-1, -1, -1, -1, -1], strands: 2 },
  { name: "Hopf link", word: [1, 1], strands: 2 },
  { name: "mirror Hopf link", word: [-1, -1], strands: 2 },
  { name: "2-component unlink", word: [], strands: 2 },
  { name: "3-component unlink", word: [], strands: 3 },
  { name: "Solomon link", word: [1, 1, 1, 1], strands: 2 },
  { name: "mirror Solomon link", word: [-1, -1, -1, -1], strands: 2 },
  { name: "Borromean rings", word: [1, -2, 1, -2, 1, -2], strands: 3 },
];
let namedCache: { name: string; V: Poly }[] | null = null;
export function nameOf(V: Poly) {
  namedCache ??= NAMED_BRAIDS.map((b) => ({ name: b.name, V: jones(b.word, b.strands) }));
  return namedCache.find((x) => polyEq(x.V, V))?.name ?? null;
}

/** Unreduced Burau matrix of a braid word at numeric t (to check braid relations). */
export function burau(word: Braid, strands: number, t: number): Mat {
  let M = identity(strands);
  for (const g of word) {
    const i = Math.abs(g) - 1;
    const S = identity(strands);
    if (g > 0) {
      S[i][i] = 1 - t;
      S[i][i + 1] = t;
      S[i + 1][i] = 1;
      S[i + 1][i + 1] = 0;
    } else {
      S[i][i] = 0;
      S[i][i + 1] = 1;
      S[i + 1][i] = 1 / t;
      S[i + 1][i + 1] = 1 - 1 / t;
    }
    M = matMul(M, S);
  }
  return M;
}

/** Strand positions after each step (for drawing): perm[t][j] = original strand at slot j. */
export function braidSlots(word: Braid, strands: number) {
  const out = [Array.from({ length: strands }, (_, i) => i)];
  for (const g of word) {
    const p = out[out.length - 1].slice();
    const i = Math.abs(g) - 1;
    [p[i], p[i + 1]] = [p[i + 1], p[i]];
    out.push(p);
  }
  return out;
}

/** Mirror-symmetry Hodge numbers: the quintic threefold and its mirror swap h¹¹ ↔ h²¹; χ = 2(h¹¹ − h²¹). */
export const QUINTIC = { h11: 1, h21: 101 };
export const mirrorHodge = (h: { h11: number; h21: number }) => ({ h11: h.h21, h21: h.h11 });
export const cyEuler = (h: { h11: number; h21: number }) => 2 * (h.h11 - h.h21);
