// Discrete mathematics core: propositional logic, proofs, sets, relations, combinatorics.
// Pure functions only — visuals in components/visuals/discrete/* call these.

/* ───────────────────────── propositional logic ───────────────────────── */

export type Bin = "and" | "or" | "imp" | "iff" | "diff";
export type Prop = { k: "var"; n: string } | { k: "not"; a: Prop } | { k: Bin; a: Prop; b: Prop } | { k: "const"; v: boolean };

export class ParseError extends Error {
  constructor(
    message: string,
    public pos: number,
  ) {
    super(message);
  }
}

type Tok = { t: string; pos: number };

const TOKMAP: Record<string, string> = {
  "¬": "not", "~": "not", "!": "not",
  "∧": "and", "&": "and", "∩": "and",
  "∨": "or", "|": "or", "∪": "or",
  "→": "imp", "⇒": "imp", "->": "imp",
  "↔": "iff", "⇔": "iff", "<->": "iff",
  "\\": "diff", "−": "diff",
  "'": "comp", "ᶜ": "comp", "′": "comp",
  "(": "(", ")": ")", "⊤": "T", "⊥": "F",
};

function lex(src: string): Tok[] {
  const out: Tok[] = [];
  let i = 0;
  while (i < src.length) {
    const c = src[i];
    if (/\s/.test(c)) { i++; continue; }
    if (src.startsWith("<->", i)) { out.push({ t: "iff", pos: i }); i += 3; continue; }
    if (src.startsWith("->", i)) { out.push({ t: "imp", pos: i }); i += 2; continue; }
    if (TOKMAP[c]) { out.push({ t: TOKMAP[c], pos: i }); i++; continue; }
    if (/[A-Za-z]/.test(c)) { out.push({ t: "v:" + c, pos: i }); i++; continue; }
    throw new ParseError(`Unexpected "${c}"`, i);
  }
  return out;
}

/**
 * Parse a formula. Precedence (tightest first): ¬ / postfix complement ', ∧ (∩), ∨ (∪) and \ , →, ↔.
 * → is right-associative; the rest are left-associative. Single letters are variables (or sets).
 */
export function parseProp(src: string): Prop {
  const toks = lex(src);
  let i = 0;
  const peek = () => toks[i]?.t;
  const fail = (msg: string): never => {
    throw new ParseError(msg, toks[i]?.pos ?? src.length);
  };
  const atom = (): Prop => {
    const t = peek();
    let p: Prop;
    if (t === undefined) return fail("Formula ends too early");
    if (t === "not") { i++; return { k: "not", a: atom() }; }
    if (t === "(") {
      i++;
      p = iff();
      if (peek() !== ")") fail("Missing )");
      i++;
    } else if (t === "T" || t === "F") { i++; p = { k: "const", v: t === "T" }; }
    else if (t.startsWith("v:")) { i++; p = { k: "var", n: t.slice(2) }; }
    else return fail(`Unexpected ${t === ")" ? ")" : "operator"}`);
    while (peek() === "comp") { i++; p = { k: "not", a: p }; }
    return p;
  };
  const and = (): Prop => {
    let p = atom();
    while (peek() === "and") { i++; p = { k: "and", a: p, b: atom() }; }
    return p;
  };
  const or = (): Prop => {
    let p = and();
    while (peek() === "or" || peek() === "diff") {
      const k = peek() as "or" | "diff";
      i++;
      p = { k, a: p, b: and() };
    }
    return p;
  };
  const imp = (): Prop => {
    const p = or();
    if (peek() === "imp") { i++; return { k: "imp", a: p, b: imp() }; }
    return p;
  };
  const iff = (): Prop => {
    let p = imp();
    while (peek() === "iff") { i++; p = { k: "iff", a: p, b: imp() }; }
    return p;
  };
  const p = iff();
  if (i < toks.length) fail("Unexpected extra symbols");
  return p;
}

export function tryParse(src: string): { ok: true; p: Prop } | { ok: false; error: string; pos: number } {
  try {
    return { ok: true, p: parseProp(src) };
  } catch (e) {
    if (e instanceof ParseError) return { ok: false, error: e.message, pos: e.pos };
    throw e;
  }
}

const PREC: Record<Prop["k"], number> = { iff: 1, imp: 2, or: 3, diff: 3, and: 4, not: 5, var: 6, const: 6 };
const SYM = {
  logic: { and: "∧", or: "∨", imp: "→", iff: "↔", diff: "∧¬", not: "¬", T: "⊤", F: "⊥" },
  set: { and: "∩", or: "∪", imp: "→", iff: "↔", diff: "\\", not: "ᶜ", T: "U", F: "∅" },
};

/** Pretty-print with the fewest parentheses that re-parse to the same tree. */
export function show(p: Prop, style: "logic" | "set" = "logic"): string {
  const s = SYM[style];
  const wrap = (q: Prop, min: number) => (PREC[q.k] < min ? `(${show(q, style)})` : show(q, style));
  switch (p.k) {
    case "var": return p.n;
    case "const": return p.v ? s.T : s.F;
    case "not":
      return style === "set" ? `${wrap(p.a, 6)}ᶜ` : `¬${wrap(p.a, 5)}`;
    case "imp": return `${wrap(p.a, 3)} ${s.imp} ${wrap(p.b, 2)}`;
    case "iff": return `${wrap(p.a, 1)} ${s.iff} ${wrap(p.b, 2)}`;
    default: {
      const pr = PREC[p.k];
      return `${wrap(p.a, pr)} ${s[p.k]} ${wrap(p.b, pr + 1)}`;
    }
  }
}

export function varsOf(p: Prop, acc = new Set<string>()): string[] {
  if (p.k === "var") acc.add(p.n);
  else if (p.k === "not") varsOf(p.a, acc);
  else if (p.k !== "const") { varsOf(p.a, acc); varsOf(p.b, acc); }
  return [...acc].sort();
}

export type Env = Record<string, boolean>;

export function evalProp(p: Prop, env: Env): boolean {
  switch (p.k) {
    case "var": return !!env[p.n];
    case "const": return p.v;
    case "not": return !evalProp(p.a, env);
    case "and": return evalProp(p.a, env) && evalProp(p.b, env);
    case "or": return evalProp(p.a, env) || evalProp(p.b, env);
    case "diff": return evalProp(p.a, env) && !evalProp(p.b, env);
    case "imp": return !evalProp(p.a, env) || evalProp(p.b, env);
    case "iff": return evalProp(p.a, env) === evalProp(p.b, env);
  }
}

/** All 2ⁿ assignments in textbook order: first variable changes slowest, T before F. */
export function assignments(vars: string[]): Env[] {
  const n = vars.length;
  return Array.from({ length: 2 ** n }, (_, r) => Object.fromEntries(vars.map((v, j) => [v, ((r >> (n - 1 - j)) & 1) === 0])));
}

export function truthColumn(p: Prop, vars: string[]): boolean[] {
  return assignments(vars).map((e) => evalProp(p, e));
}

/** Truth column as "1"/"0" string in textbook row order. */
export const bits = (p: Prop, vars: string[]) => truthColumn(p, vars).map((b) => (b ? "1" : "0")).join("");

export function equivalent(p: Prop, q: Prop): boolean {
  const vs = [...new Set([...varsOf(p), ...varsOf(q)])].sort();
  return bits(p, vs) === bits(q, vs);
}

export const isTautology = (p: Prop) => truthColumn(p, varsOf(p)).every(Boolean);
export const isContradiction = (p: Prop) => !truthColumn(p, varsOf(p)).some(Boolean);

/** Semantic entailment: returns a counterexample (premises all true, conclusion false) or null if valid. */
export function counterexample(premises: Prop[], concl: Prop): Env | null {
  const vs = [...new Set([...premises.flatMap((p) => varsOf(p)), ...varsOf(concl)])].sort();
  for (const e of assignments(vs)) if (premises.every((p) => evalProp(p, e)) && !evalProp(concl, e)) return e;
  return null;
}

/** Negation normal form using only ∧, ∨ and negated variables (→, ↔, \ expanded). */
export function nnf(p: Prop, neg = false): Prop {
  switch (p.k) {
    case "var": return neg ? { k: "not", a: p } : p;
    case "const": return { k: "const", v: neg ? !p.v : p.v };
    case "not": return nnf(p.a, !neg);
    case "and": return { k: neg ? "or" : "and", a: nnf(p.a, neg), b: nnf(p.b, neg) };
    case "or": return { k: neg ? "and" : "or", a: nnf(p.a, neg), b: nnf(p.b, neg) };
    case "diff": return nnf({ k: "and", a: p.a, b: { k: "not", a: p.b } }, neg);
    case "imp": return nnf({ k: "or", a: { k: "not", a: p.a }, b: p.b }, neg);
    case "iff":
      return nnf({ k: "or", a: { k: "and", a: p.a, b: p.b }, b: { k: "and", a: { k: "not", a: p.a }, b: { k: "not", a: p.b } } }, neg);
  }
}

/** Switching circuit: AND = switches in series, OR = in parallel, ¬p = a switch that is closed when p is off. */
export type Circuit = { k: "sw"; v: string; neg: boolean } | { k: "const"; v: boolean } | { k: "ser" | "par"; parts: Circuit[] };

export function toCircuit(p: Prop): Circuit {
  const go = (q: Prop): Circuit => {
    if (q.k === "var") return { k: "sw", v: q.n, neg: false };
    if (q.k === "not" && q.a.k === "var") return { k: "sw", v: q.a.n, neg: true };
    if (q.k === "const") return q;
    if (q.k === "and" || q.k === "or") {
      const kind = q.k === "and" ? "ser" : "par";
      const parts = [go(q.a), go(q.b)].flatMap((c) => (c.k === kind ? c.parts : [c]));
      return { k: kind, parts };
    }
    throw new Error("not in NNF");
  };
  return go(nnf(p));
}

export function circuitClosed(c: Circuit, env: Env): boolean {
  if (c.k === "sw") return env[c.v] !== c.neg;
  if (c.k === "const") return c.v;
  return c.k === "ser" ? c.parts.every((x) => circuitClosed(x, env)) : c.parts.some((x) => circuitClosed(x, env));
}

/* ───────────────────────── proofs ───────────────────────── */

export type Rule = "MP" | "MT" | "HS" | "DS" | "AndI" | "AndE" | "OrI" | "AC" | "DA";

export const RULES: Record<Rule, { name: string; form: string; valid: boolean; arity: number }> = {
  MP: { name: "Modus ponens", form: "A, A → B ⊢ B", valid: true, arity: 2 },
  MT: { name: "Modus tollens", form: "A → B, ¬B ⊢ ¬A", valid: true, arity: 2 },
  HS: { name: "Chain (hyp. syllogism)", form: "A → B, B → C ⊢ A → C", valid: true, arity: 2 },
  DS: { name: "Disjunctive syllogism", form: "A ∨ B, ¬A ⊢ B", valid: true, arity: 2 },
  AndI: { name: "∧-introduction", form: "A, B ⊢ A ∧ B", valid: true, arity: 2 },
  AndE: { name: "∧-elimination", form: "A ∧ B ⊢ A (and B)", valid: true, arity: 1 },
  OrI: { name: "∨-introduction", form: "A, B ⊢ A ∨ B", valid: true, arity: 2 },
  AC: { name: "Affirming the consequent", form: "A → B, B ⊢ A ??", valid: false, arity: 2 },
  DA: { name: "Denying the antecedent", form: "A → B, ¬A ⊢ ¬B ??", valid: false, arity: 2 },
};

export const same = (p: Prop, q: Prop) => show(p) === show(q);
const isNegOf = (n: Prop, p: Prop) => (n.k === "not" && same(n.a, p)) || (p.k === "not" && same(p.a, n));
const negate = (p: Prop): Prop => (p.k === "not" ? p.a : { k: "not", a: p });

/**
 * Try a rule on the selected lines (order-insensitive). Returns the conclusions it produces,
 * or an error message. Fallacies (AC, DA) "succeed" syntactically but are flagged invalid:
 * the caller shows a counterexample from `counterexample`.
 */
export function applyRule(rule: Rule, sel: Prop[]): { ok: true; out: Prop[] } | { ok: false; msg: string } {
  const need = RULES[rule].arity;
  if (sel.length !== need) return { ok: false, msg: `${RULES[rule].name} needs ${need} line${need > 1 ? "s" : ""} selected.` };
  const [x, y] = sel;
  const pairs: [Prop, Prop][] = need === 2 ? [[x, y], [y, x]] : [];
  const find = (f: (a: Prop, b: Prop) => Prop | null) => {
    for (const [a, b] of pairs) {
      const r = f(a, b);
      if (r) return r;
    }
    return null;
  };
  let r: Prop | null = null;
  switch (rule) {
    case "MP": r = find((a, b) => (b.k === "imp" && same(b.a, a) ? b.b : null)); break;
    case "MT": r = find((a, b) => (a.k === "imp" && isNegOf(b, a.b) ? negate(a.a) : null)); break;
    case "HS": r = find((a, b) => (a.k === "imp" && b.k === "imp" && same(a.b, b.a) ? { k: "imp", a: a.a, b: b.b } : null)); break;
    case "DS": r = find((a, b) => (a.k === "or" ? (isNegOf(b, a.a) ? a.b : isNegOf(b, a.b) ? a.a : null) : null)); break;
    case "AndI": r = { k: "and", a: x, b: y }; break;
    case "OrI": r = { k: "or", a: x, b: y }; break;
    case "AndE": if (x.k === "and") return { ok: true, out: [x.a, x.b] }; return { ok: false, msg: "∧-elimination needs a line of the form A ∧ B." };
    case "AC": r = find((a, b) => (a.k === "imp" && same(a.b, b) ? a.a : null)); break;
    case "DA": r = find((a, b) => (a.k === "imp" && isNegOf(b, a.a) ? negate(a.b) : null)); break;
  }
  if (!r) return { ok: false, msg: `Those lines don't fit the pattern ${RULES[rule].form.replace(" ??", "")}.` };
  return { ok: true, out: [r] };
}

/* ───────────────────────── sets ───────────────────────── */

/** Region code for k sets: bit i set ⇔ the region lies inside set letters[i]. 0 = outside every set. */
export function regionsOf(p: Prop, letters: string[]): number[] {
  const out: number[] = [];
  for (let m = 0; m < 2 ** letters.length; m++) {
    const env = Object.fromEntries(letters.map((l, i) => [l, ((m >> i) & 1) === 1]));
    if (evalProp(p, env)) out.push(m);
  }
  return out;
}

export function regionName(m: number, letters: string[]): string {
  if (m === 0) return "outside every set";
  const ins = letters.filter((_, i) => (m >> i) & 1);
  if (ins.length === letters.length) return letters.length === 2 ? `in both ${ins.join(" and ")}` : `in all of ${ins.join(", ")}`;
  return `in ${ins.join(" and ")} only`;
}

/** Inclusion–exclusion check: |A ∪ B ∪ …| from region counts. */
export const unionSize = (counts: number[]) => counts.reduce((s, c, m) => (m ? s + c : s), 0);

/* ───────────────────────── relations & functions ───────────────────────── */

export type Arrow = [number, number];
const has = (arr: Arrow[], a: number, b: number) => arr.some(([x, y]) => x === a && y === b);

export function functionKind(nx: number, ny: number, arrows: Arrow[]) {
  const out = Array.from({ length: nx }, (_, i) => arrows.filter(([a]) => a === i).length);
  const inn = Array.from({ length: ny }, (_, j) => arrows.filter(([, b]) => b === j).length);
  const isFunction = out.every((c) => c === 1);
  const injective = isFunction && inn.every((c) => c <= 1);
  const surjective = isFunction && inn.every((c) => c >= 1);
  return { isFunction, injective, surjective, bijective: injective && surjective, out, inn };
}

export function relationProps(n: number, arrows: Arrow[]) {
  const idx = Array.from({ length: n }, (_, i) => i);
  const reflexive = idx.every((i) => has(arrows, i, i));
  const symmetric = arrows.every(([a, b]) => has(arrows, b, a));
  const antisymmetric = arrows.every(([a, b]) => a === b || !has(arrows, b, a));
  let transitive = true;
  let missing: Arrow | null = null;
  for (const [a, b] of arrows)
    for (const [c, d] of arrows)
      if (b === c && !has(arrows, a, d)) {
        transitive = false;
        missing ??= [a, d];
      }
  const equivalence = reflexive && symmetric && transitive;
  // classes: connected components (only meaningful for an equivalence relation)
  const cls: number[] = idx.map((i) => i);
  const root = (i: number): number => (cls[i] === i ? i : (cls[i] = root(cls[i])));
  for (const [a, b] of arrows) cls[root(a)] = root(b);
  const groups = new Map<number, number[]>();
  idx.forEach((i) => groups.set(root(i), [...(groups.get(root(i)) ?? []), i]));
  return { reflexive, symmetric, antisymmetric, transitive, equivalence, missing, classes: [...groups.values()] };
}

/* ───────────────────────── combinatorics ───────────────────────── */

export function factorial(n: number): number {
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
}
/** n!/(n−k)! ordered selections of k from n distinct things. */
export function perm(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r *= n - i;
  return r;
}
/** n choose k, exact for the sizes used here (n ≤ 60). */
export function nCk(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  k = Math.min(k, n - k);
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}

/** All k-element combinations of 0..n−1 in lexicographic order. */
export function combinations(n: number, k: number): number[][] {
  const out: number[][] = [];
  const cur: number[] = [];
  const go = (start: number) => {
    if (cur.length === k) { out.push([...cur]); return; }
    for (let i = start; i < n; i++) { cur.push(i); go(i + 1); cur.pop(); }
  };
  go(0);
  return out;
}

/** All orderings of the given items (Heap-free simple recursion, lexicographic). */
export function permutationsOf<T>(items: T[]): T[][] {
  if (items.length <= 1) return [items.slice()];
  return items.flatMap((x, i) => permutationsOf([...items.slice(0, i), ...items.slice(i + 1)]).map((r) => [x, ...r]));
}

export function pascalRow(n: number): number[] {
  return Array.from({ length: n + 1 }, (_, k) => nCk(n, k));
}

/** Row n of Pascal's triangle reduced mod m, built additively so it never overflows. */
export function pascalRowsMod(rows: number, m: number): number[][] {
  const out: number[][] = [[1 % m]];
  for (let n = 1; n < rows; n++) {
    const p = out[n - 1];
    out.push(Array.from({ length: n + 1 }, (_, k) => ((p[k - 1] ?? 0) + (p[k] ?? 0)) % m));
  }
  return out;
}

/** (a + b)ⁿ written out: e.g. n = 2 → "a^2 + 2ab + b^2" (TeX). */
export function binomialTex(n: number): string {
  if (n === 0) return "1";
  const pw = (v: string, e: number) => (e === 0 ? "" : e === 1 ? v : `${v}^{${e}}`);
  return pascalRow(n)
    .map((c, k) => `${c === 1 ? "" : c}${pw("a", n - k)}${pw("b", k)}`)
    .join(" + ");
}

/* ───────────────────────── pigeonhole ───────────────────────── */

/** Some box must hold at least ⌈n/m⌉ pigeons. */
export const pigeonMin = (n: number, m: number) => Math.ceil(n / m);

/** P(at least two of k people share a birthday), d equally likely days. */
export function birthdayProb(k: number, d = 365): number {
  let q = 1;
  for (let i = 0; i < k; i++) q *= (d - i) / d;
  return 1 - Math.max(0, q);
}

/* ───────────────────────── induction & infinity ───────────────────────── */

export const triangular = (n: number) => (n * (n + 1)) / 2;
export const sumOdd = (n: number) => n * n;

/** Cantor's diagonal: flip the i-th digit of the i-th row. */
export const diagonalFlip = (rows: number[][]) => rows.map((r, i) => 1 - (r[i] ?? 0));

/** Hilbert's hotel moves. "one": n → n+1, "k": n → n+k, "bus": n → 2n (frees every odd room). */
export function hotelMove(kind: "one" | "k" | "bus", room: number, k = 1): number {
  return kind === "one" ? room + 1 : kind === "k" ? room + k : 2 * room;
}
