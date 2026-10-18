// Pure helpers for the pre-algebra & equations package (order of operations, ratios, powers,
// scientific notation, irrationals, statistics, equations, systems, inequalities, |x|).

/* ───────────── Expression trees (order of operations) ───────────── */

export type Op = "+" | "-" | "*" | "/" | "^";
export type ExprNode =
  | { kind: "num"; value: number; paren?: boolean }
  | { kind: "op"; op: Op; left: ExprNode; right: ExprNode; paren?: boolean };

const RANK: Record<Op, number> = { "+": 1, "-": 1, "*": 2, "/": 2, "^": 3 };

/** Parse +, −, ×, ÷, ^ (right-assoc), parentheses and unary minus on numbers. Throws on bad input. */
export function parseExpr(src: string): ExprNode {
  const s = src.replace(/×|·/g, "*").replace(/÷/g, "/").replace(/−/g, "-").replace(/\s+/g, "");
  let i = 0;
  const peek = () => s[i];
  const expect = (c: string) => {
    if (s[i] !== c) throw new Error(`expected ${c} at ${i}`);
    i++;
  };
  function primary(): ExprNode {
    if (peek() === "(") {
      i++;
      const e = sum();
      expect(")");
      return { ...e, paren: true };
    }
    const m = /^\d+(\.\d+)?/.exec(s.slice(i));
    if (!m) throw new Error(`unexpected "${peek() ?? "end"}" at ${i}`);
    i += m[0].length;
    return { kind: "num", value: Number(m[0]) };
  }
  // unary minus binds looser than ^ (so −3^2 = −9) but tighter than × ÷
  function unary(): ExprNode {
    if (peek() !== "-") return power();
    i++;
    const p = unary();
    if (p.kind === "num" && !p.paren) return { kind: "num", value: -p.value };
    return { kind: "op", op: "*", left: { kind: "num", value: -1 }, right: p };
  }
  function power(): ExprNode {
    const base = primary();
    if (peek() === "^") {
      i++;
      return { kind: "op", op: "^", left: base, right: unary() };
    }
    return base;
  }
  function product(): ExprNode {
    let n = unary();
    while (peek() === "*" || peek() === "/") {
      const op = s[i++] as Op;
      n = { kind: "op", op, left: n, right: unary() };
    }
    return n;
  }
  function sum(): ExprNode {
    let n = product();
    while (peek() === "+" || peek() === "-") {
      const op = s[i++] as Op;
      n = { kind: "op", op, left: n, right: product() };
    }
    return n;
  }
  const tree = sum();
  if (i !== s.length) throw new Error(`unexpected "${s[i]}" at ${i}`);
  return tree;
}

export function applyOp(op: Op, a: number, b: number) {
  switch (op) {
    case "+": return a + b;
    case "-": return a - b;
    case "*": return a * b;
    case "/": return a / b;
    case "^": return a ** b;
  }
}

export function evalExpr(n: ExprNode): number {
  return n.kind === "num" ? n.value : applyOp(n.op, evalExpr(n.left), evalExpr(n.right));
}

/** Path ("L"/"R" string) of the node that order of operations evaluates next, or null when done.
 *  Among nodes whose children are both numbers: deepest inside parentheses first, then ^, then × ÷,
 *  then + −, ties broken left to right. */
export function nextStep(root: ExprNode): string | null {
  let best: { path: string; parens: number; rank: number; order: number } | null = null;
  let order = 0;
  const visit = (n: ExprNode, path: string, parens: number) => {
    if (n.kind === "num") return;
    const p = parens + (n.paren ? 1 : 0);
    visit(n.left, path + "L", p);
    const here = order++;
    if (n.left.kind === "num" && n.right.kind === "num") {
      const cand = { path, parens: p, rank: RANK[n.op], order: here };
      if (!best || cand.parens > best.parens || (cand.parens === best.parens && (cand.rank > best.rank || (cand.rank === best.rank && cand.order < best.order))))
        best = cand;
    }
    visit(n.right, path + "R", p);
  };
  visit(root, "", 0);
  return best ? (best as { path: string }).path : null;
}

export function nodeAt(root: ExprNode, path: string): ExprNode {
  let n = root;
  for (const c of path) {
    if (n.kind === "num") break;
    n = c === "L" ? n.left : n.right;
  }
  return n;
}

/** Replace the (ready) node at `path` by its value. */
export function reduceAt(root: ExprNode, path: string): ExprNode {
  if (path === "") {
    if (root.kind === "num") return root;
    // a parenthesised group that becomes a single number loses its brackets
    return { kind: "num", value: evalExpr(root) };
  }
  if (root.kind === "num") return root;
  return path[0] === "L"
    ? { ...root, left: reduceAt(root.left, path.slice(1)) }
    : { ...root, right: reduceAt(root.right, path.slice(1)) };
}

/** All intermediate expressions, from the start to the final number. */
export function allSteps(root: ExprNode): ExprNode[] {
  const out = [root];
  let cur = root;
  for (let p = nextStep(cur); p !== null; p = nextStep(cur)) out.push((cur = reduceAt(cur, p)));
  return out;
}

const SYM: Record<Op, string> = { "+": "+", "-": "−", "*": "×", "/": "÷", "^": "^" };
export const opSymbol = (op: Op) => SYM[op];
export const numStr = (v: number) => {
  const r = Math.round(v * 1e6) / 1e6;
  return String(r).replace("-", "−");
};

/** Infix text of a tree (keeps the user's parentheses). */
export function exprToString(n: ExprNode): string {
  const inner = n.kind === "num" ? (n.value < 0 ? `(${numStr(n.value)})` : numStr(n.value)) : `${exprToString(n.left)} ${SYM[n.op]} ${exprToString(n.right)}`;
  return n.paren && n.kind === "op" ? `(${inner})` : inner;
}

/** Evaluate strictly left to right, ignoring precedence (a common mistake) — used for "what if" contrasts. */
export function leftToRight(src: string): number {
  const toks = src.replace(/×/g, "*").replace(/÷/g, "/").replace(/\s+/g, "").match(/\d+(\.\d+)?|[+\-*/^]/g) ?? [];
  let acc = Number(toks[0]);
  for (let k = 1; k + 1 < toks.length; k += 2) acc = applyOp(toks[k] as Op, acc, Number(toks[k + 1]));
  return acc;
}

/* ───────────── Ratios ───────────── */

export function gcd(a: number, b: number): number {
  a = Math.abs(Math.round(a));
  b = Math.abs(Math.round(b));
  while (b) [a, b] = [b, a % b];
  return a;
}
/** Simplest whole-number form of a : b. */
export const simplestRatio = (a: number, b: number): [number, number] => {
  const g = gcd(a, b) || 1;
  return [a / g, b / g];
};
/** Missing fourth term of a/b = c/x. */
export const solveProportion = (a: number, b: number, c: number) => (b * c) / a;
export const unitRate = (amount: number, per: number) => amount / per;

/* ───────────── Powers, roots, scientific notation ───────────── */

/** x = m × 10^e with 1 ≤ |m| < 10 (m rounded to `digits` significant figures). */
export function toScientific(x: number, digits = 3): { m: number; e: number } {
  if (x === 0) return { m: 0, e: 0 };
  let e = Math.floor(Math.log10(Math.abs(x)));
  let m = Number((x / 10 ** e).toPrecision(digits));
  if (Math.abs(m) >= 10) {
    m /= 10;
    e += 1;
  }
  return { m, e };
}
export const fromScientific = (m: number, e: number) => m * 10 ** e;

/** Largest integer whose square is ≤ n (exact for n < 2^52). */
export function isqrt(n: number) {
  let r = Math.floor(Math.sqrt(n));
  while (r * r > n) r--;
  while ((r + 1) * (r + 1) <= n) r++;
  return r;
}
export const isPerfectSquare = (n: number) => n >= 0 && isqrt(n) ** 2 === n;
export const isPerfectCube = (n: number) => Math.round(Math.cbrt(n)) ** 3 === n;

/** Best fraction p/q (q fixed) to a target, and its error. */
export function bestWithDenominator(target: number, q: number) {
  const p = Math.round(target * q);
  return { p, q, error: Math.abs(p / q - target) };
}

/* ───────────── Statistics ───────────── */

export const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN);
export function median(xs: number[]) {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
}
/** All most-frequent values (ascending). Empty when every value occurs once (no mode). */
export function modes(xs: number[]) {
  const c = new Map<number, number>();
  for (const x of xs) c.set(x, (c.get(x) ?? 0) + 1);
  const top = Math.max(0, ...c.values());
  if (top <= 1 && xs.length > 1) return [];
  return [...c].filter(([, n]) => n === top).map(([v]) => v).sort((a, b) => a - b);
}
export const range = (xs: number[]) => (xs.length ? Math.max(...xs) - Math.min(...xs) : NaN);
/** Total torque about pivot p (Σ (x − p)); zero exactly when p is the mean. */
export const torque = (xs: number[], p: number) => xs.reduce((a, x) => a + (x - p), 0);

/** Pie slices: start/end angles (radians, clockwise from 12 o'clock) and share of the total. */
export function pieAngles(values: number[]) {
  const total = values.reduce((a, b) => a + Math.max(0, b), 0) || 1;
  let a = 0;
  return values.map((v) => {
    const share = Math.max(0, v) / total;
    const s = { start: a, end: a + share * 2 * Math.PI, share };
    a = s.end;
    return s;
  });
}

/* ───────────── Equations ───────────── */

/** Solve a·x + b = c·x + d. Returns x, or "all" (identity) / "none" (contradiction). */
export function solveLinear(a: number, b: number, c: number, d: number): number | "all" | "none" {
  if (a === c) return b === d ? "all" : "none";
  return (d - b) / (a - c);
}

/** Intersection of y = m1 x + b1 and y = m2 x + b2. */
export function intersect(m1: number, b1: number, m2: number, b2: number): { x: number; y: number } | "same" | "parallel" {
  if (m1 === m2) return b1 === b2 ? "same" : "parallel";
  const x = (b2 - b1) / (m1 - m2);
  return { x, y: m1 * x + b1 };
}

/** Solve a1x + b1y = c1, a2x + b2y = c2 by Cramer's rule (null if the determinant is 0). */
export function solve2x2(a1: number, b1: number, c1: number, a2: number, b2: number, c2: number) {
  const det = a1 * b2 - a2 * b1;
  if (det === 0) return null;
  return { x: (c1 * b2 - c2 * b1) / det, y: (a1 * c2 - a2 * c1) / det };
}

export type Rel = "<" | "<=" | ">" | ">=";
export const holds = (lhs: number, rel: Rel, rhs: number) =>
  rel === "<" ? lhs < rhs : rel === "<=" ? lhs <= rhs : rel === ">" ? lhs > rhs : lhs >= rhs;
/** Multiplying/dividing both sides by a negative number flips the sign. */
export const flip = (r: Rel): Rel => ({ "<": ">", "<=": ">=", ">": "<", ">=": "<=" } as const)[r];
export const relTex = (r: Rel) => ({ "<": "<", "<=": "\\le", ">": ">", ">=": "\\ge" })[r];
export const relText = (r: Rel) => ({ "<": "<", "<=": "≤", ">": ">", ">=": "≥" })[r];

/** Solve a·x + b (rel) c for x: returns the boundary and the relation for x. a ≠ 0. */
export function solveLinearIneq(a: number, b: number, rel: Rel, c: number): { bound: number; rel: Rel } {
  const bound = (c - b) / a;
  return { bound, rel: a < 0 ? flip(rel) : rel };
}

/* ───────────── Absolute value ───────────── */

export const distance = (a: number, b: number) => Math.abs(a - b);
/** Solutions of |x − c| = r. */
export function absSolutions(c: number, r: number): number[] {
  if (r < 0) return [];
  if (r === 0) return [c];
  return [c - r, c + r];
}

/** Quadrant of (x, y): 1–4, or 0 on an axis. */
export function quadrant(x: number, y: number) {
  if (x === 0 || y === 0) return 0;
  return x > 0 ? (y > 0 ? 1 : 4) : y > 0 ? 2 : 3;
}

/** m × 10^e written out in ordinary decimal form with thin-space digit groups, e.g. 0.000 001 2. */
export function expandDecimal(m: number, e: number): string {
  const neg = m < 0;
  const digits = String(Math.abs(m)).replace(".", "");
  const intLen = String(Math.floor(Math.abs(m))).length + e; // digits before the point
  let s: string;
  if (intLen <= 0) s = "0." + "0".repeat(-intLen) + digits;
  else if (intLen >= digits.length) s = digits + "0".repeat(intLen - digits.length);
  else s = digits.slice(0, intLen) + "." + digits.slice(intLen);
  const [ip, fp] = s.split(".");
  const g = ip.replace(/\B(?=(\d{3})+(?!\d))/g, " ");
  const f = fp ? "." + fp.replace(/(\d{3})(?=\d)/g, "$1 ") : "";
  return (neg ? "−" : "") + g + f;
}
