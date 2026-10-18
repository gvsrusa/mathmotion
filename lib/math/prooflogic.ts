// A tiny Lean-flavoured tactic checker: propositional logic and equations of natural numbers
// (Peano addition, defined by n + 0 = n and n + succ m = succ (n + m)). Each tactic transforms
// the goal list and fills a hole in the proof term (Curry–Howard: proofs are programs).

export type Term = { k: "zero" } | { k: "succ"; t: Term } | { k: "add"; a: Term; b: Term } | { k: "v"; n: string };
export type Prop =
  | { k: "var"; n: string }
  | { k: "imp"; a: Prop; b: Prop }
  | { k: "and"; a: Prop; b: Prop }
  | { k: "or"; a: Prop; b: Prop }
  | { k: "eq"; l: Term; r: Term };

export type Hyp = { name: string; type: Prop | "ℕ" };
export type Goal = { id: number; hyps: Hyp[]; target: Prop };

export type PTerm =
  | { k: "hole"; g: number }
  | { k: "name"; s: string }
  | { k: "lam"; x: string; body: PTerm }
  | { k: "app"; f: string; args: PTerm[] }
  | { k: "pair"; a: PTerm; b: PTerm }
  | { k: "match"; h: string; x: string; y: string; body: PTerm }
  | { k: "inl"; t: PTerm }
  | { k: "inr"; t: PTerm }
  | { k: "elim"; h: string; x: string; a: PTerm; y: string; b: PTerm }
  | { k: "rec"; n: string; base: PTerm; m: string; ih: string; step: PTerm }
  | { k: "rw"; h: string; body: PTerm };

export type ProofState = { goals: Goal[]; term: PTerm; next: number };

export type Tactic =
  | { t: "intro" }
  | { t: "exact"; h: string }
  | { t: "apply"; h: string }
  | { t: "constructor" }
  | { t: "cases"; h: string }
  | { t: "left" }
  | { t: "right" }
  | { t: "rfl" }
  | { t: "unfold" }
  | { t: "induction"; n: string }
  | { t: "rw"; h: string };

// ---------- constructors & printing ----------
export const V = (n: string): Prop => ({ k: "var", n });
export const imp = (a: Prop, b: Prop): Prop => ({ k: "imp", a, b });
export const and = (a: Prop, b: Prop): Prop => ({ k: "and", a, b });
export const or = (a: Prop, b: Prop): Prop => ({ k: "or", a, b });
export const Z: Term = { k: "zero" };
export const S = (t: Term): Term => ({ k: "succ", t });
export const add = (a: Term, b: Term): Term => ({ k: "add", a, b });
export const tv = (n: string): Term => ({ k: "v", n });
export const eq = (l: Term, r: Term): Prop => ({ k: "eq", l, r });

export function showTerm(t: Term): string {
  switch (t.k) {
    case "zero": return "0";
    case "v": return t.n;
    case "succ": return `succ ${t.t.k === "zero" || t.t.k === "v" ? showTerm(t.t) : `(${showTerm(t.t)})`}`;
    case "add": return `${t.a.k === "add" ? `(${showTerm(t.a)})` : showTerm(t.a)} + ${t.b.k === "add" || t.b.k === "succ" ? `(${showTerm(t.b)})` : showTerm(t.b)}`;
  }
}
const prec = (p: Prop) => (p.k === "imp" ? 1 : p.k === "or" ? 2 : p.k === "and" ? 3 : 4);
export function showProp(p: Prop): string {
  const wrap = (q: Prop, min: number) => (prec(q) < min ? `(${showProp(q)})` : showProp(q));
  switch (p.k) {
    case "var": return p.n;
    case "eq": return `${showTerm(p.l)} = ${showTerm(p.r)}`;
    case "imp": return `${wrap(p.a, 2)} → ${wrap(p.b, 1)}`;
    case "or": return `${wrap(p.a, 3)} ∨ ${wrap(p.b, 2)}`;
    case "and": return `${wrap(p.a, 4)} ∧ ${wrap(p.b, 3)}`;
  }
}
export const showHyp = (h: Hyp) => `${h.name} : ${h.type === "ℕ" ? "ℕ" : showProp(h.type)}`;

const sameT = (a: Term, b: Term): boolean => JSON.stringify(a) === JSON.stringify(b);
export const sameP = (a: Prop, b: Prop): boolean => JSON.stringify(a) === JSON.stringify(b);

/** Definitional unfolding of +: n + 0 ⟶ n, n + succ m ⟶ succ (n + m). */
export function whnfAll(t: Term): Term {
  switch (t.k) {
    case "zero":
    case "v": return t;
    case "succ": return S(whnfAll(t.t));
    case "add": {
      const a = whnfAll(t.a);
      const b = whnfAll(t.b);
      if (b.k === "zero") return a;
      if (b.k === "succ") return S(whnfAll(add(a, b.t)));
      return add(a, b);
    }
  }
}
const substT = (t: Term, x: string, by: Term): Term =>
  t.k === "v" ? (t.n === x ? by : t) : t.k === "succ" ? S(substT(t.t, x, by)) : t.k === "add" ? add(substT(t.a, x, by), substT(t.b, x, by)) : t;
const substP = (p: Prop, x: string, by: Term): Prop => (p.k === "eq" ? eq(substT(p.l, x, by), substT(p.r, x, by)) : p);
const rewriteT = (t: Term, from: Term, to: Term): Term =>
  sameT(t, from) ? to : t.k === "succ" ? S(rewriteT(t.t, from, to)) : t.k === "add" ? add(rewriteT(t.a, from, to), rewriteT(t.b, from, to)) : t;
const containsT = (t: Term, s: Term): boolean => sameT(t, s) || (t.k === "succ" && containsT(t.t, s)) || (t.k === "add" && (containsT(t.a, s) || containsT(t.b, s)));

// ---------- proof terms ----------
function fill(t: PTerm, g: number, by: PTerm): PTerm {
  switch (t.k) {
    case "hole": return t.g === g ? by : t;
    case "name": return t;
    case "lam": return { ...t, body: fill(t.body, g, by) };
    case "app": return { ...t, args: t.args.map((a) => fill(a, g, by)) };
    case "pair": return { ...t, a: fill(t.a, g, by), b: fill(t.b, g, by) };
    case "match": return { ...t, body: fill(t.body, g, by) };
    case "inl":
    case "inr": return { ...t, t: fill(t.t, g, by) };
    case "elim": return { ...t, a: fill(t.a, g, by), b: fill(t.b, g, by) };
    case "rec": return { ...t, base: fill(t.base, g, by), step: fill(t.step, g, by) };
    case "rw": return { ...t, body: fill(t.body, g, by) };
  }
}
export function showPTerm(t: PTerm, focus?: number): string {
  const s = (u: PTerm) => showPTerm(u, focus);
  const atom = (u: PTerm) => (["hole", "name", "pair"].includes(u.k) ? s(u) : `(${s(u)})`);
  switch (t.k) {
    case "hole": return t.g === focus ? "?◆" : "?";
    case "name": return t.s;
    case "lam": return `fun ${t.x} => ${s(t.body)}`;
    case "app": return [t.f, ...t.args.map(atom)].join(" ");
    case "pair": return `⟨${s(t.a)}, ${s(t.b)}⟩`;
    case "match": return `match ${t.h} with ⟨${t.x}, ${t.y}⟩ => ${s(t.body)}`;
    case "inl": return `Or.inl ${atom(t.t)}`;
    case "inr": return `Or.inr ${atom(t.t)}`;
    case "elim": return `${t.h}.elim (fun ${t.x} => ${s(t.a)}) (fun ${t.y} => ${s(t.b)})`;
    case "rec": return `Nat.rec (motive := …) ${atom(t.base)} (fun ${t.m} ${t.ih} => ${s(t.step)}) ${t.n}`;
    case "rw": return `${t.h} ▸ ${atom(t.body)}`;
  }
}

export function startProof(target: Prop, vars: string[] = []): ProofState {
  return { goals: [{ id: 0, hyps: vars.map((n) => ({ name: n, type: "ℕ" as const })), target }], term: { k: "hole", g: 0 }, next: 1 };
}

const freshName = (g: Goal, base: string) => {
  const used = new Set(g.hyps.map((h) => h.name));
  if (!used.has(base)) return base;
  for (let i = 2; ; i++) if (!used.has(`${base}${i}`)) return `${base}${i}`;
};
const hypBase = (p: Prop) => (p.k === "var" ? `h${p.n}` : p.k === "imp" ? "himp" : p.k === "and" ? "hand" : p.k === "or" ? "hor" : "heq");

export type StepResult = { ok: true; state: ProofState; msg: string } | { ok: false; msg: string };

/** Apply one tactic to the first goal. */
export function step(st: ProofState, tac: Tactic): StepResult {
  const g = st.goals[0];
  if (!g) return { ok: false, msg: "No goals left: the proof is complete." };
  const rest = st.goals.slice(1);
  const T = g.target;
  const hyp = (n: string) => g.hyps.find((h) => h.name === n);
  let next = st.next;
  const newGoal = (hyps: Hyp[], target: Prop): Goal => ({ id: next++, hyps, target });
  const done = (goals: Goal[], by: PTerm, msg: string): StepResult => ({ ok: true, state: { goals: [...goals, ...rest], term: fill(st.term, g.id, by), next }, msg });

  switch (tac.t) {
    case "intro": {
      if (T.k !== "imp") return { ok: false, msg: "intro needs a goal of the form A → B." };
      const x = freshName(g, hypBase(T.a));
      const ng = newGoal([...g.hyps, { name: x, type: T.a }], T.b);
      return done([ng], { k: "lam", x, body: { k: "hole", g: ng.id } }, `Assume ${x} : ${showProp(T.a)}; now prove ${showProp(T.b)}.`);
    }
    case "exact": {
      const h = hyp(tac.h);
      if (!h || h.type === "ℕ") return { ok: false, msg: `No hypothesis ${tac.h}.` };
      if (!sameP(h.type, T)) return { ok: false, msg: `${tac.h} proves ${showProp(h.type)}, not ${showProp(T)}.` };
      return done([], { k: "name", s: tac.h }, `${tac.h} is exactly the goal. ✓`);
    }
    case "apply": {
      const h = hyp(tac.h);
      if (!h || h.type === "ℕ") return { ok: false, msg: `No hypothesis ${tac.h}.` };
      const premises: Prop[] = [];
      let c: Prop = h.type;
      while (!sameP(c, T) && c.k === "imp") {
        premises.push(c.a);
        c = c.b;
      }
      if (!sameP(c, T)) return { ok: false, msg: `The conclusion of ${tac.h} does not match ${showProp(T)}.` };
      if (!premises.length) return done([], { k: "name", s: tac.h }, `${tac.h} closes the goal. ✓`);
      const gs = premises.map((p) => newGoal(g.hyps, p));
      return done(gs, { k: "app", f: tac.h, args: gs.map((x) => ({ k: "hole", g: x.id })) }, `To use ${tac.h}, prove ${premises.map(showProp).join(" and ")}.`);
    }
    case "constructor": {
      if (T.k !== "and") return { ok: false, msg: "constructor (here) splits a goal A ∧ B." };
      const a = newGoal(g.hyps, T.a);
      const b = newGoal(g.hyps, T.b);
      return done([a, b], { k: "pair", a: { k: "hole", g: a.id }, b: { k: "hole", g: b.id } }, "Two goals: prove each half.");
    }
    case "cases": {
      const h = hyp(tac.h);
      if (!h || h.type === "ℕ" || (h.type.k !== "and" && h.type.k !== "or")) return { ok: false, msg: "cases needs a hypothesis A ∧ B or A ∨ B." };
      const others = g.hyps.filter((x) => x !== h);
      const ht = h.type;
      if (ht.k === "and") {
        const gx: Goal = { ...g, hyps: others };
        const x = freshName(gx, hypBase(ht.a));
        const y = freshName({ ...gx, hyps: [...others, { name: x, type: ht.a }] }, hypBase(ht.b));
        const ng = newGoal([...others, { name: x, type: ht.a }, { name: y, type: ht.b }], T);
        return done([ng], { k: "match", h: tac.h, x, y, body: { k: "hole", g: ng.id } }, `Unpack ${tac.h} into ${x} and ${y}.`);
      }
      if (ht.k !== "or") return { ok: false, msg: "cases needs A ∧ B or A ∨ B." };
      const x = freshName({ ...g, hyps: others }, hypBase(ht.a));
      const y = freshName({ ...g, hyps: others }, hypBase(ht.b));
      const ga = newGoal([...others, { name: x, type: ht.a }], T);
      const gb = newGoal([...others, { name: y, type: ht.b }], T);
      return done([ga, gb], { k: "elim", h: tac.h, x, a: { k: "hole", g: ga.id }, y, b: { k: "hole", g: gb.id } }, "Two cases: one for each side of ∨.");
    }
    case "left":
    case "right": {
      if (T.k !== "or") return { ok: false, msg: `${tac.t} needs a goal A ∨ B.` };
      const ng = newGoal(g.hyps, tac.t === "left" ? T.a : T.b);
      return done([ng], { k: tac.t === "left" ? "inl" : "inr", t: { k: "hole", g: ng.id } }, `Prove the ${tac.t} side.`);
    }
    case "rfl": {
      if (T.k !== "eq") return { ok: false, msg: "rfl proves equations a = a." };
      const l = whnfAll(T.l);
      const r = whnfAll(T.r);
      if (!sameT(l, r)) return { ok: false, msg: `Both sides compute to ${showTerm(l)} and ${showTerm(r)}: not the same.` };
      return done([], { k: "name", s: "rfl" }, "Both sides compute to the same thing. ✓");
    }
    case "unfold": {
      if (T.k !== "eq") return { ok: false, msg: "Nothing to unfold." };
      const t2 = eq(whnfAll(T.l), whnfAll(T.r));
      if (sameP(t2, T)) return { ok: false, msg: "The definition of + does not apply here (the right argument is not 0 or succ _)." };
      const ng = newGoal(g.hyps, t2);
      return done([ng], { k: "hole", g: ng.id }, "Unfold + using n + 0 = n and n + succ m = succ (n + m).");
    }
    case "induction": {
      const h = hyp(tac.n);
      if (!h || h.type !== "ℕ") return { ok: false, msg: `No natural number ${tac.n}.` };
      const others = g.hyps.filter((x) => x !== h);
      const m = freshName({ ...g, hyps: others }, "k");
      const ihT = substP(T, tac.n, tv(m));
      const base = newGoal(others, substP(T, tac.n, Z));
      const stepG = newGoal([...others, { name: m, type: "ℕ" }, { name: "ih", type: ihT }], substP(T, tac.n, S(tv(m))));
      return done(
        [base, stepG],
        { k: "rec", n: tac.n, base: { k: "hole", g: base.id }, m, ih: "ih", step: { k: "hole", g: stepG.id } },
        "Two goals: the case 0, and succ k assuming the claim for k (ih).",
      );
    }
    case "rw": {
      const h = hyp(tac.h);
      if (!h || h.type === "ℕ" || h.type.k !== "eq") return { ok: false, msg: "rw needs an equation hypothesis." };
      if (T.k !== "eq") return { ok: false, msg: "rw works on an equation goal here." };
      const { l, r } = h.type;
      if (!containsT(T.l, l) && !containsT(T.r, l)) return { ok: false, msg: `The goal has no ${showTerm(l)} to rewrite.` };
      const nl = rewriteT(T.l, l, r);
      const nr = rewriteT(T.r, l, r);
      const t2 = eq(nl, nr);
      if (sameT(whnfAll(nl), whnfAll(nr))) return done([], { k: "rw", h: tac.h, body: { k: "name", s: "rfl" } }, `Rewrite ${showTerm(l)} → ${showTerm(r)}; then rfl closes it. ✓`);
      const ng = newGoal(g.hyps, t2);
      return done([ng], { k: "rw", h: tac.h, body: { k: "hole", g: ng.id } }, `Rewrite ${showTerm(l)} → ${showTerm(r)}.`);
    }
  }
}

/** Run a list of tactics; stops at the first error. */
export function runTactics(st: ProofState, tacs: Tactic[]): { state: ProofState; error?: string } {
  let s = st;
  for (const t of tacs) {
    const r = step(s, t);
    if (!r.ok) return { state: s, error: r.msg };
    s = r.state;
  }
  return { state: s };
}

// ---------- semantics: models ----------
export function propVars(p: Prop, acc = new Set<string>()): string[] {
  if (p.k === "var") acc.add(p.n);
  else if (p.k !== "eq") {
    propVars(p.a, acc);
    propVars(p.b, acc);
  }
  return [...acc].sort();
}
export function evalProp(p: Prop, v: Record<string, boolean>): boolean {
  switch (p.k) {
    case "var": return !!v[p.n];
    case "imp": return !evalProp(p.a, v) || evalProp(p.b, v);
    case "and": return evalProp(p.a, v) && evalProp(p.b, v);
    case "or": return evalProp(p.a, v) || evalProp(p.b, v);
    case "eq": return true;
  }
}
/** Every valuation of the variables with the truth value of p (a tautology is true in every row). */
export function truthTable(p: Prop) {
  const vs = propVars(p);
  return Array.from({ length: 2 ** vs.length }, (_, i) => {
    const v = Object.fromEntries(vs.map((n, j) => [n, !((i >> (vs.length - 1 - j)) & 1)]));
    return { v, value: evalProp(p, v) };
  });
}
export function evalTerm(t: Term, env: Record<string, number>): number {
  switch (t.k) {
    case "zero": return 0;
    case "v": return env[t.n] ?? 0;
    case "succ": return evalTerm(t.t, env) + 1;
    case "add": return evalTerm(t.a, env) + evalTerm(t.b, env);
  }
}

export type Puzzle = { id: string; label: string; target: Prop; vars?: string[]; hint: string };
const p = V("p");
const q = V("q");
const r = V("r");
const n = tv("n");
export const PUZZLES: Puzzle[] = [
  { id: "id", label: "p → p", target: imp(p, p), hint: "intro, then exact." },
  { id: "mp", label: "p → (p → q) → q", target: imp(p, imp(imp(p, q), q)), hint: "intro twice, apply the implication, exact." },
  { id: "swap", label: "p ∧ q → q ∧ p", target: imp(and(p, q), and(q, p)), hint: "intro, cases, constructor, exact, exact." },
  { id: "orl", label: "p → p ∨ q", target: imp(p, or(p, q)), hint: "intro, left, exact." },
  { id: "trans", label: "(p → q) → (q → r) → p → r", target: imp(imp(p, q), imp(imp(q, r), imp(p, r))), hint: "intro ×3, apply the second, apply the first, exact." },
  { id: "add0", label: "n + 0 = n", target: eq(add(n, Z), n), vars: ["n"], hint: "rfl: this is the definition of +." },
  { id: "zeroadd", label: "0 + n = n", target: eq(add(Z, n), n), vars: ["n"], hint: "induction n; rfl; unfold; rw ih." },
];
