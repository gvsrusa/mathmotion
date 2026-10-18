// Pure math for the L9 "modern frontiers" visuals: Langlands (elliptic curve ↔ modular form),
// p-adic numbers, HoTT loops/transport, a tiny Lean-style proof kernel, and the philosophy compass.

/* ───────────────────────── Langlands: 11a ↔ η(q)²η(q¹¹)² ───────────────────────── */

export function isPrime(n: number) {
  if (n < 2 || !Number.isInteger(n)) return false;
  for (let d = 2; d * d <= n; d++) if (n % d === 0) return false;
  return true;
}

export const primesUpTo = (n: number) => Array.from({ length: Math.max(0, n - 1) }, (_, i) => i + 2).filter(isPrime);

const mod = (a: number, m: number) => ((a % m) + m) % m;

/** Affine points (x, y) ∈ F_p² on y² + y = x³ − x² (Cremona 11a3, conductor 11), by brute force. */
export function curvePoints(p: number): [number, number][] {
  const pts: [number, number][] = [];
  for (let x = 0; x < p; x++) {
    const rhs = mod(x * x * x - x * x, p);
    for (let y = 0; y < p; y++) if (mod(y * y + y, p) === rhs) pts.push([x, y]);
  }
  return pts;
}

/** #E(F_p): affine points plus the point at infinity. */
export const countPoints = (p: number) => curvePoints(p).length + 1;

/** a_p = p + 1 − #E(F_p). */
export const ap = (p: number) => p + 1 - countPoints(p);

/** Coefficients c[0..N] of f(q) = q ∏_{n≥1} (1 − qⁿ)² (1 − q¹¹ⁿ)² = η(q)² η(q¹¹)². */
export function etaProductCoeffs(N: number): number[] {
  // start with q¹ and multiply by each factor, truncating at q^N
  let c = new Array(N + 1).fill(0);
  if (N >= 1) c[1] = 1;
  const mulOneMinus = (k: number) => {
    // c ← c · (1 − q^k)
    const out = c.slice();
    for (let i = N; i >= k; i--) out[i] -= c[i - k];
    c = out;
  };
  for (let n = 1; n <= N; n++) {
    mulOneMinus(n);
    mulOneMinus(n);
    if (11 * n <= N) {
      mulOneMinus(11 * n);
      mulOneMinus(11 * n);
    }
  }
  return c;
}

/* ─────────────────────────────── p-adic numbers ─────────────────────────────── */

/** v_p(n) for a non-zero integer n (Infinity for 0). */
export function valuation(n: number, p: number): number {
  if (n === 0) return Infinity;
  let v = 0;
  let m = Math.abs(n);
  while (m % p === 0) {
    m /= p;
    v++;
  }
  return v;
}

/** v_p of a rational a/b. */
export const valuationQ = (a: number, b: number, p: number) => (a === 0 ? Infinity : valuation(a, p) - valuation(b, p));

/** |a/b|_p = p^(−v_p(a/b)), with |0|_p = 0. */
export function padicNorm(a: number, p: number, b = 1): number {
  const v = valuationQ(a, b, p);
  return v === Infinity ? 0 : Math.pow(p, -v);
}

/** p-adic distance between integers: |a − b|_p. */
export const padicDist = (a: number, b: number, p: number) => padicNorm(a - b, p);

/** The first k base-p digits of n ∈ ℤ ⊂ ℤ_p, least significant first (negatives wrap: −1 = …(p−1)(p−1)). */
export function padicDigits(n: number, p: number, k: number): number[] {
  const m = mod(n, Math.pow(p, k));
  const d: number[] = [];
  let r = m;
  for (let i = 0; i < k; i++) {
    d.push(r % p);
    r = Math.floor(r / p);
  }
  return d;
}

/** Depth at which two integers' paths in the p-adic tree split (= v_p(a − b), capped at k). */
export const splitDepth = (a: number, b: number, p: number, k: number) => Math.min(k, valuation(a - b, p));

/* ───────────────────────── HoTT: loops in the circle ───────────────────────── */

/** A loop in S¹ as a word in "loop" / "loop⁻¹": +1 / −1 entries. Concatenation and inverse. */
export const concatLoops = (p: number[], q: number[]) => [...p, ...q];
export const invLoop = (p: number[]) => p.map((s) => -s).reverse();
/** Winding number: the integer the loop represents in π₁(S¹) ≅ ℤ. */
export const winding = (p: number[]) => p.reduce((a, b) => a + b, 0);
/** Cancel adjacent inverse pairs (each cancellation is a homotopy). */
export function reduceLoop(p: number[]): number[] {
  const out: number[] = [];
  for (const s of p) {
    if (out.length && out[out.length - 1] === -s) out.pop();
    else out.push(s);
  }
  return out;
}
/** Transport in the helix family over S¹ (fibre ℤ): along `loop` it adds 1, along loop⁻¹ it subtracts 1. */
export const transportHelix = (p: number[], start: number) => p.reduce((z, s) => z + s, start);

/* ─────────────────────────── a tiny Lean-style kernel ─────────────────────────── */

export type NatT = { k: "z" } | { k: "s"; a: NatT } | { k: "v"; n: string } | { k: "add"; a: NatT; b: NatT };
export const Z: NatT = { k: "z" };
export const S = (a: NatT): NatT => ({ k: "s", a });
export const V = (n: string): NatT => ({ k: "v", n });
export const Add = (a: NatT, b: NatT): NatT => ({ k: "add", a, b });
export const num = (n: number): NatT => (n === 0 ? Z : S(num(n - 1)));

export function showT(t: NatT): string {
  // closed numerals print as digits
  let n = 0;
  let u: NatT = t;
  while (u.k === "s") {
    n++;
    u = u.a;
  }
  if (u.k === "z") return String(n);
  switch (t.k) {
    case "v":
      return t.n;
    case "s":
      return t.a.k === "add" ? `succ (${showT(t.a)})` : `succ ${showT(t.a)}`;
    case "add": {
      const r = t.b.k === "add" || showT(t.b).startsWith("succ") ? `(${showT(t.b)})` : showT(t.b);
      const l = t.a.k === "s" && showT(t.a).startsWith("succ") ? `(${showT(t.a)})` : showT(t.a);
      return `${l} + ${r}`;
    }
    default:
      return "?";
  }
}

const eqT = (a: NatT, b: NatT): boolean =>
  a.k === b.k &&
  (a.k === "z" ||
    (a.k === "v" && a.n === (b as { n: string }).n) ||
    (a.k === "s" && eqT(a.a, (b as { a: NatT }).a)) ||
    (a.k === "add" && eqT(a.a, (b as { a: NatT }).a) && eqT(a.b, (b as { b: NatT }).b)));

/** Definitional unfolding of + by recursion on the right: n + 0 ⇝ n, n + succ m ⇝ succ (n + m). */
export function whnfNorm(t: NatT): NatT {
  switch (t.k) {
    case "z":
    case "v":
      return t;
    case "s":
      return S(whnfNorm(t.a));
    case "add": {
      const b = whnfNorm(t.b);
      if (b.k === "z") return whnfNorm(t.a);
      if (b.k === "s") return S(whnfNorm(Add(t.a, b.a)));
      return Add(whnfNorm(t.a), b);
    }
  }
}

/** Definitional equality (what `rfl` and the kernel accept). */
export const defEq = (a: NatT, b: NatT) => eqT(whnfNorm(a), whnfNorm(b));

const hasVar = (t: NatT): boolean => t.k === "v" || (t.k === "s" && hasVar(t.a)) || (t.k === "add" && (hasVar(t.a) || hasVar(t.b)));
const subst = (t: NatT, x: string, r: NatT): NatT =>
  t.k === "v" ? (t.n === x ? r : t) : t.k === "s" ? S(subst(t.a, x, r)) : t.k === "add" ? Add(subst(t.a, x, r), subst(t.b, x, r)) : t;
const occurs = (t: NatT, x: string): boolean => (t.k === "v" ? t.n === x : t.k === "s" ? occurs(t.a, x) : t.k === "add" ? occurs(t.a, x) || occurs(t.b, x) : false);

/** Rewrite the first (outermost, left-to-right) subterm matching `f` with its image. */
function rewriteFirst(t: NatT, f: (u: NatT) => NatT | null): NatT | null {
  const here = f(t);
  if (here) return here;
  if (t.k === "s") {
    const a = rewriteFirst(t.a, f);
    return a ? S(a) : null;
  }
  if (t.k === "add") {
    const a = rewriteFirst(t.a, f);
    if (a) return Add(a, t.b);
    const b = rewriteFirst(t.b, f);
    return b ? Add(t.a, b) : null;
  }
  return null;
}

export type Hyp = { name: string; l: NatT; r: NatT };
export type Goal = { vars: string[]; hyps: Hyp[]; l: NatT; r: NatT };
export type KState = { goals: Goal[]; sorry: boolean; fresh: number };
export type KTactic = "rfl" | "decide" | "induction" | "rw add_zero" | "rw add_succ" | "rw ih" | "sorry";
export const K_TACTICS: KTactic[] = ["rfl", "decide", "induction", "rw add_zero", "rw add_succ", "rw ih", "sorry"];
/** How each tactic is written in Lean 4 (for display). */
export const leanName: Record<KTactic, string> = {
  rfl: "rfl",
  decide: "decide",
  induction: "induction",
  "rw add_zero": "rw [Nat.add_zero]",
  "rw add_succ": "rw [Nat.add_succ]",
  "rw ih": "rw [ih]",
  sorry: "sorry",
};

export type KPuzzle = { id: string; label: string; l: NatT; r: NatT; vars: string[]; hint: string };
export const K_PUZZLES: KPuzzle[] = [
  { id: "two", label: "2 + 2 = 4", l: Add(num(2), num(2)), r: num(4), vars: [], hint: "No variables: the computer can just compute both sides." },
  { id: "add_zero", label: "n + 0 = n", l: Add(V("n"), Z), r: V("n"), vars: ["n"], hint: "+ is defined by n + 0 = n. That is true by definition." },
  { id: "zero_add", label: "0 + n = n", l: Add(Z, V("n")), r: V("n"), vars: ["n"], hint: "induction, then rfl, then rw [Nat.add_succ], then rw [ih]." },
  {
    id: "succ_add",
    label: "succ a + b = succ (a + b)",
    l: Add(S(V("a")), V("b")),
    r: S(Add(V("a"), V("b"))),
    vars: ["a", "b"],
    hint: "Induct on b (the right-hand argument, where + does its work).",
  },
];

/** A correct tactic script for each puzzle (used by the stepper's "watch" mode; tested). */
export const K_SOLUTIONS: Record<string, KTactic[]> = {
  two: ["decide"],
  add_zero: ["rfl"],
  zero_add: ["induction", "rfl", "rw add_succ", "rw ih"],
  succ_add: ["induction", "rfl", "rw add_succ", "rw ih", "rw add_succ"],
};

export const startK = (p: KPuzzle): KState => ({ goals: [{ vars: p.vars, hyps: [], l: p.l, r: p.r }], sorry: false, fresh: 0 });
export const showGoal = (g: Goal) => `${showT(g.l)} = ${showT(g.r)}`;

export type KResult = { ok: true; state: KState; msg: string } | { ok: false; msg: string };

/** Apply one tactic to the first goal. Wrong moves are refused with a reason, like Lean's error messages. */
export function kStep(st: KState, tac: KTactic): KResult {
  const [g, ...rest] = st.goals;
  if (!g) return { ok: false, msg: "no goals — the proof is already finished" };
  const close = (msg: string, extra: Partial<KState> = {}): KResult => ({ ok: true, state: { ...st, ...extra, goals: rest }, msg });
  const replace = (ng: Goal[], msg: string): KResult => ({ ok: true, state: { ...st, goals: [...ng, ...rest] }, msg });
  switch (tac) {
    case "rfl":
      return defEq(g.l, g.r)
        ? close("rfl: both sides compute to the same thing.")
        : { ok: false, msg: `rfl failed: ${showT(whnfNorm(g.l))} and ${showT(whnfNorm(g.r))} are not definitionally equal` };
    case "decide":
      if (hasVar(g.l) || hasVar(g.r)) return { ok: false, msg: "decide failed: the goal has a free variable, so there are infinitely many cases" };
      return defEq(g.l, g.r) ? close("decide: evaluated both sides — equal.") : { ok: false, msg: "decide: the statement is false" };
    case "induction": {
      // induct on the last variable that occurs in the goal (the one + recurses on)
      const x = [...g.vars].reverse().find((v) => occurs(g.l, v) || occurs(g.r, v));
      if (!x) return { ok: false, msg: "induction: no natural-number variable to induct on" };
      const k = st.fresh === 0 ? "k" : `k${st.fresh}`;
      const vars = [...g.vars.filter((v) => v !== x), k];
      const zero: Goal = { vars: g.vars.filter((v) => v !== x), hyps: g.hyps, l: subst(g.l, x, Z), r: subst(g.r, x, Z) };
      const succ: Goal = {
        vars,
        hyps: [...g.hyps, { name: "ih", l: subst(g.l, x, V(k)), r: subst(g.r, x, V(k)) }],
        l: subst(g.l, x, S(V(k))),
        r: subst(g.r, x, S(V(k))),
      };
      const r = replace([zero, succ], `induction on ${x}: case zero, and case succ ${k} with hypothesis ih.`);
      if (r.ok) r.state.fresh = st.fresh + 1;
      return r;
    }
    case "rw add_zero":
    case "rw add_succ":
    case "rw ih": {
      let f: (u: NatT) => NatT | null;
      if (tac === "rw add_zero") f = (u) => (u.k === "add" && u.b.k === "z" ? u.a : null);
      else if (tac === "rw add_succ") f = (u) => (u.k === "add" && u.b.k === "s" ? S(Add(u.a, u.b.a)) : null);
      else {
        const ih = [...g.hyps].reverse().find((h) => h.name === "ih");
        if (!ih) return { ok: false, msg: "unknown identifier 'ih' — there is no induction hypothesis here" };
        f = (u) => (eqT(u, ih.l) ? ih.r : null);
      }
      const l2 = rewriteFirst(g.l, f);
      const r2 = l2 ? g.r : rewriteFirst(g.r, f);
      if (!l2 && !r2) return { ok: false, msg: "rewrite failed: did not find an instance of the pattern in the goal" };
      const ng: Goal = { ...g, l: l2 ?? g.l, r: r2 ?? g.r };
      // like Lean, rw tries rfl afterwards (syntactic match only)
      if (eqT(ng.l, ng.r)) return close(`${leanName[tac]}: goal became ${showGoal(ng)}, closed by rfl.`);
      return replace([ng], `${leanName[tac]}: goal is now ${showGoal(ng)}.`);
    }
    case "sorry":
      return close("sorry: goal skipped (an IOU, not a proof).", { sorry: true });
  }
}

export type KernelVerdict = "open" | "accepted" | "rejected";
/** The kernel only accepts a finished proof with no `sorry` in it. */
export const kernelVerdict = (st: KState): KernelVerdict => (st.goals.length ? "open" : st.sorry ? "rejected" : "accepted");

/** Run a tactic script; returns the final state or the index of the first refused tactic. */
export function runScript(p: KPuzzle, script: KTactic[]): { state: KState; failedAt: number | null; verdict: KernelVerdict } {
  let st = startK(p);
  for (let i = 0; i < script.length; i++) {
    const r = kStep(st, script[i]);
    if (!r.ok) return { state: st, failedAt: i, verdict: "rejected" };
    st = r.state;
  }
  return { state: st, failedAt: null, verdict: kernelVerdict(st) };
}

/* ─────────────────────────── philosophy compass ─────────────────────────── */

export type School = "platonism" | "formalism" | "intuitionism" | "structuralism";
export const SCHOOLS: { id: School; label: string; x: number; y: number; who: string }[] = [
  // x: −1 invented … +1 discovered;  y: −1 constructive logic only … +1 classical logic, all of it
  { id: "platonism", label: "Platonism", x: 0.8, y: 0.75, who: "Plato, Gödel" },
  { id: "formalism", label: "Formalism", x: -0.75, y: 0.6, who: "Hilbert, Curry" },
  { id: "intuitionism", label: "Intuitionism", x: -0.55, y: -0.8, who: "Brouwer, Heyting" },
  { id: "structuralism", label: "Structuralism", x: 0.4, y: 0.15, who: "Benacerraf, Shapiro" },
];
/** +1 accepts, 0 neutral / "the question is mis-posed", −1 rejects. */
export type Stance = -1 | 0 | 1;
export type Statement = { id: string; text: string; stance: Record<School, Stance>; why: Record<School, string> };
export const STATEMENTS: Statement[] = [
  {
    id: "lem",
    text: "Every statement is either true or false (excluded middle), even if we never find out which.",
    stance: { platonism: 1, formalism: 1, intuitionism: -1, structuralism: 1 },
    why: {
      platonism: "Facts about numbers are already settled out there.",
      formalism: "It is an axiom of the classical game, so we may use it.",
      intuitionism: "True means proved. With no proof or disproof, neither holds yet.",
      structuralism: "Statements about a structure have determinate answers.",
    },
  },
  {
    id: "inf",
    text: "Completed infinite sets, like the set of all natural numbers, really exist.",
    stance: { platonism: 1, formalism: 0, intuitionism: -1, structuralism: 1 },
    why: {
      platonism: "ℕ exists as a finished object, independent of us.",
      formalism: "\"Exist\" just means an axiom (Infinity) lets us write it down.",
      intuitionism: "Infinity is only potential: we can always count one more, never finish.",
      structuralism: "The structure of ℕ exists; numbers are positions in it.",
    },
  },
  {
    id: "humans",
    text: "2 + 2 = 4 would still be true if no minds had ever existed.",
    stance: { platonism: 1, formalism: -1, intuitionism: -1, structuralism: 1 },
    why: {
      platonism: "Mathematical truth is timeless and mind-independent.",
      formalism: "Without people there are no symbols and no rules to follow.",
      intuitionism: "Mathematics is a construction of the mind.",
      structuralism: "Any system shaped like ℕ satisfies it, observed or not.",
    },
  },
  {
    id: "ch",
    text: "The continuum hypothesis has a definite answer, even though ZFC cannot decide it.",
    stance: { platonism: 1, formalism: -1, intuitionism: 0, structuralism: 0 },
    why: {
      platonism: "Gödel thought so: we just need better axioms to see it.",
      formalism: "ZFC + CH and ZFC + ¬CH are two consistent games. Neither is \"the\" truth.",
      intuitionism: "The question about arbitrary sets of reals is not even well-posed.",
      structuralism: "Depends on whether \"the\" universe of sets is one structure or many.",
    },
  },
  {
    id: "game",
    text: "Mathematics is a game played with symbols by fixed rules.",
    stance: { platonism: -1, formalism: 1, intuitionism: -1, structuralism: -1 },
    why: {
      platonism: "The symbols describe real objects; the rules are not arbitrary.",
      formalism: "Exactly. Meaning is optional; consistency is what matters.",
      intuitionism: "Symbols are only an imperfect record of mental constructions.",
      structuralism: "The rules describe structures, which is why they apply to the world.",
    },
  },
  {
    id: "construct",
    text: "To prove something exists, you must show how to build it.",
    stance: { platonism: -1, formalism: -1, intuitionism: 1, structuralism: 0 },
    why: {
      platonism: "A contradiction from non-existence is enough: it was there all along.",
      formalism: "Proof by contradiction is a legal move in the game.",
      intuitionism: "An existence proof must give a construction.",
      structuralism: "Either is fine; it depends which logic you study the structure in.",
    },
  },
];

/** Answers: +1 agree, −1 disagree, 0 unsure; missing = not answered. Score of a school = −Σ |answer − stance| (0 = perfect match). */
export function closestSchool(answers: Partial<Record<string, Stance>>): { school: School; scores: Record<School, number> } {
  const scores = { platonism: 0, formalism: 0, intuitionism: 0, structuralism: 0 } as Record<School, number>;
  for (const s of STATEMENTS) {
    const a = answers[s.id];
    if (a === undefined) continue;
    for (const sc of SCHOOLS) scores[sc.id] -= Math.abs(a - s.stance[sc.id]);
  }
  let best: School = "platonism";
  for (const sc of SCHOOLS) if (scores[sc.id] > scores[best]) best = sc.id;
  return { school: best, scores };
}

/** Map position for a set of answers: average of the school positions weighted by (score − min + ¼)². */
export function compassPoint(answers: Partial<Record<string, Stance>>): [number, number] {
  const { scores } = closestSchool(answers);
  const min = Math.min(...Object.values(scores));
  let wx = 0;
  let wy = 0;
  let w = 0;
  for (const sc of SCHOOLS) {
    const k = (scores[sc.id] - min + 0.25) ** 2;
    wx += k * sc.x;
    wy += k * sc.y;
    w += k;
  }
  return [wx / w, wy / w];
}
