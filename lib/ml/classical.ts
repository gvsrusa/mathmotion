// Classical AI (L10, logic / constraints / planning / decisions): pure, dependency-free algorithms
// behind the SudokuPropagation, SatPhaseTransition, UnifyStepper, BlocksWorldPlanner,
// KnowledgeGraphExplorer and ExpectedUtilityTree visuals. Every function is deterministic
// (seeded RNG) so the visuals and the Vitest tests see the same numbers.

/* ─────────────────────────────── seeded RNG ─────────────────────────────── */

/** mulberry32: tiny seeded PRNG returning floats in [0, 1). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ═══════════════════════ 1. CSP: Sudoku, AC-3, search ═══════════════════════ */

/** Board shape: n×n grid split into boxes of br rows × bc columns (4 → 2×2, 6 → 2×3, 9 → 3×3). */
export type SudokuShape = { n: number; br: number; bc: number };
export function sudokuShape(n: number): SudokuShape {
  if (n === 4) return { n, br: 2, bc: 2 };
  if (n === 6) return { n, br: 2, bc: 3 };
  if (n === 9) return { n, br: 3, bc: 3 };
  throw new Error(`unsupported sudoku size ${n}`);
}

/** "53..7...." → numbers (0 = empty). Length must be a square of 4, 6 or 9. */
export function parseGrid(s: string): number[] {
  return [...s.replace(/\s/g, "")].map((c) =>
    c === "." || c === "0" ? 0 : Number(c),
  );
}

const peerCache = new Map<number, number[][]>();
/** For every cell, the other cells that share its row, column or box (the ≠ neighbours). */
export function peers(n: number): number[][] {
  const hit = peerCache.get(n);
  if (hit) return hit;
  const { br, bc } = sudokuShape(n);
  const out: number[][] = [];
  for (let i = 0; i < n * n; i++) {
    const r = Math.floor(i / n);
    const c = i % n;
    const set = new Set<number>();
    for (let k = 0; k < n; k++) {
      set.add(r * n + k);
      set.add(k * n + c);
    }
    const r0 = r - (r % br);
    const c0 = c - (c % bc);
    for (let a = 0; a < br; a++)
      for (let b = 0; b < bc; b++) set.add((r0 + a) * n + c0 + b);
    set.delete(i);
    out.push([...set].sort((x, y) => x - y));
  }
  peerCache.set(n, out);
  return out;
}

/** Bit masks: bit (v−1) set ⇔ value v still possible. */
export const full = (n: number) => (1 << n) - 1;
export const bitCount = (m: number) => {
  let c = 0;
  while (m) {
    m &= m - 1;
    c++;
  }
  return c;
};
export const maskValues = (m: number): number[] => {
  const out: number[] = [];
  for (let v = 1; m; v++, m >>= 1) if (m & 1) out.push(v);
  return out;
};
/** Value of a singleton mask, 0 otherwise. */
export const single = (m: number) =>
  m && !(m & (m - 1)) ? Math.log2(m) + 1 : 0;

export function initialDomains(grid: number[], n: number): number[] {
  return grid.map((v) => (v ? 1 << (v - 1) : full(n)));
}

/** One AC-3 deletion: value `value` left cell `cell` because neighbour `by` can only be `value`. */
export type Prune = { cell: number; by: number; value: number };
export type Ac3Result = {
  domains: number[];
  prunes: Prune[];
  /** arcs taken off the queue (each one a "revise" call) */
  revisions: number;
  /** false when some domain became empty */
  consistent: boolean;
  wiped?: number;
};

/**
 * AC-3 for the binary ≠ constraints of Sudoku. Arc (Xi, Xj) is revised by deleting every v ∈ Di
 * with no supporting w ∈ Dj, w ≠ v — for ≠ that happens only when Dj = {v}. When Di shrinks, every
 * arc (Xk, Xi) with k ≠ j is queued again. `queue` defaults to every arc.
 */
export function ac3(
  domains: number[],
  n: number,
  queue?: [number, number][],
): Ac3Result {
  const P = peers(n);
  const D = domains.slice();
  const q: [number, number][] = queue ? queue.slice() : [];
  if (!queue)
    for (let i = 0; i < D.length; i++) for (const j of P[i]) q.push([i, j]);
  const inQ = new Set(q.map(([a, b]) => a * 1000 + b));
  const prunes: Prune[] = [];
  let revisions = 0;
  let head = 0;
  while (head < q.length) {
    const [i, j] = q[head++];
    inQ.delete(i * 1000 + j);
    revisions++;
    const v = single(D[j]);
    if (!v || !(D[i] & (1 << (v - 1)))) continue;
    D[i] &= ~(1 << (v - 1));
    prunes.push({ cell: i, by: j, value: v });
    if (!D[i])
      return { domains: D, prunes, revisions, consistent: false, wiped: i };
    for (const k of P[i])
      if (k !== j && !inQ.has(k * 1000 + i)) {
        q.push([k, i]);
        inQ.add(k * 1000 + i);
      }
  }
  return { domains: D, prunes, revisions, consistent: true };
}

/** Arcs into the neighbours of `cell` — what AC-3 must re-check after `cell` changes. */
export const arcsFrom = (cell: number, n: number): [number, number][] =>
  peers(n)[cell].map((k) => [k, cell]);

export type SearchMode = "plain" | "forward" | "mac";
/** A frame of the search movie: what happened plus the domains right after it. */
export type SearchFrame = {
  kind: "start" | "assign" | "prune" | "fail" | "undo" | "solved";
  cell: number;
  value: number;
  depth: number;
  domains: number[];
};
export type SearchResult = {
  solved: boolean;
  solution?: number[];
  /** values tried (search-tree nodes) */
  nodes: number;
  backtracks: number;
  frames: SearchFrame[];
  /** hit the node limit before finishing */
  gaveUp: boolean;
};

/**
 * Backtracking search. "plain": fill cells left-to-right, try 1…n, check only against filled
 * peers. "forward": MRV (fewest values first) + forward checking (strike the value from each
 * peer). "mac": MRV + full AC-3 after every guess (maintaining arc consistency). Records up to
 * `maxFrames` frames for animation and gives up after `maxNodes` guesses.
 */
export function solveSudoku(
  grid: number[],
  n: number,
  mode: SearchMode,
  opt: { maxNodes?: number; maxFrames?: number } = {},
): SearchResult {
  const maxNodes = opt.maxNodes ?? 200000;
  const maxFrames = opt.maxFrames ?? 3000;
  const P = peers(n);
  const frames: SearchFrame[] = [];
  let nodes = 0;
  let backtracks = 0;
  let gaveUp = false;
  const rec = (
    kind: SearchFrame["kind"],
    cell: number,
    value: number,
    depth: number,
    D: number[],
  ) => {
    // the final "solved" frame is always kept, even past the cap
    if (frames.length < maxFrames || kind === "solved")
      frames.push({ kind, cell, value, depth, domains: D.slice() });
  };

  if (mode === "plain") {
    const g = grid.slice();
    const D0 = initialDomains(g, n);
    rec("start", -1, 0, 0, D0);
    const order = g.map((v, i) => (v ? -1 : i)).filter((i) => i >= 0);
    const ok = (i: number, v: number) => P[i].every((k) => g[k] !== v);
    const toDom = () => g.map((v) => (v ? 1 << (v - 1) : full(n)));
    // the givens must not clash
    if (g.some((v, i) => v && !ok(i, v)))
      return { solved: false, nodes, backtracks, frames, gaveUp };
    const go = (d: number): boolean => {
      if (d === order.length) return true;
      const i = order[d];
      for (let v = 1; v <= n; v++) {
        if (nodes >= maxNodes) {
          gaveUp = true;
          return false;
        }
        nodes++;
        if (!ok(i, v)) continue;
        g[i] = v;
        rec("assign", i, v, d + 1, toDom());
        if (go(d + 1)) return true;
        if (gaveUp) return false;
        g[i] = 0;
        backtracks++;
        rec("undo", i, v, d, toDom());
      }
      return false;
    };
    const solved = go(0);
    if (solved) rec("solved", -1, 0, order.length, toDom());
    return {
      solved,
      solution: solved ? g : undefined,
      nodes,
      backtracks,
      frames,
      gaveUp,
    };
  }

  // MRV + forward checking or MAC, on domains
  let D = initialDomains(grid, n);
  rec("start", -1, 0, 0, D);
  const first = ac3(D, n);
  if (!first.consistent)
    return { solved: false, nodes, backtracks, frames, gaveUp };
  for (const p of first.prunes.slice(0, 400)) {
    D = D.slice();
    D[p.cell] &= ~(1 << (p.value - 1));
    rec("prune", p.cell, p.value, 0, D);
  }
  D = first.domains;
  const go = (Din: number[], depth: number): number[] | null => {
    let best = -1;
    let bc = 99;
    for (let i = 0; i < Din.length; i++) {
      const c = bitCount(Din[i]);
      if (c > 1 && c < bc) {
        bc = c;
        best = i;
      }
    }
    if (best < 0) return Din;
    for (const v of maskValues(Din[best])) {
      if (nodes >= maxNodes) {
        gaveUp = true;
        return null;
      }
      nodes++;
      let Dn = Din.slice();
      Dn[best] = 1 << (v - 1);
      rec("assign", best, v, depth + 1, Dn);
      let ok = true;
      if (mode === "forward") {
        for (const k of P[best])
          if (Dn[k] & (1 << (v - 1))) {
            Dn[k] &= ~(1 << (v - 1));
            if (!Dn[k]) {
              ok = false;
              rec("fail", k, v, depth + 1, Dn);
              break;
            }
          }
        if (ok) {
          // a forward-checked board can still hold two equal singletons; reject those
          for (let i = 0; i < Dn.length && ok; i++) {
            const s = single(Dn[i]);
            if (s) for (const k of P[i]) if (Dn[k] === Dn[i]) ok = false;
          }
          if (!ok) rec("fail", best, v, depth + 1, Dn);
        }
      } else {
        const r = ac3(Dn, n, arcsFrom(best, n));
        let cur = Dn;
        for (const p of r.prunes) {
          cur = cur.slice();
          cur[p.cell] &= ~(1 << (p.value - 1));
          rec("prune", p.cell, p.value, depth + 1, cur);
        }
        Dn = r.domains;
        if (!r.consistent) {
          ok = false;
          rec("fail", r.wiped ?? best, v, depth + 1, Dn);
        }
      }
      if (ok) {
        const res = go(Dn, depth + 1);
        if (res) return res;
        if (gaveUp) return null;
      }
      backtracks++;
      rec("undo", best, v, depth, Din);
    }
    return null;
  };
  const res = go(D, 0);
  if (res) rec("solved", -1, 0, 0, res);
  return {
    solved: !!res,
    solution: res ? res.map(single) : undefined,
    nodes,
    backtracks,
    frames,
    gaveUp,
  };
}

/** Number of solutions, stopping at `limit` (2 is enough to test uniqueness). */
export function countSolutions(grid: number[], n: number, limit = 2): number {
  const P = peers(n);
  let count = 0;
  const go = (D: number[]) => {
    if (count >= limit) return;
    let best = -1;
    let bc = 99;
    for (let i = 0; i < D.length; i++) {
      const c = bitCount(D[i]);
      if (c === 0) return;
      if (c > 1 && c < bc) {
        bc = c;
        best = i;
      }
    }
    if (best < 0) {
      count++;
      return;
    }
    for (const v of maskValues(D[best])) {
      const Dn = D.slice();
      Dn[best] = 1 << (v - 1);
      const r = ac3(Dn, n, arcsFrom(best, n));
      if (r.consistent) go(r.domains);
      if (count >= limit) return;
    }
  };
  const r = ac3(initialDomains(grid, n), n);
  // reject givens that already clash
  if (grid.some((v, i) => v && P[i].some((k) => grid[k] === v))) return 0;
  if (r.consistent) go(r.domains);
  return count;
}

/** Hand-made puzzles (generated for MathMotion by a seeded script; each has exactly one solution). */
export const SUDOKUS = {
  /** 4×4 for beginners: AC-3 alone solves it */
  mini: "..1.3.........34",
  /** 9×9 that AC-3 alone solves, peeling one cell after another */
  easy: ".4.6...1.....1.8.419..24..59.2.4..5.........8531..87..87.561....1....487.........",
  /** 9×9 where AC-3 gets stuck and one guess finishes it */
  medium:
    "..7.......2...69..68.9.4.5..5....7..9...1.....7...8.4....185..3....9.42......7.8.",
  /** 9×9 where AC-3 stalls and search with MAC must guess */
  hard: "347...1...5.......8....36.5......3..4......96.7.2...4..2..8......5..14.87.4..6...",
};
export type SudokuId = keyof typeof SUDOKUS;

/* ═════════════════════ 2. SAT: DPLL and random 3-SAT ═════════════════════ */

/** Literal: +v means x_v, −v means ¬x_v (variables 1…n, DIMACS style). */
export type Cnf = { n: number; clauses: number[][] };

/** Random k-SAT: m clauses, each on k distinct variables with fair random signs. */
export function randomKSat(n: number, m: number, seed: number, k = 3): Cnf {
  const r = rng(seed);
  const clauses: number[][] = [];
  for (let c = 0; c < m; c++) {
    const vs = new Set<number>();
    while (vs.size < Math.min(k, n)) vs.add(1 + Math.floor(r() * n));
    clauses.push([...vs].map((v) => (r() < 0.5 ? -v : v)));
  }
  return { n, clauses };
}

/** assignment[v]: 1 true, −1 false, 0 unset */
export function clauseStatus(
  c: number[],
  a: ArrayLike<number>,
): "sat" | "unsat" | "open" | "unit" {
  let open = 0;
  for (const l of c) {
    const val = a[Math.abs(l)];
    if (!val) open++;
    else if (val > 0 === l > 0) return "sat";
  }
  return open === 0 ? "unsat" : open === 1 ? "unit" : "open";
}

export type DpllNode = {
  id: number;
  parent: number;
  /** branch variable and value tried (var 0 for the root) */
  v: number;
  val: boolean;
  depth: number;
  /** literals forced by unit propagation right after this branch */
  units: number[];
  /** literals set because they were pure */
  pures: number[];
  status: "open" | "conflict" | "sat";
  /** index of the clause found empty */
  conflict?: number;
};
export type DpllResult = {
  sat: boolean;
  model?: number[];
  decisions: number;
  propagations: number;
  nodes: DpllNode[];
  aborted: boolean;
};

/**
 * Davis–Putnam–Logemann–Loveland. After each decision: unit propagation (a clause with one
 * unset literal and the rest false forces that literal) and, optionally, pure-literal
 * elimination. Branches on the unset variable that appears most often in not-yet-satisfied
 * clauses (true first). Records the search tree (first `maxTree` nodes).
 */
export function dpll(
  cnf: Cnf,
  opt: {
    unit?: boolean;
    pure?: boolean;
    maxDecisions?: number;
    maxTree?: number;
    branch?: "frequent" | "ordered";
  } = {},
): DpllResult {
  const useUnit = opt.unit ?? true;
  const usePure = opt.pure ?? false;
  const maxDec = opt.maxDecisions ?? 1e6;
  const maxTree = opt.maxTree ?? 400;
  const { n, clauses } = cnf;
  const a = new Int8Array(n + 1);
  const nodes: DpllNode[] = [];
  let decisions = 0;
  let propagations = 0;
  let aborted = false;
  const trail: number[] = [];
  const set = (l: number) => {
    a[Math.abs(l)] = l > 0 ? 1 : -1;
    trail.push(Math.abs(l));
  };
  const undoTo = (len: number) => {
    while (trail.length > len) a[trail.pop()!] = 0;
  };
  /** returns index of an empty clause, −1 if none */
  const propagate = (units: number[], pures: number[]): number => {
    for (;;) {
      let changed = false;
      for (let ci = 0; ci < clauses.length; ci++) {
        const s = clauseStatus(clauses[ci], a);
        if (s === "unsat") return ci;
        if (s === "unit" && useUnit) {
          const l = clauses[ci].find((x) => !a[Math.abs(x)])!;
          set(l);
          units.push(l);
          propagations++;
          changed = true;
        }
      }
      if (!changed && usePure) {
        const pol = new Int8Array(n + 1);
        for (const c of clauses) {
          if (clauseStatus(c, a) === "sat") continue;
          for (const l of c) {
            const v = Math.abs(l);
            if (a[v]) continue;
            const s = l > 0 ? 1 : 2;
            pol[v] |= s;
          }
        }
        for (let v = 1; v <= n; v++)
          if (!a[v] && (pol[v] === 1 || pol[v] === 2)) {
            const l = pol[v] === 1 ? v : -v;
            set(l);
            pures.push(l);
            changed = true;
          }
      }
      if (!changed) return -1;
    }
  };
  const pick = (): number => {
    if (opt.branch === "ordered") {
      for (let v = 1; v <= n; v++) if (!a[v]) return v;
      return 0;
    }
    const cnt = new Int32Array(n + 1);
    for (const c of clauses) {
      if (clauseStatus(c, a) === "sat") continue;
      for (const l of c) if (!a[Math.abs(l)]) cnt[Math.abs(l)]++;
    }
    let best = 0;
    for (let v = 1; v <= n; v++)
      if (!a[v] && (best === 0 || cnt[v] > cnt[best])) best = v;
    return best;
  };
  const allSat = () => clauses.every((c) => clauseStatus(c, a) === "sat");

  const node = (
    parent: number,
    v: number,
    val: boolean,
    depth: number,
  ): DpllNode | null => {
    if (nodes.length >= maxTree) return null;
    const nd: DpllNode = {
      id: nodes.length,
      parent,
      v,
      val,
      depth,
      units: [],
      pures: [],
      status: "open",
    };
    nodes.push(nd);
    return nd;
  };

  const go = (
    parent: number,
    depth: number,
    units: number[],
    pures: number[],
    me: DpllNode | null,
  ): boolean => {
    const conflict = propagate(units, pures);
    if (me) {
      me.units = units.slice();
      me.pures = pures.slice();
    }
    if (conflict >= 0) {
      if (me) {
        me.status = "conflict";
        me.conflict = conflict;
      }
      return false;
    }
    if (allSat()) {
      if (me) me.status = "sat";
      return true;
    }
    const v = pick();
    if (!v) {
      // every variable set but some clause unsatisfied (only without unit propagation)
      if (me) me.status = "conflict";
      return false;
    }
    for (const val of [true, false]) {
      if (decisions >= maxDec) {
        aborted = true;
        return false;
      }
      decisions++;
      const mark = trail.length;
      set(val ? v : -v);
      const child = node(me ? me.id : parent, v, val, depth + 1);
      if (go(child ? child.id : -1, depth + 1, [], [], child)) return true;
      undoTo(mark);
      if (aborted) return false;
    }
    return false;
  };
  const root = node(-1, 0, true, 0)!;
  const sat = go(-1, 0, [], [], root);
  return {
    sat,
    model: sat ? Array.from(a) : undefined,
    decisions,
    propagations,
    nodes,
    aborted,
  };
}

/** Brute force over all 2ⁿ assignments (tests only; n ≤ 20). */
export function bruteSat(cnf: Cnf): boolean {
  const a = new Int8Array(cnf.n + 1);
  for (let m = 0; m < 1 << cnf.n; m++) {
    for (let v = 1; v <= cnf.n; v++) a[v] = m & (1 << (v - 1)) ? 1 : -1;
    if (cnf.clauses.every((c) => clauseStatus(c, a) === "sat")) return true;
  }
  return false;
}

export type PhasePoint = {
  ratio: number;
  pSat: number;
  medianDecisions: number;
  meanDecisions: number;
};
/** Run `trials` random 3-SAT instances at clause/variable ratio `ratio` with DPLL. */
export function phasePoint(
  n: number,
  ratio: number,
  trials: number,
  seed: number,
  branch: "frequent" | "ordered" = "ordered",
): PhasePoint {
  const ds: number[] = [];
  let sat = 0;
  for (let t = 0; t < trials; t++) {
    const r = dpll(
      randomKSat(n, Math.round(ratio * n), seed * 7919 + t * 104729 + n * 31),
      { maxTree: 0, branch },
    );
    if (r.sat) sat++;
    ds.push(r.decisions);
  }
  ds.sort((x, y) => x - y);
  const mid =
    ds.length % 2
      ? ds[(ds.length - 1) / 2]
      : (ds[ds.length / 2 - 1] + ds[ds.length / 2]) / 2;
  return {
    ratio,
    pSat: sat / trials,
    medianDecisions: mid,
    meanDecisions: ds.reduce((s, x) => s + x, 0) / ds.length,
  };
}

/* ═════════════════════ 3. First-order logic: unification ═════════════════════ */

/** Lowercase names are variables; Capitalised names are constants (no args) or functions. */
export type Term =
  { k: "var"; name: string } | { k: "fn"; name: string; args: Term[] };
export const V = (name: string): Term => ({ k: "var", name });
export const F = (name: string, ...args: Term[]): Term => ({
  k: "fn",
  name,
  args,
});

/** Parse "Likes(x, Cake(Ann))". Returns null on a syntax error. */
export function parseTerm(src: string): Term | null {
  const s = src.replace(/\s+/g, "");
  let i = 0;
  const ident = () => {
    const m = /^[A-Za-z_][A-Za-z0-9_]*/.exec(s.slice(i));
    if (!m) return null;
    i += m[0].length;
    return m[0];
  };
  const term = (): Term | null => {
    const name = ident();
    if (!name) return null;
    const isVar = /^[a-z]/.test(name);
    if (s[i] === "(") {
      if (isVar) return null;
      i++;
      const args: Term[] = [];
      for (;;) {
        const t = term();
        if (!t) return null;
        args.push(t);
        if (s[i] === ",") i++;
        else if (s[i] === ")") {
          i++;
          break;
        } else return null;
      }
      return { k: "fn", name, args };
    }
    return isVar ? { k: "var", name } : { k: "fn", name, args: [] };
  };
  const t = term();
  return t && i === s.length ? t : null;
}

export function showTerm(t: Term): string {
  return t.k === "var"
    ? t.name
    : t.args.length
      ? `${t.name}(${t.args.map(showTerm).join(", ")})`
      : t.name;
}
export const termEq = (a: Term, b: Term): boolean =>
  a.k === b.k &&
  a.name === b.name &&
  (a.k === "var" ||
    (b.k === "fn" &&
      a.args.length === b.args.length &&
      a.args.every((x, i) => termEq(x, b.args[i]))));
export const occurs = (x: string, t: Term): boolean =>
  t.k === "var" ? t.name === x : t.args.some((u) => occurs(x, u));
export const varsOfTerm = (t: Term, out = new Set<string>()): Set<string> => {
  if (t.k === "var") out.add(t.name);
  else t.args.forEach((u) => varsOfTerm(u, out));
  return out;
};
export type Subst = [string, Term][];
export function substitute(t: Term, x: string, by: Term): Term {
  return t.k === "var"
    ? t.name === x
      ? by
      : t
    : { k: "fn", name: t.name, args: t.args.map((u) => substitute(u, x, by)) };
}
/** Apply a (triangular, already-resolved) substitution. */
export function applySubst(t: Term, s: Subst): Term {
  return s.reduce((u, [x, by]) => substitute(u, x, by), t);
}

export type UnifyRule =
  | "delete"
  | "decompose"
  | "swap"
  | "eliminate"
  | "clash"
  | "occurs"
  | "cyclic"
  | "done";
export type UnifyStep = {
  rule: UnifyRule;
  /** the equation the rule acted on (absent for "done") */
  eq?: [Term, Term];
  /** equations still to solve after the step */
  todo: [Term, Term][];
  /** the answer so far */
  subst: Subst;
};

/**
 * Martelli–Montanari unification, one rule per step:
 * delete  t = t → drop it · decompose F(s₁…sₙ) = F(t₁…tₙ) → sᵢ = tᵢ · clash F(…) = G(…) → fail ·
 * swap  t = x (t not a variable) → x = t · occurs  x = t with x inside t → fail ·
 * eliminate  x = t → bind x ↦ t and replace x everywhere.
 * With `occursCheck: false` an equation x = F(…x…) is bound anyway (rule "cyclic") — the
 * answer then describes an infinite term, which is what Prolog does by default.
 */
export function unifySteps(
  a: Term,
  b: Term,
  opt: { occursCheck?: boolean } = {},
): { steps: UnifyStep[]; ok: boolean; subst: Subst; cyclic: boolean } {
  const oc = opt.occursCheck ?? true;
  let todo: [Term, Term][] = [[a, b]];
  let subst: Subst = [];
  const steps: UnifyStep[] = [];
  let cyclic = false;
  const push = (rule: UnifyRule, eq?: [Term, Term]) =>
    steps.push({ rule, eq, todo: todo.slice(), subst: subst.slice() });
  let guard = 0;
  while (todo.length && guard++ < 500) {
    const [s, t] = todo[0];
    const rest = todo.slice(1);
    if (termEq(s, t)) {
      todo = rest;
      push("delete", [s, t]);
    } else if (s.k === "fn" && t.k === "fn") {
      if (s.name !== t.name || s.args.length !== t.args.length) {
        push("clash", [s, t]);
        return { steps, ok: false, subst, cyclic };
      }
      todo = [...s.args.map((x, i) => [x, t.args[i]] as [Term, Term]), ...rest];
      push("decompose", [s, t]);
    } else if (s.k === "fn" && t.k === "var") {
      todo = [[t, s], ...rest];
      push("swap", [s, t]);
    } else if (s.k === "var") {
      if (occurs(s.name, t)) {
        if (oc) {
          push("occurs", [s, t]);
          return { steps, ok: false, subst, cyclic };
        }
        cyclic = true;
        subst = [...subst, [s.name, t]];
        todo = rest;
        push("cyclic", [s, t]);
        continue;
      }
      const x = s.name;
      todo = rest.map(([p, q]) => [substitute(p, x, t), substitute(q, x, t)]);
      subst = [
        ...subst.map(([y, u]) => [y, substitute(u, x, t)] as [string, Term]),
        [x, t],
      ];
      push("eliminate", [s, t]);
    }
  }
  push("done");
  return { steps, ok: true, subst, cyclic };
}

/** Unfold a cyclic binding x ↦ t(x) `depth` times, writing "…" for the rest. */
export function unfold(x: string, t: Term, depth: number): string {
  let cur: Term = V(x);
  for (let d = 0; d < depth; d++) cur = substitute(cur, x, t);
  return showTerm(cur).replace(new RegExp(`\\b${x}\\b`, "g"), "…");
}

/* ═════════════════════ 4. Classical planning: blocks world ═════════════════════ */

/** Stacks of blocks, bottom → top. Each block is a single capital letter. */
export type Blocks = string[][];
/** Move `block` (which must be clear) from `from` (a block or "Table") onto `to`. */
export type Move = { block: string; from: string; to: string };
export const TABLE = "Table";

export function cloneBlocks(s: Blocks): Blocks {
  return s.map((x) => x.slice());
}
/** Stacks sorted by bottom block: equal worlds get equal keys. */
export const blocksKey = (s: Blocks) =>
  s
    .filter((x) => x.length)
    .map((x) => x.join(""))
    .sort()
    .join("|");

/** STRIPS facts true in a world: On(b, x), OnTable(b), Clear(b). */
export function blockFacts(s: Blocks): string[] {
  const out: string[] = [];
  for (const st of s) {
    st.forEach((b, i) =>
      out.push(i === 0 ? `On(${b}, ${TABLE})` : `On(${b}, ${st[i - 1]})`),
    );
    if (st.length) out.push(`Clear(${st[st.length - 1]})`);
  }
  return out.sort();
}
/** Goal = every On fact of the goal picture (Clear is implied). */
export const goalFromBlocks = (s: Blocks) =>
  blockFacts(s).filter((f) => f.startsWith("On("));
export const holds = (s: Blocks, goal: string[]) => {
  const f = new Set(blockFacts(s));
  return goal.every((g) => f.has(g));
};
export function legalMoves(s: Blocks): Move[] {
  const tops = s
    .filter((x) => x.length)
    .map((x) => ({
      b: x[x.length - 1],
      under: x.length > 1 ? x[x.length - 2] : TABLE,
    }));
  const out: Move[] = [];
  for (const t of tops) {
    if (t.under !== TABLE) out.push({ block: t.b, from: t.under, to: TABLE });
    for (const u of tops)
      if (u.b !== t.b) out.push({ block: t.b, from: t.under, to: u.b });
  }
  return out;
}
export function applyMove(s: Blocks, m: Move): Blocks {
  const out = cloneBlocks(s).filter((x) => x.length);
  const si = out.findIndex((x) => x[x.length - 1] === m.block);
  if (si < 0) throw new Error(`${m.block} is not clear`);
  out[si].pop();
  if (m.to === TABLE) out.push([m.block]);
  else {
    const ti = out.findIndex((x) => x[x.length - 1] === m.to);
    if (ti < 0) throw new Error(`${m.to} is not clear`);
    out[ti].push(m.block);
  }
  return out.filter((x) => x.length);
}
/** STRIPS schema for a move (for display). */
export function strips(m: Move): {
  name: string;
  pre: string[];
  add: string[];
  del: string[];
} {
  if (m.to === TABLE)
    return {
      name: `MoveToTable(${m.block}, ${m.from})`,
      pre: [`On(${m.block}, ${m.from})`, `Clear(${m.block})`],
      add: [`On(${m.block}, ${TABLE})`, `Clear(${m.from})`],
      del: [`On(${m.block}, ${m.from})`],
    };
  const pre = [
    `On(${m.block}, ${m.from})`,
    `Clear(${m.block})`,
    `Clear(${m.to})`,
  ];
  const add = [`On(${m.block}, ${m.to})`];
  if (m.from !== TABLE) add.push(`Clear(${m.from})`);
  return {
    name: `Move(${m.block}, ${m.from}, ${m.to})`,
    pre,
    add,
    del: [`On(${m.block}, ${m.from})`, `Clear(${m.to})`],
  };
}

/** Goal On-facts not yet true — an admissible heuristic, since one move changes one On fact. */
export const unmetGoals = (s: Blocks, goal: string[]) => {
  const f = new Set(blockFacts(s));
  return goal.filter((g) => !f.has(g)).length;
};

export type PlanResult = {
  plan: Move[] | null;
  expanded: number;
  generated: number;
};
/** Breadth-first search, A* with the unmet-goals heuristic, or greedy best-first on it. */
export function planBlocks(
  start: Blocks,
  goal: string[],
  algo: "bfs" | "astar" | "greedy" = "astar",
  maxExpand = 200000,
): PlanResult {
  type N = { s: Blocks; g: number; f: number; path: Move[] };
  const h = (s: Blocks) => (algo === "bfs" ? 0 : unmetGoals(s, goal));
  const open: N[] = [{ s: start, g: 0, f: h(start), path: [] }];
  const best = new Map<string, number>([[blocksKey(start), 0]]);
  const closed = new Set<string>();
  let expanded = 0;
  let generated = 1;
  let tick = 0;
  const order = new Map<N, number>();
  order.set(open[0], tick++);
  while (open.length && expanded < maxExpand) {
    // pick lowest f (A*: g + h, greedy: h, BFS: g), ties → older first
    let bi = 0;
    const score = (x: N) => (algo === "greedy" ? x.f - x.g : x.f);
    for (let i = 1; i < open.length; i++) {
      const d = score(open[i]) - score(open[bi]);
      if (d < 0 || (d === 0 && order.get(open[i])! < order.get(open[bi])!))
        bi = i;
    }
    const cur = open.splice(bi, 1)[0];
    const k = blocksKey(cur.s);
    if (closed.has(k)) continue;
    closed.add(k);
    if (holds(cur.s, goal)) return { plan: cur.path, expanded, generated };
    expanded++;
    for (const m of legalMoves(cur.s)) {
      const ns = applyMove(cur.s, m);
      const nk = blocksKey(ns);
      const g = cur.g + 1;
      if (closed.has(nk) || (best.get(nk) ?? Infinity) <= g) continue;
      best.set(nk, g);
      const nn = { s: ns, g, f: g + h(ns), path: [...cur.path, m] };
      order.set(nn, tick++);
      open.push(nn);
      generated++;
    }
  }
  return { plan: null, expanded, generated };
}

/**
 * The "one goal at a time" planner: achieve each goal in order with BFS, ignoring the others,
 * and never revisit earlier goals. Returns the joined plan and which goals hold at the end —
 * on the Sussman anomaly some earlier goal is always undone.
 */
export function planOneGoalAtATime(
  start: Blocks,
  goal: string[],
): { plan: Move[]; final: Blocks; holding: boolean[] } {
  let s = start;
  const plan: Move[] = [];
  for (const g of goal) {
    const r = planBlocks(s, [g], "bfs");
    if (!r.plan) break;
    for (const m of r.plan) s = applyMove(s, m);
    plan.push(...r.plan);
  }
  const f = new Set(blockFacts(s));
  return { plan, final: s, holding: goal.map((g) => f.has(g)) };
}

/** Number of distinct blocks-world states with n labelled blocks (sets of ordered stacks). */
export function blocksStateCount(n: number): number {
  // Lah-number sum: Σ_k L(n,k) where L(n,k) = C(n−1,k−1) n!/k!
  const fact = (x: number): number => (x <= 1 ? 1 : x * fact(x - 1));
  const C = (a: number, b: number) => fact(a) / (fact(b) * fact(a - b));
  let s = 0;
  for (let k = 1; k <= n; k++) s += (C(n - 1, k - 1) * fact(n)) / fact(k);
  return s;
}

/* ═════════════════════ 5. Knowledge graphs: triples + rules ═════════════════════ */

export type Triple = [string, string, string];
export type KFact = {
  t: Triple;
  round: number;
  inferred: boolean;
  why?: string;
  from?: Triple[];
};
export const tripleKey = (t: Triple) => t.join("\u0001");

/**
 * Forward chaining to a fixpoint, round by round. Rules:
 *  R1 isA is transitive · R2 partOf is transitive · R3 friendOf is symmetric ·
 *  R4 property inheritance: (a isA b) ∧ (b p o) ⇒ (a p o) for p ∈ {can, cannot, has, eats, livesIn}.
 * With `defaults` on, inheritance of can/cannot is a *default*: an entity takes the verdict of
 * its nearest class that says anything about that ability, so an exception lower down wins.
 * With `defaults` off (plain monotonic logic) both verdicts flow down and `conflicts` lists every
 * entity that ends up with can o and cannot o.
 */
export const INHERITED = ["can", "cannot", "has", "eats", "livesIn"];
export function forwardChain(
  facts: Triple[],
  opt: { defaults?: boolean; maxRounds?: number } = {},
) {
  const defaults = opt.defaults ?? true;
  const maxRounds = opt.maxRounds ?? 20;
  const kb = new Map<string, KFact>();
  for (const t of facts)
    if (!kb.has(tripleKey(t)))
      kb.set(tripleKey(t), { t, round: 0, inferred: false });
  const has = (t: Triple) => kb.has(tripleKey(t));
  // distance from an entity up the isA ladder to each class (asserted edges only, BFS)
  const isaUp = new Map<string, string[]>();
  for (const [s, p, o] of facts)
    if (p === "isA") isaUp.set(s, [...(isaUp.get(s) ?? []), o]);
  const dist = (e: string) => {
    const d = new Map<string, number>([[e, 0]]);
    const q = [e];
    while (q.length) {
      const x = q.shift()!;
      for (const y of isaUp.get(x) ?? [])
        if (!d.has(y)) {
          d.set(y, d.get(x)! + 1);
          q.push(y);
        }
    }
    return d;
  };
  /** with defaults: does an entity's nearest verdict about ability o say `p`? */
  const verdict = (e: string, o: string): string | null => {
    const d = dist(e);
    let best: { p: string; d: number } | null = null;
    for (const [s, p, oo] of facts)
      if ((p === "can" || p === "cannot") && oo === o && d.has(s)) {
        const ds = d.get(s)!;
        if (!best || ds < best.d) best = { p, d: ds };
      }
    return best?.p ?? null;
  };
  for (let round = 1; round <= maxRounds; round++) {
    const cur = [...kb.values()].map((f) => f.t);
    const fresh: KFact[] = [];
    const add = (t: Triple, why: string, from: Triple[]) => {
      if (!has(t) && !fresh.some((f) => tripleKey(f.t) === tripleKey(t)))
        fresh.push({ t, round, inferred: true, why, from });
    };
    for (const a of cur) {
      const [s, p, o] = a;
      if (p === "friendOf")
        add([o, "friendOf", s], "friendship goes both ways", [a]);
      for (const b of cur) {
        if (b[0] !== o) continue;
        if (p === "isA" && b[1] === "isA")
          add([s, "isA", b[2]], "isA is transitive", [a, b]);
        if (p === "partOf" && b[1] === "partOf")
          add([s, "partOf", b[2]], "partOf is transitive", [a, b]);
        if (p === "isA" && INHERITED.includes(b[1])) {
          if (
            defaults &&
            (b[1] === "can" || b[1] === "cannot") &&
            verdict(s, b[2]) !== b[1]
          )
            continue;
          add([s, b[1], b[2]], `inherited from ${o}`, [a, b]);
        }
      }
    }
    if (!fresh.length) break;
    for (const f of fresh) kb.set(tripleKey(f.t), f);
  }
  const all = [...kb.values()];
  const conflicts = all
    .filter((f) => f.t[1] === "can" && has([f.t[0], "cannot", f.t[2]]))
    .map((f) => [f.t[0], f.t[2]] as [string, string]);
  return {
    facts: all,
    rounds: all.reduce((m, f) => Math.max(m, f.round), 0),
    conflicts,
  };
}

/** Basic graph pattern: patterns like ["?x", "isA", "Bird"]; returns every consistent binding. */
export function queryTriples(
  facts: Triple[],
  patterns: Triple[],
): Record<string, string>[] {
  let out: Record<string, string>[] = [{}];
  for (const pat of patterns) {
    const next: Record<string, string>[] = [];
    for (const b of out)
      for (const t of facts) {
        const nb = { ...b };
        let ok = true;
        for (let i = 0; i < 3 && ok; i++) {
          const p = pat[i];
          if (p.startsWith("?")) {
            if (p in nb) ok = nb[p] === t[i];
            else nb[p] = t[i];
          } else ok = p === t[i];
        }
        if (ok) next.push(nb);
      }
    out = next;
  }
  const seen = new Set<string>();
  return out.filter((b) => {
    const k = JSON.stringify(Object.entries(b).sort());
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
}

/** "?x isA Bird; ?x livesIn ?y" → patterns (null on a malformed pattern). */
export function parseQuery(src: string): Triple[] | null {
  const parts = src
    .split(/[;.\n]/)
    .map((p) => p.trim())
    .filter(Boolean);
  const pats = parts.map((p) => p.split(/\s+/));
  if (!pats.length || pats.some((p) => p.length !== 3)) return null;
  return pats as Triple[];
}

/* ═════════════════════ 6. Decision theory: expected utility ═════════════════════ */

export type DTree =
  | { kind: "leaf"; label: string; value: number }
  | {
      kind: "chance";
      label: string;
      branches: { label: string; p: number; node: DTree }[];
    }
  | {
      kind: "decision";
      label: string;
      options: { label: string; node: DTree }[];
    };

/** Attitude to risk: utility of an amount of coins x ≥ 0 (scaled so u(100) = 100). */
export type Attitude = "neutral" | "averse" | "seeking";
export function utility(x: number, att: Attitude): number {
  if (att === "neutral") return x;
  if (att === "averse") return 10 * Math.sqrt(Math.max(0, x));
  return (x * x) / 100;
}
export function inverseUtility(u: number, att: Attitude): number {
  if (att === "neutral") return u;
  if (att === "averse") return (u / 10) ** 2;
  return Math.sqrt(Math.max(0, u) * 100);
}

export type Rolled = { value: number; best?: number; children?: Rolled[] };
/** Fold back: leaves give u(value), chance nodes average, decision nodes take the max. */
export function rollback(t: DTree, att: Attitude = "neutral"): Rolled {
  if (t.kind === "leaf") return { value: utility(t.value, att) };
  if (t.kind === "chance") {
    const ch = t.branches.map((b) => rollback(b.node, att));
    return {
      value: ch.reduce((s, c, i) => s + t.branches[i].p * c.value, 0),
      children: ch,
    };
  }
  const ch = t.options.map((o) => rollback(o.node, att));
  let best = 0;
  ch.forEach((c, i) => {
    if (c.value > ch[best].value + 1e-12) best = i;
  });
  return { value: ch[best].value, best, children: ch };
}

/** P(rain | forecast) from a prior and a forecaster who is right with probability `acc` either way. */
export function forecastPosterior(pRain: number, acc: number) {
  const pSaysRain = pRain * acc + (1 - pRain) * (1 - acc);
  return {
    pSaysRain,
    rainIfSaysRain: pSaysRain ? (pRain * acc) / pSaysRain : 0,
    rainIfSaysSun: 1 - pSaysRain ? (pRain * (1 - acc)) / (1 - pSaysRain) : 0,
  };
}

/** Coins earned by the lemonade stand in each place and weather. */
export type Payoffs = {
  parkSun: number;
  parkRain: number;
  hallSun: number;
  hallRain: number;
};
export const LEMONADE: Payoffs = {
  parkSun: 100,
  parkRain: 10,
  hallSun: 50,
  hallRain: 50,
};

/** Decide park vs hall under rain chance pRain. */
export function lemonadeTree(
  pRain: number,
  pay: Payoffs = LEMONADE,
  cost = 0,
): DTree {
  const w = (sun: number, rain: number, p: number): DTree => ({
    kind: "chance",
    label: "weather",
    branches: [
      {
        label: "sun",
        p: 1 - p,
        node: { kind: "leaf", label: "", value: sun - cost },
      },
      {
        label: "rain",
        p,
        node: { kind: "leaf", label: "", value: rain - cost },
      },
    ],
  });
  return {
    kind: "decision",
    label: "where?",
    options: [
      { label: "park", node: w(pay.parkSun, pay.parkRain, pRain) },
      { label: "hall", node: w(pay.hallSun, pay.hallRain, pRain) },
    ],
  };
}

/** Look at a forecast (right with probability acc, costs `cost` coins) first, then decide. */
export function forecastTree(
  pRain: number,
  acc: number,
  cost: number,
  pay: Payoffs = LEMONADE,
): DTree {
  const post = forecastPosterior(pRain, acc);
  return {
    kind: "chance",
    label: "forecast",
    branches: [
      {
        label: "says sun",
        p: 1 - post.pSaysRain,
        node: lemonadeTree(post.rainIfSaysSun, pay, cost),
      },
      {
        label: "says rain",
        p: post.pSaysRain,
        node: lemonadeTree(post.rainIfSaysRain, pay, cost),
      },
    ],
  };
}

/** Expected value of the forecast: EU(look first, free) − EU(decide now), risk-neutral. */
export function valueOfInformation(
  pRain: number,
  acc: number,
  pay: Payoffs = LEMONADE,
): number {
  return (
    rollback(forecastTree(pRain, acc, 0, pay)).value -
    rollback(lemonadeTree(pRain, pay)).value
  );
}

/** Sure thing vs a coin flip: take `sure` coins, or 50/50 between `lo` and `hi`. */
export function gambleTree(sure: number, lo = 0, hi = 100, pHi = 0.5): DTree {
  return {
    kind: "decision",
    label: "choose",
    options: [
      { label: "sure", node: { kind: "leaf", label: "", value: sure } },
      {
        label: "flip",
        node: {
          kind: "chance",
          label: "coin",
          branches: [
            {
              label: "heads",
              p: pHi,
              node: { kind: "leaf", label: "", value: hi },
            },
            {
              label: "tails",
              p: 1 - pHi,
              node: { kind: "leaf", label: "", value: lo },
            },
          ],
        },
      },
    ],
  };
}

/** Sample one path through the tree following the best decisions; returns the leaf value reached. */
export function sampleOutcome(
  t: DTree,
  r: () => number,
  att: Attitude = "neutral",
): number {
  if (t.kind === "leaf") return t.value;
  if (t.kind === "decision")
    return sampleOutcome(t.options[rollback(t, att).best ?? 0].node, r, att);
  let u = r();
  for (const b of t.branches) {
    if (u < b.p) return sampleOutcome(b.node, r, att);
    u -= b.p;
  }
  return sampleOutcome(t.branches[t.branches.length - 1].node, r, att);
}
