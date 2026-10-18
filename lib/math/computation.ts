// Pure core for the computation visuals: sorting traces, growth rates, Boolean circuits,
// finite automata, Turing machines and Gödel numbering. No React, no randomness except via `mulberry32`.
import { mulberry32 } from "./probability";

// ---------------------------------------------------------------- sorting

export type SortAlgo = "bubble" | "insertion" | "merge" | "quick";
export const SORT_ALGOS: SortAlgo[] = ["bubble", "insertion", "merge", "quick"];
export type InputKind = "random" | "sorted" | "reversed" | "nearly";

/** One frame per comparison: the array as it stands, the two indices compared, running counts. */
export type SortFrame = { a: number[]; hi: [number, number] | null; cmp: number; writes: number };

/** Values 1..n arranged as requested (seeded for "random" / "nearly"). */
export function makeArray(n: number, kind: InputKind, seed = 1): number[] {
  const a = Array.from({ length: n }, (_, i) => i + 1);
  if (kind === "sorted") return a;
  if (kind === "reversed") return a.reverse();
  const r = mulberry32(seed);
  if (kind === "nearly") {
    if (n < 2) return a;
    for (let k = 0; k < Math.max(1, Math.floor(n / 10)); k++) {
      const i = Math.floor(r() * (n - 1));
      [a[i], a[i + 1]] = [a[i + 1], a[i]];
    }
    return a;
  }
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/** Run `algo` on a copy of `input`. If `record`, keep a frame per comparison (plus a final frame). */
export function sortRun(algo: SortAlgo, input: number[], record = true): { frames: SortFrame[]; cmp: number; writes: number; sorted: number[] } {
  const a = input.slice();
  const frames: SortFrame[] = [];
  let cmp = 0;
  let writes = 0;
  const less = (i: number, j: number, x = a[i], y = a[j]) => {
    cmp++;
    if (record) frames.push({ a: a.slice(), hi: [i, j], cmp, writes });
    return x < y;
  };
  const swap = (i: number, j: number) => {
    [a[i], a[j]] = [a[j], a[i]];
    writes += 2;
  };
  const n = a.length;
  if (algo === "bubble") {
    for (let end = n - 1; end > 0; end--) {
      let swapped = false;
      for (let i = 0; i < end; i++)
        if (less(i + 1, i)) {
          swap(i, i + 1);
          swapped = true;
        }
      if (!swapped) break; // early exit: already sorted
    }
  } else if (algo === "insertion") {
    for (let i = 1; i < n; i++) for (let j = i; j > 0 && less(j, j - 1); j--) swap(j, j - 1);
  } else if (algo === "merge") {
    const rec = (lo: number, hi: number) => {
      if (hi - lo < 2) return;
      const mid = (lo + hi) >> 1;
      rec(lo, mid);
      rec(mid, hi);
      const left = a.slice(lo, mid);
      const right = a.slice(mid, hi);
      let i = 0,
        j = 0,
        k = lo;
      while (i < left.length && j < right.length) {
        // indices shown: where the two heads currently sit in the array
        if (less(lo + i, mid + j, right[j], left[i])) a[k++] = right[j++];
        else a[k++] = left[i++];
        writes++;
      }
      while (i < left.length) {
        a[k++] = left[i++];
        writes++;
      }
      while (j < right.length) {
        a[k++] = right[j++];
        writes++;
      }
    };
    rec(0, n);
  } else {
    // quicksort, Lomuto partition, last element as pivot
    const rec = (lo: number, hi: number) => {
      if (lo >= hi) return;
      let p = lo;
      for (let i = lo; i < hi; i++)
        if (less(i, hi)) {
          if (i !== p) swap(i, p);
          p++;
        }
      if (p !== hi) swap(p, hi);
      rec(lo, p - 1);
      rec(p + 1, hi);
    };
    rec(0, n - 1);
  }
  if (record) frames.push({ a: a.slice(), hi: null, cmp, writes });
  return { frames, cmp, writes, sorted: a };
}

/** Comparisons of `algo` on size-n inputs: mean over `trials` seeded random arrays (or the one fixed kind). */
export function meanComparisons(algo: SortAlgo, n: number, kind: InputKind = "random", trials = 5, seed = 7): number {
  if (kind === "sorted" || kind === "reversed") return sortRun(algo, makeArray(n, kind), false).cmp;
  let s = 0;
  for (let t = 0; t < trials; t++) s += sortRun(algo, makeArray(n, kind, seed + 31 * t + n), false).cmp;
  return s / trials;
}

// ---------------------------------------------------------------- growth rates

export type GrowthId = "1" | "logn" | "n" | "nlogn" | "n2" | "n3" | "2n" | "nfact";
export const GROWTH: { id: GrowthId; tex: string; label: string; f: (n: number) => number }[] = [
  { id: "1", tex: "1", label: "1", f: () => 1 },
  { id: "logn", tex: "\\log_2 n", label: "log n", f: (n) => Math.log2(Math.max(1, n)) },
  { id: "n", tex: "n", label: "n", f: (n) => n },
  { id: "nlogn", tex: "n\\log_2 n", label: "n log n", f: (n) => n * Math.log2(Math.max(1, n)) },
  { id: "n2", tex: "n^2", label: "n²", f: (n) => n * n },
  { id: "n3", tex: "n^3", label: "n³", f: (n) => n ** 3 },
  { id: "2n", tex: "2^n", label: "2ⁿ", f: (n) => 2 ** n },
  { id: "nfact", tex: "n!", label: "n!", f: (n) => factorial(n) },
];
export function factorial(n: number): number {
  let p = 1;
  for (let k = 2; k <= n; k++) p *= k;
  return p;
}
export const growth = (id: GrowthId, n: number) => GROWTH.find((g) => g.id === id)!.f(n);

/** Human time for `ops` operations at `rate` ops per second (default 10⁹). */
export function humanTime(ops: number, rate = 1e9): string {
  const s = ops / rate;
  if (!Number.isFinite(s)) return "forever";
  if (s < 1e-6) return `${+(s * 1e9).toPrecision(2)} ns`;
  if (s < 1e-3) return `${+(s * 1e6).toPrecision(2)} µs`;
  if (s < 1) return `${+(s * 1e3).toPrecision(2)} ms`;
  if (s < 60) return `${+s.toPrecision(2)} s`;
  if (s < 3600) return `${+(s / 60).toPrecision(2)} min`;
  if (s < 86400) return `${+(s / 3600).toPrecision(2)} h`;
  if (s < 3.156e7) return `${+(s / 86400).toPrecision(2)} days`;
  const y = s / 3.156e7;
  if (y < 1e6) return `${+y.toPrecision(2)} years`;
  return `${y.toExponential(1).replace("e+", "×10^")} years`;
}

// ---------------------------------------------------------------- Boolean circuits

export type GateType = "AND" | "OR" | "NOT" | "XOR" | "NAND" | "NOR" | "XNOR";
export const GATE_TYPES: GateType[] = ["AND", "OR", "NOT", "XOR", "NAND", "NOR", "XNOR"];
export const arity = (t: GateType) => (t === "NOT" ? 1 : 2);
export function gateEval(t: GateType, x: boolean, y = false): boolean {
  switch (t) {
    case "AND": return x && y;
    case "OR": return x || y;
    case "NOT": return !x;
    case "XOR": return x !== y;
    case "NAND": return !(x && y);
    case "NOR": return !(x || y);
    case "XNOR": return x === y;
  }
}

/** A wire source: an input name ("A") or a gate id ("g3"). null = unconnected (reads false). */
export type Src = string | null;
export type Gate = { id: string; type: GateType; col: number; row: number; ins: Src[] };
export type Circuit = { inputs: string[]; gates: Gate[]; outputs: { name: string; src: Src }[] };

/** Evaluate every node. Unconnected inputs read 0; cycles (not buildable in the UI) read 0. */
export function evalCircuit(c: Circuit, vals: Record<string, boolean>): Record<string, boolean> {
  const out: Record<string, boolean> = { ...vals };
  const byId = new Map(c.gates.map((g) => [g.id, g]));
  const busy = new Set<string>();
  const get = (s: Src): boolean => {
    if (s === null) return false;
    if (s in out) return out[s];
    const g = byId.get(s);
    if (!g || busy.has(s)) return false;
    busy.add(s);
    const v = gateEval(g.type, get(g.ins[0] ?? null), get(g.ins[1] ?? null));
    busy.delete(s);
    out[s] = v;
    return v;
  };
  for (const g of c.gates) get(g.id);
  for (const o of c.outputs) out[`out:${o.name}`] = get(o.src);
  return out;
}

/** All 2^k rows in binary counting order (first input = most significant bit). */
export function assignments(inputs: string[]): Record<string, boolean>[] {
  const k = inputs.length;
  return Array.from({ length: 2 ** k }, (_, r) => Object.fromEntries(inputs.map((n, i) => [n, ((r >> (k - 1 - i)) & 1) === 1])));
}

/** Truth table: one string of 0/1 per output, rows in counting order. */
export function truthTable(c: Circuit): string[] {
  const rows = assignments(c.inputs).map((v) => evalCircuit(c, v));
  return c.outputs.map((o) => rows.map((r) => (r[`out:${o.name}`] ? "1" : "0")).join(""));
}

export const CIRCUIT_PRESETS: Record<string, Circuit> = {
  blank: { inputs: ["A", "B"], gates: [], outputs: [{ name: "Q", src: null }] },
  halfAdder: {
    inputs: ["A", "B"],
    gates: [
      { id: "g1", type: "XOR", col: 0, row: 0, ins: ["A", "B"] },
      { id: "g2", type: "AND", col: 0, row: 2, ins: ["A", "B"] },
    ],
    outputs: [
      { name: "S", src: "g1" },
      { name: "C", src: "g2" },
    ],
  },
  fullAdder: {
    inputs: ["A", "B", "Cin"],
    gates: [
      { id: "g1", type: "XOR", col: 0, row: 0, ins: ["A", "B"] },
      { id: "g2", type: "AND", col: 0, row: 3, ins: ["A", "B"] },
      { id: "g3", type: "XOR", col: 1, row: 0, ins: ["g1", "Cin"] },
      { id: "g4", type: "AND", col: 1, row: 1, ins: ["g1", "Cin"] },
      { id: "g5", type: "OR", col: 2, row: 2, ins: ["g4", "g2"] },
    ],
    outputs: [
      { name: "S", src: "g3" },
      { name: "Cout", src: "g5" },
    ],
  },
  deMorgan: {
    inputs: ["A", "B"],
    gates: [
      { id: "g1", type: "NAND", col: 0, row: 0, ins: ["A", "B"] },
      { id: "g2", type: "NOT", col: 0, row: 2, ins: ["A"] },
      { id: "g3", type: "NOT", col: 0, row: 3, ins: ["B"] },
      { id: "g4", type: "OR", col: 1, row: 2, ins: ["g2", "g3"] },
    ],
    outputs: [
      { name: "L", src: "g1" },
      { name: "R", src: "g4" },
    ],
  },
  nandOnly: {
    inputs: ["A", "B"],
    gates: [
      { id: "g1", type: "NAND", col: 0, row: 0, ins: ["A", "A"] },
      { id: "g2", type: "NAND", col: 0, row: 2, ins: ["B", "B"] },
      { id: "g3", type: "NAND", col: 1, row: 1, ins: ["g1", "g2"] },
    ],
    outputs: [{ name: "Q", src: "g3" }],
  },
};

// ---------------------------------------------------------------- finite automata

/** Deterministic or nondeterministic finite automaton. For a DFA every delta entry has exactly one target. */
export type Automaton = {
  states: { id: string; accept: boolean }[];
  alphabet: string[];
  start: string;
  /** delta[state][symbol] = list of next states ("" symbol = ε-move, NFA only) */
  delta: Record<string, Record<string, string[]>>;
  nfa?: boolean;
};

export function epsClosure(m: Automaton, set: Iterable<string>): Set<string> {
  const out = new Set(set);
  const stack = [...out];
  while (stack.length) {
    const s = stack.pop()!;
    for (const t of m.delta[s]?.[""] ?? [])
      if (!out.has(t)) {
        out.add(t);
        stack.push(t);
      }
  }
  return out;
}

/** Active-state sets after reading each prefix: trace[0] = start (closure), trace[k] after k symbols. */
export function runAutomaton(m: Automaton, input: string): string[][] {
  let cur = epsClosure(m, [m.start]);
  const trace = [[...cur].sort()];
  for (const ch of input) {
    const nxt = new Set<string>();
    for (const s of cur) for (const t of m.delta[s]?.[ch] ?? []) nxt.add(t);
    cur = epsClosure(m, nxt);
    trace.push([...cur].sort());
  }
  return trace;
}

export function accepts(m: Automaton, input: string): boolean {
  const last = runAutomaton(m, input).at(-1)!;
  return last.some((s) => m.states.find((x) => x.id === s)?.accept);
}

const dfa = (alphabet: string[], rows: [string, boolean, string[]][], start = rows[0][0]): Automaton => ({
  states: rows.map(([id, accept]) => ({ id, accept })),
  alphabet,
  start,
  delta: Object.fromEntries(rows.map(([id, , to]) => [id, Object.fromEntries(alphabet.map((a, i) => [a, [to[i]]]))])),
});

export const AUTOMATA: Record<string, Automaton> = {
  /** even number of 1s */
  even1s: dfa(["0", "1"], [
    ["even", true, ["even", "odd"]],
    ["odd", false, ["odd", "even"]],
  ]),
  /** binary numbers divisible by 3: state = value mod 3; reading b sends r → 2r + b */
  div3: dfa(["0", "1"], [
    ["r0", true, ["r0", "r1"]],
    ["r1", false, ["r2", "r0"]],
    ["r2", false, ["r1", "r2"]],
  ]),
  /** strings over {a, b} that end with "ab" */
  endsAb: dfa(["a", "b"], [
    ["q0", false, ["q1", "q0"]],
    ["q1", false, ["q1", "q2"]],
    ["q2", true, ["q1", "q0"]],
  ]),
  /** NFA guessing where the final "ab" starts */
  endsAbNfa: {
    nfa: true,
    alphabet: ["a", "b"],
    start: "s",
    states: [
      { id: "s", accept: false },
      { id: "p", accept: false },
      { id: "f", accept: true },
    ],
    delta: { s: { a: ["s", "p"], b: ["s"] }, p: { b: ["f"] }, f: {} },
  },
};

// ---------------------------------------------------------------- Turing machines

export type Move = "L" | "R" | "S";
/** rules["state,symbol"] = [write, move, next]. Halts when no rule applies or in a state listed in `halt`. */
export type TM = {
  start: string;
  halt: string[];
  rules: Record<string, [string, Move, string]>;
  blank: string;
  /** cell the head starts on (index into the input string) */
  head?: number | "end";
};
export type TMConfig = { tape: Map<number, string>; head: number; state: string; steps: number; halted: boolean; rule: string | null };

export function tmInit(m: TM, input: string): TMConfig {
  const tape = new Map<number, string>();
  [...input].forEach((c, i) => c !== m.blank && tape.set(i, c));
  const head = m.head === "end" ? Math.max(0, input.length - 1) : (m.head ?? 0);
  return { tape, head, state: m.start, steps: 0, halted: m.halt.includes(m.start), rule: null };
}

export function tmStep(m: TM, c: TMConfig): TMConfig {
  if (c.halted) return c;
  const sym = c.tape.get(c.head) ?? m.blank;
  const key = `${c.state},${sym}`;
  const r = m.rules[key];
  if (!r) return { ...c, halted: true, rule: null };
  const [w, mv, nx] = r;
  const tape = new Map(c.tape);
  if (w === m.blank) tape.delete(c.head);
  else tape.set(c.head, w);
  const head = c.head + (mv === "L" ? -1 : mv === "R" ? 1 : 0);
  return { tape, head, state: nx, steps: c.steps + 1, halted: m.halt.includes(nx), rule: key };
}

/** Run up to `limit` steps. `halted` false ⇒ still running when the limit hit. */
export function tmRun(m: TM, input: string, limit = 1000): TMConfig {
  let c = tmInit(m, input);
  while (!c.halted && c.steps < limit) c = tmStep(m, c);
  return c;
}

export function tapeString(m: TM, c: TMConfig): string {
  const keys = [...c.tape.keys()];
  if (!keys.length) return "";
  const lo = Math.min(...keys),
    hi = Math.max(...keys);
  let s = "";
  for (let i = lo; i <= hi; i++) s += c.tape.get(i) ?? m.blank;
  return s;
}
export const countSymbol = (c: TMConfig, sym = "1") => [...c.tape.values()].filter((v) => v === sym).length;

const R = (s: string): Record<string, [string, Move, string]> =>
  Object.fromEntries(
    s
      .trim()
      .split(/\s+/)
      .map((rule) => {
        // "state,read>write,move,next"
        const [lhs, rhs] = rule.split(">");
        const [w, mv, nx] = rhs.split(",");
        return [lhs, [w, mv as Move, nx]];
      }),
  );

export const TMS: Record<string, { m: TM; input: string; note: string }> = {
  increment: {
    note: "Binary +1: walk right to the end, then turn trailing 1s into 0s until a 0 (or blank) becomes 1.",
    input: "1011",
    m: {
      start: "right",
      halt: ["done"],
      blank: "_",
      rules: R(`right,0>0,R,right right,1>1,R,right right,_>_,L,carry
                carry,1>0,L,carry carry,0>1,S,done carry,_>1,S,done`),
    },
  },
  unaryAdd: {
    note: "Unary 3 + 2: turn the + into a 1, run to the end, erase one 1.",
    input: "111+11",
    m: {
      start: "scan",
      halt: ["done"],
      blank: "_",
      rules: R(`scan,1>1,R,scan scan,+>1,R,scan scan,_>_,L,erase erase,1>_,S,done`),
    },
  },
  palindrome: {
    note: "Palindromes over a, b: erase the first letter, remember it, erase a matching last letter, repeat.",
    input: "abba",
    m: {
      start: "start",
      halt: ["accept", "reject"],
      blank: "_",
      rules: R(`start,a>_,R,haveA start,b>_,R,haveB start,_>_,S,accept
                haveA,a>a,R,haveA haveA,b>b,R,haveA haveA,_>_,L,checkA
                haveB,a>a,R,haveB haveB,b>b,R,haveB haveB,_>_,L,checkB
                checkA,a>_,L,back checkA,b>b,S,reject checkA,_>_,S,accept
                checkB,b>_,L,back checkB,a>a,S,reject checkB,_>_,S,accept
                back,a>a,L,back back,b>b,L,back back,_>_,R,start`),
    },
  },
  bb2: {
    note: "2-state busy beaver: the most 1s any halting 2-state machine can write on a blank tape (4, in 6 steps).",
    input: "",
    m: { start: "A", halt: ["H"], blank: "0", rules: R(`A,0>1,R,B A,1>1,L,B B,0>1,L,A B,1>1,R,H`) },
  },
  bb3: {
    note: "3-state busy beaver: 6 ones, the most for 3 states (it takes 14 steps).",
    input: "",
    m: { start: "A", halt: ["H"], blank: "0", rules: R(`A,0>1,R,B A,1>1,R,H B,0>0,R,C B,1>1,R,B C,0>1,L,C C,1>1,L,A`) },
  },
  forever: {
    note: "This one never halts: it writes 1s to the right forever. A step limit is the only way to give up.",
    input: "",
    m: { start: "A", halt: ["H"], blank: "0", rules: R(`A,0>1,R,A`) },
  },
};

// ---------------------------------------------------------------- Gödel numbering

/** Symbol codes for a tiny arithmetic language (after Nagel & Newman). */
export const GODEL_SYMBOLS: { s: string; code: number; tex: string; meaning: string }[] = [
  { s: "¬", code: 1, tex: "\\neg", meaning: "not" },
  { s: "∨", code: 2, tex: "\\lor", meaning: "or" },
  { s: "⇒", code: 3, tex: "\\Rightarrow", meaning: "implies" },
  { s: "∃", code: 4, tex: "\\exists", meaning: "there is" },
  { s: "=", code: 5, tex: "=", meaning: "equals" },
  { s: "0", code: 6, tex: "0", meaning: "zero" },
  { s: "S", code: 7, tex: "S", meaning: "successor (+1)" },
  { s: "(", code: 8, tex: "(", meaning: "open" },
  { s: ")", code: 9, tex: ")", meaning: "close" },
  { s: "+", code: 11, tex: "+", meaning: "plus" },
  { s: "×", code: 12, tex: "\\times", meaning: "times" },
  { s: "x", code: 13, tex: "x", meaning: "a variable" },
];

export function primes(k: number): number[] {
  const out: number[] = [];
  for (let n = 2; out.length < k; n++) if (out.every((p) => n % p !== 0)) out.push(n);
  return out;
}

/** Gödel number of a symbol string: 2^c1 · 3^c2 · 5^c3 · … (BigInt, exact). */
export function godelNumber(symbols: string[]): bigint {
  const ps = primes(symbols.length);
  let g = 1n;
  symbols.forEach((s, i) => {
    const code = GODEL_SYMBOLS.find((x) => x.s === s)?.code;
    if (code === undefined) throw new Error(`unknown symbol ${s}`);
    g *= BigInt(ps[i]) ** BigInt(code);
  });
  return g;
}

/** Inverse of godelNumber: read prime exponents in order until one is 0. Returns null if not a valid code. */
export function godelDecode(g: bigint): string[] | null {
  if (g < 2n) return null;
  const out: string[] = [];
  let rest = g;
  for (let n = 2n; rest > 1n; n++) {
    if (n > 1000n) return null;
    let isPrime = true;
    for (let d = 2n; d * d <= n; d++) if (n % d === 0n) isPrime = false;
    if (!isPrime) continue;
    let e = 0;
    while (rest % n === 0n) {
      rest /= n;
      e++;
    }
    if (e === 0) return null; // gap in the prime sequence
    const sym = GODEL_SYMBOLS.find((x) => x.code === e);
    if (!sym) return null;
    out.push(sym.s);
  }
  return out;
}

/** Diagonal flip: given a square table of booleans (row i = program i, column j = input j: halts?),
 *  the machine D does the opposite of program k on input k. Returns D's row. */
export const diagonalRow = (table: boolean[][]) => table.map((row, k) => !row[k]);
/** First column where `row` differs from table row i (always i for the diagonal row). */
export const firstDifference = (row: boolean[], other: boolean[]) => row.findIndex((v, j) => v !== other[j]);
