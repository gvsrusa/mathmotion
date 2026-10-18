// Game theory (2×2 games, Nash equilibria, iterated play) and information theory (entropy, Huffman codes).
// Pure functions used by PayoffMatrix / EntropyBits; tested in tests/unit/games.test.ts.

// ---------- 2×2 games ----------
/** payoff[i][j] = [row player's payoff, column player's payoff] when Row plays i and Column plays j. */
export type Game = {
  name: string;
  rows: [string, string];
  cols: [string, string];
  payoff: [[[number, number], [number, number]], [[number, number], [number, number]]];
};

export const GAMES: Record<"prisoners" | "chicken" | "pennies" | "stag", Game> = {
  prisoners: {
    name: "Prisoner's dilemma",
    rows: ["Cooperate", "Defect"],
    cols: ["Cooperate", "Defect"],
    payoff: [
      [[3, 3], [0, 5]],
      [[5, 0], [1, 1]],
    ],
  },
  chicken: {
    name: "Chicken",
    rows: ["Swerve", "Straight"],
    cols: ["Swerve", "Straight"],
    payoff: [
      [[0, 0], [-1, 1]],
      [[1, -1], [-10, -10]],
    ],
  },
  pennies: {
    name: "Matching pennies",
    rows: ["Heads", "Tails"],
    cols: ["Heads", "Tails"],
    payoff: [
      [[1, -1], [-1, 1]],
      [[-1, 1], [1, -1]],
    ],
  },
  stag: {
    name: "Stag hunt",
    rows: ["Stag", "Hare"],
    cols: ["Stag", "Hare"],
    payoff: [
      [[4, 4], [0, 3]],
      [[3, 0], [3, 3]],
    ],
  },
};

/** Row player's best responses (row indices) to Column playing j. */
export function bestRowResponses(g: Game, j: number) {
  const a = [g.payoff[0][j][0], g.payoff[1][j][0]];
  const m = Math.max(...a);
  return [0, 1].filter((i) => a[i] === m);
}

/** Column player's best responses (column indices) to Row playing i. */
export function bestColResponses(g: Game, i: number) {
  const b = [g.payoff[i][0][1], g.payoff[i][1][1]];
  const m = Math.max(...b);
  return [0, 1].filter((j) => b[j] === m);
}

/** Pure-strategy Nash equilibria: cells where each strategy is a best response to the other. */
export function pureNash(g: Game): [number, number][] {
  const out: [number, number][] = [];
  for (const i of [0, 1]) for (const j of [0, 1]) if (bestRowResponses(g, j).includes(i) && bestColResponses(g, i).includes(j)) out.push([i, j]);
  return out;
}

/** Expected payoffs [row, column] when Row plays row 0 with probability p and Column plays column 0 with probability q. */
export function expectedPayoff(g: Game, p: number, q: number): [number, number] {
  const P = [p, 1 - p];
  const Q = [q, 1 - q];
  let a = 0;
  let b = 0;
  for (const i of [0, 1])
    for (const j of [0, 1]) {
      a += P[i] * Q[j] * g.payoff[i][j][0];
      b += P[i] * Q[j] * g.payoff[i][j][1];
    }
  return [a, b];
}

/**
 * Fully mixed Nash equilibrium of a 2×2 game, or null if none exists in (0, 1)².
 * p = P(Row plays row 0) makes Column indifferent; q = P(Column plays column 0) makes Row indifferent.
 */
export function mixedNash(g: Game): { p: number; q: number } | null {
  const A = (i: number, j: number) => g.payoff[i][j][0];
  const B = (i: number, j: number) => g.payoff[i][j][1];
  const dp = B(0, 0) - B(1, 0) - B(0, 1) + B(1, 1);
  const dq = A(0, 0) - A(0, 1) - A(1, 0) + A(1, 1);
  if (Math.abs(dp) < 1e-12 || Math.abs(dq) < 1e-12) return null;
  const p = (B(1, 1) - B(1, 0)) / dp;
  const q = (A(1, 1) - A(0, 1)) / dq;
  if (!(p > 0 && p < 1 && q > 0 && q < 1)) return null;
  return { p, q };
}

// ---------- iterated play ----------
export type Strategy = "always0" | "always1" | "titForTat" | "grim" | "random";
export const STRATEGY_LABEL: Record<Strategy, string> = {
  always0: "Always 1st move",
  always1: "Always 2nd move",
  titForTat: "Tit for tat",
  grim: "Grim trigger",
  random: "Coin flip",
};

/** Tiny seeded PRNG (mulberry32), so iterated games replay identically. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function move(s: Strategy, mine: number[], theirs: number[], rand: () => number) {
  switch (s) {
    case "always0":
      return 0;
    case "always1":
      return 1;
    case "titForTat":
      return theirs.length ? theirs[theirs.length - 1] : 0;
    case "grim":
      return theirs.includes(1) ? 1 : 0;
    case "random":
      return rand() < 0.5 ? 0 : 1;
  }
}

/** Play `rounds` rounds of g between two strategies; returns each round's moves and the running scores. */
export function playIterated(g: Game, sRow: Strategy, sCol: Strategy, rounds: number, seed = 1) {
  const rand = rng(seed);
  const a: number[] = [];
  const b: number[] = [];
  let sa = 0;
  let sb = 0;
  const scores: [number, number][] = [];
  for (let k = 0; k < rounds; k++) {
    const i = move(sRow, a, b, rand);
    const j = move(sCol, b, a, rand);
    a.push(i);
    b.push(j);
    sa += g.payoff[i][j][0];
    sb += g.payoff[i][j][1];
    scores.push([sa, sb]);
  }
  return { row: a, col: b, scores };
}

// ---------- information theory ----------
/** Shannon entropy H = −Σ p log₂ p in bits (zero probabilities contribute 0; input is normalised). */
export function entropy(ps: number[]) {
  const s = ps.reduce((a, b) => a + b, 0);
  if (!(s > 0)) return 0;
  let h = 0;
  for (const v of ps) if (v > 0) h -= (v / s) * Math.log2(v / s);
  return h;
}

/** Entropy of a coin that lands heads with probability p. */
export const binaryEntropy = (p: number) => entropy([p, 1 - p]);

/** Information (surprise) of an outcome of probability p: −log₂ p bits. */
export const surprisal = (p: number) => -Math.log2(p);

/** Yes/no questions needed in the worst case to find one of n equally likely things: ⌈log₂ n⌉. */
export const questionsNeeded = (n: number) => (n <= 1 ? 0 : Math.ceil(Math.log2(n) - 1e-12));

export type HuffNode = { sym?: string; w: number; left?: HuffNode; right?: HuffNode; id: number };

/**
 * Huffman code for symbol weights: repeatedly merge the two lightest nodes (ties broken by creation order).
 * Returns the tree, each symbol's code (0 = left, 1 = right), and the average code length Σ pᵢ·lenᵢ.
 */
export function huffman(freqs: Record<string, number>) {
  const syms = Object.keys(freqs).filter((k) => freqs[k] > 0);
  let id = 0;
  let pool: HuffNode[] = syms.map((s) => ({ sym: s, w: freqs[s], id: id++ }));
  if (!pool.length) return { tree: null, codes: {} as Record<string, string>, avg: 0 };
  while (pool.length > 1) {
    pool.sort((a, b) => a.w - b.w || a.id - b.id);
    const [l, r, ...rest] = pool;
    pool = [...rest, { w: l.w + r.w, left: l, right: r, id: id++ }];
  }
  const tree = pool[0];
  const codes: Record<string, string> = {};
  const walk = (n: HuffNode, code: string) => {
    if (n.sym !== undefined) codes[n.sym] = code || "0";
    if (n.left) walk(n.left, code + "0");
    if (n.right) walk(n.right, code + "1");
  };
  walk(tree, "");
  const total = syms.reduce((a, s) => a + freqs[s], 0);
  const avg = syms.reduce((a, s) => a + (freqs[s] / total) * codes[s].length, 0);
  return { tree, codes, avg };
}
