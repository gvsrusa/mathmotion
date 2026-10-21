// lib/ml/rl.ts — gridworld MDPs and the classic tabular RL algorithms (value iteration, policy evaluation,
// policy iteration, Q-learning, SARSA) for the GridWorld kit and the L15 RL lessons. Pure and seeded.
import { makeRng, type Rng } from "./nn";

/**
 * Map legend (one string per row):
 *  "." empty   "#" wall   "S" start   "G" goal (+goal, episode ends)   "X" pit (+pit, ends)
 *  "C" cliff (+cliff, Dot is sent back to S; the episode goes on)   "*" treat (+bonus, does NOT end: reward-hacking bait)
 */
export type Cell = "." | "#" | "S" | "G" | "X" | "C" | "*";
export type Rewards = { goal: number; pit: number; cliff: number; bonus: number; step: number };
export const DEFAULT_REWARDS: Rewards = { goal: 1, pit: -1, cliff: -100, bonus: 0.3, step: -0.04 };

export const ACTIONS = [
  { name: "up", dr: -1, dc: 0, arrow: "↑" },
  { name: "right", dr: 0, dc: 1, arrow: "→" },
  { name: "down", dr: 1, dc: 0, arrow: "↓" },
  { name: "left", dr: 0, dc: -1, arrow: "←" },
] as const;

export type Grid = { rows: number; cols: number; cells: Cell[]; start: number };
/** One possible outcome of an action. */
export type Outcome = { p: number; s: number; r: number; done: boolean };
export type MDP = Grid & { rewards: Rewards; slip: number; T: Outcome[][][] /* T[s][a] */ };

export function parseGrid(rows: readonly string[]): Grid {
  const R = rows.length;
  const C = Math.max(...rows.map((r) => r.length));
  const cells: Cell[] = [];
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) cells.push(((rows[r][c] ?? ".") as Cell) || ".");
  const s = cells.indexOf("S");
  return { rows: R, cols: C, cells, start: s >= 0 ? s : cells.findIndex((x) => x === ".") };
}

export const gridToRows = (g: Grid) => Array.from({ length: g.rows }, (_, r) => g.cells.slice(r * g.cols, (r + 1) * g.cols).join(""));
export const isTerminalCell = (c: Cell) => c === "G" || c === "X";

/**
 * Build the transition model. `slip` = probability the move goes sideways instead (split evenly between the two
 * perpendicular directions), as in Russell & Norvig's 4×3 world (slip 0.2). Walls and edges: Dot stays put.
 * Rewards are paid on ENTERING a cell: step cost + the cell's reward.
 */
export function buildMDP(g: Grid, rewards: Partial<Rewards> = {}, slip = 0): MDP {
  const rw = { ...DEFAULT_REWARDS, ...rewards };
  const n = g.cells.length;
  const move = (s: number, a: number) => {
    const r = Math.floor(s / g.cols) + ACTIONS[a].dr;
    const c = (s % g.cols) + ACTIONS[a].dc;
    if (r < 0 || c < 0 || r >= g.rows || c >= g.cols) return s;
    const t = r * g.cols + c;
    return g.cells[t] === "#" ? s : t;
  };
  const enter = (t: number): Outcome => {
    const cell = g.cells[t];
    if (cell === "G") return { p: 1, s: t, r: rw.step + rw.goal, done: true };
    if (cell === "X") return { p: 1, s: t, r: rw.step + rw.pit, done: true };
    if (cell === "C") return { p: 1, s: g.start, r: rw.step + rw.cliff, done: false };
    if (cell === "*") return { p: 1, s: t, r: rw.step + rw.bonus, done: false };
    return { p: 1, s: t, r: rw.step, done: false };
  };
  const T: Outcome[][][] = [];
  for (let s = 0; s < n; s++) {
    T.push(
      ACTIONS.map((_, a) => {
        if (g.cells[s] === "#" || isTerminalCell(g.cells[s])) return [];
        const outs: Outcome[] = [];
        const add = (dir: number, p: number) => {
          if (p <= 0) return;
          const o = enter(move(s, dir));
          const same = outs.find((q) => q.s === o.s && q.r === o.r && q.done === o.done);
          if (same) same.p += p;
          else outs.push({ ...o, p });
        };
        add(a, 1 - slip);
        add((a + 1) % 4, slip / 2);
        add((a + 3) % 4, slip / 2);
        return outs;
      }),
    );
  }
  return { ...g, rewards: rw, slip, T };
}

/** States where an agent can act (not walls, not terminal). */
export const liveStates = (m: MDP) => m.cells.map((_, s) => s).filter((s) => m.T[s].length && m.T[s][0].length);

/** Expected return of action a in s under values V: Σ p (r + γ V(s')), V(terminal) = 0. */
export const qFromV = (m: MDP, V: ArrayLike<number>, s: number, a: number, gamma: number) =>
  m.T[s][a].reduce((acc, o) => acc + o.p * (o.r + (o.done ? 0 : gamma * V[o.s])), 0);

/** One synchronous Bellman-optimality sweep. Returns the new V and the largest change. */
export function valueSweep(m: MDP, V: ArrayLike<number>, gamma: number): { V: Float64Array; delta: number } {
  const out = new Float64Array(m.cells.length);
  let delta = 0;
  for (const s of liveStates(m)) {
    let best = -Infinity;
    for (let a = 0; a < 4; a++) best = Math.max(best, qFromV(m, V, s, a, gamma));
    out[s] = best;
    delta = Math.max(delta, Math.abs(best - V[s]));
  }
  return { V: out, delta };
}

/** Value iteration until the largest change < tol (or maxSweeps). Records V after every sweep (for the "ripple"). */
export function valueIteration(m: MDP, gamma = 0.9, tol = 1e-6, maxSweeps = 1000) {
  let V: Float64Array = new Float64Array(m.cells.length);
  const history: Float64Array[] = [V];
  let sweeps = 0;
  for (; sweeps < maxSweeps; sweeps++) {
    const r = valueSweep(m, V, gamma);
    V = r.V;
    history.push(V);
    if (r.delta < tol) {
      sweeps++;
      break;
    }
  }
  return { V, policy: greedyPolicy(m, V, gamma), sweeps, history };
}

/** Greedy policy from V (−1 for walls/terminals). Ties → the first action in ↑ → ↓ ← order. */
export function greedyPolicy(m: MDP, V: ArrayLike<number>, gamma: number): Int8Array {
  const pi = new Int8Array(m.cells.length).fill(-1);
  for (const s of liveStates(m)) {
    let best = -Infinity;
    for (let a = 0; a < 4; a++) {
      const q = qFromV(m, V, s, a, gamma);
      if (q > best + 1e-12) {
        best = q;
        pi[s] = a;
      }
    }
  }
  return pi;
}

/** Iterative policy evaluation of a deterministic policy (actions per state). */
export function policyEvaluation(m: MDP, pi: ArrayLike<number>, gamma = 0.9, tol = 1e-8, maxSweeps = 10000): Float64Array {
  let V: Float64Array = new Float64Array(m.cells.length);
  for (let k = 0; k < maxSweeps; k++) {
    const out = new Float64Array(m.cells.length);
    let d = 0;
    for (const s of liveStates(m)) {
      out[s] = qFromV(m, V, s, Math.max(0, pi[s]), gamma);
      d = Math.max(d, Math.abs(out[s] - V[s]));
    }
    V = out;
    if (d < tol) break;
  }
  return V;
}

/** Policy iteration: evaluate, improve, repeat until stable. */
export function policyIteration(m: MDP, gamma = 0.9) {
  let pi: Int8Array = new Int8Array(m.cells.length).fill(-1);
  for (const s of liveStates(m)) pi[s] = 0;
  for (let it = 1; it <= 100; it++) {
    const V = policyEvaluation(m, pi, gamma);
    const next = greedyPolicy(m, V, gamma);
    if (next.every((a, s) => a === pi[s])) return { V, policy: pi, iterations: it };
    pi = next;
  }
  return { V: policyEvaluation(m, pi, gamma), policy: pi, iterations: 100 };
}

/** Sample one environment step. */
export function envStep(m: MDP, s: number, a: number, rng: Rng): Outcome {
  const outs = m.T[s][a];
  let u = rng();
  for (const o of outs) {
    if ((u -= o.p) <= 0) return o;
  }
  return outs[outs.length - 1];
}

// ---------------------------------------------------------------- tabular agents

export type AgentKind = "q-learning" | "sarsa";
export type AgentOptions = { kind: AgentKind; alpha?: number; gamma?: number; epsilon?: number; seed?: number; maxSteps?: number };
export type Transition = { s: number; a: number; r: number; s2: number; done: boolean; tdError: number; episodeEnd: boolean };

/**
 * ε-greedy tabular agent. Q-learning (off-policy): target r + γ max_a' Q(s', a').
 * SARSA (on-policy): target r + γ Q(s', a') with a' the action it will actually take next.
 */
export class TabularAgent {
  Q: Float64Array;
  s: number;
  a: number;
  rng: Rng;
  episodes = 0;
  steps = 0;
  epSteps = 0;
  epReturn = 0;
  returns: number[] = [];
  readonly o: Required<AgentOptions>;
  constructor(public m: MDP, opts: AgentOptions) {
    this.o = { alpha: 0.5, gamma: 0.95, epsilon: 0.1, seed: 1, maxSteps: 200, ...opts };
    this.Q = new Float64Array(m.cells.length * 4);
    this.rng = makeRng(this.o.seed);
    this.s = m.start;
    this.a = this.act(this.s);
  }
  greedy(s: number) {
    let b = 0;
    for (let a = 1; a < 4; a++) if (this.Q[s * 4 + a] > this.Q[s * 4 + b] + 1e-12) b = a;
    return b;
  }
  maxQ(s: number) {
    return Math.max(this.Q[s * 4], this.Q[s * 4 + 1], this.Q[s * 4 + 2], this.Q[s * 4 + 3]);
  }
  act(s: number) {
    return this.rng() < this.o.epsilon ? Math.floor(this.rng() * 4) : this.greedy(s);
  }
  /** One interaction + update. */
  step(): Transition {
    const { s, a } = this;
    const out = envStep(this.m, s, a, this.rng);
    const a2 = out.done ? 0 : this.act(out.s);
    const next = out.done ? 0 : this.o.kind === "q-learning" ? this.maxQ(out.s) : this.Q[out.s * 4 + a2];
    const td = out.r + this.o.gamma * next - this.Q[s * 4 + a];
    this.Q[s * 4 + a] += this.o.alpha * td;
    this.steps++;
    this.epSteps++;
    this.epReturn += out.r;
    const end = out.done || this.epSteps >= this.o.maxSteps;
    if (end) {
      this.returns.push(this.epReturn);
      this.episodes++;
      this.epSteps = 0;
      this.epReturn = 0;
      this.s = this.m.start;
      this.a = this.act(this.s);
    } else {
      this.s = out.s;
      this.a = a2;
    }
    return { s, a, r: out.r, s2: out.s, done: out.done, tdError: td, episodeEnd: end };
  }
  /** Run whole episodes. */
  runEpisodes(k: number) {
    const target = this.episodes + k;
    while (this.episodes < target) this.step();
  }
  /** V(s) = max_a Q(s, a). */
  values(): Float64Array {
    const V = new Float64Array(this.m.cells.length);
    for (const s of liveStates(this.m)) V[s] = this.maxQ(s);
    return V;
  }
  policy(): Int8Array {
    const pi = new Int8Array(this.m.cells.length).fill(-1);
    for (const s of liveStates(this.m)) pi[s] = this.greedy(s);
    return pi;
  }
}

/** Follow a policy from `from` (deterministic: intended moves only); returns visited cells, stops at terminal/loop. */
export function rollout(m: MDP, pi: ArrayLike<number>, from = m.start, maxLen = 200): number[] {
  const path = [from];
  const seen = new Set([from]);
  let s = from;
  for (let i = 0; i < maxLen; i++) {
    if (pi[s] < 0) break;
    const outs = m.T[s][pi[s]];
    const o = outs.reduce((a, b) => (b.p > a.p ? b : a));
    path.push(o.s);
    if (o.done || seen.has(o.s)) break;
    seen.add(o.s);
    s = o.s;
  }
  return path;
}

/** Preset maps. */
export const GRID_PRESETS: Record<string, string[]> = {
  // Russell & Norvig 4×3 world (use slip 0.2, step −0.04, γ = 1)
  classic: ["...G", ".#.X", "S..."],
  // Sutton & Barto cliff walking (step −1, cliff −100, γ = 1)
  cliff: ["............", "............", "............", "SCCCCCCCCCCG"],
  maze: ["S..#....", ".#.#.##.", ".#...#..", ".####.#.", "......#G"],
  treats: ["S...#...", ".##.#.#.", "..*...#.", ".#.##...", "...#..*G"],
  open: ["S......", ".......", "...X...", ".......", "......G"],
};
