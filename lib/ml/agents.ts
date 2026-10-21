// lib/ml/agents.ts — the vacuum world of the intelligent-agents lesson (after Russell & Norvig's two-square world,
// grown into a small house). Five agent programs share one environment: random, simple reflex, model-based reflex,
// goal-based and utility-based. Pure and deterministic: dirt that "arrives" during an episode is decided by a hash of
// (seed, tick, room), so every agent faces exactly the same mess.

export type AgentKind = "random" | "reflex" | "model" | "goal" | "utility";
/** "clean": +1 per clean room per tick, minus `moveCost` per move. "sucked": +1 per bit of dirt sucked (a bad measure). */
export type Measure = "clean" | "sucked";
export type VacAction = "up" | "right" | "down" | "left" | "suck" | "wait" | "dump";

export const MOVES: { a: VacAction; dr: number; dc: number }[] = [
  { a: "up", dr: -1, dc: 0 },
  { a: "right", dr: 0, dc: 1 },
  { a: "down", dr: 1, dc: 0 },
  { a: "left", dr: 0, dc: -1 },
];

/** What each agent program is allowed to sense. */
export const SENSES: Record<AgentKind, "nothing" | "room" | "house"> = {
  random: "nothing",
  reflex: "room",
  model: "room",
  goal: "house",
  utility: "house",
};

/** House legend: "." clean room, "d" dirty room, "#" furniture (blocked), "S" start (clean), "D" start (dirty). */
export type House = { rows: number; cols: number; blocked: boolean[]; start: number };

export function parseHouse(rows: readonly string[]): { house: House; dirt: boolean[] } {
  const R = rows.length;
  const C = Math.max(...rows.map((r) => r.length));
  const blocked: boolean[] = [];
  const dirt: boolean[] = [];
  let start = -1;
  for (let r = 0; r < R; r++)
    for (let c = 0; c < C; c++) {
      const ch = rows[r][c] ?? ".";
      blocked.push(ch === "#");
      dirt.push(ch === "d" || ch === "D");
      if (ch === "S" || ch === "D") start = r * C + c;
    }
  if (start < 0) start = blocked.indexOf(false);
  return { house: { rows: R, cols: C, blocked, start }, dirt };
}

export const HOUSES: Record<string, string[]> = {
  // Russell & Norvig's original: two rooms, A and B
  two: ["Dd"],
  home: ["S.d.", ".#.d", "d...", "..#d"],
  big: ["S..d.", ".#..d", "d..#.", ".d...", "...d#"],
};

export const rooms = (h: House) => h.blocked.filter((b) => !b).length;
export const cleanCount = (h: House, dirt: readonly boolean[]) => h.blocked.reduce((n, b, i) => n + (!b && !dirt[i] ? 1 : 0), 0);

export function step1(h: House, s: number, a: VacAction): number {
  const m = MOVES.find((x) => x.a === a);
  if (!m) return s;
  const r = Math.floor(s / h.cols) + m.dr;
  const c = (s % h.cols) + m.dc;
  if (r < 0 || c < 0 || r >= h.rows || c >= h.cols) return s;
  const t = r * h.cols + c;
  return h.blocked[t] ? s : t;
}

/** Breadth-first distances from `from` (−1 = unreachable) and the first move toward each cell. */
export function bfsFrom(h: House, from: number) {
  const dist = new Array<number>(h.rows * h.cols).fill(-1);
  const first = new Array<VacAction | null>(h.rows * h.cols).fill(null);
  const prev = new Array<number>(h.rows * h.cols).fill(-1);
  dist[from] = 0;
  const q = [from];
  for (let i = 0; i < q.length; i++) {
    const u = q[i];
    for (const m of MOVES) {
      const v = step1(h, u, m.a);
      if (v === u || dist[v] >= 0) continue;
      dist[v] = dist[u] + 1;
      first[v] = u === from ? m.a : first[u];
      prev[v] = u;
      q.push(v);
    }
  }
  return { dist, first, prev };
}

/** Cells on the shortest route from → to (excluding `from`). */
export function routeTo(h: House, from: number, to: number): number[] {
  const { prev, dist } = bfsFrom(h, from);
  if (dist[to] < 0) return [];
  const out: number[] = [];
  for (let v = to; v !== from; v = prev[v]) out.unshift(v);
  return out;
}

export type VacState = {
  t: number;
  pos: number;
  dirt: boolean[];
  /** score under the chosen performance measure */
  points: number;
  moves: number;
  sucked: number;
  dumps: number;
  last: VacAction | null;
  /** model-based agent: tick each room was last seen (−1 = never) */
  seen: number[];
  /** goal / utility agents: the rooms on their current plan (for drawing) */
  plan: number[];
  /** points after each tick */
  history: number[];
  /** how clean the house really is (fraction of rooms) after each tick */
  cleanHistory: number[];
};

export function vacInit(h: House, dirt: readonly boolean[]): VacState {
  const seen = new Array<number>(h.rows * h.cols).fill(-1);
  seen[h.start] = 0;
  return { t: 0, pos: h.start, dirt: dirt.slice(), points: 0, moves: 0, sucked: 0, dumps: 0, last: null, seen, plan: [], history: [], cleanHistory: [cleanCount(h, dirt) / rooms(h)] };
}

export type VacOptions = { measure?: Measure; moveCost?: number; mess?: number; seed?: number; ticks?: number };

/** Deterministic "does dirt land in room `cell` at tick `t`?" in [0, 1). The same for every agent. */
export function dirtHash(seed: number, t: number, cell: number): number {
  let x = (seed * 374761393 + t * 668265263 + cell * 2246822519) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 1274126177) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return x / 4294967296;
}

/** The agent program: percepts (as allowed by SENSES) → action. `rand` ∈ [0,1) is this tick's coin. */
export function decide(h: House, s: VacState, kind: AgentKind, o: Required<VacOptions>, rand: number): { a: VacAction; plan: number[] } {
  const here = s.dirt[s.pos];
  const legal = MOVES.filter((m) => step1(h, s.pos, m.a) !== s.pos).map((m) => m.a);
  if (kind === "random") {
    const all: VacAction[] = ["up", "right", "down", "left", "suck"];
    return { a: all[Math.floor(rand * all.length)], plan: [] };
  }
  if (kind === "utility" && o.measure === "sucked") return { a: here ? "suck" : "dump", plan: [] };
  if (here) return { a: "suck", plan: [] };
  if (kind === "reflex") return { a: legal[Math.floor(rand * legal.length)] ?? "wait", plan: [] };
  const { dist, first } = bfsFrom(h, s.pos);
  if (kind === "model") {
    // go and look at the room it has not seen for longest (never-seen rooms first), nearest on ties
    let best = -1;
    let bestKey = -Infinity;
    for (let c = 0; c < dist.length; c++) {
      if (dist[c] <= 0) continue;
      const age = s.seen[c] < 0 ? 1e6 : s.t - s.seen[c];
      const key = age * 1000 - dist[c];
      if (key > bestKey) {
        bestKey = key;
        best = c;
      }
    }
    return best < 0 ? { a: "wait", plan: [] } : { a: first[best]!, plan: routeTo(h, s.pos, best) };
  }
  const targets = s.dirt.flatMap((d, c) => (d && dist[c] > 0 ? [c] : []));
  if (!targets.length) return { a: "wait", plan: [] };
  if (kind === "goal") {
    const t = targets.reduce((b, c) => (dist[c] < dist[b] ? c : b));
    return { a: first[t]!, plan: routeTo(h, s.pos, t) };
  }
  // utility: choose the visiting order (and where to stop) that maximises
  //   U = Σ_k (R − tick room k is cleaned) − moveCost · (moves made)
  const order = utilityPlan(h, s.pos, targets, o.ticks - s.t, o.moveCost);
  if (!order.length) return { a: "wait", plan: [] };
  const plan: number[] = [];
  let at = s.pos;
  for (const c of order) {
    plan.push(...routeTo(h, at, c));
    at = c;
  }
  return { a: first[order[0]]!, plan };
}

/** Best prefix of a permutation of (up to 6 nearest) dirty rooms for the utility agent. Exported for tests. */
export function utilityPlan(h: House, pos: number, targets: number[], remaining: number, moveCost: number): number[] {
  const d0 = bfsFrom(h, pos).dist;
  const T = targets.slice().sort((a, b) => d0[a] - d0[b] || a - b).slice(0, 6);
  const D = T.map((a) => bfsFrom(h, a).dist);
  let best: number[] = [];
  let bestU = 0;
  const used = new Array(T.length).fill(false);
  const seq: number[] = [];
  const rec = (at: number, moves: number, ticks: number, gain: number) => {
    const U = gain - moveCost * moves;
    if (U > bestU + 1e-9 || (Math.abs(U - bestU) <= 1e-9 && seq.length > best.length && seq.length > 0)) {
      bestU = U;
      best = seq.map((i) => T[i]);
    }
    for (let i = 0; i < T.length; i++) {
      if (used[i]) continue;
      const d = at < 0 ? d0[T[i]] : D[at][T[i]];
      const tk = ticks + d + 1; // walk there, then one tick to suck
      if (tk > remaining) continue;
      used[i] = true;
      seq.push(i);
      rec(i, moves + d, tk, gain + (remaining - tk));
      seq.pop();
      used[i] = false;
    }
  };
  rec(-1, 0, 0, 0);
  return best;
}

/** One tick: the agent acts, the score updates, then (maybe) new dirt lands. Returns a new state. */
export function vacStep(h: House, s: VacState, kind: AgentKind, opts: VacOptions = {}): VacState {
  const o: Required<VacOptions> = { measure: "clean", moveCost: 1, mess: 0, seed: 1, ticks: 60, ...opts };
  if (s.t >= o.ticks) return s;
  const rand = dirtHash(o.seed * 31 + kindIndex(kind), s.t, 7777);
  const { a, plan } = decide(h, s, kind, o, rand);
  const dirt = s.dirt.slice();
  const seen = s.seen.slice();
  let pos = s.pos;
  let moves = s.moves;
  let sucked = s.sucked;
  let dumps = s.dumps;
  let gainSucked = 0;
  if (a === "suck") {
    if (dirt[pos]) {
      dirt[pos] = false;
      sucked++;
      gainSucked = 1;
    }
  } else if (a === "dump") {
    dirt[pos] = true;
    dumps++;
  } else if (a !== "wait") {
    moves++;
    pos = step1(h, pos, a);
  }
  const t = s.t + 1;
  seen[pos] = t;
  for (let c = 0; c < dirt.length; c++) if (!h.blocked[c] && !dirt[c] && c !== pos && o.mess > 0 && dirtHash(o.seed, t, c) < o.mess) dirt[c] = true;
  const clean = cleanCount(h, dirt);
  const moved = a === "up" || a === "right" || a === "down" || a === "left";
  const points = s.points + (o.measure === "clean" ? clean - (moved ? o.moveCost : 0) : gainSucked);
  return {
    t, pos, dirt, points, moves, sucked, dumps, last: a, seen,
    plan: plan.length && plan[0] === pos ? plan.slice(1) : plan,
    history: [...s.history, points],
    cleanHistory: [...s.cleanHistory, clean / rooms(h)],
  };
}

const kindIndex = (k: AgentKind) => ["random", "reflex", "model", "goal", "utility"].indexOf(k);

/** Run a whole episode. */
export function vacRun(h: House, dirt: readonly boolean[], kind: AgentKind, opts: VacOptions = {}): VacState {
  const ticks = opts.ticks ?? 60;
  let s = vacInit(h, dirt);
  while (s.t < ticks) s = vacStep(h, s, kind, opts);
  return s;
}
