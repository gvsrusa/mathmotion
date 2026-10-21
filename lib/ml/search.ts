// lib/ml/search.ts — classical search for the L10 lessons and the SearchTree kit: BFS / DFS / UCS / greedy / A*
// on grid mazes, and minimax with optional alpha-beta pruning on tic-tac-toe. Every algorithm can record a
// trace (a list of TraceEvents) that SearchTree replays step by step. Pure and deterministic.

/** One step of a recorded search, replayed by the SearchTree kit. */
export type TraceEvent =
  /** a node appears in the tree (its parent is already there) */
  | { op: "add"; id: string; parent: string | null; label?: string; board?: string; cell?: number; g?: number; h?: number }
  /** the current frontier (open list), replacing the previous one */
  | { op: "frontier"; ids: string[] }
  /** the node being expanded / evaluated now */
  | { op: "expand"; id: string }
  /** a value is known for a node (leaf utility, or backed up from children); alpha/beta for alpha-beta */
  | { op: "value"; id: string; value: number; alpha?: number; beta?: number }
  /** this node's remaining children are skipped (alpha-beta cut-off or a closed state) */
  | { op: "prune"; id: string; reason?: string }
  /** the answer: the solution path, or the principal variation of a game */
  | { op: "path"; ids: string[] };

// ---------------------------------------------------------------- grid search

export type GridAlgo = "bfs" | "dfs" | "ucs" | "greedy" | "astar";

/**
 * Maze legend: "#" wall, "S" start, "G" goal, "." floor (cost 1), digits "2"–"9" = slow terrain with that cost.
 */
export type Maze = { rows: number; cols: number; cells: string[]; start: number; goal: number };

export function parseMaze(rows: readonly string[]): Maze {
  const R = rows.length;
  const C = Math.max(...rows.map((r) => r.length));
  const cells: string[] = [];
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) cells.push(rows[r][c] ?? ".");
  return { rows: R, cols: C, cells, start: Math.max(0, cells.indexOf("S")), goal: cells.indexOf("G") };
}

export const cellCost = (ch: string) => (/^[2-9]$/.test(ch) ? Number(ch) : 1);
export const manhattan = (m: Maze, a: number, b: number) =>
  Math.abs(Math.floor(a / m.cols) - Math.floor(b / m.cols)) + Math.abs((a % m.cols) - (b % m.cols));

/** Neighbours in a fixed order: up, right, down, left. */
export function neighbours(m: Maze, s: number): number[] {
  const r = Math.floor(s / m.cols);
  const c = s % m.cols;
  const out: number[] = [];
  for (const [dr, dc] of [[-1, 0], [0, 1], [1, 0], [0, -1]]) {
    const rr = r + dr;
    const cc = c + dc;
    if (rr < 0 || cc < 0 || rr >= m.rows || cc >= m.cols) continue;
    const t = rr * m.cols + cc;
    if (m.cells[t] !== "#") out.push(t);
  }
  return out;
}

export type Heuristic = "manhattan" | "euclid" | "zero";
export type GridOptions = { w?: number; heuristic?: Heuristic };

/** Distance-to-goal estimate. Manhattan and Euclidean are both admissible on a 4-connected grid with step cost ≥ 1. */
export function heuristicFn(m: Maze, kind: Heuristic): (s: number) => number {
  if (kind === "zero" || m.goal < 0) return () => 0;
  if (kind === "manhattan") return (s) => manhattan(m, s, m.goal);
  const gr = Math.floor(m.goal / m.cols);
  const gc = m.goal % m.cols;
  return (s) => Math.hypot(Math.floor(s / m.cols) - gr, (s % m.cols) - gc);
}

export type GridResult = {
  /** cells in expansion order */
  expanded: number[];
  /** solution path (cells, start → goal), [] if none */
  path: number[];
  cost: number;
  /** most nodes ever held in the frontier at once */
  maxFrontier: number;
  trace: TraceEvent[];
};

/**
 * Graph search (each cell expanded at most once). BFS: FIFO. DFS: LIFO. UCS: lowest g. Greedy: lowest h.
 * A*: lowest g + w·h, by default with w = 1 and the Manhattan heuristic (admissible and consistent for unit-or-more
 * step costs, so A* returns an optimal path). `opts.w` > 1 gives weighted A* (cost ≤ w × optimal with a consistent
 * h, even without re-opening closed cells); w = 0 is UCS. `opts.heuristic`: "manhattan" (default), "euclid", "zero".
 * Ties break by insertion order (A*: larger g first, then insertion order), so runs are reproducible.
 */
export function gridSearch(m: Maze, algo: GridAlgo, maxExpand = 10000, opts: GridOptions = {}): GridResult {
  const hf = heuristicFn(m, opts.heuristic ?? "manhattan");
  const w = opts.w ?? 1;
  const h = (s: number) => (m.goal < 0 ? 0 : hf(s));
  type F = { s: number; g: number; id: string; order: number };
  const trace: TraceEvent[] = [];
  const parent = new Map<number, number>();
  const gBest = new Map<number, number>([[m.start, 0]]);
  const closed = new Set<number>();
  const idOf = new Map<number, string>();
  let order = 0;
  const label = (s: number) => `${Math.floor(s / m.cols)},${s % m.cols}`;
  const root: F = { s: m.start, g: 0, id: `n${m.start}`, order: order++ };
  idOf.set(m.start, root.id);
  trace.push({ op: "add", id: root.id, parent: null, label: label(m.start), cell: m.start, g: 0, h: h(m.start) });
  let frontier: F[] = [root];
  const expanded: number[] = [];
  let maxFrontier = 1;
  const key = (f: F) => (algo === "ucs" ? f.g : algo === "greedy" ? h(f.s) : algo === "astar" ? f.g + w * h(f.s) : 0);
  const pop = (): F => {
    if (algo === "bfs") return frontier.shift()!;
    if (algo === "dfs") return frontier.pop()!;
    let bi = 0;
    for (let i = 1; i < frontier.length; i++) {
      const a = key(frontier[i]);
      const b = key(frontier[bi]);
      // A* ties: prefer the deeper node (larger g, so smaller h) — it is closer to the goal; then insertion order
      const deeper = algo === "astar" && w > 0 && frontier[i].g !== frontier[bi].g ? frontier[i].g > frontier[bi].g : frontier[i].order < frontier[bi].order;
      if (a < b || (a === b && deeper)) bi = i;
    }
    return frontier.splice(bi, 1)[0];
  };
  while (frontier.length && expanded.length < maxExpand) {
    trace.push({ op: "frontier", ids: frontier.map((f) => f.id) });
    const cur = pop();
    if (closed.has(cur.s)) continue;
    closed.add(cur.s);
    expanded.push(cur.s);
    trace.push({ op: "expand", id: cur.id });
    if (cur.s === m.goal) {
      const path = [cur.s];
      while (path[0] !== m.start) path.unshift(parent.get(path[0])!);
      trace.push({ op: "frontier", ids: frontier.map((f) => f.id) });
      trace.push({ op: "path", ids: path.map((s) => idOf.get(s)!) });
      return { expanded, path, cost: cur.g, maxFrontier, trace };
    }
    const nb = neighbours(m, cur.s);
    // DFS pushes in reverse so it explores up/right/down/left in that order
    for (const t of algo === "dfs" ? nb.slice().reverse() : nb) {
      if (closed.has(t)) continue;
      const g = cur.g + cellCost(m.cells[t]);
      const known = gBest.get(t);
      // BFS/DFS/greedy: first discovery wins; UCS/A*: keep improving g
      if (known !== undefined && (algo === "bfs" || algo === "greedy" || g >= known)) continue;
      if (algo === "dfs" && known !== undefined) {
        // DFS re-pushes a cell to the top of the stack (classic tree-like behaviour), dropping the old entry
        frontier = frontier.filter((f) => f.s !== t);
      }
      gBest.set(t, g);
      parent.set(t, cur.s);
      const id = `n${t}.${order}`;
      idOf.set(t, id);
      trace.push({ op: "add", id, parent: cur.id, label: label(t), cell: t, g, h: h(t) });
      frontier.push({ s: t, g, id, order: order++ });
    }
    maxFrontier = Math.max(maxFrontier, frontier.length);
  }
  trace.push({ op: "frontier", ids: [] });
  return { expanded, path: [], cost: Infinity, maxFrontier, trace };
}

export const MAZES: Record<string, string[]> = {
  small: ["S..#....", ".#.#.##.", ".#...#..", ".##.##.#", "...#...G"],
  open: ["S.......", "........", "...##...", "...#....", ".......G"],
  // "5" = mud (cost 5): the straight route costs 28, the long way round 14 (UCS / A* go round, BFS ploughs through)
  terrain: ["S..5555..", ".#.5##5#.", ".#.5555#.", ".#######.", "....3...G"],
  // the goal sits in a room whose door faces away: greedy and DFS walk 25 steps, BFS / A* 11
  trap: ["..........", ".########.", ".#......#.", "S#...G..#.", ".#......#.", ".####.###.", ".........."],
};

// ---------------------------------------------------------------- tic-tac-toe

/** Board: 9 chars, "x" / "o" / "." row by row. X moves first. */
export const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];

export function winner(b: string): "x" | "o" | "draw" | null {
  for (const [p, q, r] of LINES) if (b[p] !== "." && b[p] === b[q] && b[q] === b[r]) return b[p] as "x" | "o";
  return b.includes(".") ? null : "draw";
}

export const toMove = (b: string): "x" | "o" => ([...b].filter((c) => c === "x").length > [...b].filter((c) => c === "o").length ? "o" : "x");
export const moves = (b: string) => [...b].flatMap((c, i) => (c === "." ? [i] : []));
export const play = (b: string, i: number) => b.slice(0, i) + toMove(b) + b.slice(i + 1);

/** Utility for X: +1 win, −1 loss, 0 draw. */
const utility = (w: "x" | "o" | "draw") => (w === "x" ? 1 : w === "o" ? -1 : 0);

export type MinimaxResult = { value: number; best: number; nodes: number; trace: TraceEvent[] };

/**
 * Minimax (X maximises, O minimises) from board b. With `alphaBeta`, branches that cannot change the decision are
 * cut (same value, fewer nodes). `record` = false skips the trace (for counting big trees). Children are tried in
 * board order 0…8 (move ordering matters for how much alpha-beta prunes).
 */
export function minimax(b: string, alphaBeta = false, record = true): MinimaxResult {
  const trace: TraceEvent[] = [];
  let nodes = 0;
  let next = 0;
  const visit = (board: string, parent: string | null, move: number, alpha: number, beta: number): { v: number; id: string; best: number } => {
    const id = `t${next++}`;
    nodes++;
    if (record) trace.push({ op: "add", id, parent, board, label: move < 0 ? "root" : String(move) });
    const w = winner(board);
    if (w) {
      const v = utility(w);
      if (record) trace.push({ op: "value", id, value: v });
      return { v, id, best: -1 };
    }
    if (record) trace.push({ op: "expand", id });
    const max = toMove(board) === "x";
    let best = max ? -Infinity : Infinity;
    let bestMove = -1;
    let a = alpha;
    let bb = beta;
    const ms = moves(board);
    for (let k = 0; k < ms.length; k++) {
      const r = visit(play(board, ms[k]), id, ms[k], a, bb);
      if (max ? r.v > best : r.v < best) {
        best = r.v;
        bestMove = ms[k];
      }
      if (alphaBeta) {
        if (max) a = Math.max(a, best);
        else bb = Math.min(bb, best);
        if (record) trace.push({ op: "value", id, value: best, alpha: a, beta: bb });
        if (a >= bb) {
          if (record && k < ms.length - 1) trace.push({ op: "prune", id, reason: `${max ? "α" : "β"} cut: ${ms.length - 1 - k} move${ms.length - 1 - k > 1 ? "s" : ""} skipped` });
          break;
        }
      } else if (record) trace.push({ op: "value", id, value: best });
    }
    return { v: best, id, best: bestMove };
  };
  const r = visit(b, null, -1, -Infinity, Infinity);
  if (record) {
    // principal variation: follow the best child from the root by replaying values
    trace.push({ op: "path", ids: principal(trace) });
  }
  return { value: r.v, best: r.best, nodes, trace };
}

/** Principal variation from a minimax trace: from the root, repeatedly step to the child whose value equals the parent's. */
function principal(trace: TraceEvent[]): string[] {
  const kids = new Map<string, string[]>();
  const val = new Map<string, number>();
  const board = new Map<string, string>();
  let root = "";
  for (const e of trace) {
    if (e.op === "add") {
      if (e.parent === null) root = e.id;
      else kids.set(e.parent, [...(kids.get(e.parent) ?? []), e.id]);
      if (e.board) board.set(e.id, e.board);
    } else if (e.op === "value") val.set(e.id, e.value);
  }
  const path = [root];
  let cur = root;
  for (;;) {
    const ks = (kids.get(cur) ?? []).filter((k) => val.get(k) === val.get(cur));
    if (!ks.length) break;
    cur = ks[0];
    path.push(cur);
  }
  return path;
}

export const BOARDS: Record<string, string> = {
  // X to move, 5 empty squares: a small tree that still shows real pruning
  midgame: "xo..x.o..",
  // X can win now or must block: a sharp position
  sharp: "xo.xo....",
  endgame: "xoxoo.x..",
};

// ---------------------------------------------------------------- replay helpers

export type TreeNode = { id: string; parent: string | null; depth: number; label?: string; board?: string; cell?: number; g?: number; h?: number; children: string[] };

/** The full tree described by a trace (in insertion order) plus a tidy layout: x = leaf order, y = depth. */
export function treeLayout(trace: readonly TraceEvent[]) {
  const nodes = new Map<string, TreeNode>();
  const order: string[] = [];
  for (const e of trace)
    if (e.op === "add" && !nodes.has(e.id)) {
      const p = e.parent ? nodes.get(e.parent) : undefined;
      nodes.set(e.id, { id: e.id, parent: e.parent, depth: p ? p.depth + 1 : 0, label: e.label, board: e.board, cell: e.cell, g: e.g, h: e.h, children: [] });
      p?.children.push(e.id);
      order.push(e.id);
    }
  const x = new Map<string, number>();
  let leaf = 0;
  const place = (id: string): number => {
    const n = nodes.get(id)!;
    if (!n.children.length) {
      x.set(id, leaf++);
      return x.get(id)!;
    }
    const xs = n.children.map(place);
    const v = (xs[0] + xs[xs.length - 1]) / 2;
    x.set(id, v);
    return v;
  };
  for (const id of order) if (nodes.get(id)!.parent === null) place(id);
  const depth = Math.max(0, ...[...nodes.values()].map((n) => n.depth));
  return { nodes, order, x, leaves: Math.max(1, leaf), depth };
}

/** State of the replay after the first `k` events. */
export function replay(trace: readonly TraceEvent[], k: number) {
  const shown = new Set<string>();
  const values = new Map<string, { value: number; alpha?: number; beta?: number }>();
  const pruned = new Map<string, string | undefined>();
  let frontier: string[] = [];
  let current: string | null = null;
  let path: string[] = [];
  const expandedOrder: string[] = [];
  for (let i = 0; i < Math.min(k, trace.length); i++) {
    const e = trace[i];
    if (e.op === "add") shown.add(e.id);
    else if (e.op === "frontier") frontier = e.ids;
    else if (e.op === "expand") {
      current = e.id;
      expandedOrder.push(e.id);
    } else if (e.op === "value") {
      values.set(e.id, { value: e.value, alpha: e.alpha, beta: e.beta });
      current = e.id;
    } else if (e.op === "prune") pruned.set(e.id, e.reason);
    else if (e.op === "path") path = e.ids;
  }
  return { shown, values, pruned, frontier, current, path, expandedOrder };
}

// ---------------------------------------------------------------- maze generator

/**
 * A random maze carved by depth-first search (the "recursive backtracker"), then braided: each remaining inner wall
 * between two rooms is knocked down with probability `braid`, which adds loops (so paths stop being unique).
 * Rooms sit at even (row, col); odd sizes give a closed border. S top-left, G bottom-right. Seeded.
 */
export function makeMaze(rows: number, cols: number, seed = 1, braid = 0.15): string[] {
  let a = seed >>> 0 || 0x9e3779b9;
  const rnd = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const g: string[][] = Array.from({ length: rows }, () => Array.from({ length: cols }, () => "#"));
  const stack: [number, number][] = [[0, 0]];
  g[0][0] = ".";
  while (stack.length) {
    const [r, c] = stack[stack.length - 1];
    const opts = [[-2, 0], [0, 2], [2, 0], [0, -2]].filter(([dr, dc]) => {
      const rr = r + dr;
      const cc = c + dc;
      return rr >= 0 && cc >= 0 && rr < rows && cc < cols && g[rr][cc] === "#";
    });
    if (!opts.length) {
      stack.pop();
      continue;
    }
    const [dr, dc] = opts[Math.floor(rnd() * opts.length)];
    g[r + dr / 2][c + dc / 2] = ".";
    g[r + dr][c + dc] = ".";
    stack.push([r + dr, c + dc]);
  }
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      if (g[r][c] !== "#") continue;
      const horiz = r % 2 === 0 && c % 2 === 1 && c + 1 < cols;
      const vert = r % 2 === 1 && c % 2 === 0 && r + 1 < rows;
      if ((horiz || vert) && rnd() < braid) g[r][c] = ".";
    }
  g[0][0] = "S";
  const gr = rows - 1 - ((rows - 1) % 2);
  const gc = cols - 1 - ((cols - 1) % 2);
  g[gr][gc] = "G";
  return g.map((row) => row.join(""));
}

// ---------------------------------------------------------------- game search with depth limits and ordering

/** Lines still open for player p (no opponent mark on them). */
export const openLines = (b: string, p: "x" | "o") => LINES.filter((l) => l.every((i) => b[i] !== (p === "x" ? "o" : "x"))).length;

/**
 * Score for X used by the depth-limited player: a win is worth (1 + empty squares)/10 (so faster wins score more,
 * always ≥ 0.1), a draw 0, and an unfinished position at the depth limit (open X lines − open O lines)/100 (always
 * |·| ≤ 0.08, smaller than any win). Returns null when the game is not over.
 */
export function terminalScore(b: string): number | null {
  const w = winner(b);
  if (!w) return null;
  if (w === "draw") return 0;
  const e = moves(b).length;
  return (w === "x" ? 1 : -1) * (1 + e) / 10;
}
export const evalBoard = (b: string) => (openLines(b, "x") - openLines(b, "o")) / 100;

/** Centre, then corners, then edges: good moves first so alpha-beta cuts sooner. */
export const ORDER = [4, 0, 2, 6, 8, 1, 3, 5, 7];

export type GameSearchOptions = { depth?: number; alphaBeta?: boolean; ordering?: boolean };
export type GameSearchResult = { value: number; move: number; nodes: number };

/** Depth-limited minimax for the side to move (X maximises). Counts every position visited, root included. */
export function searchMove(b: string, { depth = 9, alphaBeta = true, ordering = false }: GameSearchOptions = {}): GameSearchResult {
  let nodes = 0;
  const visit = (board: string, d: number, alpha: number, beta: number): number => {
    nodes++;
    const t = terminalScore(board);
    if (t !== null) return t;
    if (d === 0) return evalBoard(board);
    const max = toMove(board) === "x";
    let best = max ? -Infinity : Infinity;
    const ms = ordering ? ORDER.filter((i) => board[i] === ".") : moves(board);
    for (const m of ms) {
      const v = visit(play(board, m), d - 1, alpha, beta);
      best = max ? Math.max(best, v) : Math.min(best, v);
      if (alphaBeta) {
        if (max) alpha = Math.max(alpha, best);
        else beta = Math.min(beta, best);
        if (alpha >= beta) break;
      }
    }
    return best;
  };
  nodes++;
  const max = toMove(b) === "x";
  const ms = ordering ? ORDER.filter((i) => b[i] === ".") : moves(b);
  let best = max ? -Infinity : Infinity;
  let move = ms[0] ?? -1;
  let alpha = -Infinity;
  let beta = Infinity;
  for (const m of ms) {
    // the root keeps exact child values only when not pruning; with alpha-beta the bound is enough to pick a best move
    const v = visit(play(b, m), depth - 1, alphaBeta ? alpha : -Infinity, alphaBeta ? beta : Infinity);
    if (max ? v > best : v < best) {
      best = v;
      move = m;
    }
    if (alphaBeta) {
      if (max) alpha = Math.max(alpha, best);
      else beta = Math.min(beta, best);
    }
  }
  return { value: best, move, nodes };
}

const SOLVED = new Map<string, number>();
/** Exact game value for X under perfect play: +1 X wins, 0 draw, −1 O wins (memoised over all 5,478 positions). */
export function solve(b: string): number {
  const hit = SOLVED.get(b);
  if (hit !== undefined) return hit;
  const w = winner(b);
  let v: number;
  if (w) v = w === "x" ? 1 : w === "o" ? -1 : 0;
  else {
    const vs = moves(b).map((m) => solve(play(b, m)));
    v = toMove(b) === "x" ? Math.max(...vs) : Math.min(...vs);
  }
  SOLVED.set(b, v);
  return v;
}

/** For each square: the exact value (for X) after the side to move plays there, or null if taken. */
export const moveValues = (b: string): (number | null)[] => [...b].map((c, i) => (c === "." && !winner(b) ? solve(play(b, i)) : null));

/** Size of the full game tree from b: positions visited by plain minimax, and complete games (leaves). */
export function gameTree(b = "........."): { nodes: number; games: number } {
  let nodes = 0;
  let games = 0;
  const rec = (x: string) => {
    nodes++;
    if (winner(x)) {
      games++;
      return;
    }
    for (const m of moves(x)) rec(play(x, m));
  };
  rec(b);
  return { nodes, games };
}

/** Number of distinct legal positions reachable from the empty board (terminal ones included). */
export function countPositions(): number {
  const seen = new Set<string>();
  const rec = (x: string) => {
    if (seen.has(x)) return;
    seen.add(x);
    if (!winner(x)) for (const m of moves(x)) rec(play(x, m));
  };
  rec(".........");
  return seen.size;
}

// ---------------------------------------------------------------- Monte Carlo tree search

/**
 * "uct": Kocsis & Szepesvári's UCT — select by Q + c·√(ln N_parent / N), expand one untried move, finish the game
 * with random moves (a rollout), back the result up. "puct": AlphaZero-style — select by Q + c·P·√N_parent / (1 + N)
 * with move priors P, expand all children at once, and score the leaf with a value guess instead of a rollout. Here a
 * small hand-made heuristic stands in for AlphaZero's trained network (see `prior` and `valueGuess`).
 */
export type MctsMode = "uct" | "puct";
export type MctsOptions = { c?: number; mode?: MctsMode; seed?: number };

export type MctsTree = {
  mode: MctsMode;
  c: number;
  board: string[];
  move: number[];
  parent: number[];
  kids: number[][];
  untried: number[][];
  depth: number[];
  /** visits */
  N: number[];
  /** total reward for the player who made the move INTO this node (win 1, draw ½, loss 0) */
  W: number[];
  /** prior probability of the move into this node (puct) */
  P: number[];
  iterations: number;
  /** the latest iteration, for drawing: selected node ids (root first), rollout squares in play order, result for the root player */
  last: { path: number[]; rollout: number[]; result: number } | null;
  rnd: () => number;
};

function seeded(seed: number) {
  let a = seed >>> 0 || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Hand-made move priors (a stand-in policy network): win now ≫ block ≫ centre > corner > edge. Sums to 1. */
export function prior(b: string): number[] {
  const me = toMove(b);
  const them = me === "x" ? "o" : "x";
  const ms = moves(b);
  const score = ms.map((m) => {
    if (winner(b.slice(0, m) + me + b.slice(m + 1)) === me) return 12;
    if (winner(b.slice(0, m) + them + b.slice(m + 1)) === them) return 6;
    return m === 4 ? 2 : m % 2 === 0 ? 1.5 : 1;
  });
  const s = score.reduce((x, y) => x + y, 0);
  const out = new Array(9).fill(0);
  ms.forEach((m, i) => (out[m] = score[i] / s));
  return out;
}

/** Hand-made value guess (a stand-in value network) for the player who just moved into b: in [0, 1]. */
export function valueGuess(b: string): number {
  const w = winner(b);
  const mover = toMove(b) === "x" ? "o" : "x";
  if (w) return w === "draw" ? 0.5 : w === mover ? 1 : 0;
  const next = toMove(b);
  // the side to move can win at once → bad for the mover
  for (const m of moves(b)) if (winner(b.slice(0, m) + next + b.slice(m + 1)) === next) return 0.1;
  return Math.max(0.15, Math.min(0.85, 0.5 + 0.06 * (openLines(b, mover) - openLines(b, next))));
}

export function mctsCreate(b: string, { c = 1.4, mode = "uct", seed = 1 }: MctsOptions = {}): MctsTree {
  return {
    mode, c, board: [b], move: [-1], parent: [-1], kids: [[]], untried: [winner(b) ? [] : moves(b)], depth: [0],
    N: [0], W: [0], P: [1], iterations: 0, last: null, rnd: seeded(seed),
  };
}

function addNode(t: MctsTree, p: number, m: number, P: number) {
  const id = t.board.length;
  const b = play(t.board[p], m);
  t.board.push(b);
  t.move.push(m);
  t.parent.push(p);
  t.kids.push([]);
  t.untried.push(winner(b) ? [] : t.mode === "uct" ? moves(b) : []);
  t.depth.push(t.depth[p] + 1);
  t.N.push(0);
  t.W.push(0);
  t.P.push(P);
  t.kids[p].push(id);
  return id;
}

const expandedFully = (t: MctsTree, n: number) => (t.mode === "uct" ? t.untried[n].length === 0 : t.kids[n].length > 0 || !!winner(t.board[n]));

/** The child that selection would pick at node n. */
export function selectChild(t: MctsTree, n: number): number {
  let best = -1;
  let bestS = -Infinity;
  for (const k of t.kids[n]) {
    const q = t.N[k] ? t.W[k] / t.N[k] : 0.5;
    const u = t.mode === "uct" ? (t.N[k] ? t.c * Math.sqrt(Math.log(Math.max(1, t.N[n])) / t.N[k]) : Infinity) : t.c * t.P[k] * Math.sqrt(t.N[n]) / (1 + t.N[k]);
    const s = q + u;
    if (s > bestS) {
      bestS = s;
      best = k;
    }
  }
  return best;
}

/** Run k iterations of select → expand → simulate (or evaluate) → back up. */
export function mctsRun(t: MctsTree, k: number): MctsTree {
  for (let it = 0; it < k; it++) {
    let n = 0;
    const path = [0];
    while (expandedFully(t, n) && t.kids[n].length) {
      n = selectChild(t, n);
      path.push(n);
    }
    let reward: number; // for the player who moved into n
    const rollout: number[] = [];
    if (t.mode === "uct") {
      if (t.untried[n].length) {
        const i = Math.floor(t.rnd() * t.untried[n].length);
        const m = t.untried[n].splice(i, 1)[0];
        n = addNode(t, n, m, 0);
        path.push(n);
      }
      let b = t.board[n];
      while (!winner(b)) {
        const ms = moves(b);
        const m = ms[Math.floor(t.rnd() * ms.length)];
        b = play(b, m);
        rollout.push(m);
      }
      const w = winner(b)!;
      const mover = toMove(t.board[n]) === "x" ? "o" : "x";
      reward = w === "draw" ? 0.5 : w === mover ? 1 : 0;
    } else {
      const b = t.board[n];
      if (!winner(b) && !t.kids[n].length) {
        const pr = prior(b);
        for (const m of moves(b)) addNode(t, n, m, pr[m]);
      }
      reward = valueGuess(b);
    }
    // back up: alternate perspective each level
    let r = reward;
    for (let i = path.length - 1; i >= 0; i--) {
      t.N[path[i]]++;
      t.W[path[i]] += r;
      r = 1 - r;
    }
    t.iterations++;
    // the mover into a node at odd depth is the root player
    t.last = { path, rollout, result: path.length % 2 === 0 ? reward : 1 - reward };
  }
  return t;
}

/** Root children: move, visits, mean value for the root player, prior. */
export function mctsRootStats(t: MctsTree): { move: number; N: number; Q: number; P: number }[] {
  return t.kids[0].map((k) => ({ move: t.move[k], N: t.N[k], Q: t.N[k] ? t.W[k] / t.N[k] : NaN, P: t.P[k] }));
}

/** The move MCTS plays: the most visited root child (ties → higher Q). */
export function mctsBest(t: MctsTree): number {
  const s = mctsRootStats(t);
  if (!s.length) return -1;
  return s.reduce((a, b) => (b.N > a.N || (b.N === a.N && (b.Q || 0) > (a.Q || 0)) ? b : a)).move;
}
