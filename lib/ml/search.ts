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
 * A*: lowest g + h with the Manhattan heuristic (admissible and consistent for unit-or-more step costs, so A*
 * returns an optimal path). Ties break by insertion order, so runs are reproducible.
 */
export function gridSearch(m: Maze, algo: GridAlgo, maxExpand = 10000): GridResult {
  const h = (s: number) => (m.goal < 0 ? 0 : manhattan(m, s, m.goal));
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
  const key = (f: F) => (algo === "ucs" ? f.g : algo === "greedy" ? h(f.s) : algo === "astar" ? f.g + h(f.s) : 0);
  const pop = (): F => {
    if (algo === "bfs") return frontier.shift()!;
    if (algo === "dfs") return frontier.pop()!;
    let bi = 0;
    for (let i = 1; i < frontier.length; i++) {
      const a = key(frontier[i]);
      const b = key(frontier[bi]);
      if (a < b || (a === b && frontier[i].order < frontier[bi].order)) bi = i;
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
