"use client";
// @visual view
// @height 760
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { BOARDS, MAZES, gridSearch, minimax, parseMaze, replay, toMove, treeLayout, type GridAlgo, type TraceEvent } from "@/lib/ml/search";
import { Pills } from "./aiKit";

export type SearchTreeProps = {
  /** a precomputed trace to replay (see lib/ml/search.ts TraceEvent: add / frontier / expand / value / prune / path) */
  trace?: TraceEvent[];
  /** maze mode: rows ("S" start, "G" goal, "#" wall, "2"–"9" slow terrain) or a preset: "small", "open", "terrain", "trap" */
  maze?: string[] | string;
  /** maze algorithm: "bfs" | "dfs" | "ucs" | "greedy" | "astar" (default "bfs"); `algorithms` adds a switcher */
  algorithm?: GridAlgo;
  algorithms?: GridAlgo[];
  /** game mode (default when no trace/maze): tic-tac-toe from `board` (9 chars x/o/., or preset "midgame" | "sharp" | "endgame") */
  board?: string;
  /** game mode: prune with alpha-beta (default false); `compare` shows a minimax / alpha-beta switch */
  alphaBeta?: boolean;
  compare?: boolean;
  /** start at this step (default 0; reduced motion starts at the end) */
  start?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "step", "expanded" (nodes expanded so far), "frontier" (frontier size now), "nodes" (nodes
   * shown), "pruned" (cut-offs so far), "pathLength" (moves on the solution path, once found), "value" (root value, game),
   * "cost" (path cost, maze).
   */
  task?: TaskSpec & { on?: "step" | "expanded" | "frontier" | "nodes" | "pruned" | "pathLength" | "value" | "cost" };
};

const ALGO_LABEL: Record<GridAlgo, string> = { bfs: "BFS", dfs: "DFS", ucs: "UCS", greedy: "Greedy", astar: "A*" };

/**
 * SearchTree — watch a search tree grow, one event at a time. Nodes appear as they are generated, the frontier
 * (open list) glows orange, the node being expanded is ringed, values bubble up from the leaves, cut-off
 * branches are marked ✂ and the answer path lights up at the end. Three sources: a precomputed `trace`; a maze
 * (BFS / DFS / UCS / greedy / A* from lib/ml/search.ts, with the maze drawn alongside: explored cells shaded by
 * order, frontier cells outlined, the path in yellow); or tic-tac-toe minimax / alpha-beta (▲ = X to move, a max
 * node; ▼ = O, a min node; values +1 X wins, 0 draw, −1 O wins; the current position is drawn beside the tree with
 * α and β). Step with ◀ ▶, the slider, or Play; keyboard: the slider and buttons. Reduced motion: starts on the
 * final frame.
 * Links: "frontier" (5 accent), "expanded" (1 blue, expanded nodes/cells), "value" (2 green, backed-up values),
 * "pruned" (4 pink, cut-offs), "path" (3 yellow, the answer).
 */
export function SearchTree({ trace: given, maze, algorithm = "bfs", algorithms, board = "midgame", alphaBeta = false, compare = false, start = 0, title, task }: SearchTreeProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const mode: "trace" | "maze" | "game" = given ? "trace" : maze ? "maze" : "game";
  const [algo, setAlgo] = useState<GridAlgo>(algorithm);
  const [ab, setAb] = useState(alphaBeta);
  const mz = useMemo(() => (mode === "maze" ? parseMaze(typeof maze === "string" ? MAZES[maze] ?? MAZES.small : maze!) : null), [mode, maze]);
  const b0 = BOARDS[board] ?? board;
  const run = useMemo(() => {
    if (mode === "trace") return { trace: given!, extra: null };
    if (mode === "maze") {
      const r = gridSearch(mz!, algo);
      return { trace: r.trace, extra: { cost: r.cost, pathCells: r.path } };
    }
    const r = minimax(b0, ab);
    return { trace: r.trace, extra: { value: r.value, nodes: r.nodes } };
  }, [mode, given, mz, algo, b0, ab]);
  const trace = run.trace;
  const total = trace.length;
  const lay = useMemo(() => treeLayout(trace), [trace]);
  const [k, setK] = useState(() => (reduced ? total : Math.min(start, total)));
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(mode === "game" ? 12 : 6);
  const [acc, setAcc] = useState(0);
  const step = Math.min(k, total);
  const st = useMemo(() => replay(trace, step), [trace, step]);
  const fL = useLink("frontier");
  const eL = useLink("expanded");
  const vL = useLink("value");
  const pL = useLink("pruned");
  const yL = useLink("path");

  const describe = (e: TraceEvent) => {
    const n = (id: string) => lay.nodes.get(id)?.label ?? id;
    switch (e.op) {
      case "add": return `Generated ${n(e.id)}.`;
      case "expand": return `Expanding ${n(e.id)}.`;
      case "frontier": return `Frontier holds ${e.ids.length}.`;
      case "value": return `${n(e.id)} is worth ${fmt(e.value)}${e.alpha !== undefined ? ` (α ${fmtAB(e.alpha)}, β ${fmtAB(e.beta!)})` : ""}.`;
      case "prune": return `Pruned at ${n(e.id)}: ${e.reason ?? "skipped"}.`;
      case "path": return `Answer found: ${e.ids.length - 1} moves.`;
    }
  };
  const summary = (nk: number) => {
    const s = replay(trace, nk);
    return `Done: ${s.shown.size} nodes, ${s.expandedOrder.length} expanded${s.pruned.size ? `, ${s.pruned.size} cut-offs` : ""}${s.path.length ? `, answer ${s.path.length - 1} moves` : ""}.`;
  };

  useRaf(playing, (dt) => {
    const a = acc + dt * speed;
    const n = Math.floor(a);
    setAcc(a - n);
    if (!n) return;
    const nk = Math.min(total, step + n);
    setK(nk);
    if (nk >= total) {
      setPlaying(false);
      announce(summary(nk));
    }
  });
  const go = (nk: number) => {
    const c = Math.max(0, Math.min(total, nk));
    setK(c);
    setPlaying(false);
    const e = trace[c - 1];
    if (e) announce(describe(e));
  };
  const reset = () => {
    setK(0);
    setPlaying(false);
  };

  const rootId = lay.order[0];
  const tv: Record<string, number> = {
    step, expanded: st.expandedOrder.length, frontier: st.frontier.length, nodes: st.shown.size, pruned: st.pruned.size,
    pathLength: st.path.length ? st.path.length - 1 : NaN, value: rootId ? (st.values.get(rootId)?.value ?? NaN) : NaN,
    cost: mode === "maze" && st.path.length ? (run.extra as { cost: number }).cost : NaN,
  };
  const done = useTask(task, tv[task?.on ?? "step"] ?? NaN);

  // ---- tree geometry
  const COLW = lay.leaves > 60 ? 12 : lay.leaves > 30 ? 18 : 30;
  const ROWH = mode === "maze" ? 34 : 64;
  const W = Math.max(320, lay.leaves * COLW + 40);
  const H = (lay.depth + 1) * ROWH + 40;
  const X = (id: string) => 20 + (lay.x.get(id)! + 0.5) * ((W - 40) / lay.leaves);
  const Y = (id: string) => 24 + lay.nodes.get(id)!.depth * ROWH;
  const front = new Set(st.frontier);
  const onPath = new Set(st.path);
  const r = Math.max(3, Math.min(9, ((W - 40) / lay.leaves) * 0.35));
  const cur = st.current ? lay.nodes.get(st.current) : null;

  const desc = `${mode === "maze" ? `${ALGO_LABEL[algo]} on a ${mz!.rows} by ${mz!.cols} maze` : mode === "game" ? `Tic-tac-toe ${ab ? "alpha-beta" : "minimax"} search` : "Search trace"}: step ${step} of ${total}. ${summary(step)}`;

  return (
    <Frame
      title={title ?? (mode === "maze" ? `Search, live: ${ALGO_LABEL[algo]}` : mode === "game" ? (ab ? "Alpha-beta: same answer, fewer nodes" : "Minimax: look ahead, assume the best reply") : "Search tree")}
      desc={desc}
      controls={
        <>
          {mode === "maze" && (algorithms?.length ?? 0) > 1 && <Pills label="Algorithm" value={algo} options={algorithms!.map((a) => ({ v: a, label: ALGO_LABEL[a] }))} onChange={(a) => { setAlgo(a); setK(reduced ? Infinity : 0); setPlaying(false); }} />}
          {mode === "game" && compare && <Pills label="Search" value={ab ? "ab" : "mm"} options={[{ v: "mm", label: "minimax" }, { v: "ab", label: "alpha-beta" }]} onChange={(v) => { setAb(v === "ab"); setK(reduced ? Infinity : 0); setPlaying(false); }} />}
          <Slider label="speed" value={speed} min={1} max={60} onChange={setSpeed} format={(v) => `${v}/s`} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => { if (reduced) return go(total); if (step >= total) setK(0); setPlaying((p) => !p); }} />
        <Button onClick={() => go(step - 1)}>◀</Button>
        <Button onClick={() => go(step + 1)}>▶</Button>
        <Button onClick={reset}>↺</Button>
        <Slider label="step" value={step} min={0} max={total} onChange={go} />
      </div>
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_auto]">
        <div className="overflow-x-auto rounded-lg border border-line bg-surface-2" tabIndex={0} role="group" aria-label="Search tree (scrolls sideways when wide)">
          <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" style={{ minWidth: Math.min(W, lay.leaves * 9 + 40) }} aria-hidden>
            {lay.order.map((id) => {
              const n = lay.nodes.get(id)!;
              if (!st.shown.has(id) || !n.parent) return null;
              const hot = onPath.has(id) && onPath.has(n.parent);
              return <path key={`e${id}`} d={`M${X(n.parent)},${Y(n.parent)}L${X(id)},${Y(id)}`} stroke={hot ? "var(--link-3)" : "var(--ink)"} strokeOpacity={hot ? 1 : 0.25} strokeWidth={hot ? (yL.on ? 5 : 3) : 1} />;
            })}
            {lay.order.map((id) => {
              if (!st.shown.has(id)) return null;
              const n = lay.nodes.get(id)!;
              const x = X(id);
              const y = Y(id);
              const v = st.values.get(id);
              const isMax = n.board ? toMove(n.board) === "x" : null;
              const expanded = st.expandedOrder.includes(id);
              const fill = v ? (v.value > 0 ? "var(--accent)" : v.value < 0 ? "var(--link-1)" : "var(--muted)") : expanded ? "var(--link-1)" : "var(--surface)";
              const stroke = front.has(id) ? "var(--accent)" : onPath.has(id) ? "var(--link-3)" : "var(--ink)";
              const shape = isMax === null
                ? <circle cx={x} cy={y} r={r} fill={fill} fillOpacity={v || expanded ? 0.85 : 1} stroke={stroke} strokeWidth={front.has(id) ? (fL.on ? 3.5 : 2.5) : 1.2} />
                : <path d={isMax ? `M${x},${y - r * 1.2}L${x + r * 1.1},${y + r * 0.8}L${x - r * 1.1},${y + r * 0.8}Z` : `M${x},${y + r * 1.2}L${x + r * 1.1},${y - r * 0.8}L${x - r * 1.1},${y - r * 0.8}Z`} fill={fill} stroke={stroke} strokeWidth={1.2} />;
              return (
                <g key={id}>
                  {shape}
                  {st.current === id && <circle cx={x} cy={y} r={r + 5} fill="none" stroke="var(--ink)" strokeWidth={2} />}
                  {v && r >= 5 && mode === "game" && (
                    <text {...vL.props} x={x} y={y + r + 13} fontSize={11} textAnchor="middle" fill="var(--link-2)" fontWeight={vL.on ? 700 : 400}>{v.value > 0 ? "+1" : v.value < 0 ? "−1" : "0"}</text>
                  )}
                  {mode === "maze" && n.g !== undefined && r >= 6 && (
                    <text x={x + r + 2} y={y - r} fontSize={9} fill="var(--muted)">{algo === "astar" ? `${n.g}+${n.h}` : algo === "greedy" ? `h${n.h}` : `${n.g}`}</text>
                  )}
                  {st.pruned.has(id) && (
                    <g {...pL.props}>
                      <path d={`M${x},${y + r}l${8},${ROWH * 0.45}`} stroke="var(--link-4)" strokeWidth={pL.on ? 3 : 1.5} strokeDasharray="3 3" />
                      <text x={x + 10} y={y + r + ROWH * 0.45} fontSize={11} fill="var(--link-4)">✂</text>
                    </g>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
        <div className="mx-auto w-full max-w-xs space-y-2 md:w-60">
          {mode === "maze" && mz && <MazePanel m={mz} lay={lay} st={st} eOn={eL.on} fOn={fL.on} pOn={yL.on} />}
          {mode === "game" && <BoardPanel board={cur?.board ?? b0} v={st.current ? st.values.get(st.current) : undefined} />}
          <dl className="grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-xs">
            <dt className="text-muted">step</dt><dd className="text-right">{step}/{total}</dd>
            <dt className="text-muted" {...eL.props}>expanded</dt><dd className="text-right" style={{ color: "var(--link-1)" }}>{st.expandedOrder.length}</dd>
            {mode !== "game" && (<><dt className="text-muted" {...fL.props}>frontier</dt><dd className="text-right" style={{ color: "var(--accent)" }}>{st.frontier.length}</dd></>)}
            <dt className="text-muted">nodes</dt><dd className="text-right">{st.shown.size}</dd>
            {mode !== "maze" && (<><dt className="text-muted" {...pL.props}>cut-offs</dt><dd className="text-right" style={{ color: "var(--link-4)" }}>{st.pruned.size}</dd></>)}
            {st.path.length > 0 && (<><dt className="text-muted" {...yL.props}>answer</dt><dd className="text-right" style={{ color: "var(--link-3)" }}>{st.path.length - 1} moves{mode === "maze" ? `, cost ${tv.cost}` : ""}</dd></>)}
            {mode === "game" && Number.isFinite(tv.value) && (<><dt className="text-muted" {...vL.props}>root value</dt><dd className="text-right" style={{ color: "var(--link-2)" }}>{tv.value > 0 ? "+1 X wins" : tv.value < 0 ? "−1 O wins" : "0 draw"}</dd></>)}
          </dl>
          {mode === "game" && st.current && st.pruned.get(st.current) && <p className="text-xs" style={{ color: "var(--link-4)" }}>✂ {st.pruned.get(st.current)}</p>}
        </div>
      </div>
    </Frame>
  );
}

const fmtAB = (v: number) => (v === Infinity ? "+∞" : v === -Infinity ? "−∞" : fmt(v));

function BoardPanel({ board, v }: { board: string; v?: { value: number; alpha?: number; beta?: number } }) {
  const S = 40;
  return (
    <div>
      <svg viewBox={`0 0 ${3 * S} ${3 * S}`} className="mx-auto w-32" role="img" aria-label={`Position: ${board.replace(/\./g, "_")}. ${toMove(board) === "x" ? "X" : "O"} to move.`}>
        <path d={`M${S},4V${3 * S - 4}M${2 * S},4V${3 * S - 4}M4,${S}H${3 * S - 4}M4,${2 * S}H${3 * S - 4}`} stroke="var(--muted)" strokeWidth={2} />
        {[...board].map((c, i) => {
          const x = (i % 3) * S + S / 2;
          const y = Math.floor(i / 3) * S + S / 2;
          if (c === "x") return <path key={i} d={`M${x - 11},${y - 11}L${x + 11},${y + 11}M${x + 11},${y - 11}L${x - 11},${y + 11}`} stroke="var(--accent)" strokeWidth={4} strokeLinecap="round" />;
          if (c === "o") return <circle key={i} cx={x} cy={y} r={12} fill="none" stroke="var(--link-1)" strokeWidth={4} />;
          return null;
        })}
      </svg>
      <p className="mt-1 text-center font-mono text-xs text-muted">
        {toMove(board) === "x" ? "▲ X (max)" : "▼ O (min)"} to move
        {v?.alpha !== undefined && (
          <>
            {" · "}α {fmtAB(v.alpha)} β {fmtAB(v.beta!)}
          </>
        )}
      </p>
    </div>
  );
}

function MazePanel({ m, lay, st, eOn, fOn, pOn }: { m: ReturnType<typeof parseMaze>; lay: ReturnType<typeof treeLayout>; st: ReturnType<typeof replay>; eOn: boolean; fOn: boolean; pOn: boolean }) {
  const S = 24;
  const cellOf = (id: string) => lay.nodes.get(id)?.cell ?? -1;
  const order = new Map(st.expandedOrder.map((id, i) => [cellOf(id), i]));
  const front = new Set(st.frontier.map(cellOf));
  const path = new Set(st.path.map(cellOf));
  const cur = st.current ? cellOf(st.current) : -1;
  const n = Math.max(1, st.expandedOrder.length);
  return (
    <svg viewBox={`-1 -1 ${m.cols * S + 2} ${m.rows * S + 2}`} className="w-full" role="img" aria-label={`Maze: ${order.size} cells explored, ${front.size} on the frontier${path.size ? `, path of ${path.size - 1} moves` : ""}.`}>
      {m.cells.map((c, i) => {
        const x = (i % m.cols) * S;
        const y = Math.floor(i / m.cols) * S;
        const o = order.get(i);
        return (
          <g key={i}>
            <rect x={x + 0.5} y={y + 0.5} width={S - 1} height={S - 1} rx={3} fill={c === "#" ? "var(--muted)" : "var(--surface-2)"} fillOpacity={c === "#" ? 0.55 : 1} stroke="var(--line)" strokeWidth={0.5} />
            {/[2-9]/.test(c) && <rect x={x + 0.5} y={y + 0.5} width={S - 1} height={S - 1} rx={3} fill="var(--link-4)" fillOpacity={0.12 + Number(c) * 0.04} />}
            {o !== undefined && <rect x={x + 0.5} y={y + 0.5} width={S - 1} height={S - 1} rx={3} fill="var(--link-1)" fillOpacity={(eOn ? 0.3 : 0.15) + 0.5 * (1 - o / n)} />}
            {front.has(i) && <rect x={x + 2} y={y + 2} width={S - 4} height={S - 4} rx={3} fill="none" stroke="var(--accent)" strokeWidth={fOn ? 3 : 2} />}
            {path.has(i) && <circle cx={x + S / 2} cy={y + S / 2} r={pOn ? 6 : 4.5} fill="var(--link-3)" />}
            {i === cur && <rect x={x + 1} y={y + 1} width={S - 2} height={S - 2} rx={3} fill="none" stroke="var(--ink)" strokeWidth={2} />}
            {(c === "S" || c === "G") && <text x={x + S / 2} y={y + S / 2 + 4} fontSize={12} textAnchor="middle" fill="var(--ink)" fontWeight={700}>{c}</text>}
            {/[2-9]/.test(c) && <text x={x + S - 4} y={y + 9} fontSize={7} textAnchor="end" fill="var(--muted)">{c}</text>}
          </g>
        );
      })}
    </svg>
  );
}

export const demo: SearchTreeProps = { maze: "trap", algorithm: "astar", algorithms: ["bfs", "dfs", "greedy", "astar"] };
