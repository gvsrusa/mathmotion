"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { MAZES, makeMaze, parseMaze, type GridAlgo } from "@/lib/ml/search";
import { Pills } from "../aiKit";
import { ALGO_NAME, BRUSHES, MazeBoard, paintRows, raceFrames, type Brush } from "./mazeParts";

type Metric = "expanded" | "cost" | "pathLength" | "memory";

export type DrawYourMazeProps = {
  /** rows ("#" wall, "S", "G", "." floor, "2"–"9" mud costing that much) or a preset: "small", "open", "terrain", "trap", "random" (a DFS-carved maze), "field" (empty 9×13) */
  maze?: string[] | string;
  /** the racers (default ["bfs", "dfs", "ucs"]); any of bfs, dfs, ucs, greedy, astar */
  algorithms?: GridAlgo[];
  /** let the learner paint walls / mud / start / goal (default true) */
  editable?: boolean;
  /** which brushes to offer (default all: "#", "5", ".", "S", "G") */
  brushes?: Brush[];
  /** expansions per second (default 8) */
  speed?: number;
  /** seed for the "random" preset and the 🎲 button (default 1) */
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "walls" / "mud" (cells painted), or a racer metric for `algo` — "expanded" (cells looked
   * at before finding G), "cost" (path cost), "pathLength" (moves), "memory" (most cells ever waiting in its
   * frontier) — or "gap": metric(algo) − metric(vs) using `metric` (default "pathLength"). Race metrics count only
   * once that racer has finished.
   */
  task?: TaskSpec & { on?: "walls" | "mud" | Metric | "gap"; algo?: GridAlgo; vs?: GridAlgo; metric?: Metric };
};

const FIELD = ["S............", ".............", ".............", ".............", "......#......", ".............", ".............", ".............", "............G"];

function presetRows(maze: DrawYourMazeProps["maze"], seed: number): string[] {
  if (Array.isArray(maze)) return maze;
  if (maze === "random") return makeMaze(9, 13, seed, 0.18);
  if (maze === "field" || !maze) return FIELD;
  return MAZES[maze] ?? FIELD;
}

/**
 * DrawYourMaze — a maze race. Paint walls and mud (drag with a mouse, tap on a phone, or arrows + Enter), then
 * press Play: every racer takes one "look" (expands one cell) per tick on the same maze, side by side. Explored
 * cells glow blue in a moving wavefront, the frontier is outlined orange, and when a racer reaches the flag its
 * path lights up yellow and Dot walks it. Each card counts looks, path moves, path cost (mud costs 5) and memory
 * (the biggest frontier). 🏁 marks who finished first; ★ marks every racer whose path is cheapest. Uses
 * gridSearch from lib/ml/search.ts (BFS, DFS, UCS, greedy, A* with Manhattan h). 🎲 carves a fresh maze with DFS.
 * Links: "expanded" (1 blue), "frontier" (5 accent), "path" (3 yellow), "cost" (4 pink, mud + cost), "memory"
 * (2 green, biggest frontier).
 */
export function DrawYourMaze({ maze, algorithms = ["bfs", "dfs", "ucs"], editable = true, brushes, speed: sp0 = 8, seed: seed0 = 1, title, task }: DrawYourMazeProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [seed, setSeed] = useState(seed0);
  const [rows, setRows] = useState<string[]>(() => presetRows(maze, seed0));
  const [brush, setBrush] = useState<Brush>("#");
  const [k, setK] = useState(() => (reduced ? Infinity : 0));
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(sp0);
  const acc = useRef(0);
  const dragBrush = useRef<Brush>("#");
  const m = useMemo(() => parseMaze(rows), [rows]);
  const runs = useMemo(() => algorithms.map((a) => ({ a, r: raceFrames(m, a) })), [m, algorithms]);
  const longest = Math.max(...runs.map((x) => x.r.expanded.length));
  const end = longest + 1 + Math.max(...runs.map((x) => x.r.path.length)); // finish + Dot's walk
  const tick = Math.min(k, end);
  const best = Math.min(...runs.map((x) => x.r.cost));
  const firstDone = Math.min(...runs.map((x) => (x.r.path.length ? x.r.expanded.length : Infinity)));
  const eL = useLink("expanded");
  const fL = useLink("frontier");
  const pL = useLink("path");
  const cL = useLink("cost");
  const mL = useLink("memory");

  useRaf(playing, (dt) => {
    acc.current += dt * speed;
    const n = Math.floor(acc.current);
    if (!n) return;
    acc.current -= n;
    const nk = Math.min(end, tick + n);
    setK(nk);
    if (nk >= end) {
      setPlaying(false);
      announce(runs.map(({ a, r }) => `${ALGO_NAME[a]}: ${r.path.length ? `${r.expanded.length} looks, ${r.path.length - 1} moves, cost ${r.cost}` : "no path"}`).join(". ") + ".");
    }
  });

  const restart = (nr: string[]) => {
    setRows(nr);
    setK(reduced ? Infinity : 0);
    setPlaying(false);
  };
  const paint = (cell: number, mode: "toggle" | "drag") => {
    if (!editable) return;
    let b = mode === "drag" ? dragBrush.current : brush;
    if (mode === "toggle") {
      if ((b === "#" || b === "5") && m.cells[cell] === b) b = ".";
      dragBrush.current = b;
    }
    if (b === "S" || b === "G") dragBrush.current = ".";
    if (mode === "drag" && (b === "S" || b === "G")) return;
    const nr = paintRows(rows, cell, b);
    if (nr.join() === rows.join()) return;
    restart(nr);
    if (mode === "toggle") announce(`${b === "." ? "Cleared" : BRUSHES.find((x) => x.v === b)!.label.slice(2)} at row ${Math.floor(cell / m.cols) + 1}, column ${(cell % m.cols) + 1}.`);
  };

  const metric = (a: GridAlgo | undefined, mt: Metric) => {
    const x = runs.find((y) => y.a === a) ?? runs[0];
    if (tick < x.r.expanded.length || !x.r.path.length) return NaN;
    return mt === "expanded" ? x.r.expanded.length : mt === "cost" ? x.r.cost : mt === "pathLength" ? x.r.path.length - 1 : x.r.maxFrontier;
  };
  const on = task?.on ?? "walls";
  const tv =
    on === "walls" ? m.cells.filter((c) => c === "#").length
    : on === "mud" ? m.cells.filter((c) => /[2-9]/.test(c)).length
    : on === "gap" ? metric(task?.algo, task?.metric ?? "pathLength") - metric(task?.vs, task?.metric ?? "pathLength")
    : metric(task?.algo, on);
  const done = useTask(task, tv);
  const cols = runs.length >= 3 ? "sm:grid-cols-3" : runs.length === 2 ? "sm:grid-cols-2" : "";
  const desc = `${m.rows} by ${m.cols} maze, ${m.cells.filter((c) => c === "#").length} walls. ` + runs.map(({ a, r }) => `${ALGO_NAME[a]} ${tick >= r.expanded.length ? (r.path.length ? `finished: ${r.expanded.length} looks, path cost ${r.cost}` : "found no path") : `has looked at ${Math.min(tick, r.expanded.length)} cells`}`).join("; ") + ".";

  return (
    <Frame
      title={title ?? `Maze race: ${algorithms.map((a) => ALGO_NAME[a]).join(" vs ")}`}
      desc={desc}
      controls={
        <>
          {editable && <Pills label="Paint" value={brush} options={BRUSHES.filter((b) => !brushes || brushes.includes(b.v))} onChange={setBrush} />}
          <Slider label="speed" value={speed} min={1} max={60} onChange={setSpeed} format={(v) => `${v}/s`} />
          {editable && (
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => { const s = seed + 1; setSeed(s); restart(makeMaze(9, 13, s, 0.18)); announce("New maze carved by depth-first search."); }}>🎲 new maze</Button>
              <Button onClick={() => restart(FIELD)}>empty field</Button>
              <Button onClick={() => restart(presetRows(maze, seed0))}>original</Button>
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => { if (reduced) { setK(end); return; } if (tick >= end) setK(0); setPlaying((p) => !p); }} />
        <Button onClick={() => { setPlaying(false); setK(Math.min(end, tick + 1)); }}>+1 look</Button>
        <Button onClick={() => { setPlaying(false); setK(end); }}>⏭ finish</Button>
        <Button onClick={() => { setPlaying(false); setK(0); }}>↺</Button>
        <span className="font-mono text-xs text-muted">tick {Math.min(tick, longest)}</span>
      </div>
      <div className={`grid grid-cols-1 gap-3 ${cols}`}>
        {runs.map(({ a, r }, idx) => {
          const kk = Math.min(tick, r.expanded.length);
          const finished = tick >= r.expanded.length;
          const walk = finished ? tick - r.expanded.length : 0;
          const optimal = r.path.length > 0 && r.cost === best;
          return (
            <div key={a} className="min-w-0 rounded-xl border border-line p-2">
              <div className="mb-1 flex items-baseline justify-between gap-2">
                <span className="font-mono text-sm font-bold">{ALGO_NAME[a]}</span>
                <span className="text-xs text-muted">{a === "bfs" ? "ripples out" : a === "dfs" ? "dives deep" : a === "ucs" ? "cheapest first" : a === "greedy" ? "closest-looking first" : "cheap + close"}</span>
              </div>
              <MazeBoard
                m={m}
                view={{ k: kk, run: r, finished, walk }}
                editable={editable && idx === 0}
                onPaint={editable ? paint : undefined}
                label={`${ALGO_NAME[a]} maze${editable && idx === 0 ? " (paintable)" : ""}`}
                links={{ e: eL.on, f: fL.on, p: pL.on, cost: cL.on }}
              />
              <dl className="mt-1.5 grid grid-cols-2 gap-x-2 font-mono text-xs">
                <dt className="text-muted" {...eL.props}>looks</dt>
                <dd className="text-right" style={{ color: "var(--link-1)" }}>{kk}{finished && r.path.length && r.expanded.length === firstDone ? " 🏁" : ""}</dd>
                <dt className="text-muted" {...mL.props}>memory</dt>
                <dd className="text-right" style={{ color: "var(--link-2)" }}>{finished ? r.maxFrontier : Math.max(0, ...r.frontiers.slice(0, kk).map((f) => f.length))}</dd>
                <dt className="text-muted" {...pL.props}>path</dt>
                <dd className="text-right" style={{ color: "var(--link-3)" }}>{finished ? (r.path.length ? `${r.path.length - 1} moves` : "none!") : "…"}</dd>
                <dt className="text-muted" {...cL.props}>cost</dt>
                <dd className="text-right" style={{ color: "var(--link-4)" }}>{finished && r.path.length ? `${r.cost}${optimal ? " ★" : ""}` : "…"}</dd>
              </dl>
            </div>
          );
        })}
      </div>
      <p className="mt-2 text-xs text-muted">{editable ? "Paint on the first maze (all racers share it). " : ""}🏁 first to the flag · ★ cheapest path · mud ≈ costs 5 per step</p>
    </Frame>
  );
}

export const demo: DrawYourMazeProps = { maze: "terrain", algorithms: ["bfs", "dfs", "ucs"] };
