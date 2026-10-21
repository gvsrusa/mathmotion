"use client";
// @visual view
// @height 820
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { MAZES, heuristicFn, makeMaze, parseMaze, type Heuristic } from "@/lib/ml/search";
import { Pills } from "../aiKit";
import { BRUSHES, MazeBoard, paintRows, raceFrames, type Brush } from "./mazeParts";

export type HeuristicSliderProps = {
  /** rows or a preset ("small", "open", "terrain", "trap", "random" = 15×21 braided DFS maze); default "random" */
  maze?: string[] | string;
  /** starting weight w on h (default 1 = A*); 0 = UCS; the slider's last stop (6) means "∞" = greedy */
  w?: number;
  /** "manhattan" (default) or "euclid"; `heuristics` shows a switch */
  heuristic?: Heuristic;
  heuristics?: Heuristic[];
  /** show the h numbers/tint at first (default false) */
  showH?: boolean;
  /** let the learner paint walls / mud (default true) */
  editable?: boolean;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "expanded" (cells looked at), "cost" (path cost), "excess" (cost − optimal cost),
   * "ratio" (cost / optimal), "w" (the weight; ∞ reads as 99), "walls".
   */
  task?: TaskSpec & { on?: "expanded" | "cost" | "excess" | "ratio" | "w" | "walls" };
};

const INF = 6;
const wOf = (s: number) => (s >= INF ? Infinity : s);
const fmtW = (s: number) => (s >= INF ? "∞" : fmt(s, 2));

function rowsFor(maze: HeuristicSliderProps["maze"], seed: number) {
  if (Array.isArray(maze)) return maze;
  if (!maze || maze === "random") return makeMaze(15, 21, seed, 0.3);
  return MAZES[maze] ?? makeMaze(15, 21, seed, 0.3);
}

/**
 * HeuristicSlider — weighted A*: f = g + w·h. One slider morphs the search: w = 0 is uniform-cost search (careful,
 * floods everywhere), w = 1 is A* (still optimal: Manhattan h never overestimates), larger w trusts the hunch more
 * (fewer cells looked at, path may get longer, but never more than w × optimal), and ∞ is greedy best-first. The
 * maze shows explored cells (blue wavefront), the frontier ranked by f (orange), the path (yellow, Dot walks it),
 * the optimal path as a dashed ghost, and optionally h itself (green: greener = "warmer", closer to the flag).
 * Below, a live chart sweeps w from 0 to ∞ on this very maze: cells looked at (blue) and path cost ÷ optimal (yellow)
 * with the w × optimal guarantee (dashed pink). Paint walls/mud to reshape the trade-off. Links: "g" (1 blue,
 * explored), "h" (2 green, heuristic), "w" (4 pink, weight), "f" (5 accent, frontier), "path" (3 yellow).
 */
export function HeuristicSlider({ maze, w: w0 = 1, heuristic: h0 = "manhattan", heuristics, showH = false, editable = true, seed: seed0 = 4, title, task }: HeuristicSliderProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [seed, setSeed] = useState(seed0);
  const [rows, setRows] = useState(() => rowsFor(maze, seed0));
  const [ws, setWs] = useState(Math.min(INF, w0));
  const [hk, setHk] = useState<Heuristic>(h0);
  const [hOn, setHOn] = useState(showH);
  const [brush, setBrush] = useState<Brush>("#");
  const dragBrush = useRef<Brush>("#");
  const [k, setK] = useState(Infinity);
  const [playing, setPlaying] = useState(false);
  const acc = useRef(0);
  const m = useMemo(() => parseMaze(rows), [rows]);
  const w = wOf(ws);
  const run = useMemo(() => (w === Infinity ? raceFrames(m, "greedy", { heuristic: hk }) : raceFrames(m, "astar", { w, heuristic: hk })), [m, w, hk]);
  const opt = useMemo(() => raceFrames(m, "ucs"), [m]);
  const sweep = useMemo(() => {
    const out: { s: number; e: number; c: number }[] = [];
    for (let s = 0; s <= INF; s += 0.25) {
      const r = s >= INF ? raceFrames(m, "greedy", { heuristic: hk }) : raceFrames(m, "astar", { w: s, heuristic: hk });
      out.push({ s, e: r.expanded.length, c: r.cost });
    }
    return out;
  }, [m, hk]);
  const hmap = useMemo(() => {
    const f = heuristicFn(m, hk);
    return m.cells.map((c, i) => (c === "#" ? NaN : f(i)));
  }, [m, hk]);
  const total = run.expanded.length + 1 + run.path.length;
  const tick = Math.min(k, total);
  const finished = tick >= run.expanded.length;
  const gL = useLink("g");
  const hL = useLink("h");
  const wL = useLink("w");
  const fL = useLink("f");
  const pL = useLink("path");

  useRaf(playing, (dt) => {
    acc.current += dt * Math.max(12, run.expanded.length / 4);
    const n = Math.floor(acc.current);
    if (!n) return;
    acc.current -= n;
    const nk = Math.min(total, tick + n);
    setK(nk);
    if (nk >= total) setPlaying(false);
  });
  const replay = () => {
    if (reduced) return setK(Infinity);
    setK(0);
    setPlaying(true);
  };
  const setW = (s: number) => {
    setWs(s);
    const nw = wOf(s);
    const r = nw === Infinity ? raceFrames(m, "greedy", { heuristic: hk }) : raceFrames(m, "astar", { w: nw, heuristic: hk });
    announce(`w ${fmtW(s)}: ${r.expanded.length} cells looked at, path cost ${r.cost}${r.cost === opt.cost ? " (optimal)" : `, ${fmt(r.cost / opt.cost, 2)} times optimal`}.`);
    if (!reduced) {
      setK(0);
      setPlaying(true);
    }
  };
  const paint = (cell: number, mode: "toggle" | "drag") => {
    let b = mode === "drag" ? dragBrush.current : brush;
    if (mode === "toggle") {
      if ((b === "#" || b === "5") && m.cells[cell] === b) b = ".";
      dragBrush.current = b === "S" || b === "G" ? "." : b;
    }
    if (mode === "drag" && (b === "S" || b === "G")) return;
    const nr = paintRows(rows, cell, b);
    if (nr.join() === rows.join()) return;
    setRows(nr);
    setPlaying(false);
    setK(Infinity);
  };

  const excess = run.path.length ? run.cost - opt.cost : NaN;
  const on = task?.on ?? "expanded";
  const tv: Record<string, number> = {
    expanded: run.expanded.length, cost: run.path.length ? run.cost : NaN, excess, ratio: run.path.length ? run.cost / opt.cost : NaN,
    w: ws >= INF ? 99 : ws, walls: m.cells.filter((c) => c === "#").length,
  };
  const done = useTask(task, finished ? tv[on] : on === "w" || on === "walls" ? tv[on] : NaN);

  // ---- sweep chart
  const CW = 240;
  const CH = 150;
  const eMax = Math.max(...sweep.map((p) => p.e), 1);
  const rMax = Math.max(2, ...sweep.map((p) => (Number.isFinite(p.c) ? p.c / opt.cost : 1)));
  const xs = (s: number) => 14 + (s / INF) * (CW - 28);
  const yE = (e: number) => CH - 18 - (e / eMax) * (CH - 36);
  const yR = (r: number) => CH - 18 - ((r - 1) / (rMax - 1)) * (CH - 36);
  const line = (f: (p: { s: number; e: number; c: number }) => number) => sweep.map((p, i) => `${i ? "L" : "M"}${xs(p.s).toFixed(1)},${f(p).toFixed(1)}`).join("");
  const bound = sweep.filter((p) => p.s >= 1 && p.s < INF && p.s <= rMax).map((p, i) => `${i ? "L" : "M"}${xs(p.s).toFixed(1)},${yR(p.s).toFixed(1)}`).join("");

  const desc = `Weighted A* with w ${fmtW(ws)} and ${hk} heuristic on a ${m.rows} by ${m.cols} maze: ${run.expanded.length} cells looked at (uniform-cost search looks at ${opt.expanded.length}), path cost ${run.cost} versus optimal ${opt.cost}.`;

  return (
    <Frame
      title={title ?? "Trust your hunch? f = g + w·h"}
      desc={desc}
      controls={
        <>
          <span {...wL.props} className="contents">
            <Slider label="w" value={ws} min={0} max={INF} step={0.25} onChange={setW} format={fmtW} color="var(--link-4)" />
          </span>
          {(heuristics?.length ?? 0) > 1 && <Pills label="h" value={hk} options={heuristics!.map((h) => ({ v: h, label: h === "manhattan" ? "Manhattan |Δr|+|Δc|" : h === "euclid" ? "straight line" : "zero" }))} onChange={(h) => { setHk(h); setK(Infinity); }} />}
          <Button pressed={hOn} onClick={() => setHOn((v) => !v)}>show h</Button>
          {editable && <Pills label="Paint" value={brush} options={BRUSHES.filter((b) => b.v !== "S")} onChange={setBrush} />}
          {editable && <Button onClick={() => { const s = seed + 1; setSeed(s); setRows(makeMaze(15, 21, s, 0.3)); setK(Infinity); }}>🎲 new maze</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (playing ? setPlaying(false) : replay())} />
        <Button onClick={() => { setPlaying(false); setK(Infinity); }}>⏭ result</Button>
        <span className="font-mono text-xs" style={{ color: "var(--link-4)" }}>
          {ws === 0 ? "w = 0 → UCS" : ws === 1 ? "w = 1 → A*" : ws >= INF ? "w = ∞ → greedy" : `w = ${fmt(ws, 2)} → weighted A*`}
        </span>
      </div>
      <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_14rem]">
        <div className="min-w-0">
          <MazeBoard
            m={m}
            view={{ k: Math.min(tick, run.expanded.length), run, finished, walk: tick - run.expanded.length }}
            editable={editable}
            onPaint={paint}
            label="Weighted A* maze (paintable)"
            hmap={hOn || hL.on ? hmap : null}
            ghost={opt.path}
            compact={m.cols > 16}
            links={{ e: gL.on, f: fL.on, p: pL.on, h: hL.on }}
          />
        </div>
        <div className="space-y-2">
          <dl className="grid grid-cols-2 gap-x-2 gap-y-1 font-mono text-xs">
            <dt className="text-muted" {...gL.props}>looked at</dt>
            <dd className="text-right" style={{ color: "var(--link-1)" }}>{Math.min(tick, run.expanded.length)}</dd>
            <dt className="text-muted">UCS looks</dt>
            <dd className="text-right text-muted">{opt.expanded.length}</dd>
            <dt className="text-muted" {...pL.props}>path cost</dt>
            <dd className="text-right" style={{ color: "var(--link-3)" }}>{finished ? (run.path.length ? run.cost : "none") : "…"}</dd>
            <dt className="text-muted">optimal</dt>
            <dd className="text-right text-muted">{opt.cost}</dd>
            <dt className="text-muted" {...wL.props}>guarantee</dt>
            <dd className="text-right" style={{ color: "var(--link-4)" }}>{ws >= INF ? "none" : `≤ ${fmt(Math.max(1, ws) * opt.cost, 2)}`}</dd>
          </dl>
          <p className="text-xs" style={{ color: finished && run.path.length ? (run.cost === opt.cost ? "var(--ok)" : "var(--link-4)") : "var(--muted)" }}>
            {finished && run.path.length ? (run.cost === opt.cost ? "✓ optimal path" : `+${run.cost - opt.cost} longer than the best path`) : "searching…"}
          </p>
          <svg viewBox={`0 0 ${CW} ${CH}`} className="w-full" role="img" aria-label={`Sweep over w: cells looked at fall from ${sweep[0].e} at w 0 to ${sweep.at(-1)!.e} at w infinity; path cost rises from ${sweep[0].c} to ${sweep.at(-1)!.c}.`}>
            <path d={`M14,${CH - 18}H${CW - 14}`} stroke="var(--line)" />
            {[0, 1, 2, 3, 4, 5].map((s) => (
              <text key={s} x={xs(s)} y={CH - 5} fontSize={12} textAnchor="middle" fill="var(--muted)">{s}</text>
            ))}
            <text x={xs(INF)} y={CH - 5} fontSize={13} textAnchor="middle" fill="var(--muted)">∞</text>
            <text x={4} y={12} fontSize={12} fill="var(--link-1)">looks</text>
            <text x={CW - 4} y={12} fontSize={12} textAnchor="end" fill="var(--link-3)">cost ÷ best</text>
            {bound && <path d={bound} fill="none" stroke="var(--link-4)" strokeDasharray="3 3" strokeWidth={1.2} />}
            <path d={line((p) => yE(p.e))} fill="none" stroke="var(--link-1)" strokeWidth={2} />
            <path d={line((p) => yR(Number.isFinite(p.c) ? p.c / opt.cost : 1))} fill="none" stroke="var(--link-3)" strokeWidth={2} />
            <g {...wL.props}>
              <path d={`M${xs(ws)},14V${CH - 18}`} stroke="var(--link-4)" strokeWidth={wL.on ? 3 : 1.5} />
            </g>
          </svg>
        </div>
      </div>
    </Frame>
  );
}

export const demo: HeuristicSliderProps = { w: 1, heuristics: ["manhattan", "euclid"] };
