"use client";
// Shared maze board + race frames for the search visuals (not a visual itself: no @visual marker).
import { useRef, useState } from "react";
import { gridSearch, parseMaze, type GridAlgo, type GridOptions, type Maze } from "@/lib/ml/search";
import { DotFigure } from "../classical/kit";

export type Brush = "#" | "5" | "." | "S" | "G";
export const BRUSHES: { v: Brush; label: string }[] = [
  { v: "#", label: "▦ wall" },
  { v: "5", label: "≈ mud" },
  { v: ".", label: "⌫ erase" },
  { v: "S", label: "S start" },
  { v: "G", label: "G goal" },
];
export const ALGO_NAME: Record<GridAlgo, string> = { bfs: "BFS", dfs: "DFS", ucs: "UCS", greedy: "Greedy", astar: "A*" };

/** Set one cell of a maze to `brush` ("." clears; S/G move the start/goal). Returns new rows (unchanged if not allowed). */
export function paintRows(rows: readonly string[], cell: number, brush: Brush): string[] {
  const m = parseMaze(rows);
  const cur = m.cells[cell];
  if ((cur === "S" || cur === "G") && brush !== cur) return rows.slice();
  const cells = m.cells.slice();
  if (brush === "S" || brush === "G") for (let i = 0; i < cells.length; i++) if (cells[i] === brush) cells[i] = ".";
  cells[cell] = brush;
  return Array.from({ length: m.rows }, (_, r) => cells.slice(r * m.cols, (r + 1) * m.cols).join(""));
}

/** Expansion-by-expansion frames of one search: frontier cells after the k-th expansion, plus the result. */
export function raceFrames(m: Maze, algo: GridAlgo, opts: GridOptions = {}) {
  const r = gridSearch(m, algo, 10000, opts);
  const cellOf = new Map<string, number>();
  const frontiers: number[][] = [];
  let pending = false;
  for (const e of r.trace) {
    if (e.op === "add") cellOf.set(e.id, e.cell!);
    else if (e.op === "expand") pending = true;
    else if (e.op === "frontier" && pending) {
      frontiers.push(e.ids.map((id) => cellOf.get(id)!));
      pending = false;
    }
  }
  while (frontiers.length < r.expanded.length) frontiers.push([]);
  return { ...r, frontiers };
}
export type RaceFrames = ReturnType<typeof raceFrames>;

export type MazeView = {
  /** expansions shown so far (cells r.expanded[0..k−1]) */
  k: number;
  run: RaceFrames;
  /** show the path (search finished) */
  finished: boolean;
  /** step along the path Dot has walked (path index) */
  walk?: number;
};

/**
 * The maze drawn as an SVG with the search painted on: explored cells glow blue (newest brightest: a wavefront),
 * frontier cells are outlined orange, the answer path is a yellow line Dot walks along. Editable boards paint with
 * mouse drags or taps, and with the keyboard (arrows move a cursor, Enter/Space paints).
 */
export function MazeBoard({
  m, view, editable, onPaint, label, hmap, ghost, links, compact,
}: {
  m: Maze;
  view: MazeView | null;
  editable: boolean;
  onPaint?: (cell: number, mode: "toggle" | "drag") => void;
  label: string;
  /** heuristic values per cell (tinted green, with numbers when cells are big enough) */
  hmap?: number[] | null;
  /** cells outlined dashed (e.g. the optimal path, for comparison) */
  ghost?: number[];
  links?: { e?: boolean; f?: boolean; p?: boolean; h?: boolean; cost?: boolean };
  compact?: boolean;
}) {
  const S = 24;
  const [cursor, setCursor] = useState(m.start);
  const [focused, setFocused] = useState(false);
  const drag = useRef<{ on: boolean; last: number; type: string }>({ on: false, last: -1, type: "" });
  const svg = useRef<SVGSVGElement>(null);
  const cellAt = (e: React.PointerEvent | React.MouseEvent) => {
    const b = svg.current!.getBoundingClientRect();
    const c = Math.floor(((e.clientX - b.left) / b.width) * m.cols);
    const r = Math.floor(((e.clientY - b.top) / b.height) * m.rows);
    return r < 0 || c < 0 || r >= m.rows || c >= m.cols ? -1 : r * m.cols + c;
  };
  const k = view?.k ?? 0;
  const exp = view ? view.run.expanded.slice(0, k) : [];
  const order = new Map(exp.map((c, i) => [c, i]));
  const frontier = new Set(view && k > 0 && !view.finished ? view.run.frontiers[k - 1] : []);
  const path = view?.finished ? view.run.path : [];
  const cur = view && k > 0 && !view.finished ? exp[k - 1] : -1;
  const ghostSet = new Set(ghost ?? []);
  const hMax = hmap ? Math.max(1, ...hmap.filter(Number.isFinite)) : 1;
  const XY = (c: number) => [(c % m.cols) * S + S / 2, Math.floor(c / m.cols) * S + S / 2];
  const pathD = path.map((c, i) => `${i ? "L" : "M"}${XY(c)[0]},${XY(c)[1]}`).join("");
  const ghostD = (ghost ?? []).map((c, i) => `${i ? "L" : "M"}${XY(c)[0]},${XY(c)[1]}`).join("");
  const walkAt = path.length ? path[Math.min(path.length - 1, Math.max(0, Math.floor(view?.walk ?? path.length)))] : -1;
  const dotCell = view?.finished ? (path.length ? walkAt : m.start) : cur >= 0 ? cur : m.start;
  const atGoal = view?.finished && path.length > 0 && walkAt === m.goal;

  const onKey = (e: React.KeyboardEvent) => {
    const d: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowRight: [0, 1], ArrowDown: [1, 0], ArrowLeft: [0, -1] };
    if (e.key in d) {
      e.preventDefault();
      const r = Math.max(0, Math.min(m.rows - 1, Math.floor(cursor / m.cols) + d[e.key][0]));
      const c = Math.max(0, Math.min(m.cols - 1, (cursor % m.cols) + d[e.key][1]));
      setCursor(r * m.cols + c);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onPaint?.(cursor, "toggle");
    }
  };

  return (
    <div
      role="group"
      tabIndex={editable ? 0 : undefined}
      aria-label={editable ? `${label}. Arrow keys move the paint cursor (row ${Math.floor(cursor / m.cols) + 1}, column ${(cursor % m.cols) + 1}); Enter paints.` : label}
      onKeyDown={editable ? onKey : undefined}
      onFocus={() => setFocused(true)}
      onBlur={() => setFocused(false)}
      className="rounded-lg outline-offset-4"
    >
      <svg
        ref={svg}
        viewBox={`-1 -1 ${m.cols * S + 2} ${m.rows * S + 2}`}
        className={`block w-full select-none ${editable ? "cursor-crosshair" : ""}`}
        aria-hidden
        onPointerDown={(e) => {
          drag.current.type = e.pointerType;
          if (!editable || e.pointerType !== "mouse") return;
          const c = cellAt(e);
          if (c < 0) return;
          drag.current = { on: true, last: c, type: "mouse" };
          (e.target as Element).setPointerCapture?.(e.pointerId);
          setCursor(c);
          onPaint?.(c, "toggle");
        }}
        onPointerMove={(e) => {
          if (!drag.current.on) return;
          const c = cellAt(e);
          if (c < 0 || c === drag.current.last) return;
          drag.current.last = c;
          onPaint?.(c, "drag");
        }}
        onPointerUp={() => (drag.current.on = false)}
        onPointerCancel={() => (drag.current.on = false)}
        onClick={(e) => {
          if (!editable || drag.current.type === "mouse") return;
          const c = cellAt(e);
          if (c >= 0) {
            setCursor(c);
            onPaint?.(c, "toggle");
          }
        }}
      >
        {m.cells.map((ch, i) => {
          const x = (i % m.cols) * S;
          const y = Math.floor(i / m.cols) * S;
          const o = order.get(i);
          const age = o === undefined ? 0 : k - 1 - o;
          const glow = o === undefined ? 0 : 0.22 + 0.55 * Math.exp(-age / 6);
          const mud = /[2-9]/.test(ch);
          return (
            <g key={i}>
              {ch === "#" ? (
                <rect x={x + 1.5} y={y + 1.5} width={S - 3} height={S - 3} rx={4} fill="var(--ink)" fillOpacity={0.62} />
              ) : (
                <rect x={x + 0.5} y={y + 0.5} width={S - 1} height={S - 1} rx={3} fill="var(--surface-2)" stroke="var(--line)" strokeWidth={0.5} />
              )}
              {mud && (
                <g>
                  <rect x={x + 0.5} y={y + 0.5} width={S - 1} height={S - 1} rx={3} fill="var(--link-4)" fillOpacity={links?.cost ? 0.5 : 0.28} />
                  <path d={`M${x + 4},${y + 9}q3,-3 6,0t6,0 M${x + 4},${y + 16}q3,-3 6,0t6,0`} stroke="var(--link-4)" strokeWidth={1.3} fill="none" />
                </g>
              )}
              {o !== undefined && <rect x={x + 0.5} y={y + 0.5} width={S - 1} height={S - 1} rx={3} fill="var(--link-1)" fillOpacity={(links?.e ? Math.min(0.95, glow + 0.2) : glow) * (hmap ? 0.6 : 1)} />}
              {hmap && ch !== "#" && Number.isFinite(hmap[i]) && (
                <rect x={x + 0.5} y={y + 0.5} width={S - 1} height={S - 1} rx={3} fill="var(--link-2)" fillOpacity={(links?.h ? 0.7 : 0.55) * (1 - hmap[i] / hMax) + 0.05} />
              )}
              {hmap && !compact && ch !== "#" && Number.isFinite(hmap[i]) && ch !== "S" && ch !== "G" && (
                <text x={x + S / 2} y={y + S / 2 + 3} fontSize={8} textAnchor="middle" fill="var(--ink)" fillOpacity={0.75} className="font-mono">{Math.round(hmap[i] * 10) / 10}</text>
              )}
              {frontier.has(i) && <rect x={x + 2.5} y={y + 2.5} width={S - 5} height={S - 5} rx={3} fill="none" stroke="var(--accent)" strokeWidth={links?.f ? 3 : 2} />}
              {ghostSet.has(i) && !path.includes(i) && <circle cx={x + S / 2} cy={y + S / 2} r={2} fill="var(--link-3)" fillOpacity={0.7} />}
              {(ch === "S" || ch === "G") && (
                <g>
                  {ch === "G" && <path d={`M${x + 8},${y + 19}V${y + 5}l9,3.5l-9,3.5`} fill="var(--link-3)" stroke="var(--ink)" strokeWidth={1} />}
                  {ch === "S" && <text x={x + S / 2} y={y + S / 2 + 4} fontSize={11} textAnchor="middle" fill="var(--ink)" fontWeight={700}>S</text>}
                </g>
              )}
            </g>
          );
        })}
        {ghostD && <path d={ghostD} fill="none" stroke="var(--link-3)" strokeOpacity={0.6} strokeWidth={1.5} strokeDasharray="2 3" />}
        {pathD && <path d={pathD} fill="none" stroke="var(--link-3)" strokeWidth={links?.p ? 5 : 3.2} strokeLinecap="round" strokeLinejoin="round" />}
        {editable && focused && (
          <rect x={(cursor % m.cols) * S + 1} y={Math.floor(cursor / m.cols) * S + 1} width={S - 2} height={S - 2} rx={4} fill="none" stroke="var(--ink)" strokeWidth={2} strokeDasharray="4 3" pointerEvents="none" />
        )}
        <g style={{ transform: `translate(${XY(dotCell)[0]}px, ${XY(dotCell)[1] + S * 0.38}px)` }} pointerEvents="none">
          <DotFigure x={0} y={0} s={0.48} pose={atGoal ? "cheer" : view?.finished && !path.length ? "oops" : "point"} />
        </g>
      </svg>
    </div>
  );
}
