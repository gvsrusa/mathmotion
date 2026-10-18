"use client";
// @visual ssr
// @height 520
import { useState } from "react";
import { Frame, Slider } from "../shared";
import { factorPairs, tileCounts } from "@/lib/math/algebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type AlgebraTilesProps = {
  /** Starting extra length on the top side (x + p) and the left side (x + q), whole numbers 0–6. */
  p?: number;
  q?: number;
  /** Factor mode: the trinomial x² + bx + c to rebuild as a rectangle. Omit for free "multiply" mode. */
  b?: number;
  c?: number;
  title?: string;
  /** on: "p" | "q" | "x" (number of x-tiles) | "unit" (number of 1-tiles) | "fit" (1 when the rectangle is exactly x² + bx + c). */
  task?: TaskSpec & { on: "p" | "q" | "x" | "unit" | "fit" };
};

const U = 22; // one unit
const X = 5.4 * U; // the length "x" — deliberately not a whole number of units
const O = 40; // origin offset (room for labels)
const G = 1.5; // gap between tiles

/**
 * Algebra tiles: a big blue x² square, green x-by-1 strips and small yellow 1-by-1 squares.
 * Sliders set the rectangle's sides x + p (top) and x + q (left); its area is (x + p)(x + q) =
 * x² + (p + q)x + pq, read off by counting tiles. With `b`, `c` it becomes a factoring puzzle:
 * find p, q so the rectangle uses exactly the tiles of x² + bx + c.
 * Links: "x2" (slot 1, blue), "x" (slot 2, green), "unit" (slot 3, yellow), "p"/"q" (slot 5, side lengths).
 */
export function AlgebraTiles({ p: p0 = 2, q: q0 = 1, b, c, title = "Algebra tiles", task }: AlgebraTilesProps) {
  const [p, setP] = useState(p0);
  const [q, setQ] = useState(q0);
  const announce = useAnnounce();
  const n = tileCounts(p, q);
  const factor = b !== undefined && c !== undefined;
  const fit = factor && n.x === b && n.unit === c;
  const value = task?.on === "p" ? p : task?.on === "q" ? q : task?.on === "x" ? n.x : task?.on === "unit" ? n.unit : fit ? 1 : 0;
  const done = useTask(task, value);
  const lx2 = useLink("x2");
  const lx = useLink("x");
  const lu = useLink("unit");
  const lp = useLink("p");
  const lq = useLink("q");

  const set = (np: number, nq: number) => {
    setP(np);
    setQ(nq);
    const t = tileCounts(np, nq);
    const ok = factor && t.x === b && t.unit === c;
    announce(`(x + ${np})(x + ${nq}) = x² + ${t.x}x + ${t.unit}${ok ? ". That matches — factored!" : ""}`);
  };

  const W = O + X + p * U + 10;
  const H = O + X + q * U + 10;
  const vb = O + X + 6 * U + 12;
  const tile = (x: number, y: number, w: number, h: number, color: string, on: boolean, key: string, props: object) => (
    <rect key={key} x={x + G / 2} y={y + G / 2} width={w - G} height={h - G} rx={3} fill={color} fillOpacity={on ? 0.95 : 0.6} stroke={color} strokeWidth={on ? 3 : 1.2} {...props} />
  );
  const sign = (v: number) => (v === 0 ? "" : ` + ${v}`);

  return (
    <Frame
      title={title}
      desc={`Rectangle (x + ${p}) by (x + ${q}): 1 x-squared tile, ${n.x} x-tiles and ${n.unit} unit tiles, so (x + ${p})(x + ${q}) = x² + ${n.x}x + ${n.unit}.${factor ? (fit ? " It matches the target." : ` Target x² + ${b}x + ${c}.`) : ""}`}
      controls={
        <>
          <Slider label="top + p" value={p} min={0} max={6} onChange={(v) => set(v, q)} color="var(--link-5)" />
          <Slider label="side + q" value={q} min={0} max={6} onChange={(v) => set(p, v)} color="var(--link-5)" />
          <p className="w-full font-mono text-base tabular-nums">
            <span style={{ color: "var(--link-5)" }}>(x{sign(p)})(x{sign(q)})</span> ={" "}
            <span style={{ color: "var(--link-1)" }}>x²</span>
            {n.x > 0 && <> + <span style={{ color: "var(--link-2)" }}>{n.x}x</span></>}
            {n.unit > 0 && <> + <span style={{ color: "var(--link-3)" }}>{n.unit}</span></>}
          </p>
          {factor && (
            <p className={`w-full text-sm ${fit ? "text-ok" : "text-muted"}`}>
              Target: x² + {b}x + {c}. x-tiles {n.x}/{b} {n.x === b ? "✓" : "✗"} · unit tiles {n.unit}/{c} {n.unit === c ? "✓" : "✗"}
              {fit ? " — factored!" : factorPairs(b, c).length === 0 ? " (no whole-number answer exists)" : ""}
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${vb} ${vb}`} className="mx-auto w-full max-w-md" role="img" aria-label={`Tile rectangle (x + ${p}) by (x + ${q})`}>
        {/* side labels */}
        <g fontSize={14} className="font-mono" fill="var(--ink)">
          <text x={O + X / 2} y={O - 12} textAnchor="middle" fill="var(--link-1)">x</text>
          <text x={O - 12} y={O + X / 2 + 5} textAnchor="middle" fill="var(--link-1)">x</text>
          <g {...lp.props} fill="var(--link-5)" fontWeight={lp.on ? 700 : 400}>
            {p > 0 && <text x={O + X + (p * U) / 2} y={O - 12} textAnchor="middle">{p}</text>}
            <line x1={O} x2={O + X + p * U} y1={O - 6} y2={O - 6} stroke="var(--link-5)" strokeWidth={lp.on ? 3 : 1.5} />
          </g>
          <g {...lq.props} fill="var(--link-5)" fontWeight={lq.on ? 700 : 400}>
            {q > 0 && <text x={O - 12} y={O + X + (q * U) / 2 + 5} textAnchor="middle">{q}</text>}
            <line y1={O} y2={O + X + q * U} x1={O - 6} x2={O - 6} stroke="var(--link-5)" strokeWidth={lq.on ? 3 : 1.5} />
          </g>
        </g>
        <rect x={O} y={O} width={W - O - 10} height={H - O - 10} fill="none" stroke="var(--line)" strokeDasharray="4 4" />
        {tile(O, O, X, X, "var(--link-1)", lx2.on, "x2", lx2.props)}
        <text x={O + X / 2} y={O + X / 2 + 7} textAnchor="middle" fontSize={22} fill="var(--surface)" className="pointer-events-none font-mono font-bold">x²</text>
        {Array.from({ length: p }, (_, i) => tile(O + X + i * U, O, U, X, "var(--link-2)", lx.on, `px${i}`, lx.props))}
        {Array.from({ length: q }, (_, j) => tile(O, O + X + j * U, X, U, "var(--link-2)", lx.on, `qx${j}`, lx.props))}
        {Array.from({ length: p * q }, (_, k) => tile(O + X + (k % p) * U, O + X + Math.floor(k / p) * U, U, U, "var(--link-3)", lu.on, `u${k}`, lu.props))}
      </svg>
    </Frame>
  );
}

export const demo: AlgebraTilesProps = { p: 1, q: 1, b: 5, c: 6 };
