"use client";
// @visual ssr
// @height 500
import { useRef, useState } from "react";
import { Button, Frame, fmt } from "../shared";
import { angleType, transversalAngles } from "@/lib/math/algebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type AngleRaysProps = {
  /** "angle": one fixed ray and one you turn (0–360°). "cross": two crossing lines (vertical angles).
   *  "transversal": a line crossing two parallel lines. */
  mode?: "angle" | "cross" | "transversal";
  /** Starting angle in degrees. */
  angle?: number;
  /** Snap step in degrees (default 1; arrow keys move by this, Shift ×15). */
  step?: number;
  title?: string;
  /** on: "angle" (degrees, the turned ray / transversal angle). */
  task?: TaskSpec & { on?: "angle" };
};

const C = 200;
const rad = (d: number) => (d * Math.PI) / 180;
// rounded so server- and client-rendered SVG agree (Math.cos can differ in the last bits → hydration mismatch)
const r2 = (v: number) => Math.round(v * 100) / 100;
const pt = (cx: number, cy: number, r: number, d: number) => [r2(cx + r * Math.cos(rad(d))), r2(cy - r * Math.sin(rad(d)))] as const;
function arc(cx: number, cy: number, r: number, d0: number, d1: number) {
  const [x0, y0] = pt(cx, cy, r, d0);
  const [x1, y1] = pt(cx, cy, r, d1);
  const sweep = ((d1 - d0) % 360 + 360) % 360;
  return `M${cx},${cy} L${x0},${y0} A${r},${r} 0 ${sweep > 180 ? 1 : 0} 0 ${x1},${y1} Z`;
}
type Pair = "none" | "corresponding" | "alternate" | "co-interior";
// angle slots at each crossing: 0 top-right, 1 top-left, 2 bottom-left, 3 bottom-right; crossing A (top) = 0–3, B = 4–7
const PAIRS: Record<Exclude<Pair, "none">, [number, number]> = { corresponding: [0, 4], alternate: [2, 4], "co-interior": [3, 4] };

/**
 * Angles as turning rays. Drag the orange handle (or focus it and use arrow keys) to turn a ray
 * about the vertex; the arc, the size in degrees and the name (acute, right, obtuse, straight,
 * reflex) update live. "cross" shows two crossing lines: opposite (vertical) angles are equal and
 * neighbours add to 180°. "transversal" crosses two parallel lines: all eight angles are θ (blue)
 * or 180° − θ (green); buttons highlight corresponding, alternate and co-interior pairs.
 * Links: "theta" (slot 1, the angle θ), "supp" (slot 2, 180° − θ), "ray" (slot 5, the turning ray), "parallel" (slot 4).
 */
export function AngleRays({ mode = "angle", angle: a0 = 50, step = 1, title, task }: AngleRaysProps) {
  const lim = mode === "angle" ? [0, 360] : [5, 175];
  const [deg, setDeg] = useState(Math.max(lim[0], Math.min(lim[1], a0)));
  const [pair, setPair] = useState<Pair>("none");
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const done = useTask(task, deg);
  const lt = useLink("theta");
  const ls = useLink("supp");
  const lr = useLink("ray");
  const lp = useLink("parallel");

  const set = (d: number, speak = true) => {
    const s = Math.round(d / step) * step;
    const v = Math.max(lim[0], Math.min(lim[1], mode === "angle" ? ((s % 360) + 360) % 360 || (d > 180 ? 360 : 0) : s));
    setDeg(v);
    if (speak) announce(mode === "transversal" ? `θ = ${v}°, its partner is ${180 - v}°.` : `${v} degrees: ${angleType(v)}.`);
  };
  const cy = mode === "transversal" ? 210 : C;
  const onPointer = (e: React.PointerEvent) => {
    if (e.type === "pointermove" && e.buttons === 0) return;
    const r = svg.current!.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 400;
    const y = ((e.clientY - r.top) / r.height) * (mode === "transversal" ? 420 : 400);
    const d = (Math.atan2(-(y - cy), x - C) * 180) / Math.PI;
    // a full line through the vertex: pointing below it means the same line, direction d + 180°
    set(mode === "angle" ? (d + 360) % 360 : d < 0 ? d + 180 : d, false);
  };
  const key = (e: React.KeyboardEvent) => {
    const big = e.shiftKey ? 15 : 1;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") set(deg + step * big);
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") set(deg - step * big);
    else if (e.key === "Home") set(lim[0]);
    else if (e.key === "End") set(lim[1]);
    else return;
    e.preventDefault();
  };
  const type = angleType(deg);
  const heading = title ?? (mode === "transversal" ? "Parallel lines & a transversal" : mode === "cross" ? "Crossing lines" : "Turn the ray");

  const handle = (hx: number, hy: number) => (
    <g
      role="slider"
      tabIndex={0}
      aria-label="Angle"
      aria-valuemin={lim[0]}
      aria-valuemax={lim[1]}
      aria-valuenow={deg}
      aria-valuetext={`${deg} degrees, ${type}`}
      onKeyDown={key}
      className="cursor-grab outline-none focus-visible:[&>circle]:stroke-[var(--ink)]"
      {...lr.props}
    >
      <circle cx={hx} cy={hy} r={lr.on ? 15 : 13} fill="var(--accent)" stroke="var(--surface)" strokeWidth={3} />
    </g>
  );

  let body: React.ReactNode;
  let desc: string;
  if (mode === "transversal") {
    const ys = [130, 290];
    const vals = transversalAngles(deg);
    const dx = (y: number) => C + (cy - y) / Math.tan(rad(deg)); // x of transversal at height y
    const hl: number[] = pair === "none" ? [] : PAIRS[pair];
    // the four angles at a crossing lie between the rays at 0°, θ, 180°, 180° + θ
    const ranges: [number, number][] = [[0, deg], [deg, 180], [180, 180 + deg], [180 + deg, 360]];
    body = (
      <>
        <g {...lp.props}>
          {ys.map((y) => (
            <g key={y}>
              <line x1={10} x2={390} y1={y} y2={y} stroke="var(--link-4)" strokeWidth={lp.on ? 4 : 2.5} />
              <path d={`M${370},${y - 6} L${380},${y} L${370},${y + 6}`} fill="none" stroke="var(--link-4)" strokeWidth={2} />
            </g>
          ))}
        </g>
        {ys.map((y, c) =>
          ranges.map(([d0, d1], s) => {
            const idx = c * 4 + s;
            const isT = vals[idx] === deg;
            const on = hl.includes(idx);
            const lk = isT ? lt : ls;
            const cx = dx(y);
            const [tx, ty] = pt(cx, y, 44, (d0 + d1) / 2);
            return (
              <g key={idx} {...lk.props}>
                <path d={arc(cx, y, 28, d0, d1)} fill={isT ? "var(--link-1)" : "var(--link-2)"} fillOpacity={on || lk.on ? 0.85 : 0.3} stroke={on ? "var(--ink)" : "none"} strokeWidth={2} />
                <text x={tx} y={ty + 5} textAnchor="middle" fontSize={13} fill={isT ? "var(--link-1)" : "var(--link-2)"} className="font-mono" fontWeight={on ? 700 : 400}>
                  {vals[idx]}°
                </text>
              </g>
            );
          }),
        )}
        <line x1={dx(10)} y1={10} x2={dx(410)} y2={410} stroke="var(--link-5)" strokeWidth={3} />
        {handle(...pt(C, cy, 185, deg))}
      </>
    );
    desc = `Transversal at ${deg}° to two parallel lines. Four angles are ${deg}° and four are ${180 - deg}°.${pair !== "none" ? ` Highlighted: a ${pair} pair.` : ""}`;
  } else {
    const R = 150;
    const cross = mode === "cross";
    body = (
      <>
        {/* protractor ring */}
        <circle cx={C} cy={C} r={R} fill="none" stroke="var(--line)" strokeDasharray="2 6" />
        {Array.from({ length: 12 }, (_, i) => {
          const [x0, y0] = pt(C, C, R - 6, i * 30);
          const [x1, y1] = pt(C, C, R + 6, i * 30);
          const [tx, ty] = pt(C, C, R + 24, i * 30);
          return (
            <g key={i}>
              <line x1={x0} y1={y0} x2={x1} y2={y1} stroke="var(--muted)" strokeWidth={i % 3 ? 1 : 2} />
              {!cross && i % 3 === 0 && <text x={tx} y={ty + 4} textAnchor="middle" fontSize={12} fill="var(--muted)" className="font-mono">{i * 30}°</text>}
            </g>
          );
        })}
        <g {...lt.props}>
          <path d={arc(C, C, 52, 0, deg)} fill="var(--link-1)" fillOpacity={lt.on ? 0.85 : 0.45} />
          {cross && <path d={arc(C, C, 52, 180, 180 + deg)} fill="var(--link-1)" fillOpacity={lt.on ? 0.85 : 0.45} />}
        </g>
        {cross && (
          <g {...ls.props}>
            <path d={arc(C, C, 40, deg, 180)} fill="var(--link-2)" fillOpacity={ls.on ? 0.85 : 0.35} />
            <path d={arc(C, C, 40, 180 + deg, 360)} fill="var(--link-2)" fillOpacity={ls.on ? 0.85 : 0.35} />
            {[(deg + 180) / 2, 180 + (deg + 180) / 2].map((m) => {
              const [x, y] = pt(C, C, 72, m);
              return <text key={m} x={x} y={y + 5} textAnchor="middle" fontSize={14} fill="var(--link-2)" className="font-mono">{180 - deg}°</text>;
            })}
          </g>
        )}
        {type === "right" && !cross && <path d={`M${C + 22},${C} L${C + 22},${C - 22} L${C},${C - 22}`} fill="none" stroke="var(--ink)" strokeWidth={2} />}
        {/* rays */}
        <line x1={cross ? C - R - 30 : C} y1={C} x2={C + R + 12} y2={C} stroke="var(--ink)" strokeWidth={3} />
        <line x1={cross ? pt(C, C, R + 12, deg + 180)[0] : C} y1={cross ? pt(C, C, R + 12, deg + 180)[1] : C} x2={pt(C, C, R + 12, deg)[0]} y2={pt(C, C, R + 12, deg)[1]} stroke="var(--link-5)" strokeWidth={3} />
        <circle cx={C} cy={C} r={5} fill="var(--ink)" />
        {(() => {
          const [x, y] = pt(C, C, 82, deg / 2);
          return <text x={x} y={y + 6} textAnchor="middle" fontSize={18} fontWeight={700} fill="var(--link-1)" className="font-mono">{deg}°</text>;
        })()}
        {cross && (() => {
          const [x, y] = pt(C, C, 82, 180 + deg / 2);
          return <text x={x} y={y + 6} textAnchor="middle" fontSize={18} fontWeight={700} fill="var(--link-1)" className="font-mono">{deg}°</text>;
        })()}
        {handle(...pt(C, C, R, deg))}
      </>
    );
    desc = cross ? `Two lines cross at ${deg}°: opposite angles are ${deg}° and ${180 - deg}°.` : `An angle of ${deg} degrees, ${type}.`;
  }

  return (
    <Frame
      title={heading}
      desc={desc}
      controls={
        <>
          {mode === "transversal" ? (
            (["corresponding", "alternate", "co-interior"] as const).map((p) => (
              <Button key={p} pressed={pair === p} onClick={() => { const np = pair === p ? "none" : p; setPair(np); if (np !== "none") announce(np === "co-interior" ? `Co-interior angles add to 180°.` : `${np} angles are equal.`); }}>
                {p}
              </Button>
            ))
          ) : (
            <p className="font-mono text-base">
              <span style={{ color: "var(--link-1)" }}>{deg}°</span> <span className="text-muted">— {type}{mode === "cross" ? ` · neighbours: ${deg}° + ${180 - deg}° = 180°` : ""}</span>
            </p>
          )}
          {mode === "transversal" && (
            <p className="w-full font-mono text-sm">
              <span style={{ color: "var(--link-1)" }}>θ = {deg}°</span> · <span style={{ color: "var(--link-2)" }}>180° − θ = {fmt(180 - deg)}°</span>
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox={`0 0 400 ${mode === "transversal" ? 420 : 400}`}
        className="mx-auto w-full max-w-md touch-none select-none"
        onPointerDown={(e) => { (e.target as Element).setPointerCapture?.(e.pointerId); onPointer(e); }}
        onPointerMove={onPointer}
      >
        {body}
      </svg>
    </Frame>
  );
}

export const demo: AngleRaysProps = { mode: "angle", angle: 50 };
