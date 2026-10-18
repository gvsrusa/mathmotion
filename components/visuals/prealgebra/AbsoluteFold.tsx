"use client";
// @visual ssr
// @height 520
import { useRef, useState } from "react";
import { animate } from "motion";
import { Button, Frame, Slider, fmt } from "../shared";
import { absSolutions } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type AbsoluteFoldProps = {
  /** Starting point x. */
  x?: number;
  /** Fold point (the centre a in |x − a|). */
  center?: number;
  /** Let the learner move the centre. */
  movableCenter?: boolean;
  /** Show the distance-r ring: the solutions of |x − a| = r. */
  radius?: number;
  /** Draw the graph y = |x − a| underneath. */
  graph?: boolean;
  title?: string;
  /** on "x"; "dist": |x − a|; "solutions": how many x satisfy |x − a| = r. */
  task?: TaskSpec & { on: "x" | "dist" | "solutions" };
};

const MIN = -8;
const MAX = 8;
const X = (v: number) => 40 + ((v - MIN) / (MAX - MIN)) * 560;
const LY = 95;

/**
 * Absolute value as distance and as folding. |x − a| is how far x is from a, ignoring direction.
 * "Fold" bends the number line at a so the left half swings over onto the right half: −3 lands on
 * 3, so |−3| = |3|. With `radius`, the two points at distance r (the solutions of |x − a| = r)
 * light up, and after folding they become one. `graph` adds y = |x − a|: the fold is the V.
 * Drag the orange point (or ←/→).
 * Links: "x" (5, accent — the point), "a" (1, blue — fold centre), "dist" (2, green — distance), "r" (4, pink — target distance).
 */
export function AbsoluteFold({ x: x0 = -3, center = 0, movableCenter = false, radius, graph = false, title = "Absolute value: fold the line", task }: AbsoluteFoldProps) {
  const [x, setX] = useState(x0);
  const [a, setA] = useState(center);
  const [r, setR] = useState(radius ?? 3);
  const [t, setT] = useState(0); // 0 flat, 1 folded
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const dist = Math.abs(x - a);
  const sols = radius !== undefined ? absSolutions(a, r) : [];
  const done = useTask(task, task?.on === "dist" ? dist : task?.on === "solutions" ? absSolutions(a, r).length : x);
  const lx = useLink("x");
  const la = useLink("a");
  const ld = useLink("dist");
  const lr = useLink("r");

  // folded position: points left of a swing up and over onto the right side
  const fold = (v: number): [number, number] => {
    if (v >= a) return [X(v), LY];
    const d = a - v;
    const ang = Math.PI * t;
    const px = X(a) + (X(a + d) - X(a)) * -Math.cos(ang);
    const py = LY - (X(a + d) - X(a)) * Math.sin(ang) * 0.35 - t * 10;
    return [px, py];
  };
  const doFold = () => {
    const to = t < 0.5 ? 1 : 0;
    const say = () => announce(to ? `Folded at ${a}: every point lands at its distance from ${a}. ${fmt(x)} lands on ${fmt(a + dist)}.` : "Unfolded.");
    if (reduced) {
      setT(to);
      say();
      return;
    }
    animate(t, to, { duration: 1.1, ease: "easeInOut", onUpdate: setT, onComplete: say });
  };
  const set = (v: number) => {
    const nv = Math.max(MIN, Math.min(MAX, Math.round(v * 2) / 2));
    if (nv === x) return;
    setX(nv);
    announce(`x = ${fmt(nv)}. Distance from ${fmt(a)} is ${fmt(Math.abs(nv - a))}.`);
  };
  const ticks = Array.from({ length: MAX - MIN + 1 }, (_, i) => MIN + i);
  const [px, py] = fold(x);
  const H = graph ? 385 : 172;
  // graph panel
  const GY0 = 350;
  const GU = 22;

  return (
    <Frame
      title={title}
      desc={`x = ${fmt(x)}, centre ${fmt(a)}, distance |x − a| = ${fmt(dist)}.${radius !== undefined ? ` Points at distance ${fmt(r)}: ${sols.map(fmt).join(" and ") || "none"}.` : ""}`}
      controls={
        <>
          <Button pressed={t > 0.5} onClick={doFold}>
            {t > 0.5 ? "Unfold" : "Fold at a"}
          </Button>
          {movableCenter && <Slider label="a" value={a} min={-4} max={4} onChange={(v) => { setA(v); setT(0); announce(`Centre ${v}`); }} color="var(--link-1)" />}
          {radius !== undefined && <Slider label="r" value={r} min={-2} max={7} onChange={(v) => { setR(v); const s = absSolutions(a, v); announce(s.length ? `Distance ${v}: x = ${s.join(" or ")}` : `Distance ${v}: impossible, distances are never negative.`); }} color="var(--link-4)" />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-lg sm:text-2xl">
        |
        <span style={{ color: "var(--accent)" }} {...lx.props} className={lx.on ? "underline" : ""}>
          {fmt(x)}
        </span>
        {a !== 0 || movableCenter ? (
          <>
            {" "}
            −{" "}
            <span style={{ color: "var(--link-1)" }} {...la.props} className={la.on ? "underline" : ""}>
              {a < 0 ? `(${fmt(a)})` : fmt(a)}
            </span>
          </>
        ) : null}
        | ={" "}
        <span style={{ color: "var(--link-2)" }} {...ld.props} className={ld.on ? "underline" : ""}>
          {fmt(dist)}
        </span>
        {radius !== undefined && (
          <span className="ml-3 text-sm" style={{ color: "var(--link-4)" }} {...lr.props}>
            {a === 0 ? "|x|" : `|x − ${fmt(a)}|`} = {fmt(r)} → {sols.length ? `x = ${sols.map(fmt).join(" or ")}` : "no solution"}
          </span>
        )}
      </p>
      <svg
        ref={svg}
        viewBox={`0 0 640 ${H}`}
        className="w-full touch-none select-none"
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          const rr = svg.current!.getBoundingClientRect();
          set(MIN + ((((e.clientX - rr.left) / rr.width) * 640 - 40) / 560) * (MAX - MIN));
        }}
        onPointerMove={(e) => {
          if (!e.buttons) return;
          const rr = svg.current!.getBoundingClientRect();
          set(MIN + ((((e.clientX - rr.left) / rr.width) * 640 - 40) / 560) * (MAX - MIN));
        }}
        role="group"
        aria-label="Number line folded at the centre"
      >
        {/* right half (fixed) */}
        <line x1={X(a)} x2={X(MAX) + 10} y1={LY} y2={LY} stroke="var(--muted)" strokeWidth={2} />
        {/* left half (swings) */}
        <polyline
          points={Array.from({ length: 41 }, (_, i) => fold(a - ((a - MIN + 0.4) * i) / 40).join(",")).join(" ")}
          fill="none"
          stroke="var(--muted)"
          strokeWidth={2}
          strokeOpacity={1 - 0.4 * t}
        />
        {ticks.map((v) => {
          const [tx, ty] = fold(v);
          const left = v < a;
          return (
            <g key={v}>
              <line x1={tx} x2={tx} y1={ty - 6} y2={ty + 6} stroke={v === a ? "var(--link-1)" : "var(--muted)"} strokeWidth={v === a ? 3 : 1} />
              <text x={tx} y={left ? ty + 28 - 47 * t : ty + 28} textAnchor="middle" fontSize={22} fill={left ? "var(--link-4)" : "var(--muted)"} fillOpacity={left ? 0.6 + 0.4 * t : 1} className="font-mono">
                {String(v).replace("-", "−")}
              </text>
            </g>
          );
        })}
        <g {...la.props}>
          <path d={`M${X(a)},${LY + 34} l-9,14 h18 Z`} fill="var(--link-1)" />
          <text x={X(a)} y={LY + 68} textAnchor="middle" fontSize={21} fill="var(--link-1)">
            fold here (a = {fmt(a)})
          </text>
        </g>
        {/* distance bracket (unfolded) */}
        {t < 0.05 && dist > 0 && (
          <g {...ld.props}>
            <path d={`M${X(Math.min(x, a))},${LY - 14} Q${(X(x) + X(a)) / 2},${LY - 14 - Math.min(70, 8 + dist * 9)} ${X(Math.max(x, a))},${LY - 14}`} fill="none" stroke="var(--link-2)" strokeWidth={ld.on ? 5 : 3} />
            <text x={(X(x) + X(a)) / 2} y={LY - 20 - Math.min(64, 4 + dist * 9) / 2 - 12} textAnchor="middle" fontSize={26} fill="var(--link-2)" className="font-mono font-bold">
              {fmt(dist)}
            </text>
          </g>
        )}
        {/* solutions of |x − a| = r */}
        {radius !== undefined &&
          sols.map((s, i) => {
            const [sx, sy] = fold(s);
            return (
              <g key={i} {...lr.props}>
                <circle cx={sx} cy={sy} r={lr.on ? 13 : 11} fill="none" stroke="var(--link-4)" strokeWidth={3} />
              </g>
            );
          })}
        {/* the point */}
        <g
          role="slider"
          tabIndex={0}
          aria-label="x"
          aria-valuemin={MIN}
          aria-valuemax={MAX}
          aria-valuenow={x}
          aria-valuetext={`x ${fmt(x)}, distance ${fmt(dist)}`}
          onKeyDown={(e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowUp") set(x + 1);
            else if (e.key === "ArrowLeft" || e.key === "ArrowDown") set(x - 1);
            else return;
            e.preventDefault();
          }}
          className="cursor-grab outline-none focus-visible:[&>circle]:stroke-[var(--ink)]"
          {...lx.props}
        >
          <circle cx={px} cy={py} r={lx.on ? 11 : 9} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2.5} />
        </g>
        {graph && (
          <g>
            <text x={40} y={GY0 - 6 * GU - 18} fontSize={21} fill="var(--muted)">
              graph of y = {a === 0 ? "|x|" : `|x − ${fmt(a)}|`}: the fold makes the V
            </text>
            <line x1={40} x2={610} y1={GY0} y2={GY0} stroke="var(--line)" />
            <line x1={X(0)} x2={X(0)} y1={GY0 + 6} y2={GY0 - 6.5 * GU} stroke="var(--line)" />
            {[2, 4, 6].map((g) => (
              <text key={g} x={X(0) - 6} y={GY0 - g * GU + 4} textAnchor="end" fontSize={20} fill="var(--muted)" className="font-mono">
                {g}
              </text>
            ))}
            <polyline points={[Math.max(MIN, a - 6.5), a, Math.min(MAX, a + 6.5)].map((v) => `${X(v)},${GY0 - Math.abs(v - a) * GU}`).join(" ")} fill="none" stroke="var(--link-2)" strokeWidth={3} strokeLinejoin="round" />
            <line x1={X(x)} x2={X(x)} y1={GY0} y2={GY0 - Math.min(6.5, dist) * GU} stroke="var(--link-2)" strokeDasharray="4 4" />
            <circle cx={X(x)} cy={GY0 - Math.min(6.5, dist) * GU} r={7} fill="var(--accent)" />
            {radius !== undefined && r >= 0 && r <= 6.5 && <line x1={40} x2={610} y1={GY0 - r * GU} y2={GY0 - r * GU} stroke="var(--link-4)" strokeDasharray="6 4" />}
          </g>
        )}
      </svg>
    </Frame>
  );
}

export const demo: AbsoluteFoldProps = { x: -3, radius: 3, graph: true };
