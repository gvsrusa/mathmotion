"use client";
// @visual ssr
// @height 560
import { useRef, useState } from "react";
import { motion } from "motion/react";
import { Button, Frame } from "../shared";
import { quadrant } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type P = [number, number];

export type CoordinateGameProps = {
  /** Starting point. */
  point?: P;
  /** Half-width of the grid (axes run from −size to size). */
  size?: number;
  /** Targets to hit in order (game mode). Shown as rings with their coordinates hidden or shown. */
  targets?: P[];
  /** Hide the A, B, C letters next to the target rings. */
  hideTargetLabels?: boolean;
  /** Shade and name the four quadrants. */
  quadrants?: boolean;
  title?: string;
  /** on "x" | "y" | "quadrant" (1–4, 0 on an axis) | "hits" (targets reached). */
  task?: TaskSpec & { on: "x" | "y" | "quadrant" | "hits" };
};

const NAMES = ["on an axis", "Quadrant I", "Quadrant II", "Quadrant III", "Quadrant IV"];

/**
 * Two number lines crossing at 0 make a map. Drag the orange point (or focus it and use the arrow
 * keys): the walk from the origin goes across first (x, blue) then up or down (y, green), and the
 * point is named (x, y). Optional quadrant shading, and a target game: reach each ring in turn.
 * Links: "x" (1, blue — across), "y" (2, green — up/down), "origin" (5, accent — (0, 0)), "point" (5).
 */
export function CoordinateGame({ point = [3, 2], size = 6, targets = [], hideTargetLabels = false, quadrants = false, title = "The coordinate plane", task }: CoordinateGameProps) {
  const [p, setP] = useState<P>(point);
  const [hit, setHit] = useState(0);
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const q = quadrant(p[0], p[1]);
  const done = useTask(task, task?.on === "x" ? p[0] : task?.on === "y" ? p[1] : task?.on === "quadrant" ? q : hit);
  const lx = useLink("x");
  const ly = useLink("y");
  const lo = useLink("origin");
  const lp = useLink("point");
  const C = 300;
  const U = 270 / size;
  const SX = (x: number) => C + x * U;
  const SY = (y: number) => C - y * U;
  const goal = targets[hit];

  const move = (np: P) => {
    const c: P = [Math.max(-size, Math.min(size, Math.round(np[0]))), Math.max(-size, Math.min(size, Math.round(np[1])))];
    if (c[0] === p[0] && c[1] === p[1]) return;
    setP(c);
    let msg = `(${c[0]}, ${c[1]}), ${NAMES[quadrant(c[0], c[1])]}.`;
    if (goal && c[0] === goal[0] && c[1] === goal[1]) {
      setHit((h) => h + 1);
      msg += hit + 1 === targets.length ? " All targets hit!" : " Target hit!";
    }
    announce(msg.replace(/-/g, "minus "));
  };
  const fromPointer = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const vx = ((e.clientX - r.left) / r.width) * 600;
    const vy = ((e.clientY - r.top) / r.height) * 600;
    move([(vx - C) / U, (C - vy) / U]);
  };
  const spring = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 500, damping: 35 };
  const ticks = Array.from({ length: 2 * size + 1 }, (_, i) => i - size);
  const n = (v: number) => String(v).replace("-", "−");

  return (
    <Frame
      title={title}
      desc={`Point at (${p[0]}, ${p[1]}), ${NAMES[q]}.${goal ? ` Next target: (${goal[0]}, ${goal[1]}).` : ""}`}
      controls={
        <>
          <Button onClick={() => { setP(point); setHit(0); announce("Reset."); }}>Reset</Button>
          {targets.length > 0 && (
            <span className="text-sm">
              {hit < targets.length ? (
                <>
                  Go to{" "}
                  <b className="font-mono text-accent">
                    ({n(goal![0])}, {n(goal![1])})
                  </b>{" "}
                  · {hit}/{targets.length} hit
                </>
              ) : (
                <b className="text-ok">All {targets.length} targets hit!</b>
              )}
            </span>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-xl sm:text-2xl">
        (
        <span style={{ color: "var(--link-1)" }} {...lx.props} className={lx.on ? "underline" : ""}>
          {n(p[0])}
        </span>
        ,{" "}
        <span style={{ color: "var(--link-2)" }} {...ly.props} className={ly.on ? "underline" : ""}>
          {n(p[1])}
        </span>
        )<span className="ml-3 text-sm text-muted">{NAMES[q]}</span>
      </p>
      <svg
        ref={svg}
        viewBox="0 0 600 600"
        className="mx-auto w-full max-w-xl touch-none select-none"
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          fromPointer(e);
        }}
        onPointerMove={(e) => e.buttons && fromPointer(e)}
        role="group"
        aria-label="Coordinate grid"
      >
        {quadrants &&
          [
            [1, 1, "I"],
            [-1, 1, "II"],
            [-1, -1, "III"],
            [1, -1, "IV"],
          ].map(([sx, sy, name]) => (
            <g key={name as string}>
              <rect x={(sx as number) > 0 ? C : C - size * U} y={(sy as number) > 0 ? C - size * U : C} width={size * U} height={size * U} fill={q && NAMES[q].endsWith(` ${name}`) ? "var(--accent)" : "var(--ink)"} fillOpacity={q && NAMES[q].endsWith(` ${name}`) ? 0.1 : 0.03} />
              <text x={C + (sx as number) * size * U * 0.78} y={C - (sy as number) * size * U * 0.86} textAnchor="middle" fontSize={34} fill="var(--muted)" className="font-bold">
                {name}
              </text>
              <text x={C + (sx as number) * size * U * 0.78} y={C - (sy as number) * size * U * 0.86 + 28} textAnchor="middle" fontSize={22} fill="var(--muted)" className="font-mono">
                ({(sx as number) > 0 ? "+" : "−"}, {(sy as number) > 0 ? "+" : "−"})
              </text>
            </g>
          ))}
        {ticks.map((v) => (
          <g key={v}>
            <line x1={SX(v)} x2={SX(v)} y1={SY(size)} y2={SY(-size)} stroke="var(--line)" />
            <line x1={SX(-size)} x2={SX(size)} y1={SY(v)} y2={SY(v)} stroke="var(--line)" />
          </g>
        ))}
        <line x1={SX(-size) - 10} x2={SX(size) + 14} y1={C} y2={C} stroke="var(--link-1)" strokeWidth={2} />
        <line x1={C} x2={C} y1={SY(-size) + 10} y2={SY(size) - 14} stroke="var(--link-2)" strokeWidth={2} />
        <text x={SX(size) + 14} y={C + 7} fontSize={22} fill="var(--link-1)" className="font-mono">
          x
        </text>
        <text x={C - 6} y={SY(size) - 18} fontSize={22} fill="var(--link-2)" className="font-mono">
          y
        </text>
        {ticks
          .filter((v) => v !== 0 && (size <= 8 || v % 2 === 0))
          .map((v) => (
            <g key={`l${v}`} fontSize={22} className="font-mono">
              <text x={SX(v)} y={C + 24} textAnchor="middle" fill="var(--link-1)" fillOpacity={0.8}>
                {n(v)}
              </text>
              <text x={C - 8} y={SY(v) + 7} textAnchor="end" fill="var(--link-2)" fillOpacity={0.8}>
                {n(v)}
              </text>
            </g>
          ))}
        <g {...lo.props}>
          <circle cx={C} cy={C} r={lo.on ? 8 : 5} fill="var(--accent)" />
          <text x={C - 8} y={C + 24} textAnchor="end" fontSize={21} fill="var(--accent)" className="font-mono">
            0
          </text>
        </g>
        {targets.map((t, i) => (
          <g key={i} opacity={i < hit ? 0.35 : i === hit ? 1 : 0.6}>
            <circle cx={SX(t[0])} cy={SY(t[1])} r={15} fill="none" stroke={i < hit ? "var(--ok)" : "var(--link-4)"} strokeWidth={2.5} strokeDasharray={i === hit ? "0" : "4 3"} />
            {!hideTargetLabels && (
              <text x={SX(t[0]) + 16} y={SY(t[1]) - 12} fontSize={24} fill="var(--link-4)" className="font-mono font-bold">
                {i < hit ? "✓" : `${String.fromCharCode(65 + i)}`}
              </text>
            )}
          </g>
        ))}
        {/* the walk: across (x) then up/down (y) */}
        <g {...lx.props}>
          <line x1={C} y1={C} x2={SX(p[0])} y2={C} stroke="var(--link-1)" strokeWidth={lx.on ? 8 : 5} strokeLinecap="round" />
        </g>
        <g {...ly.props}>
          <line x1={SX(p[0])} y1={C} x2={SX(p[0])} y2={SY(p[1])} stroke="var(--link-2)" strokeWidth={ly.on ? 8 : 5} strokeLinecap="round" />
        </g>
        <line x1={C} y1={SY(p[1])} x2={SX(p[0])} y2={SY(p[1])} stroke="var(--link-2)" strokeDasharray="4 4" strokeOpacity={0.5} />
        <motion.g
          initial={false}
          animate={{ x: SX(p[0]), y: SY(p[1]) }}
          transition={spring}
          role="slider"
          tabIndex={0}
          aria-label="Point"
          aria-valuemin={0 - size}
          aria-valuemax={size}
          aria-valuenow={p[0]}
          aria-valuetext={`x ${p[0]}, y ${p[1]}`}
          onKeyDown={(e) => {
            const k = e.key;
            if (k === "ArrowRight") move([p[0] + 1, p[1]]);
            else if (k === "ArrowLeft") move([p[0] - 1, p[1]]);
            else if (k === "ArrowUp") move([p[0], p[1] + 1]);
            else if (k === "ArrowDown") move([p[0], p[1] - 1]);
            else if (k === "Home") move([0, 0]);
            else return;
            e.preventDefault();
          }}
          className="cursor-grab outline-none focus-visible:[&>circle]:stroke-[var(--ink)]"
          {...lp.props}
        >
          <circle r={lp.on ? 14 : 11} fill="var(--accent)" stroke="var(--surface)" strokeWidth={3} />
        </motion.g>
      </svg>
    </Frame>
  );
}

export const demo: CoordinateGameProps = { point: [3, 2], quadrants: true, targets: [[-4, 1], [2, -3], [0, 5]] };
