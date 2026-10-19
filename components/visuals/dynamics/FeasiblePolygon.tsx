"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Curve, Head, Plot, Pt, Txt, usePlot, type R2 } from "./kit";
import { lpSolve, type Constraint } from "@/lib/math/dynamics";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

/** labelAt: where along the visible line its label sits (0–1). Default 0.85. */
type LC = Constraint & { label?: string; labelAt?: number };
const DEFAULT: LC[] = [
  { a: 1, b: 0, c: 4, label: "x ≤ 4", labelAt: 0.6 },
  { a: 0, b: 2, c: 12, label: "2y ≤ 12" },
  { a: 3, b: 2, c: 18, label: "3x + 2y ≤ 18" },
];
const COLORS = ["var(--link-1)", "var(--link-4)", "var(--ink)", "var(--muted)"];

export type FeasiblePolygonProps = {
  /** Constraints a·x + b·y ≤ c (each with an optional label). Default x ≤ 4, 2y ≤ 12, 3x + 2y ≤ 18. */
  constraints?: LC[];
  /** Add x ≥ 0 and y ≥ 0. Default true. */
  nonneg?: boolean;
  /** Objective to maximise: p·x + q·y. Default [3, 5]. */
  objective?: [number, number];
  /** Show sliders for p and q. Default true. */
  objSliders?: boolean;
  /** Let the learner drag each constraint line parallel to itself (keyboard: arrows). Default true. */
  drag?: boolean;
  /** Visible window. Default [−0.5, 9] × [−0.5, 9]. */
  view?: { x: R2; y: R2 };
  /** Axis names, e.g. ["tables", "chairs"]. Default ["x", "y"]. */
  names?: [string, string];
  title?: string;
  /**
   * on: "z" (level of the sweeping objective line) | "best" (optimal value) | "x" | "y" (optimal vertex) |
   * "vertices" (corner count) | "p" | "q" | "c0" … "c4" (right-hand side of constraint i) | "hit" (1 once the
   * sweeping line reaches the optimum).
   */
  task?: TaskSpec & { on?: string };
};

/** Clip the line a·x + b·y = c to the window; returns its two end points or null. */
function clipLine({ a, b, c }: Constraint, x: R2, y: R2): [R2, R2] | null {
  const pts: R2[] = [];
  if (Math.abs(b) > 1e-12)
    for (const xx of x) {
      const yy = (c - a * xx) / b;
      if (yy >= y[0] - 1e-9 && yy <= y[1] + 1e-9) pts.push([xx, yy]);
    }
  if (Math.abs(a) > 1e-12)
    for (const yy of y) {
      const xx = (c - b * yy) / a;
      if (xx >= x[0] - 1e-9 && xx <= x[1] + 1e-9) pts.push([xx, yy]);
    }
  const uniq = pts.filter((p, i) => pts.findIndex((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-9) === i);
  return uniq.length >= 2 ? [uniq[0], uniq[1]] : null;
}

/**
 * Linear programming in two variables. Each constraint a·x + b·y ≤ c is a line with a draggable
 * handle; the feasible region (green) is the polygon where all hold. The objective p·x + q·y = z is
 * a dashed line with an arrow towards higher z: slide z (or press ▶ Sweep) and the last corner it
 * touches before leaving the polygon is the optimum — an LP's best value always sits at a vertex.
 * Every vertex shows its objective value. Vertices come from pairwise intersections (lib/math/dynamics).
 * Links: "region" (2 green, feasible polygon), "obj" (3 yellow, objective line), "best" (5 accent,
 * optimal vertex), "c0", "c1", … (constraint lines: blue, pink, ink, grey).
 */
export function FeasiblePolygon({ constraints = DEFAULT, nonneg = true, objective = [3, 5], objSliders = true, drag = true, view, names = ["x", "y"], title = "The feasible polygon", task }: FeasiblePolygonProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [cs, setCs] = useState<LC[]>(constraints);
  const [p, setP] = useState(objective[0]);
  const [q, setQ] = useState(objective[1]);
  const [z, setZ] = useState(() => {
    const r = lpSolve(nonneg ? [...constraints, { a: -1, b: 0, c: 0 }, { a: 0, b: -1, c: 0 }] : constraints, objective[0], objective[1]);
    return r.bounded && r.best ? Math.round(r.value * 0.35) : 0;
  });
  const [playing, setPlaying] = useState(false);
  const zRef = useRef(z);
  const win = view ?? { x: [-0.5, 9] as R2, y: [-0.5, 9] as R2 };

  const all = useMemo(() => (nonneg ? [...cs, { a: -1, b: 0, c: 0 }, { a: 0, b: -1, c: 0 }] : cs), [cs, nonneg]);
  const sol = useMemo(() => lpSolve(all, p, q), [all, p, q]);
  const best = sol.bounded && sol.best ? sol.value : NaN;
  const zMax = Number.isFinite(best) ? Math.max(1, best * 1.4) : 60;
  const hit = Number.isFinite(best) && z >= best - Math.max(1e-6, zMax * 0.004);

  useRaf(playing, (dt) => {
    const target = Number.isFinite(best) ? best : zMax;
    const nz = Math.min(target, zRef.current + dt * zMax * 0.25);
    zRef.current = nz;
    setZ(nz);
    if (nz >= target) {
      setPlaying(false);
      if (Number.isFinite(best)) announce(`The line last touches the corner (${fmt(sol.best![0])}, ${fmt(sol.best![1])}) at z = ${fmt(best)}.`);
    }
  });

  const tv: Record<string, number> = { z, best, x: sol.best?.[0] ?? NaN, y: sol.best?.[1] ?? NaN, vertices: sol.vertices.length, p, q, hit: hit ? 1 : 0 };
  cs.forEach((k, i) => (tv[`c${i}`] = k.c));
  const done = useTask(task, tv[task?.on ?? "best"] ?? NaN);
  const lR = useLink("region");
  const lO = useLink("obj");

  const objLine = clipLine({ a: p, b: q, c: z }, win.x, win.y);
  const mid: R2 | null = objLine ? [(objLine[0][0] + objLine[1][0]) / 2, (objLine[0][1] + objLine[1][1]) / 2] : null;
  const gn = Math.hypot(p, q) || 1;
  const arrowLen = (win.x[1] - win.x[0]) * 0.09;

  const moveC = (i: number, c: number) => {
    setCs((old) => old.map((k, j) => (j === i ? { ...k, c: Math.round(c * 4) / 4 } : k)));
  };

  return (
    <Frame
      title={title}
      desc={`Maximise ${fmt(p)}${names[0]} + ${fmt(q)}${names[1]} subject to ${cs.map((k) => `${fmt(k.a)}${names[0]} + ${fmt(k.b)}${names[1]} ≤ ${fmt(k.c)}`).join(", ")}${nonneg ? ", both non-negative" : ""}. ${sol.vertices.length} corners. ${!sol.vertices.length ? "No feasible point." : sol.bounded ? `Best value ${fmt(best)} at (${fmt(sol.best![0])}, ${fmt(sol.best![1])}).` : "The objective is unbounded."}`}
      controls={
        <>
          {!reduced && (
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (!playing && (hit || zRef.current >= zMax)) {
                  zRef.current = 0;
                  setZ(0);
                }
                setPlaying(!playing);
              }}
            />
          )}
          {reduced && Number.isFinite(best) && (
            <Button
              onClick={() => {
                zRef.current = best;
                setZ(best);
              }}
            >
              Jump to the best corner
            </Button>
          )}
          <Slider
            label="level z"
            color="var(--link-3)"
            value={z}
            min={0}
            max={Math.round(zMax)}
            step={0.25}
            format={(v) => fmt(v)}
            onChange={(v) => {
              zRef.current = v;
              setZ(v);
            }}
          />
          {objSliders && (
            <>
              <Slider label={`p (per ${names[0]})`} value={p} min={0} max={10} step={0.5} format={(v) => fmt(v)} onChange={setP} />
              <Slider label={`q (per ${names[1]})`} value={q} min={0} max={10} step={0.5} format={(v) => fmt(v)} onChange={setQ} />
            </>
          )}
          <Button
            onClick={() => {
              setCs(constraints);
              setP(objective[0]);
              setQ(objective[1]);
            }}
          >
            ↺ Reset
          </Button>
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            <span style={{ color: "var(--link-3)" }}>
              z = {fmt(p)}·{names[0]} + {fmt(q)}·{names[1]} = {fmt(z)}
            </span>
            {" · "}
            {!sol.vertices.length ? (
              <span style={{ color: "var(--bad)" }}>no feasible point</span>
            ) : sol.bounded ? (
              <span style={{ color: "var(--accent)" }}>
                best {fmt(best)} at ({fmt(sol.best![0])}, {fmt(sol.best![1])}){hit ? " ✓ reached" : ""}
              </span>
            ) : (
              <span style={{ color: "var(--bad)" }}>unbounded — no best</span>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plot x={win.x} y={win.y} H={Math.round((480 * (win.y[1] - win.y[0])) / (win.x[1] - win.x[0]))} role={drag ? "group" : "img"} label={`Feasible region with ${sol.vertices.length} corners`} xLabel={names[0]} yLabel={names[1]}>
        {sol.vertices.length >= 3 && <Curve pts={[...sol.vertices, sol.vertices[0]]} color="var(--link-2)" fill="var(--link-2)" width={lR.on ? 5 : 2} link="region" />}
        {cs.map((k, i) => (
          <ConstraintLine key={i} k={k} i={i} win={win} drag={drag} onMove={(c) => moveC(i, c)} onEnd={() => announce(`${k.label ?? `constraint ${i + 1}`} moved; best value ${fmt(lpSolve(all, p, q).value)}`)} />
        ))}
        {objLine && (
          <g {...(lO.props as React.SVGProps<SVGGElement>)}>
            <Curve pts={objLine} color="var(--link-3)" width={lO.on ? 5 : 2.5} dash="8 5" />
            {mid && (
              <>
                <Curve pts={[mid, [mid[0] + (p / gn) * arrowLen, mid[1] + (q / gn) * arrowLen]]} color="var(--link-3)" width={2.5} />
                <Head p={mid} q={[mid[0] + (p / gn) * arrowLen, mid[1] + (q / gn) * arrowLen]} color="var(--link-3)" size={10} />
              </>
            )}
          </g>
        )}
        {sol.vertices.map((v, i) => {
          const isBest = sol.best && v === sol.best && sol.bounded;
          const val = p * v[0] + q * v[1];
          return (
            <g key={i}>
              <Pt at={v} r={isBest ? 8 : 4.5} color={isBest ? "var(--accent)" : "var(--ink)"} link={isBest ? "best" : undefined} />
              <Txt at={v} dx={8} dy={-8} size={13} color={isBest ? "var(--accent)" : "var(--muted)"}>
                {fmt(val)}
              </Txt>
            </g>
          );
        })}
      </Plot>
    </Frame>
  );
}

function ConstraintLine({ k, i, win, drag, onMove, onEnd }: { k: LC; i: number; win: { x: R2; y: R2 }; drag: boolean; onMove: (c: number) => void; onEnd: () => void }) {
  const { X, Y, invX, invY, W, H } = usePlot();
  const l = useLink(`c${i}`);
  const seg = clipLine(k, win.x, win.y);
  if (!seg) return null;
  const color = COLORS[i % COLORS.length];
  const h: R2 = [(seg[0][0] + seg[1][0]) / 2, (seg[0][1] + seg[1][1]) / 2];
  const n = Math.hypot(k.a, k.b) || 1;
  // label near the far end, nudged to the infeasible side
  const t = k.labelAt ?? 0.85;
  const lab: R2 = [seg[0][0] * (1 - t) + seg[1][0] * t + (k.a / n) * 0.35, seg[0][1] * (1 - t) + seg[1][1] * t + (k.b / n) * 0.35];
  const toMath = (e: React.PointerEvent<SVGGElement>): R2 => {
    const svg = e.currentTarget.ownerSVGElement!;
    const r = svg.getBoundingClientRect();
    return [invX(((e.clientX - r.left) / r.width) * W), invY(((e.clientY - r.top) / r.height) * H)];
  };
  return (
    <g>
      <g {...(l.props as React.SVGProps<SVGGElement>)}>
        <Curve pts={seg} color={color} width={l.on ? 5 : 2.5} />
      </g>
      {k.label && (
        <Txt at={lab} anchor={k.a / n > 0.5 ? "start" : k.a / n < -0.5 ? "end" : "middle"} color={color} size={13}>
          {k.label}
        </Txt>
      )}
      {drag && (
        <g
          role="slider"
          tabIndex={0}
          aria-label={`Constraint ${k.label ?? i + 1}: right-hand side`}
          aria-valuemin={-100}
          aria-valuemax={100}
          aria-valuenow={k.c}
          aria-valuetext={`${fmt(k.a)}x + ${fmt(k.b)}y ≤ ${fmt(k.c)}`}
          className="cursor-grab outline-none focus-visible:[&>circle:last-child]:stroke-[var(--ink)]"
          onPointerDown={(e) => {
            e.stopPropagation();
            e.currentTarget.setPointerCapture?.(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (!e.buttons) return;
            const [x, y] = toMath(e);
            onMove(k.a * x + k.b * y);
          }}
          onPointerUp={onEnd}
          onKeyDown={(e) => {
            const d = { ArrowUp: 0.5, ArrowRight: 0.5, ArrowDown: -0.5, ArrowLeft: -0.5 }[e.key];
            if (d === undefined) return;
            e.preventDefault();
            onMove(k.c + d * (e.shiftKey ? 4 : 1));
            onEnd();
          }}
        >
          <circle cx={X(h[0])} cy={Y(h[1])} r={18} fill="transparent" />
          <circle cx={X(h[0])} cy={Y(h[1])} r={8} fill={color} fillOpacity={0.3} stroke={color} strokeWidth={2.5} />
        </g>
      )}
    </g>
  );
}

export const demo: FeasiblePolygonProps = {};
