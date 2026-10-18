"use client";
// Shared SVG building blocks for the linear-algebra visuals (not a visual itself: no @visual tag).
// World coordinates are maths coordinates (y up). A <Stage> maps the square [-R, R]² onto an SVG
// whose origin is the centre of the viewBox, so X(x) = x·s and Y(y) = −y·s.
import { createContext, useContext, useId } from "react";
import { useLink } from "@/components/lesson/LessonContext";
import { fmt } from "../shared";

export type P2 = [number, number];
const SIZE = 400;

type StageCtx = { s: number; R: number; X: (x: number) => number; Y: (y: number) => number; clip: string };
const Ctx = createContext<StageCtx>({ s: 50, R: 4, X: (x) => x * 50, Y: (y) => -y * 50, clip: "" });
export const useStage = () => useContext(Ctx);

/** Square SVG stage showing [-R, R]² with an optional integer grid and axes. */
export function Stage({
  R = 4,
  grid = true,
  axes = true,
  children,
  className = "",
  label,
  maxWidth = 460,
  onPointerDown,
  onPointerMove,
}: {
  R?: number;
  grid?: boolean;
  axes?: boolean;
  children: React.ReactNode;
  className?: string;
  label?: string;
  maxWidth?: number;
  onPointerDown?: (p: P2, e: React.PointerEvent<SVGSVGElement>) => void;
  onPointerMove?: (p: P2, e: React.PointerEvent<SVGSVGElement>) => void;
}) {
  const id = useId().replace(/:/g, "");
  const s = SIZE / 2 / R;
  const ctx: StageCtx = { s, R, X: (x) => x * s, Y: (y) => -y * s, clip: `url(#${id}-clip)` };
  const ticks: number[] = [];
  for (let k = -Math.floor(R); k <= Math.floor(R); k++) ticks.push(k);
  const toWorld = (e: React.PointerEvent<SVGSVGElement>): P2 => {
    const r = e.currentTarget.getBoundingClientRect();
    return [(((e.clientX - r.left) / r.width) * SIZE - SIZE / 2) / s, -(((e.clientY - r.top) / r.height) * SIZE - SIZE / 2) / s];
  };
  return (
    <svg
      viewBox={`${-SIZE / 2} ${-SIZE / 2} ${SIZE} ${SIZE}`}
      className={`mx-auto block w-full touch-none select-none ${className}`}
      style={{ maxWidth }}
      role="group"
      aria-label={label}
      onPointerDown={onPointerDown && ((e) => onPointerDown(toWorld(e), e))}
      onPointerMove={onPointerMove && ((e) => onPointerMove(toWorld(e), e))}
    >
      <defs>
        <clipPath id={`${id}-clip`}>
          <rect x={-SIZE / 2} y={-SIZE / 2} width={SIZE} height={SIZE} />
        </clipPath>
      </defs>
      <Ctx.Provider value={ctx}>
        {grid &&
          ticks.map((k) => (
            <g key={k} stroke="var(--line)" strokeWidth={1}>
              <line x1={k * s} x2={k * s} y1={-SIZE / 2} y2={SIZE / 2} />
              <line y1={k * s} y2={k * s} x1={-SIZE / 2} x2={SIZE / 2} />
            </g>
          ))}
        {axes && (
          <g stroke="var(--muted)" strokeOpacity={0.6} strokeWidth={1.2}>
            <line x1={-SIZE / 2} x2={SIZE / 2} y1={0} y2={0} />
            <line y1={-SIZE / 2} y2={SIZE / 2} x1={0} x2={0} />
          </g>
        )}
        {children}
      </Ctx.Provider>
    </svg>
  );
}

/** A world-space line through two points, extended across the whole stage (clipped). */
export function InfiniteLine({ p, d, color, width = 1.5, dash, opacity = 1, link }: { p: P2; d: P2; color: string; width?: number; dash?: string; opacity?: number; link?: string }) {
  const { X, Y, clip, R } = useStage();
  const l = useLink(link);
  const n = Math.hypot(d[0], d[1]);
  if (n < 1e-9) return null;
  const L = (R * 3) / n;
  return (
    <line
      x1={X(p[0] - d[0] * L)}
      y1={Y(p[1] - d[1] * L)}
      x2={X(p[0] + d[0] * L)}
      y2={Y(p[1] + d[1] * L)}
      stroke={color}
      strokeWidth={l.on ? width + 3 : width}
      strokeDasharray={dash}
      strokeOpacity={opacity}
      clipPath={clip}
      {...(l.props as React.SVGProps<SVGLineElement>)}
    />
  );
}

/** World-space segment. */
export function Seg({ a, b, color, width = 2, dash, opacity = 1, link }: { a: P2; b: P2; color: string; width?: number; dash?: string; opacity?: number; link?: string }) {
  const { X, Y, clip } = useStage();
  const l = useLink(link);
  return (
    <line
      x1={X(a[0])}
      y1={Y(a[1])}
      x2={X(b[0])}
      y2={Y(b[1])}
      stroke={color}
      strokeWidth={l.on ? width + 3 : width}
      strokeDasharray={dash}
      strokeOpacity={opacity}
      strokeLinecap="round"
      clipPath={clip}
      {...(l.props as React.SVGProps<SVGLineElement>)}
    />
  );
}

/** Arrow from `from` to `to` (world units) with a filled head; `link` makes it hover-linkable. */
export function Arrow({
  from = [0, 0],
  to,
  color,
  width = 3,
  dash,
  opacity = 1,
  label,
  link,
  labelOffset = 22,
}: {
  from?: P2;
  to: P2;
  color: string;
  width?: number;
  dash?: string;
  opacity?: number;
  label?: string;
  link?: string;
  labelOffset?: number;
}) {
  const { X, Y, clip } = useStage();
  const l = useLink(link);
  const x1 = X(from[0]);
  const y1 = Y(from[1]);
  const x2 = X(to[0]);
  const y2 = Y(to[1]);
  const len = Math.hypot(x2 - x1, y2 - y1);
  const w = l.on ? width + 3 : width;
  if (len < 0.5) return <circle cx={x2} cy={y2} r={w} fill={color} opacity={opacity} />;
  const ux = (x2 - x1) / len;
  const uy = (y2 - y1) / len;
  const h = Math.min(12 + w, len * 0.6);
  const bx = x2 - ux * h;
  const by = y2 - uy * h;
  const hw = h * 0.45;
  return (
    <g opacity={opacity} clipPath={clip} {...(l.props as React.SVGProps<SVGGElement>)} data-link-el={link}>
      <line x1={x1} y1={y1} x2={bx + ux * 1} y2={by + uy * 1} stroke={color} strokeWidth={w} strokeDasharray={dash} strokeLinecap="round" />
      <polygon points={`${x2},${y2} ${bx - uy * hw},${by + ux * hw} ${bx + uy * hw},${by - ux * hw}`} fill={color} />
      {label && (
        <text x={x2 + ux * labelOffset} y={y2 + uy * labelOffset + 5} textAnchor="middle" fontSize={15} fontWeight={600} fill={color} className="font-mono" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
          {label}
        </text>
      )}
    </g>
  );
}

/** Text label at a world point, with a halo so it stays readable over grid lines. */
export function Label({ at, children, color = "var(--ink)", size = 14, anchor = "middle", dy = 0 }: { at: P2; children: React.ReactNode; color?: string; size?: number; anchor?: "start" | "middle" | "end"; dy?: number }) {
  const { X, Y } = useStage();
  return (
    <text x={X(at[0])} y={Y(at[1]) + dy} textAnchor={anchor} fontSize={size} fill={color} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" className="font-mono">
      {children}
    </text>
  );
}

/** Small filled dot at a world point. */
export function Pt({ at, color = "var(--ink)", r = 4, link }: { at: P2; color?: string; r?: number; link?: string }) {
  const { X, Y, clip } = useStage();
  const l = useLink(link);
  return <circle cx={X(at[0])} cy={Y(at[1])} r={l.on ? r + 2 : r} fill={color} clipPath={clip} {...(l.props as React.SVGProps<SVGCircleElement>)} />;
}

/** Open polyline in world coordinates. */
export function PolyLine({ pts, color, width = 2, dash, opacity = 1, link }: { pts: P2[]; color: string; width?: number; dash?: string; opacity?: number; link?: string }) {
  const { X, Y, clip } = useStage();
  const l = useLink(link);
  return (
    <polyline
      points={pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")}
      fill="none"
      stroke={color}
      strokeWidth={l.on ? width + 3 : width}
      strokeDasharray={dash}
      strokeOpacity={opacity}
      strokeLinejoin="round"
      clipPath={clip}
      {...(l.props as React.SVGProps<SVGPolylineElement>)}
    />
  );
}

/** Dashed target ring at a world point. */
export function Ring({ at, color = "var(--ink)", r = 11 }: { at: P2; color?: string; r?: number }) {
  const { X, Y } = useStage();
  return <circle cx={X(at[0])} cy={Y(at[1])} r={r} fill="none" stroke={color} strokeWidth={2} strokeDasharray="4 3" />;
}

/** Filled polygon in world coordinates. */
export function Poly({ pts, fill, opacity = 0.25, stroke, link }: { pts: P2[]; fill: string; opacity?: number; stroke?: string; link?: string }) {
  const { X, Y, clip } = useStage();
  const l = useLink(link);
  return (
    <polygon
      points={pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")}
      fill={fill}
      fillOpacity={l.on ? Math.min(1, opacity * 2) : opacity}
      stroke={stroke ?? fill}
      strokeWidth={l.on ? 4 : 1.5}
      clipPath={clip}
      {...(l.props as React.SVGProps<SVGPolygonElement>)}
    />
  );
}

/**
 * Draggable, keyboard-accessible point. Arrow keys move by `step` (Shift: step/5).
 * `snap` rounds dragged positions (0 = no rounding). Values are clamped to the stage.
 */
export function Handle({
  at,
  onMove,
  label,
  color = "var(--accent)",
  step = 0.5,
  snap = 0.1,
  r = 8,
  onEnd,
}: {
  at: P2;
  onMove: (p: P2) => void;
  label: string;
  color?: string;
  step?: number;
  snap?: number;
  r?: number;
  onEnd?: () => void;
}) {
  const { X, Y, R, s } = useStage();
  const lo = 0 - R;
  const clampR = (v: number) => Math.max(-R, Math.min(R, v));
  const round = (v: number) => (snap ? Math.round(v / snap) * snap : v);
  const fix = (p: P2): P2 => [round(clampR(p[0])) + 0, round(clampR(p[1])) + 0];
  const toWorld = (e: React.PointerEvent<SVGElement>): P2 => {
    const svg = (e.currentTarget as SVGElement).ownerSVGElement!;
    const rect = svg.getBoundingClientRect();
    return [(((e.clientX - rect.left) / rect.width) * SIZE - SIZE / 2) / s, -(((e.clientY - rect.top) / rect.height) * SIZE - SIZE / 2) / s];
  };
  return (
    <g
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={lo}
      aria-valuemax={R}
      aria-valuenow={Number(at[0].toFixed(2))}
      aria-valuetext={`(${fmt(at[0])}, ${fmt(at[1])})`}
      className="cursor-grab outline-none focus-visible:[&>circle:last-child]:stroke-[var(--ink)]"
      onPointerDown={(e) => {
        e.stopPropagation();
        (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (e.buttons) onMove(fix(toWorld(e)));
      }}
      onPointerUp={() => onEnd?.()}
      onKeyDown={(e) => {
        const d = e.shiftKey ? step / 5 : step;
        const k = e.key;
        const nxt: P2 | null =
          k === "ArrowRight" ? [at[0] + d, at[1]] : k === "ArrowLeft" ? [at[0] - d, at[1]] : k === "ArrowUp" ? [at[0], at[1] + d] : k === "ArrowDown" ? [at[0], at[1] - d] : null;
        if (!nxt) return;
        e.preventDefault();
        onMove([Number(clampR(nxt[0]).toFixed(3)) + 0, Number(clampR(nxt[1]).toFixed(3)) + 0]);
        onEnd?.();
      }}
    >
      <circle cx={X(at[0])} cy={Y(at[1])} r={r + 10} fill="transparent" />
      <circle cx={X(at[0])} cy={Y(at[1])} r={r} fill={color} fillOpacity={0.25} stroke={color} strokeWidth={2.5} />
    </g>
  );
}

/** 2×2 matrix shown as a bracketed grid of coloured columns (column 1 = î's landing spot). */
export function MatrixChip({ m, colors = ["var(--link-2)", "var(--link-4)", "var(--link-3)"], name }: { m: number[][]; colors?: string[]; name?: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 font-mono text-sm tabular-nums">
      {name && <span>{name} =</span>}
      <span className="inline-grid gap-x-2 border-x-2 border-ink px-1.5 leading-tight" style={{ gridTemplateColumns: `repeat(${m[0].length}, auto)` }}>
        {m.flatMap((r, i) =>
          r.map((x, j) => (
            <span key={`${i}${j}`} className="text-right" style={{ color: colors[j] }}>
              {fmt(x)}
            </span>
          )),
        )}
      </span>
    </span>
  );
}

export function supportsWebGL() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}
