"use client";
// Shared SVG plotting pieces for the dynamics visuals (not a visual itself: no @visual tag).
// A <Plot> maps a maths window [x0,x1]×[y0,y1] into a padded SVG box (y up) and provides the map
// to its children through context, so <Curve>, <Pt>, <Txt> and <Rule> take maths coordinates.
import { createContext, useContext, useEffect, useId, useRef, useState } from "react";
import { useLink } from "@/components/lesson/LessonContext";
import { fmt } from "../shared";

export type R2 = [number, number];
type Ctx = { X: (x: number) => number; Y: (y: number) => number; invX: (p: number) => number; invY: (p: number) => number; W: number; H: number; L: number; T: number; Rr: number; B: number; clip: string; k: number };
const PlotCtx = createContext<Ctx | null>(null);
export function usePlot() {
  const c = useContext(PlotCtx);
  if (!c) throw new Error("usePlot outside <Plot>");
  return c;
}

/** About `n` round tick values covering [a, b]. */
export function niceTicks(a: number, b: number, n = 5): number[] {
  const span = b - a;
  if (!(span > 0)) return [a];
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

/** Padded SVG plot of the window x × y with grid, axes, tick labels and optional axis titles. */
export function Plot({
  x,
  y,
  W = 480,
  H = 280,
  pad = [40, 12, 14, 30],
  xLabel,
  yLabel,
  ticks = true,
  grid = true,
  label,
  role = "img",
  children,
  className = "",
  maxWidth,
  onPointer,
  xFmt = (v: number) => fmt(v, 2),
  yFmt = (v: number) => fmt(v, 2),
}: {
  x: R2;
  y: R2;
  W?: number;
  H?: number;
  /** [left, top, right, bottom] padding in px. */
  pad?: [number, number, number, number];
  xLabel?: string;
  yLabel?: string;
  ticks?: boolean;
  grid?: boolean;
  label: string;
  /** "img" for static plots, "group" when children include focusable handles. */
  role?: "img" | "group";
  children?: React.ReactNode;
  className?: string;
  maxWidth?: number;
  /** Pointer down / drag (buttons held) in maths coordinates. */
  onPointer?: (p: R2, e: React.PointerEvent<SVGSVGElement>) => void;
  xFmt?: (v: number) => string;
  yFmt?: (v: number) => string;
}) {
  const id = useId().replace(/:/g, "");
  // text grows (in viewBox units) when the SVG is drawn smaller than W px, so labels stay readable on phones
  const svgRef = useRef<SVGSVGElement>(null);
  const [k, setK] = useState(1);
  useEffect(() => {
    const el = svgRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => {
      const w = e.contentRect.width;
      if (w > 0) setK(Math.min(1.7, Math.max(1, W / w)));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [W]);
  const [L, T, Rr, B] = [pad[0] * (pad[0] > 20 ? k : 1), pad[1], pad[2], pad[3] * (pad[3] > 20 ? k : 1)];
  const sx = (W - L - Rr) / (x[1] - x[0]);
  const sy = (H - T - B) / (y[1] - y[0]);
  const ctx: Ctx = {
    X: (v) => L + (v - x[0]) * sx,
    Y: (v) => H - B - (v - y[0]) * sy,
    invX: (p) => x[0] + (p - L) / sx,
    invY: (p) => y[0] + (H - B - p) / sy,
    W,
    H,
    L,
    T,
    Rr,
    B,
    clip: `url(#${id}-c)`,
    k,
  };
  const xt = ticks ? niceTicks(x[0], x[1], W < 360 ? 4 : 6) : [];
  const yt = ticks ? niceTicks(y[0], y[1], 4) : [];
  const toMath = (e: React.PointerEvent<SVGSVGElement>): R2 => {
    const r = e.currentTarget.getBoundingClientRect();
    return [ctx.invX(((e.clientX - r.left) / r.width) * W), ctx.invY(((e.clientY - r.top) / r.height) * H)];
  };
  const x0 = Math.min(Math.max(0, x[0]), x[1]);
  const y0 = Math.min(Math.max(0, y[0]), y[1]);
  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${W} ${H}`}
      className={`block w-full select-none ${onPointer ? "touch-none" : ""} ${className}`}
      style={maxWidth ? { maxWidth, marginInline: "auto" } : undefined}
      role={role}
      aria-label={label}
      onPointerDown={onPointer && ((e) => onPointer(toMath(e), e))}
      onPointerMove={onPointer && ((e) => e.buttons && onPointer(toMath(e), e))}
    >
      <defs>
        <clipPath id={`${id}-c`}>
          <rect x={L} y={T} width={W - L - Rr} height={H - T - B} />
        </clipPath>
      </defs>
      {grid && (
        <g stroke="var(--line)" strokeWidth={1}>
          {xt.map((v) => (
            <line key={`gx${v}`} x1={ctx.X(v)} x2={ctx.X(v)} y1={T} y2={H - B} />
          ))}
          {yt.map((v) => (
            <line key={`gy${v}`} y1={ctx.Y(v)} y2={ctx.Y(v)} x1={L} x2={W - Rr} />
          ))}
        </g>
      )}
      <g stroke="var(--muted)" strokeWidth={1.2}>
        <line x1={L} x2={W - Rr} y1={ctx.Y(y0)} y2={ctx.Y(y0)} />
        <line x1={ctx.X(x0)} x2={ctx.X(x0)} y1={T} y2={H - B} />
      </g>
      <g fontSize={11 * k} fill="var(--muted)" className="font-mono">
        {xt.map((v) => (
          <text key={`tx${v}`} x={ctx.X(v)} y={H - B + 4 + 9 * k} textAnchor="middle">
            {xFmt(v)}
          </text>
        ))}
        {yt.map((v) => (
          <text key={`ty${v}`} x={L - 5} y={ctx.Y(v) + 4} textAnchor="end">
            {yFmt(v)}
          </text>
        ))}
        {xLabel && (
          <text x={W - Rr} y={H - B - 6} textAnchor="end" fill="var(--ink)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
            {xLabel}
          </text>
        )}
        {yLabel && (
          <text x={L + 6} y={T + 12 * k} textAnchor="start" fill="var(--ink)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
            {yLabel}
          </text>
        )}
      </g>
      <PlotCtx.Provider value={ctx}>{children}</PlotCtx.Provider>
    </svg>
  );
}

/** Polyline through maths points (non-finite points break the line). */
export function Curve({ pts, color, width = 2.5, dash, opacity = 1, link, fill }: { pts: R2[]; color: string; width?: number; dash?: string; opacity?: number; link?: string; fill?: string }) {
  const { X, Y, clip, H } = usePlot();
  const l = useLink(link);
  let d = "";
  let pen = false;
  for (const [a, b] of pts) {
    if (!Number.isFinite(a) || !Number.isFinite(b)) {
      pen = false;
      continue;
    }
    const py = Math.max(-H, Math.min(2 * H, Y(b)));
    d += `${pen ? "L" : "M"}${X(a).toFixed(1)} ${py.toFixed(1)}`;
    pen = true;
  }
  return (
    <path
      d={d}
      fill={fill ?? "none"}
      fillOpacity={fill ? 0.18 : undefined}
      stroke={color}
      strokeWidth={l.on ? width + 3 : width}
      strokeDasharray={dash}
      strokeOpacity={opacity}
      strokeLinejoin="round"
      strokeLinecap="round"
      clipPath={clip}
      {...(l.props as React.SVGProps<SVGPathElement>)}
    />
  );
}

/** Dot at a maths point. */
export function Pt({ at, color = "var(--ink)", r = 4, link, hollow }: { at: R2; color?: string; r?: number; link?: string; hollow?: boolean }) {
  const { X, Y, clip } = usePlot();
  const l = useLink(link);
  if (!Number.isFinite(at[0] + at[1])) return null;
  return <circle cx={X(at[0])} cy={Y(at[1])} r={l.on ? r + 2 : r} fill={hollow ? "var(--surface)" : color} stroke={color} strokeWidth={hollow ? 2 : 0} clipPath={clip} {...(l.props as React.SVGProps<SVGCircleElement>)} />;
}

/** Horizontal (`y`) or vertical (`x`) rule across the plot. */
export function Rule({ y, x, color = "var(--muted)", dash = "5 4", width = 1.5, link, label }: { y?: number; x?: number; color?: string; dash?: string; width?: number; link?: string; label?: string }) {
  const { X, Y, L, T, W, Rr, H, B, k } = usePlot();
  const l = useLink(link);
  const w = l.on ? width + 3 : width;
  if (y !== undefined) {
    const py = Y(y);
    if (py < T - 1 || py > H - B + 1) return null;
    return (
      <g {...(l.props as React.SVGProps<SVGGElement>)}>
        <line x1={L} x2={W - Rr} y1={py} y2={py} stroke={color} strokeDasharray={dash} strokeWidth={w} />
        {label && (
          <text x={W - Rr - 4} y={py - 5} textAnchor="end" fontSize={12 * k} fill={color} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" className="font-mono">
            {label}
          </text>
        )}
      </g>
    );
  }
  if (x !== undefined) {
    const px = X(x);
    if (px < L - 1 || px > W - Rr + 1) return null;
    return (
      <g {...(l.props as React.SVGProps<SVGGElement>)}>
        <line y1={T} y2={H - B} x1={px} x2={px} stroke={color} strokeDasharray={dash} strokeWidth={w} />
        {label && (
          <text x={px + 4} y={T + 12 * k} fontSize={12 * k} fill={color} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" className="font-mono">
            {label}
          </text>
        )}
      </g>
    );
  }
  return null;
}

/** Haloed text at a maths point. */
export function Txt({ at, children, color = "var(--ink)", size = 12, anchor = "start", dx = 0, dy = 0 }: { at: R2; children: React.ReactNode; color?: string; size?: number; anchor?: "start" | "middle" | "end"; dx?: number; dy?: number }) {
  const { X, Y, k } = usePlot();
  if (!Number.isFinite(at[0] + at[1])) return null;
  return (
    <text x={X(at[0]) + dx * k} y={Y(at[1]) + dy * k} textAnchor={anchor} fontSize={size * k} fill={color} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" className="font-mono">
      {children}
    </text>
  );
}

/** Small colour key: [colour, label] pairs. */
export function Legend({ items }: { items: [string, string][] }) {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
      {items.map(([c, t]) => (
        <span key={t} className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block h-1 w-4 rounded" style={{ background: c }} />
          {t}
        </span>
      ))}
    </div>
  );
}

/** Filled arrowhead at q pointing in the direction p → q (maths coordinates). */
export function Head({ p, q, color, size = 8 }: { p: R2; q: R2; color: string; size?: number }) {
  const { X, Y, clip } = usePlot();
  const x1 = X(p[0]);
  const y1 = Y(p[1]);
  const x2 = X(q[0]);
  const y2 = Y(q[1]);
  const len = Math.hypot(x2 - x1, y2 - y1);
  if (!(len > 1e-6)) return null;
  const ux = (x2 - x1) / len;
  const uy = (y2 - y1) / len;
  const bx = x2 - ux * size;
  const by = y2 - uy * size;
  const w = size * 0.5;
  return <polygon points={`${x2},${y2} ${bx - uy * w},${by + ux * w} ${bx + uy * w},${by - ux * w}`} fill={color} clipPath={clip} />;
}
