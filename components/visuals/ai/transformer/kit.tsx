"use client";
// Shared parts for the g-attn transformer visuals (not a visual: no `// @visual` line).
// - Plane: an SVG coordinate plane on [−R, R]² with a faint grid and unit circle.
// - Handle2D: a draggable, keyboard-accessible point (role="slider", arrows move it).
// - Arrow: vector from the origin with a head.
// - WBar: horizontal percentage bar (accent by default).
// - useInView: pause animations when scrolled off screen.
import { useEffect, useRef, useState } from "react";
import { svgXY } from "../../fourier/kit";

export const R = 2.2;
/** World → SVG (viewBox is 0..S). */
export const toS = (v: number, S: number) => ((v + R) / (2 * R)) * S;
export const toSy = (v: number, S: number) => S - toS(v, S);

export function PlaneGrid({ S }: { S: number }) {
  const lines = [];
  for (let g = -2; g <= 2; g++) {
    lines.push(<line key={`v${g}`} x1={toS(g, S)} x2={toS(g, S)} y1={0} y2={S} stroke="var(--line)" strokeWidth={g === 0 ? 1.2 : 0.6} />);
    lines.push(<line key={`h${g}`} y1={toSy(g, S)} y2={toSy(g, S)} x1={0} x2={S} stroke="var(--line)" strokeWidth={g === 0 ? 1.2 : 0.6} />);
  }
  return (
    <g aria-hidden>
      {lines}
      <circle cx={S / 2} cy={S / 2} r={(S / (2 * R)) * 1} fill="none" stroke="var(--line)" strokeDasharray="3 4" />
    </g>
  );
}

export function Arrow({ v, S, color, width = 2.4, dashed, opacity = 1, from = [0, 0] }: { v: number[]; S: number; color: string; width?: number; dashed?: boolean; opacity?: number; from?: number[] }) {
  const x0 = toS(from[0], S), y0 = toSy(from[1], S), x1 = toS(from[0] + v[0], S), y1 = toSy(from[1] + v[1], S);
  const L = Math.hypot(x1 - x0, y1 - y0);
  if (L < 1) return null;
  const ux = (x1 - x0) / L, uy = (y1 - y0) / L, h = Math.min(10, L * 0.45);
  const hx = x1 - ux * h, hy = y1 - uy * h;
  return (
    <g opacity={opacity} aria-hidden>
      <line x1={x0} y1={y0} x2={hx} y2={hy} stroke={color} strokeWidth={width} strokeLinecap="round" strokeDasharray={dashed ? "4 4" : undefined} />
      <path d={`M${x1},${y1} L${hx - uy * h * 0.5},${hy + ux * h * 0.5} L${hx + uy * h * 0.5},${hy - ux * h * 0.5} Z`} fill={color} />
    </g>
  );
}

/** Draggable point in world coordinates; arrow keys move by 0.1 (Shift: 0.5). */
export function Handle2D({ p, S, onMove, color, label, r = 9, svg }: { p: number[]; S: number; onMove: (p: number[]) => void; color: string; label: string; r?: number; svg: React.RefObject<SVGSVGElement | null> }) {
  const drag = useRef(false);
  const clamp = (v: number) => Math.max(-2.1, Math.min(2.1, Math.round(v * 100) / 100));
  const move = (e: React.PointerEvent) => {
    if (!drag.current || !svg.current) return;
    const [x, y] = svgXY(svg.current, e);
    onMove([clamp((x / S) * 2 * R - R), clamp(((S - y) / S) * 2 * R - R)]);
  };
  const ang = Math.round((Math.atan2(p[1], p[0]) * 180) / Math.PI);
  return (
    <circle
      cx={toS(p[0], S)}
      cy={toSy(p[1], S)}
      r={r}
      fill={color}
      fillOpacity={0.25}
      stroke={color}
      strokeWidth={2}
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={-180}
      aria-valuemax={180}
      aria-valuenow={ang}
      aria-valuetext={`${label}: x ${p[0].toFixed(1)}, y ${p[1].toFixed(1)}`}
      style={{ cursor: "grab", touchAction: "none" }}
      onPointerDown={(e) => {
        drag.current = true;
        (e.target as Element).setPointerCapture(e.pointerId);
        move(e);
      }}
      onPointerMove={move}
      onPointerUp={() => (drag.current = false)}
      onKeyDown={(e) => {
        const s = e.shiftKey ? 0.5 : 0.1;
        const d = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] }[e.key];
        if (!d) return;
        e.preventDefault();
        onMove([clamp(p[0] + d[0]), clamp(p[1] + d[1])]);
      }}
    />
  );
}

export function WBar({ w, color = "var(--accent)", label, right }: { w: number; color?: string; label?: React.ReactNode; right?: React.ReactNode }) {
  return (
    <div className="flex min-w-0 items-center gap-2">
      {label !== undefined && <span className="w-20 shrink-0 truncate font-mono text-xs">{label}</span>}
      <div className="relative h-3 min-w-0 flex-1 rounded bg-surface-2">
        <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${Math.max(0, Math.min(1, w)) * 100}%`, background: color }} />
      </div>
      <span className="w-12 shrink-0 text-right font-mono text-xs tabular-nums">{right ?? `${Math.round(w * 100)}%`}</span>
    </div>
  );
}

/** True while the element is on screen (true when IntersectionObserver is missing). */
export function useInView<T extends Element>() {
  const ref = useRef<T>(null);
  const [v, setV] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof IntersectionObserver === "undefined") {
      setV(true);
      return;
    }
    const io = new IntersectionObserver(([e]) => setV(e.isIntersecting));
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return [ref, v] as const;
}

/** Small diverging heat cell colour: weight w ∈ [0, 1] → surface…accent. */
export const heat = (w: number, color = "var(--accent)") => `color-mix(in srgb, ${color} ${Math.round(4 + 92 * Math.sqrt(Math.max(0, Math.min(1, w))))}%, var(--surface))`;
