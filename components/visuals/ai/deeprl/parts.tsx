"use client";
// Shared pieces for the L15 deep-RL visuals (not a visual itself: no `// @visual` line).
import { fmt } from "../../shared";

/** Dot, the orange stick-figure mascot, centred at (0, 0), about 34 units tall. */
export function DotFigure({ on = false, scale = 1, cheer = false }: { on?: boolean; scale?: number; cheer?: boolean }) {
  const k = { stroke: "var(--accent)", strokeWidth: on ? 4 : 3, strokeLinecap: "round" as const, fill: "none" };
  return (
    <g transform={`scale(${scale})`}>
      <circle cx={0} cy={-15} r={6} fill="var(--accent)" />
      <path d={cheer ? "M0,-9V6M0,-4L-9,-12M0,-4L9,-12M0,6L-6,16M0,6L6,16" : "M0,-9V6M0,-4L-8,2M0,-4L8,-1M0,6L-6,16M0,6L6,16"} {...k} />
    </g>
  );
}

/** Five-pointed star path centred at (cx, cy). */
export function starPath(cx: number, cy: number, R: number, r: number) {
  return (
    Array.from({ length: 10 }, (_, i) => {
      const a = -Math.PI / 2 + (i * Math.PI) / 5;
      const q = i % 2 ? r : R;
      return `${i ? "L" : "M"}${(cx + q * Math.cos(a)).toFixed(1)},${(cy + q * Math.sin(a)).toFixed(1)}`;
    }).join("") + "Z"
  );
}

/** A labelled number readout in a link colour. */
export function Readout({ label, value, color, linkProps }: { label: string; value: string; color?: string; linkProps?: object }) {
  return (
    <span {...linkProps} style={{ color }} className="whitespace-nowrap">
      {label} <b className="tabular-nums">{value}</b>
    </span>
  );
}

/** Mean of the last k values (NaN when empty). */
export const tailMean = (xs: number[], k: number) => {
  const t = xs.slice(-k);
  return t.length ? t.reduce((s, v) => s + v, 0) / t.length : NaN;
};

/** Moving average of a series (window k), for smoother learning curves. */
export const smooth = (xs: number[], k: number) => xs.map((_, i) => tailMean(xs.slice(Math.max(0, i - k + 1), i + 1), k));

export const pct = (v: number) => (Number.isFinite(v) ? `${Math.round(v * 100)}%` : "–");
export { fmt };
