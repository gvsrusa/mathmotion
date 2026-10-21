"use client";
// Shared pieces for the ML-foundations visuals (not a visual itself): small chart axes, scales, legends.
import type { ReactNode } from "react";
import { fmt } from "../../shared";

export const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

export type Scale = { (v: number): number; inv: (px: number) => number };

/** Linear scale [d0, d1] → [r0, r1]. */
export function lin(d0: number, d1: number, r0: number, r1: number): Scale {
  const s = ((v: number) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0)) as Scale;
  s.inv = (px) => d0 + ((px - r0) / (r1 - r0)) * (d1 - d0);
  return s;
}

/** Log₁₀ scale [d0, d1] → [r0, r1]; values are clamped into the domain first. */
export function logScale(d0: number, d1: number, r0: number, r1: number): Scale {
  const a = Math.log10(d0);
  const b = Math.log10(d1);
  const s = ((v: number) => r0 + ((Math.log10(clamp(v, d0, d1)) - a) / (b - a)) * (r1 - r0)) as Scale;
  s.inv = (px) => 10 ** (a + ((px - r0) / (r1 - r0)) * (b - a));
  return s;
}

/** "x,y x,y …" for a polyline, skipping non-finite values. */
export const pts = (xs: number[], ys: number[], sx: Scale, sy: Scale) =>
  xs
    .map((x, i) => (Number.isFinite(ys[i]) ? `${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}` : ""))
    .filter(Boolean)
    .join(" ");

/** Axes box with tick labels. `yTicks` are data values; log axes label as powers of ten. */
export function Axes({
  sx,
  sy,
  xTicks,
  yTicks,
  xLabel,
  yLabel,
  yLog,
  fmtX = (v) => fmt(v),
}: {
  sx: Scale;
  sy: Scale;
  xTicks: number[];
  yTicks: number[];
  xLabel?: string;
  yLabel?: string;
  yLog?: boolean;
  fmtX?: (v: number) => string;
}) {
  const [x0, x1] = [sx(xTicks[0]), sx(xTicks[xTicks.length - 1])];
  const [y0, y1] = [sy(yTicks[0]), sy(yTicks[yTicks.length - 1])];
  return (
    <g fontSize={11} fill="var(--muted)">
      {yTicks.map((t) => (
        <g key={`y${t}`}>
          <line x1={x0} x2={x1} y1={sy(t)} y2={sy(t)} stroke="var(--line)" strokeWidth={0.6} />
          <text x={x0 - 4} y={sy(t) + 4} textAnchor="end">
            {yLog ? (t >= 1 ? fmt(t, 0) : t.toString()) : fmt(t)}
          </text>
        </g>
      ))}
      {xTicks.map((t) => (
        <text key={`x${t}`} x={sx(t)} y={y0 + 14} textAnchor="middle">
          {fmtX(t)}
        </text>
      ))}
      <line x1={x0} x2={x1} y1={y0} y2={y0} stroke="var(--muted)" />
      <line x1={x0} x2={x0} y1={y0} y2={y1} stroke="var(--muted)" />
      {xLabel && (
        <text x={(x0 + x1) / 2} y={y0 + 28} textAnchor="middle">
          {xLabel}
        </text>
      )}
      {yLabel && (
        <text x={x0 + 6} y={y1 + 11} textAnchor="start">
          {yLabel}
        </text>
      )}
    </g>
  );
}

/** Coloured legend chips under a chart. */
export function Legend({ items }: { items: { label: ReactNode; color: string; dash?: boolean }[] }) {
  return (
    <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs">
      {items.map((it, i) => (
        <li key={i} className="flex items-center gap-1.5" style={{ color: it.color }}>
          <svg width="18" height="6" aria-hidden="true">
            <line x1="0" x2="18" y1="3" y2="3" stroke={it.color} strokeWidth="2.5" strokeDasharray={it.dash ? "4 3" : undefined} />
          </svg>
          {it.label}
        </li>
      ))}
    </ul>
  );
}

/** Big number readout card. */
export function Stat({ label, value, color, note }: { label: ReactNode; value: ReactNode; color?: string; note?: ReactNode }) {
  return (
    <div className="min-w-0 rounded-lg border border-line px-2.5 py-1.5">
      <div className="text-[11px] uppercase tracking-wider text-muted">{label}</div>
      <div className="font-mono text-lg tabular-nums" style={{ color }}>
        {value}
      </div>
      {note && <div className="text-[11px] text-muted">{note}</div>}
    </div>
  );
}

export const pct = (v: number, d = 0) => (Number.isFinite(v) ? `${(100 * v).toFixed(d)}%` : "—");

/** Keyboard handler for a custom SVG slider handle. */
export function sliderKeys(value: number, step: number, min: number, max: number, set: (v: number) => void) {
  return (e: React.KeyboardEvent) => {
    const k = e.key;
    let v = value;
    if (k === "ArrowRight" || k === "ArrowUp") v = value + step;
    else if (k === "ArrowLeft" || k === "ArrowDown") v = value - step;
    else if (k === "PageUp") v = value + step * 10;
    else if (k === "PageDown") v = value - step * 10;
    else if (k === "Home") v = min;
    else if (k === "End") v = max;
    else return;
    e.preventDefault();
    set(clamp(v, min, max));
  };
}

/** Pointer position in SVG viewBox units. */
export function svgPoint(e: React.PointerEvent, svg: SVGSVGElement | null, vbW: number, vbH: number): [number, number] {
  if (!svg) return [0, 0];
  const r = svg.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * vbW, ((e.clientY - r.top) / r.height) * vbH];
}
