"use client";
// Shared pieces for the L12 training visuals (not a visual itself): data↔SVG mapping, contour layers, a small
// line chart, and a keyboard-draggable SVG handle.
import { useMemo } from "react";
import { contours, logLevels, type Pt } from "@/lib/ml/optim";

export type View = { W: number; H: number; xr: Pt; yr: Pt; sx: (x: number) => number; sy: (y: number) => number; inv: (px: number, py: number) => Pt };
/** Map the data box xr×yr onto a W×H SVG (y up). */
export function makeView(xr: Pt, yr: Pt, W: number, H: number): View {
  const sx = (x: number) => ((x - xr[0]) / (xr[1] - xr[0])) * W;
  const sy = (y: number) => H - ((y - yr[0]) / (yr[1] - yr[0])) * H;
  const inv = (px: number, py: number): Pt => [xr[0] + (px / W) * (xr[1] - xr[0]), yr[0] + ((H - py) / H) * (yr[1] - yr[0])];
  return { W, H, xr, yr, sx, sy, inv };
}
/** Pointer event → SVG user coordinates (viewBox `0 0 W H`). */
export function svgPoint(e: { clientX: number; clientY: number; currentTarget: Element }, W: number, H: number): Pt {
  const r = (e.currentTarget as Element).getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H];
}

/** Contour lines of f as one <path> per level (≤ `n` nodes), brighter near the minimum. */
export function Contours({ f, view, n = 14, fmin, fmax, res = 70, id }: { f: (x: number, y: number) => number; view: View; n?: number; fmin: number; fmax: number; res?: number; id: string }) {
  const paths = useMemo(() => {
    const lv = logLevels(fmin, fmax, n);
    const ny = Math.round((res * view.H) / view.W);
    return contours(f, view.xr, view.yr, res, ny, lv).map((seg) => {
      let d = "";
      for (let i = 0; i < seg.length; i += 4) d += `M${view.sx(seg[i]).toFixed(1)} ${view.sy(seg[i + 1]).toFixed(1)}L${view.sx(seg[i + 2]).toFixed(1)} ${view.sy(seg[i + 3]).toFixed(1)}`;
      return d;
    });
    // `id` names the surface; f itself is recreated on every render by callers
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, n, fmin, fmax, res, view.W, view.H]);
  return (
    <g aria-hidden="true" fill="none">
      {paths.map((d, i) => (
        <path key={i} d={d} stroke={i < 3 ? "var(--link-3)" : "var(--muted)"} strokeOpacity={i < 3 ? 0.55 : 0.18 + 0.5 * (1 - i / n)} strokeWidth={i < 3 ? 1.3 : 1} />
      ))}
    </g>
  );
}

export type Series = { label: string; pts: number[]; color: string; dash?: string; width?: number };
/**
 * Small line chart: x = step index (0..xMax), y linear or log10. `marker` draws a vertical line at that step.
 * `linkProps` (from useLink) is spread on the series group so a LinkedFormula chip can highlight it.
 */
export function LineChart({ series, xMax, log = false, yMin, yMax, marker, xLabel = "step", yLabel = "loss", height = 160, label, legend = true }: { series: Series[]; xMax: number; log?: boolean; yMin?: number; yMax?: number; marker?: number; xLabel?: string; yLabel?: string; height?: number; label: string; legend?: boolean }) {
  const W = 360;
  const H = height;
  const P = { l: 44, r: 8, t: 8, b: 26 };
  const tr = (v: number) => (log ? Math.log10(Math.max(v, 1e-12)) : v);
  const all = series.flatMap((s) => s.pts.filter(Number.isFinite).map(tr));
  const lo = yMin !== undefined ? tr(yMin) : Math.min(...all, log ? 0 : 0);
  const hi = yMax !== undefined ? tr(yMax) : Math.max(...all, lo + 1e-9);
  const X = (k: number) => P.l + (k / Math.max(1, xMax)) * (W - P.l - P.r);
  const Y = (v: number) => P.t + ((hi - Math.min(hi, Math.max(lo, tr(v)))) / (hi - lo || 1)) * (H - P.t - P.b);
  const tick = (v: number) => (log ? `1e${Math.round(v)}` : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v.toPrecision(2));
  const ticks = log ? Array.from({ length: Math.floor(hi) - Math.ceil(lo) + 1 }, (_, i) => Math.ceil(lo) + i).filter((_, i, a) => a.length <= 6 || i % 2 === 0) : [lo, (lo + hi) / 2, hi];
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={label}>
        {ticks.map((t) => {
          const y = P.t + ((hi - t) / (hi - lo || 1)) * (H - P.t - P.b);
          return (
            <g key={t}>
              <line x1={P.l} x2={W - P.r} y1={y} y2={y} stroke="var(--line)" strokeWidth={0.6} />
              <text x={P.l - 4} y={y + 4} fontSize={11} textAnchor="end" fill="var(--muted)" className="font-mono">
                {tick(t)}
              </text>
            </g>
          );
        })}
        <line x1={P.l} x2={W - P.r} y1={H - P.b} y2={H - P.b} stroke="var(--line)" />
        <text x={(W + P.l) / 2} y={H - 6} fontSize={11} textAnchor="middle" fill="var(--muted)">
          {xLabel} →
        </text>
        <text x={11} y={(H - P.b) / 2 + 4} fontSize={11} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 11 ${(H - P.b) / 2 + 4})`}>
          {yLabel}
        </text>
        {marker !== undefined && <line x1={X(marker)} x2={X(marker)} y1={P.t} y2={H - P.b} stroke="var(--ink)" strokeOpacity={0.35} strokeDasharray="3 3" />}
        {series.map((s) => {
          let d = "";
          s.pts.forEach((v, k) => {
            if (!Number.isFinite(v)) return;
            d += `${d ? "L" : "M"}${X(k).toFixed(1)} ${Y(v).toFixed(1)}`;
          });
          return <path key={s.label} d={d} fill="none" stroke={s.color} strokeWidth={s.width ?? 2} strokeDasharray={s.dash} strokeLinejoin="round" />;
        })}
      </svg>
      {legend && (
        <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs">
          {series.map((s) => (
            <li key={s.label} style={{ color: s.color }}>
              {s.dash ? "╌╌" : "━━"} {s.label}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** Keyboard/pointer-draggable circle handle in an SVG (role="slider" on the x coordinate; arrows move x and y). */
export function Handle({ cx, cy, r = 9, label, valueText, onKey, color = "var(--accent)", onPointerDown }: { cx: number; cy: number; r?: number; label: string; valueText: string; onKey: (dx: number, dy: number) => void; color?: string; onPointerDown: (e: React.PointerEvent) => void }) {
  return (
    <g
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuetext={valueText}
      aria-valuenow={Math.round(cx)}
      aria-valuemin={0}
      aria-valuemax={1000}
      className="cursor-grab outline-none focus-visible:[&>circle:last-child]:stroke-[var(--ink)]"
      onPointerDown={onPointerDown}
      onKeyDown={(e) => {
        const s = e.shiftKey ? 5 : 1;
        const m: Record<string, [number, number]> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
        if (m[e.key]) {
          e.preventDefault();
          onKey(...m[e.key]);
        }
      }}
    >
      <circle cx={cx} cy={cy} r={r + 10} fill="transparent" />
      <circle cx={cx} cy={cy} r={r} fill={color} stroke="var(--surface)" strokeWidth={2} />
    </g>
  );
}
