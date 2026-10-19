"use client";
import { toFn } from "@/lib/math/expr";

type P = [number, number];
type Style = { color?: 1 | 2 | 3 | 4 | 5; label?: string };
export type Shape =
  | ({ poly: P[]; fill?: boolean } & Style)
  | ({ seg: [P, P]; arrow?: boolean; dashed?: boolean } & Style)
  | ({ circle: [number, number, number] } & Style)
  | ({ pt: P } & Style)
  | { text: string; at: P; color?: Style["color"] };

/** Static picture for an <Exercise>: plain data so it survives into the /review bank. */
export type FigureSpec = {
  /** Screen-reader description; say what is drawn, never the answer. */
  alt: string;
  x?: P;
  y?: P;
  /** Draw axes with unit ticks (default: on when there are plots). */
  axes?: boolean;
  /** y = f(x) in the Plotter's syntax, e.g. "3 sin(2x)"; colours cycle unless given (two halves of one curve share one). */
  plot?: (string | { fn: string; color?: Style["color"] })[];
  shapes?: Shape[];
};

// Largest drawing box in px; units stay 1:1 and the box shrinks to fit, so dots and labels keep their size.
const MAX_W = 320;
const MAX_H = 220;
const col = (c?: number) => (c ? `var(--link-${c})` : "var(--accent)");

export default function Figure({ alt, x = [-5, 5], y, axes, plot = [], shapes = [] }: FigureSpec) {
  // Units are always 1:1 so circles stay round and angles stay true; y defaults to 0.6 of the x window.
  const [y0, y1] = y ?? [x[0] * 0.6, x[1] * 0.6];
  const k = Math.min(MAX_W / (x[1] - x[0]), MAX_H / (y1 - y0));
  const W = Math.round(k * (x[1] - x[0]));
  const H = Math.round(k * (y1 - y0));
  const sx = (v: number) => ((v - x[0]) / (x[1] - x[0])) * W;
  const sy = (v: number) => H - ((v - y0) / (y1 - y0)) * H;
  const showAxes = axes ?? plot.length > 0;
  const ticks = (a: number, b: number) => Array.from({ length: Math.floor(b) - Math.ceil(a) + 1 }, (_, i) => Math.ceil(a) + i).filter((t) => t !== 0 && t !== a && t !== b);

  const curve = (expr: string) => {
    const f = toFn(expr);
    if (!f) return "";
    let d = "";
    let pen = false;
    for (let i = 0; i <= 240; i++) {
      const xv = x[0] + ((x[1] - x[0]) * i) / 240;
      const yv = f(xv);
      // Lift the pen off-screen and across asymptotes.
      const ok = Number.isFinite(yv) && yv > y0 - (y1 - y0) && yv < y1 + (y1 - y0);
      if (ok) d += `${pen ? "L" : "M"}${sx(xv).toFixed(1)},${sy(yv).toFixed(1)}`;
      pen = ok;
    }
    return d;
  };

  return (
    <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img" aria-label={alt} className="my-3 h-auto max-w-full rounded-lg bg-bg" fontSize={12}>
      <defs>
        <marker id="fig-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0L10,5L0,10z" fill="context-stroke" />
        </marker>
      </defs>
      {showAxes && (
        <g stroke="var(--line)" fill="var(--muted)" fontFamily="var(--font-glyph)" fontSize={9}>
          <path d={`M0,${sy(0)}H${W}M${sx(0)},0V${H}`} />
          {ticks(x[0], x[1]).map((t) => (
            <g key={`x${t}`}>
              <path d={`M${sx(t)},${sy(0) - 3}V${sy(0) + 3}`} />
              {k >= 18 && <text x={sx(t)} y={sy(0) + 13} textAnchor="middle" stroke="none">{t}</text>}
            </g>
          ))}
          {ticks(y0, y1).map((t) => (
            <g key={`y${t}`}>
              <path d={`M${sx(0) - 3},${sy(t)}H${sx(0) + 3}`} />
              {k >= 18 && <text x={sx(0) - 6} y={sy(t) + 3} textAnchor="end" stroke="none">{t}</text>}
            </g>
          ))}
        </g>
      )}
      {plot.map((e, i) => {
        const { fn, color = i || undefined } = typeof e === "string" ? { fn: e } : e;
        return <path key={i} d={curve(fn)} fill="none" stroke={col(color)} strokeWidth={2} />;
      })}
      {shapes.map((s, i) => {
        const c = col(s.color);
        const lbl = (p: P, text?: string) =>
          text && <text x={sx(p[0]) + 6} y={sy(p[1]) - 6} fill="var(--ink)">{text}</text>;
        if ("text" in s) return <text key={i} x={sx(s.at[0])} y={sy(s.at[1])} textAnchor="middle" dominantBaseline="middle" fill={s.color ? c : "var(--ink)"}>{s.text}</text>;
        if ("poly" in s)
          return <polygon key={i} points={s.poly.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" ")} stroke={c} strokeWidth={2} fill={s.fill ? c : "none"} fillOpacity={0.2} strokeLinejoin="round" />;
        if ("seg" in s)
          return (
            <g key={i}>
              <path d={`M${sx(s.seg[0][0])},${sy(s.seg[0][1])}L${sx(s.seg[1][0])},${sy(s.seg[1][1])}`} stroke={c} strokeWidth={2} strokeDasharray={s.dashed ? "5 4" : undefined} markerEnd={s.arrow ? "url(#fig-arrow)" : undefined} />
              {lbl(s.seg[1], s.label)}
            </g>
          );
        if ("circle" in s)
          return <circle key={i} cx={sx(s.circle[0])} cy={sy(s.circle[1])} r={s.circle[2] * k} stroke={c} strokeWidth={2} fill="none" />;
        return (
          <g key={i}>
            <circle cx={sx(s.pt[0])} cy={sy(s.pt[1])} r={4} fill={c} />
            {lbl(s.pt, s.label)}
          </g>
        );
      })}
    </svg>
  );
}
