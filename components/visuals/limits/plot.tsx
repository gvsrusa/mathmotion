"use client";
// Shared SVG plotting helpers for the limits visuals (not a visual itself: no @visual marker).
import type { Pt } from "@/lib/math/limits";

export type Box = { x: [number, number]; y: [number, number] };
export type Scale = { sx: (x: number) => number; sy: (y: number) => number; ix: (px: number) => number; W: number; H: number; box: Box };

export function scale(box: Box, W: number, H: number): Scale {
  const [x0, x1] = box.x;
  const [y0, y1] = box.y;
  return {
    sx: (x) => ((x - x0) / (x1 - x0)) * W,
    sy: (y) => H - ((y - y0) / (y1 - y0)) * H,
    ix: (px) => x0 + (px / W) * (x1 - x0),
    W,
    H,
    box,
  };
}

export const pathOf = (segs: Pt[][], s: Scale) =>
  segs.map((seg) => "M" + seg.map(([x, y]) => `${s.sx(x).toFixed(2)},${s.sy(y).toFixed(2)}`).join("L")).join("");

/** "Nice" grid step for a span (1, 2 or 5 × 10ᵏ, about 6 lines). */
export function niceStep(span: number) {
  const raw = span / 6;
  const p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

const tick = (v: number, step: number) => {
  const d = Math.max(0, -Math.floor(Math.log10(step)));
  return (Math.abs(v) < step / 1e6 ? "0" : v.toFixed(d)).replace("-", "−");
};

/** Grid, axes and edge labels for a Scale. */
export function Grid({ s, labels = true, fontSize = 15 }: { s: Scale; labels?: boolean; fontSize?: number }) {
  const { box, W, H } = s;
  const xs: number[] = [];
  const ys: number[] = [];
  const stx = niceStep(box.x[1] - box.x[0]);
  const sty = niceStep(box.y[1] - box.y[0]);
  for (let i = Math.ceil(box.x[0] / stx); i * stx <= box.x[1]; i++) xs.push(i * stx);
  for (let i = Math.ceil(box.y[0] / sty); i * sty <= box.y[1]; i++) ys.push(i * sty);
  return (
    <g aria-hidden>
      {xs.map((v) => (
        <line key={`x${v}`} x1={s.sx(v)} x2={s.sx(v)} y1={0} y2={H} stroke="var(--line)" strokeOpacity={0.5} />
      ))}
      {ys.map((v) => (
        <line key={`y${v}`} y1={s.sy(v)} y2={s.sy(v)} x1={0} x2={W} stroke="var(--line)" strokeOpacity={0.5} />
      ))}
      {box.y[0] < 0 && box.y[1] > 0 && <line x1={0} x2={W} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--muted)" />}
      {box.x[0] < 0 && box.x[1] > 0 && <line y1={0} y2={H} x1={s.sx(0)} x2={s.sx(0)} stroke="var(--muted)" />}
      {labels &&
        xs.slice(1, -1).map((v) => (
          <text key={`tx${v}`} x={s.sx(v)} y={H - 4} fontSize={fontSize} textAnchor="middle" fill="var(--muted)" className="font-mono">
            {tick(v, stx)}
          </text>
        ))}
      {labels &&
        ys.slice(1, -1).map((v) => (
          <text key={`ty${v}`} x={4} y={s.sy(v) - 3} fontSize={fontSize} fill="var(--muted)" className="font-mono">
            {tick(v, sty)}
          </text>
        ))}
    </g>
  );
}
