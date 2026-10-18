"use client";
// Shared pieces for the probability visuals (not a visual itself).
import { Button } from "../shared";

/** "+1 / +100 / +1000 / +10k / reset" row with a live trial counter. */
export function SimButtons({
  count,
  running,
  onRun,
  onReset,
  onStop,
  steps = [1, 100, 1000, 10000],
  noun = "trials",
  slow,
}: {
  count: number;
  running: boolean;
  onRun: (n: number, rate?: number) => void;
  onReset: () => void;
  onStop?: () => void;
  steps?: number[];
  noun?: string;
  /** trials/second for the smallest batches so they can be watched (default: 1 → instant) */
  slow?: number;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      {steps.map((n) => (
        <Button key={n} onClick={() => onRun(n, slow && n <= 100 ? slow : undefined)}>
          +{n >= 1000 ? `${n / 1000}k` : n}
        </Button>
      ))}
      {running && onStop ? <Button onClick={onStop}>■ stop</Button> : <Button onClick={onReset}>↺ reset</Button>}
      <span className="font-mono text-sm tabular-nums text-muted" aria-live="off">
        {count.toLocaleString("en-US")} {noun}
      </span>
    </div>
  );
}

/** Vertical bars for `counts` drawn between x0..x1 above baseline y; `scale` = pixels per unit count. */
export function Bars({
  counts,
  x0,
  x1,
  y,
  scale,
  fill,
  opacity = 0.75,
  gap = 1,
  fillFor,
}: {
  counts: number[];
  x0: number;
  x1: number;
  y: number;
  scale: number;
  fill: string;
  opacity?: number;
  gap?: number;
  fillFor?: (i: number) => string;
}) {
  const w = (x1 - x0) / counts.length;
  return (
    <g>
      {counts.map((c, i) => {
        const h = c * scale;
        return h > 0 ? (
          <rect key={i} x={x0 + i * w + gap / 2} y={y - h} width={Math.max(0.5, w - gap)} height={h} fill={fillFor ? fillFor(i) : fill} fillOpacity={opacity} />
        ) : null;
      })}
    </g>
  );
}

/** SVG path through sampled points of f on [a, b] mapped by sx, sy. */
export function curvePath(f: (x: number) => number, a: number, b: number, sx: (x: number) => number, sy: (y: number) => number, n = 160) {
  let d = "";
  for (let i = 0; i <= n; i++) {
    const x = a + ((b - a) * i) / n;
    d += `${i ? "L" : "M"}${sx(x).toFixed(2)},${sy(f(x)).toFixed(2)}`;
  }
  return d;
}

export const pct = (v: number, d = 1) => (Number.isFinite(v) ? `${(100 * v).toFixed(d)}%` : "—");
