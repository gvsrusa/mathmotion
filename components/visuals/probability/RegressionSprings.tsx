"use client";
// @visual ssr
// @height 600
import { useId, useRef, useState } from "react";
import { Button, Frame, fmt, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { leastSquares, makeRng } from "@/lib/math/probability";

type P = [number, number];
export type RegressionSpringsProps = {
  /** data points in [0,10]×[0,10] */
  points?: P[];
  /** draw each residual's square (area = residual²) */
  squares?: boolean;
  /** show the preset and ± point buttons (default true; hide them when a task must be solved by dragging) */
  presets?: boolean;
  seed?: number;
  title?: string;
  /** on: "r", "r2", "slope", "sse" (sum of squared residuals) */
  task?: TaskSpec & { on?: "r" | "r2" | "slope" | "sse" };
};

const PRESETS: Record<string, P[]> = {
  trend: [[1, 2.2], [2, 2.6], [3, 4.1], [4, 3.9], [5, 5.6], [6, 5.4], [7, 7.2], [8, 6.9], [9, 8.4]],
  outlier: [[1, 2.2], [2, 2.6], [3, 4.1], [4, 3.9], [5, 5.6], [6, 5.4], [7, 7.2], [8, 6.9], [9, 1]],
  cloud: [[1, 5], [2, 7.5], [3, 3], [4, 6], [5, 4.5], [6, 7], [7, 3.5], [8, 5.5], [9, 4.8]],
};

const L = 34;
const R = 404;
const T = 10;
const B = 290;
const sx = (x: number) => L + (x / 10) * (R - L);
const sy = (y: number) => B - (y / 10) * (B - T);
const clamp = (v: number) => Math.max(0, Math.min(10, Math.round(v * 10) / 10));

function spring(x: number, y0: number, y1: number) {
  const n = 7;
  const len = y1 - y0;
  if (Math.abs(len) < 6) return `M${x},${y0} L${x},${y1}`;
  let d = `M${x},${y0} L${x},${y0 + len * 0.12}`;
  for (let i = 0; i < n; i++) {
    const y = y0 + len * (0.12 + (0.76 * (i + 0.5)) / n);
    d += ` L${x + (i % 2 ? -5 : 5)},${y}`;
  }
  return `${d} L${x},${y0 + len * 0.88} L${x},${y1}`;
}

/** Least squares as springs. Every point is tied to the line by a vertical spring as long as its residual; spring
 *  energy grows like stretch², so the line settles where the sum of squared residuals is smallest — the regression
 *  line. Drag points (or Tab to one and use arrow keys; Shift = bigger steps) and watch the line get pulled to its new
 *  balance. Readout: ŷ = a + bx, r, R², SSE. Links: "line" (5), "resid" (3, springs), "points" (1), "sq" (4, squares). */
export function RegressionSprings({ points = PRESETS.trend, squares: sq0 = false, presets = true, seed = 4, title = "Springs pull the best-fit line", task }: RegressionSpringsProps) {
  const [pts, setPts] = useState<P[]>(points);
  const [squares, setSquares] = useState(sq0);
  const [drag, setDrag] = useState(-1);
  const svgRef = useRef<SVGSVGElement>(null);
  const clipId = `reg-clip-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const rng = useRef(makeRng(seed));
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lLine = useLink("line");
  const lRes = useLink("resid");
  const lPts = useLink("points");
  const lSq = useLink("sq");
  const fit = leastSquares(pts);
  // The line is a rigid stick (height c at x = 5, slope m) pulled by real springs: spring i pulls with force
  // k·e_i, where e_i = y_i − ŷ(x_i) is its stretch. Total force Σe_i moves c; total torque Σe_i(x_i − 5) turns m
  // (the stick's moment of inertia is matched to the points' spread). Friction damps it, so it comes to rest where
  // both vanish — exactly the least-squares normal equations. The fit is only used to detect "at rest".
  const target = { m: fit.slope, c: fit.intercept + 5 * fit.slope };
  const [ln, setLn] = useState({ m: target.m, c: target.c, vm: 0, vc: 0 });
  const off = Math.abs(ln.m - target.m) + Math.abs(ln.c - target.c) + Math.abs(ln.vm) + Math.abs(ln.vc);
  useRaf(off > 1e-4, (dt) => {
    setLn((s) => {
      const k = 81 / pts.length; // spring stiffness per point (≈ 9 rad/s for the whole stick)
      const fr = 5.4; // friction
      const spread = pts.reduce((a, [x]) => a + (x - 5) ** 2, 0) / pts.length;
      const inertia = Math.max(0.25, spread);
      let { m, c, vm, vc } = s;
      if (pts.every(([x]) => x === pts[0][0])) {
        // all points in one column: no torque can fix the slope, so it is simply level (as in the fit)
        m = target.m;
        vm = 0;
      }
      for (let j = 0; j < 8; j++) {
        const h = Math.min(dt, 0.05) / 8;
        let force = 0,
          torque = 0;
        for (const [x, y] of pts) {
          const e = y - (c + m * (x - 5));
          force += k * e;
          torque += k * e * (x - 5);
        }
        vc += (force - fr * vc) * h;
        vm += (torque / inertia - fr * vm) * h;
        m += vm * h;
        c += vc * h;
      }
      if (Math.abs(m - target.m) + Math.abs(c - target.c) + Math.abs(vm) + Math.abs(vc) < 1e-4) return { m: target.m, c: target.c, vm: 0, vc: 0 };
      return { m, c, vm, vc };
    });
  });
  const shown = reduced ? target : ln;
  const yHat = (x: number) => shown.c + shown.m * (x - 5);
  const value = task?.on === "r2" ? fit.r2 : task?.on === "slope" ? fit.slope : task?.on === "sse" ? fit.sse : fit.r;
  const done = useTask(task, value);

  const update = (next: P[]) => {
    setPts(next);
    const f = leastSquares(next);
    announce(`Best line: y = ${fmt(f.intercept, 2)} + ${fmt(f.slope, 2)} x. r = ${fmt(f.r, 2)}, R squared ${fmt(f.r2, 2)}.`);
  };
  const movePoint = (i: number, p: P) => update(pts.map((q, j) => (j === i ? p : q)));
  const fromPointer = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 420;
    const y = ((e.clientY - r.top) / r.height) * 330;
    return [clamp(((x - L) / (R - L)) * 10), clamp(((B - y) / (B - T)) * 10)] as P;
  };
  const nudge = () => setLn((s) => ({ ...s, vm: s.vm + (rng.current.next() < 0.5 ? -1 : 1) * 4, vc: s.vc + (rng.current.next() - 0.5) * 30 }));

  return (
    <Frame
      title={title}
      desc={`${pts.length} points. Least-squares line y = ${fmt(fit.intercept, 2)} + ${fmt(fit.slope, 2)}x, correlation r = ${fmt(fit.r, 3)}, R² = ${fmt(fit.r2, 3)}, sum of squared residuals ${fmt(fit.sse, 2)}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            {presets && Object.keys(PRESETS).map((k) => (
              <Button key={k} onClick={() => update(PRESETS[k])}>{k}</Button>
            ))}
            {presets && (
              <>
                <Button onClick={() => pts.length < 14 && update([...pts, [clamp(rng.current.next() * 10), clamp(rng.current.next() * 10)]])}>+ point</Button>
                <Button onClick={() => pts.length > 2 && update(pts.slice(0, -1))}>− point</Button>
              </>
            )}
            <Button onClick={nudge}>Nudge the line</Button>
            <Button pressed={squares} onClick={() => setSquares(!squares)}>Show squares</Button>
          </div>
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-5)" }}>ŷ = {fmt(fit.intercept, 2)} + {fmt(fit.slope, 2)}x</span> ·{" "}
            <span style={{ color: "var(--link-1)" }}>r = {fmt(fit.r, 3)}</span> · R² = {fmt(fit.r2, 3)} ·{" "}
            <span style={{ color: "var(--link-3)" }}>SSE = {fmt(fit.sse, 2)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svgRef}
        viewBox="0 0 420 330"
        className="w-full max-w-xl touch-none select-none"
        onPointerMove={(e) => drag >= 0 && e.buttons && movePoint(drag, fromPointer(e))}
        onPointerUp={() => setDrag(-1)}
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={L} y={T} width={R - L} height={B - T} />
          </clipPath>
        </defs>
        {/* grid */}
        {[0, 2, 4, 6, 8, 10].map((t) => (
          <g key={t}>
            <line x1={sx(t)} x2={sx(t)} y1={T} y2={B} stroke="var(--line)" strokeWidth={0.6} />
            <line x1={L} x2={R} y1={sy(t)} y2={sy(t)} stroke="var(--line)" strokeWidth={0.6} />
            <text x={sx(t)} y={B + 16} fontSize={14} fill="var(--muted)" textAnchor="middle" className="font-mono">{t}</text>
            <text x={L - 6} y={sy(t) + 4} fontSize={14} fill="var(--muted)" textAnchor="end" className="font-mono">{t}</text>
          </g>
        ))}
        <g clipPath={`url(#${clipId})`}>
          {squares && (
            <g {...lSq.props}>
              {pts.map(([x, y], i) => {
                const e = y - yHat(x);
                const side = Math.abs(sy(y) - sy(yHat(x)));
                return <rect key={i} x={sx(x)} y={Math.min(sy(y), sy(yHat(x)))} width={side} height={side} fill="var(--link-4)" fillOpacity={lSq.on ? 0.4 : 0.18} stroke="var(--link-4)" strokeWidth={0.8} data-e={e} />;
              })}
            </g>
          )}
          <g {...lRes.props}>
            {pts.map(([x, y], i) => (
              <path key={i} d={spring(sx(x), sy(y), sy(yHat(x)))} fill="none" stroke="var(--link-3)" strokeWidth={lRes.on ? 3 : 1.6} strokeLinejoin="round" />
            ))}
          </g>
          <g {...lLine.props}>
            <line x1={sx(0)} y1={sy(yHat(0))} x2={sx(10)} y2={sy(yHat(10))} stroke="var(--link-5)" strokeWidth={lLine.on ? 5 : 3} />
          </g>
        </g>
        <g {...lPts.props}>
          {pts.map(([x, y], i) => (
            <circle
              key={i}
              cx={sx(x)}
              cy={sy(y)}
              r={drag === i ? 9 : 7}
              fill="var(--link-1)"
              stroke="var(--surface)"
              strokeWidth={2}
              role="slider"
              tabIndex={0}
              aria-label={`Point ${i + 1}`}
              aria-valuemin={0}
              aria-valuemax={10}
              aria-valuenow={y}
              aria-valuetext={`x ${fmt(x, 1)}, y ${fmt(y, 1)}`}
              className="cursor-grab outline-none focus-visible:stroke-[var(--ink)]"
              onPointerDown={(e) => {
                svgRef.current?.setPointerCapture?.(e.pointerId);
                setDrag(i);
              }}
              onKeyDown={(e) => {
                const s = e.shiftKey ? 1 : 0.2;
                if (e.key === "ArrowUp") movePoint(i, [x, clamp(y + s)]);
                else if (e.key === "ArrowDown") movePoint(i, [x, clamp(y - s)]);
                else if (e.key === "ArrowRight") movePoint(i, [clamp(x + s), y]);
                else if (e.key === "ArrowLeft") movePoint(i, [clamp(x - s), y]);
                else return;
                e.preventDefault();
              }}
            />
          ))}
        </g>
      </svg>
    </Frame>
  );
}

export const demo: RegressionSpringsProps = { squares: true };
