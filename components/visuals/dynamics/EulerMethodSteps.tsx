"use client";
// @visual view
// @height 620
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Curve, Legend, Plot, Pt, Txt, usePlot, type R2 } from "./kit";
import { solve1, type ODE1 } from "@/lib/math/dynamics";
import { useExprFns2 } from "@/lib/math/useExpr2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type EulerMethodStepsProps = {
  /** Right-hand side f(x, y) of dy/dx = f(x, y), mathjs syntax. Default "y". */
  expr?: string;
  /** Exact solution y(x) through (x0, y0), if known (mathjs, in x). Default "exp(x)". Use "" to hide. */
  exact?: string;
  /** Start point. Default (0, 1). */
  x0?: number;
  y0?: number;
  /** End of the run (the error is measured here). Default 2. */
  x1?: number;
  /** Starting step size h (slider 0.05–1). Default 0.5. */
  h?: number;
  /** Show RK4 alongside Euler (toggle button too). Default true. */
  rk4?: boolean;
  /** Draw the slope field behind. Default true. */
  field?: boolean;
  /** Visible window. Default x ∈ [x0 − 0.2, x1 + 0.2], y fitted to the exact curve. */
  view?: { x: R2; y: R2 };
  title?: string;
  /** on: "h" (step size) | "error" (|Euler − exact| at x1) | "rk4error" | "y" (Euler value at x1) | "steps" (number of steps). */
  task?: TaskSpec & { on?: "h" | "error" | "rk4error" | "y" | "steps" };
};

/**
 * Euler's method as a staircase of tangent segments: from each point, walk h along the slope
 * f(x, y) and repeat. Compares Euler (accent), classical RK4 (blue dots) and the exact solution
 * (green) with an error readout at x1; halving h halves Euler's error but shrinks RK4's ≈16×.
 * ▶ walks the steps one at a time. Links: "euler" (5 accent), "rk4" (1 blue), "exact" (2 green),
 * "h" (3 yellow, the first step's run), "slope" (4 pink, the first tangent's rise).
 */
export function EulerMethodSteps({ expr = "y", exact = "exp(x)", x0 = 0, y0 = 1, x1 = 2, h: h0 = 0.5, rk4: rk40 = true, field = true, view, title = "Euler's method: follow the arrows", task }: EulerMethodStepsProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [h, setH] = useState(h0);
  const [showRK, setShowRK] = useState(rk40);
  const [shown, setShown] = useState(Infinity);
  const [playing, setPlaying] = useState(false);
  const fns = useExprFns2(exact ? [expr, exact] : [expr], ["x", "y"]);
  const bad = fns !== undefined && fns.some((g) => !g);
  const f: ODE1 | null = useMemo(() => (fns && !bad ? (x, y) => fns[0]!(x, y) : null), [fns, bad]);
  const ex = useMemo(() => (fns && !bad && exact ? (x: number) => fns[1]!(x, 0) : null), [fns, bad, exact]);

  const euler = useMemo(() => (f ? solve1(f, x0, y0, x1, h, "euler") : []), [f, x0, y0, x1, h]);
  const rk = useMemo(() => (f ? solve1(f, x0, y0, x1, h, "rk4") : []), [f, x0, y0, x1, h]);
  const exactPts = useMemo(() => {
    if (!ex) return [];
    const [a, b] = view ? view.x : [x0 - 0.2, x1 + 0.2];
    return Array.from({ length: 161 }, (_, i): R2 => {
      const x = a + ((b - a) * i) / 160;
      return [x, ex(x)];
    });
  }, [ex, view, x0, x1]);
  const win = useMemo(() => {
    if (view) return view;
    const ys = [...exactPts.map((p) => p[1]), ...euler.map((p) => p[1])].filter(Number.isFinite);
    const lo = Math.min(0, ...ys);
    const hi = Math.max(1, ...ys);
    const m = (hi - lo) * 0.08;
    return { x: [x0 - 0.2, x1 + 0.2] as R2, y: [lo - m, hi + m] as R2 };
  }, [view, exactPts, euler, x0, x1]);

  const n = euler.length - 1;
  const k = Math.min(n, shown);
  const acc = useRef(0);
  useRaf(playing, (dt) => {
    acc.current += dt;
    if (acc.current < 0.55) return;
    acc.current = 0;
    const nx = Math.min(n, (Number.isFinite(shown) ? shown : 0) + 1);
    setShown(nx);
    if (nx >= n) setPlaying(false);
  });

  const yE = euler.at(-1)?.[1] ?? NaN;
  const yR = rk.at(-1)?.[1] ?? NaN;
  const yX = ex ? ex(x1) : NaN;
  const eE = Math.abs(yE - yX);
  const eR = Math.abs(yR - yX);
  const value = { h, error: eE, rk4error: eR, y: yE, steps: n }[task?.on ?? "error"];
  const done = useTask(task, value);
  const lE = useLink("euler");

  return (
    <Frame
      title={title}
      desc={`dy/dx = ${expr} from (${fmt(x0)}, ${fmt(y0)}) with step h = ${fmt(h)}: ${n} Euler steps reach y ≈ ${fmt(yE, 3)} at x = ${fmt(x1)}${ex ? `; exact ${fmt(yX, 3)}, Euler error ${fmt(eE, 3)}, RK4 error ${fmt(eR, 5)}` : ""}.`}
      controls={
        <>
          <Slider
            label="step h"
            value={h}
            min={0.05}
            max={1}
            step={0.05}
            color="var(--link-3)"
            format={(v) => fmt(v)}
            onChange={(v) => {
              setH(v);
              setShown(Infinity);
              const st = Math.max(1, Math.round((x1 - x0) / v));
              announce(`h = ${fmt(v)}, ${st} steps`);
            }}
          />
          {reduced ? (
            <Button onClick={() => setShown(k >= n ? 0 : k + 1)}>Next step</Button>
          ) : (
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (!playing) setShown(0);
                setPlaying(!playing);
              }}
            />
          )}
          <Button onClick={() => setShowRK(!showRK)} pressed={showRK}>
            RK4
          </Button>
          <div className="w-full space-y-0.5 font-mono text-sm tabular-nums" aria-live="polite">
            <p>
              {n} steps · at x = {fmt(x1)}: <span style={{ color: "var(--accent)" }}>Euler {fmt(yE, 4)}</span>
              {ex && <span className="text-muted"> (error {fmt(eE, 4)})</span>}
            </p>
            {showRK && (
              <p>
                <span style={{ color: "var(--link-1)" }}>RK4 {fmt(yR, 6)}</span>
                {ex && <span className="text-muted"> (error {eR < 5e-7 ? eR.toExponential(1) : fmt(eR, 6)})</span>}
                {ex && <span style={{ color: "var(--link-2)" }}> · exact {fmt(yX, 6)}</span>}
              </p>
            )}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {bad ? (
        <p className="text-bad">Could not read “{expr}”.</p>
      ) : (
        <Plot x={win.x} y={win.y} H={320} label={`Euler staircase for dy/dx = ${expr}`} xLabel="x" yLabel="y">
          {field && f && <SlopeMarks f={f} x={win.x} y={win.y} />}
          {ex && <Curve pts={exactPts} color="var(--link-2)" width={2.5} link="exact" />}
          {f && <Steps pts={euler.slice(0, k + 1)} f={f} h={h} />}
          {euler.slice(0, k + 1).map((p, i) => (
            <Pt key={i} at={p} color="var(--accent)" r={lE.on ? 5 : 3.5} link="euler" />
          ))}
          {showRK && rk.slice(0, k + 1).map((p, i) => <Pt key={`r${i}`} at={p} color="var(--link-1)" r={3} hollow link="rk4" />)}
          {k >= n && Number.isFinite(yE) && (
            <Txt at={[x1, yE]} dx={-10} dy={-10} anchor="end" color="var(--accent)">
              Euler
            </Txt>
          )}
        </Plot>
      )}
      <div className="mt-2">
        <Legend items={[["var(--accent)", "Euler"], ...(showRK ? ([["var(--link-1)", "RK4"]] as [string, string][]) : []), ...(ex ? ([["var(--link-2)", "exact"]] as [string, string][]) : [])]} />
      </div>
    </Frame>
  );
}

function SlopeMarks({ f, x, y }: { f: ODE1; x: R2; y: R2 }) {
  const { X, Y } = usePlot();
  const marks: React.ReactNode[] = [];
  const nx = 18;
  const ny = 11;
  const sx = X(1) - X(0);
  const sy = Y(0) - Y(1);
  for (let i = 0; i < nx; i++)
    for (let j = 0; j < ny; j++) {
      const a = x[0] + ((i + 0.5) / nx) * (x[1] - x[0]);
      const b = y[0] + ((j + 0.5) / ny) * (y[1] - y[0]);
      const m = f(a, b);
      if (!Number.isFinite(m)) continue;
      const dx = sx;
      const dy = m * sy;
      const L = Math.hypot(dx, dy) || 1;
      const s = 8 / L;
      marks.push(<line key={`${i}-${j}`} x1={X(a) - dx * s} y1={Y(b) + dy * s} x2={X(a) + dx * s} y2={Y(b) - dy * s} stroke="var(--muted)" strokeOpacity={0.55} strokeWidth={1.3} strokeLinecap="round" />);
    }
  return <g aria-hidden>{marks}</g>;
}

/** Euler segments, plus the run h and rise h·f on the first step. */
function Steps({ pts, f, h }: { pts: R2[]; f: ODE1; h: number }) {
  const { X, Y } = usePlot();
  const lh = useLink("h");
  const ls = useLink("slope");
  const lE = useLink("euler");
  if (pts.length < 2) return null;
  const [a, b] = pts[0];
  const rise = h * f(a, b);
  return (
    <g>
      <Curve pts={pts} color="var(--accent)" width={lE.on ? 5 : 3} link="euler" />
      <line x1={X(a)} y1={Y(b)} x2={X(a + h)} y2={Y(b)} stroke="var(--link-3)" strokeWidth={lh.on ? 5 : 2} strokeDasharray="4 3" {...(lh.props as React.SVGProps<SVGLineElement>)} />
      <line x1={X(a + h)} y1={Y(b)} x2={X(a + h)} y2={Y(b + rise)} stroke="var(--link-4)" strokeWidth={ls.on ? 5 : 2} strokeDasharray="4 3" {...(ls.props as React.SVGProps<SVGLineElement>)} />
    </g>
  );
}

export const demo: EulerMethodStepsProps = {};
