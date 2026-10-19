"use client";
// @visual view
// @height 760
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Curve, Legend, Plot, Pt, Rule, usePlot, type R2 } from "./kit";
import { bisection, newton } from "@/lib/math/dynamics";
import { useExprFns2 } from "@/lib/math/useExpr2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const MAXIT = 12;

export type NewtonZigZagProps = {
  /** f(x) whose root we hunt (mathjs). Default "x^2 - 2". */
  expr?: string;
  /** Newton start x₀ (slider across the view; also tap the plot). Default 1. */
  x0?: number;
  /** Bisection bracket [a, b] with a sign change. Default [0, 2]. Omit compare to hide. */
  bracket?: [number, number];
  /** Show the bisection comparison (brackets on the plot and the error chart). Default true. */
  compare?: boolean;
  /** Steps shown initially. Default 0. */
  steps?: number;
  /** Visible window. Default x ∈ [−0.5, 3], y fitted. */
  view?: { x: R2; y?: R2 };
  title?: string;
  /** on: "x0" | "steps" | "x" (current Newton estimate) | "error" (|x_k − root|) | "fx" (|f(x_k)|) | "digits" (correct decimal digits). */
  task?: TaskSpec & { on?: "x0" | "steps" | "x" | "error" | "fx" | "digits" };
};

/**
 * Newton's method as a zig-zag: from x_k go up to the curve, slide down the tangent to where it
 * crosses the axis — that is x_{k+1} = x_k − f(x_k)/f′(x_k). Press Next step to add zig-zags; drag
 * or slide x₀ (a start near a flat spot flings the next guess far away). With `compare`, bisection
 * halves a bracket each step (green bars) and an error chart (log scale) shows Newton's correct
 * digits roughly doubling while bisection gains about 0.3 digits per step.
 * Links: "f" (1 blue, the curve), "tangent" (5 accent), "x" (3 yellow, the current guess),
 * "bisect" (2 green, brackets and its error line).
 */
export function NewtonZigZag({ expr = "x^2 - 2", x0: xx0 = 1, bracket = [0, 2], compare = true, steps = 0, view, title = "Newton's method zig-zags to a root", task }: NewtonZigZagProps) {
  const announce = useAnnounce();
  const [x0, setX0] = useState(xx0);
  const [k, setK] = useState(steps);
  const fns = useExprFns2([expr], ["x", "y"]);
  const bad = fns !== undefined && !fns[0];
  const f = useMemo(() => (fns && fns[0] ? (x: number) => fns[0]!(x, 0) : null), [fns]);
  const xa = view?.x[0] ?? -0.5;
  const xb = view?.x[1] ?? 3;
  const xr: R2 = useMemo(() => [xa, xb], [xa, xb]);
  const [ba, bb] = bracket;

  const nt = useMemo(() => (f ? newton(f, x0, MAXIT + 40, undefined, 0) : []), [f, x0]);
  const bs = useMemo(() => (f && compare ? bisection(f, ba, bb, 60) : []), [f, compare, ba, bb]);
  const curve = useMemo(() => (f ? Array.from({ length: 241 }, (_, i): R2 => [xr[0] + ((xr[1] - xr[0]) * i) / 240, f(xr[0] + ((xr[1] - xr[0]) * i) / 240)]) : []), [f, xr]);
  const yr: R2 = useMemo(() => {
    if (view?.y) return view.y;
    const ys = curve.map((p) => p[1]).filter(Number.isFinite);
    const lo = Math.min(-0.5, ...ys);
    const hi = Math.max(0.5, ...ys);
    const m = (hi - lo) * 0.08;
    return [lo - m, hi + m];
  }, [view, curve]);

  const xs = [x0, ...nt.map((s) => s.next)];
  const root = nt.length && Math.abs(f!(xs.at(-1)!)) < 1e-9 ? xs.at(-1)! : bs.length ? bs.at(-1)!.m : NaN;
  const bRoot = bs.length ? bs.at(-1)!.m : NaN;
  const kk = Math.min(k, MAXIT, nt.length);
  const xk = xs[kk];
  const err = Math.abs(xk - root);
  const fxk = f ? Math.abs(f(xk)) : NaN;
  const digits = err === 0 ? 16 : Math.max(0, Math.floor(-Math.log10(err)));
  const value = { x0, steps: kk, x: xk, error: err, fx: fxk, digits }[task?.on ?? "error"];
  const done = useTask(task, value);
  const lx = useLink("x");

  const errN: R2[] = xs.slice(0, MAXIT + 1).map((x, i): R2 => [i, Math.log10(Math.max(1e-16, Math.abs(x - root)))]);
  const errB: R2[] = bs.slice(0, MAXIT + 1).map((s, i): R2 => [i, Math.log10(Math.max(1e-16, Math.abs(s.m - bRoot)))]);
  const step = (n: number) => {
    const m = Math.max(0, Math.min(MAXIT, nt.length, n));
    setK(m);
    const xm = xs[m];
    if (Number.isFinite(xm)) announce(`Step ${m}: x = ${fmt(xm, 8)}, error ${Math.abs(xm - root).toExponential(1)}`);
  };

  return (
    <Frame
      title={title}
      desc={`f(x) = ${expr}. Newton from x0 = ${fmt(x0)}: after ${kk} steps x = ${fmt(xk, 8)}, error ${Number.isFinite(err) ? err.toExponential(1) : "unknown"}.${compare && bs.length ? ` Bisection on [${fmt(bracket[0])}, ${fmt(bracket[1])}] after ${kk} steps: ${fmt(bs[Math.min(kk, bs.length - 1)].m, 8)}.` : ""}`}
      controls={
        <>
          <Button onClick={() => step(kk + 1)}>Next step →</Button>
          <Button onClick={() => step(kk - 1)}>← Back</Button>
          <Button onClick={() => step(0)}>↺ Reset</Button>
          <Slider
            label="start x₀"
            color="var(--link-3)"
            value={x0}
            min={xr[0]}
            max={xr[1]}
            step={0.05}
            format={(v) => fmt(v)}
            onChange={(v) => {
              setX0(v);
            }}
          />
          <div className="w-full space-y-0.5 font-mono text-sm tabular-nums" aria-live="polite">
            <p>
              step {kk}: <span style={{ color: "var(--link-3)" }}>x = {Number.isFinite(xk) ? xk.toFixed(10) : "—"}</span> <span className="text-muted">{Number.isFinite(err) ? `(error ${err.toExponential(1)} · ${digits} correct decimal${digits === 1 ? "" : "s"})` : "(no root found — not settling down)"}</span>
            </p>
            {compare && bs.length > 0 && (
              <p>
                <span style={{ color: "var(--link-2)" }}>bisection: {bs[Math.min(kk, bs.length - 1)].m.toFixed(10)}</span>{" "}
                <span className="text-muted">(error {Math.abs(bs[Math.min(kk, bs.length - 1)].m - bRoot).toExponential(1)})</span>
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
        <Plot
          x={xr}
          y={yr}
          H={300}
          label={`Graph of f(x) = ${expr} with ${kk} Newton steps`}
          xLabel="x"
          yLabel="f(x)"
          onPointer={([px]) => setX0(Math.round(Math.max(xr[0], Math.min(xr[1], px)) * 20) / 20)}
        >
          {compare && <Brackets bs={bs.slice(0, kk + 1)} yr={yr} />}
          <Curve pts={curve} color="var(--link-1)" width={2.5} link="f" />
          {f && <ZigZag xs={xs.slice(0, kk + 1)} f={f} />}
          <Rule x={xk} color="var(--link-3)" width={lx.on ? 4 : 1.5} link="x" />
          <Pt at={[xk, 0]} r={6} color="var(--link-3)" link="x" />
        </Plot>
      )}
      {compare && (
        <div className="mt-3">
          <Plot x={[0, MAXIT]} y={[-16, 3]} H={190} label="Error against step number, log scale" xLabel="step" yLabel="error" yFmt={(v) => `1e${Math.round(v)}`}>
            <Curve pts={errB} color="var(--link-2)" width={2.5} link="bisect" />
            {errB.map((p, i) => (
              <Pt key={`b${i}`} at={p} r={3} color="var(--link-2)" />
            ))}
            <Curve pts={errN} color="var(--accent)" width={2.5} link="tangent" />
            {errN.map((p, i) => (
              <Pt key={`n${i}`} at={p} r={i === kk ? 5.5 : 3} color="var(--accent)" />
            ))}
          </Plot>
          <div className="mt-1">
            <Legend items={[["var(--accent)", "Newton error"], ["var(--link-2)", "bisection error"]]} />
          </div>
        </div>
      )}
    </Frame>
  );
}

function ZigZag({ xs, f }: { xs: number[]; f: (x: number) => number }) {
  const lt = useLink("tangent");
  const out: React.ReactNode[] = [];
  for (let i = 0; i < xs.length - 1; i++) {
    const a = xs[i];
    const fa = f(a);
    out.push(
      <g key={i}>
        <Curve pts={[[a, 0], [a, fa]]} color="var(--muted)" width={1.5} dash="4 3" />
        <Curve pts={[[a, fa], [xs[i + 1], 0]]} color="var(--accent)" width={lt.on ? 5 : 2.5} link="tangent" />
        <Pt at={[a, fa]} r={4} color="var(--accent)" />
      </g>,
    );
  }
  return <g>{out}</g>;
}

function Brackets({ bs, yr }: { bs: { a: number; b: number }[]; yr: R2 }) {
  const { X, Y } = usePlot();
  const l = useLink("bisect");
  const base = Y(yr[0]) - 6;
  return (
    <g {...(l.props as React.SVGProps<SVGGElement>)}>
      {bs.map((s, i) => (
        <line key={i} x1={X(s.a)} x2={X(s.b)} y1={base - i * 6} y2={base - i * 6} stroke="var(--link-2)" strokeWidth={l.on ? 5 : 3.5} strokeOpacity={0.4 + (0.6 * (i + 1)) / bs.length} strokeLinecap="round" />
      ))}
    </g>
  );
}

export const demo: NewtonZigZagProps = { steps: 3 };
