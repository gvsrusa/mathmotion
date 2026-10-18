"use client";
// @visual view
// @height 600
import { useMemo, useState } from "react";
import { Line, Plot, Point, Polygon } from "mafs";
import { Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { type View } from "../Plane";
import { CalcPlane as Plane } from "./CalcPlane";
import { useExprFn } from "@/lib/math/useExpr";
import { cumulativeIntegral, interp } from "@/lib/math/calctech";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const ZERO = () => 0;
type P = [number, number];

export type AreaAccumulatorProps = {
  /** integrand f, an expression in x */
  expr?: string;
  /** lower limit a (accumulation starts here) and the right end of the range */
  a?: number;
  b?: number;
  /** starting upper limit x */
  x?: number;
  /** window for the f graph (top) and the A graph (bottom) */
  view?: View;
  aView?: View;
  title?: string;
  /** task on: "x" (upper limit), "A" (accumulated area A(x)), "f" (height f(x) = slope of A) */
  task?: TaskSpec & { on: "x" | "A" | "f" };
};

/**
 * The Fundamental Theorem of Calculus as a machine. Top: f (link "f", slot 5) with the signed
 * area from a to x shaded (link "area", slot 1; negative parts in slot 4). Bottom: the running
 * total A(x) = ∫ₐˣ f(t) dt (link "A", slot 2) and its tangent at x (link "slope", slot 3), whose
 * slope always equals the height f(x) (also slot 3 in the top graph).
 */
export function AreaAccumulator({
  expr = "cos(x) + 0.5",
  a = 0,
  b = 6,
  x: x0 = 1,
  view,
  aView,
  title = "Area accumulator",
  task,
}: AreaAccumulatorProps) {
  const f = useExprFn(expr, {}, ZERO) ?? ZERO;
  const [x, setX] = useState(x0);
  const [playing, setPlaying] = useState(false);
  const announce = useAnnounce();
  useRaf(playing, (dt) => setX((v) => (v + dt * 0.6 > b ? a : v + dt * 0.6)));
  const table = useMemo(() => cumulativeIntegral(f, a, b, 600), [f, a, b]);
  const A = interp(table.xs, table.As, x);
  const fx = f(x);
  const done = useTask(task, task?.on === "A" ? A : task?.on === "f" ? fx : x);
  const lf = useLink("f");
  const lA = useLink("A");
  const larea = useLink("area");
  const lslope = useLink("slope");

  const auto = useMemo(() => {
    let flo = 0;
    let fhi = 0;
    let alo = 0;
    let ahi = 0;
    table.xs.forEach((t, i) => {
      const v = f(t);
      if (Number.isFinite(v)) {
        flo = Math.min(flo, v);
        fhi = Math.max(fhi, v);
      }
      alo = Math.min(alo, table.As[i]);
      ahi = Math.max(ahi, table.As[i]);
    });
    const pf = (fhi - flo) * 0.15 + 0.3;
    const pa = (ahi - alo) * 0.15 + 0.3;
    const xv: [number, number] = [a - (b - a) * 0.05, b + (b - a) * 0.03];
    return { top: { x: xv, y: [flo - pf, fhi + pf] } as View, bot: { x: xv, y: [alo - pa, ahi + pa] } as View };
  }, [f, table, a, b]);
  const vTop = view ?? auto.top;
  const vBot = aView ?? auto.bot;

  // signed area pieces split where f changes sign
  const pieces = useMemo(() => {
    const out: { pos: boolean; pts: P[] }[] = [];
    const n = 160;
    const lo = Math.min(a, x);
    const hi = Math.max(a, x);
    if (hi - lo < 1e-9) return out;
    let cur: { pos: boolean; pts: P[] } | null = null;
    for (let i = 0; i <= n; i++) {
      const t = lo + ((hi - lo) * i) / n;
      const v = f(t);
      const pos = v >= 0;
      if (!cur || cur.pos !== pos) {
        if (cur) {
          cur.pts.push([t, 0]);
          out.push(cur);
        }
        cur = { pos, pts: [[t, 0]] };
      }
      cur.pts.push([t, v]);
    }
    if (cur) {
      cur.pts.push([hi, 0]);
      out.push(cur);
    }
    return out;
  }, [f, a, x]);

  const tan = (t: number) => A + fx * (t - x);
  const dxT = (vBot.x[1] - vBot.x[0]) * 0.12;

  return (
    <Frame
      title={title}
      desc={`Area under f from ${a} to ${fmt(x)} is ${fmt(A, 3)}. The slope of the area graph there is ${fmt(fx, 3)}, the same as the height f(${fmt(x)}).`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <Slider
            label="x"
            value={Math.round(x * 100) / 100}
            min={a}
            max={b}
            step={0.05}
            format={(v) => fmt(v)}
            onChange={(v) => {
              setX(v);
              announce(`x ${fmt(v)}: area so far ${fmt(interp(table.xs, table.As, v), 3)}, growing at rate ${fmt(f(v), 3)}`);
            }}
          />
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-2)" }}>A({fmt(x)}) = {fmt(A, 3)}</span>
            {"   "}
            <span style={{ color: "var(--link-3)" }}>
              slope of A = f({fmt(x)}) = {fmt(fx, 3)}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 font-mono text-xs text-muted">y = f(x) — the rate</p>
      <Plane view={vTop} height={220}>
        {pieces.map((p, i) => (
          <Polygon
            key={i}
            points={p.pts}
            color={p.pos ? "var(--link-1)" : "var(--link-4)"}
            fillOpacity={larea.on ? 0.6 : 0.35}
            weight={0}
            svgPolygonProps={larea.props as React.SVGProps<SVGPolygonElement>}
          />
        ))}
        <Plot.OfX y={f} domain={[a, b]} color="var(--accent)" weight={lf.on ? 5 : 3} svgPathProps={lf.props as React.SVGProps<SVGPathElement>} />
        <g {...(lslope.props as React.SVGProps<SVGGElement>)}>
          <Line.Segment point1={[x, 0]} point2={[x, fx]} color="var(--link-3)" weight={lslope.on ? 6 : 4} />
        </g>
        <Point x={x} y={fx} color="var(--accent)" />
      </Plane>
      <p className="mb-1 mt-3 font-mono text-xs text-muted">y = A(x) — the area so far</p>
      <Plane view={vBot} height={220}>
        <Plot.OfX y={(t) => interp(table.xs, table.As, t)} domain={[a, b]} color="var(--link-2)" opacity={0.3} weight={2} />
        <Plot.OfX
          y={(t) => interp(table.xs, table.As, t)}
          domain={[a, Math.max(a + 1e-6, x)]}
          color="var(--link-2)"
          weight={lA.on ? 5 : 3}
          svgPathProps={lA.props as React.SVGProps<SVGPathElement>}
        />
        <g {...(lslope.props as React.SVGProps<SVGGElement>)}>
          <Line.Segment point1={[x - dxT, tan(x - dxT)]} point2={[x + dxT, tan(x + dxT)]} color="var(--link-3)" weight={lslope.on ? 6 : 3} />
        </g>
        <Point x={x} y={A} color="var(--link-2)" />
      </Plane>
    </Frame>
  );
}

export const demo: AreaAccumulatorProps = {};
