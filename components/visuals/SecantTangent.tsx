"use client";
// @visual view
import { useState } from "react";
import { Line, MovablePoint, Plot, Point } from "mafs";
import { Frame, PlayButton, Slider, fmt, useRaf } from "./shared";
import { Plane, type View } from "./Plane";
import { useExprFn } from "@/lib/math/useExpr";
import { derivative, secantSlope } from "@/lib/math/calculus";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useReducedMotion } from "@/components/ui/Providers";

const ZERO = () => 0;

export type SecantTangentProps = {
  expr?: string;
  x?: number;
  h?: number;
  view?: View;
  /** Also draw the derivative's graph, traced as x moves. */
  showDerivative?: boolean;
  title?: string;
  task?: TaskSpec & { on: "x" | "slope" | "h" };
};

/**
 * Shrink h and the secant turns into the tangent. Move the point by dragging it or with the x
 * slider. Task `on`: "x", "slope" (tangent slope at x), "h". Links: "secant", "tangent", "h".
 */
export function SecantTangent({
  expr = "x^2/2",
  x: x0 = 1,
  h: h0 = 2,
  view = { x: [-4, 4], y: [-2, 6] },
  showDerivative = false,
  title = "Secant → tangent",
  task,
}: SecantTangentProps) {
  const f = useExprFn(expr, {}, ZERO)!;
  const [x, setX] = useState(x0);
  const [h, setH] = useState(h0);
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const m = secantSlope(f, x, h);
  const d = derivative(f, x);
  const done = useTask(task, task?.on === "x" ? x : task?.on === "h" ? h : d);
  const sec = useLink("secant");
  const tan = useLink("tangent");
  const hL = useLink("h");

  useRaf(playing, (dt) => {
    const nv = h * Math.pow(0.35, dt);
    setH(Math.max(0.001, nv));
    if (nv < 0.001) setPlaying(false);
  });

  return (
    <Frame
      title={title}
      desc={`Curve y = ${expr}. Secant from x = ${fmt(x)} to x + h with h = ${fmt(h, 3)} has slope ${fmt(m, 3)}; the tangent slope is ${fmt(d, 3)}.`}
      controls={
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              // reduced motion: jump straight to the final frame; at the end, start again from h0
              if (reduced) return setH(h <= 0.001 ? h0 : 0.001);
              if (!playing && h <= 0.001) setH(h0 > 0.001 ? h0 : 2);
              setPlaying((p) => !p);
            }}
          />
          <Slider label="x" value={x} min={view.x[0]} max={view.x[1]} step={0.01} onChange={(v) => setX(Number(v.toFixed(2)))} format={(v) => fmt(v)} color="var(--accent)" />
          <Slider label="h" value={Number(h.toFixed(3))} min={0.001} max={3} step={0.001} onChange={setH} format={(v) => fmt(v, 3)} color="var(--link-3)" />
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>secant slope {fmt(m, 3)}</span>
            <span className="text-muted"> → </span>
            <span style={{ color: "var(--accent)" }}>tangent slope {fmt(d, 3)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plane view={view}>
        <Plot.OfX y={f} color="var(--ink)" weight={2.5} />
        {showDerivative && <Plot.OfX y={(t) => derivative(f, t)} domain={[view.x[0], x]} color="var(--link-2)" weight={2.5} />}
        <g {...(sec.props as React.SVGProps<SVGGElement>)}>
          <Line.ThroughPoints point1={[x, f(x)]} point2={[x + h, f(x + h)]} color="var(--link-1)" weight={sec.on ? 5 : 2.5} />
        </g>
        <g {...(tan.props as React.SVGProps<SVGGElement>)}>
          <Line.PointSlope point={[x, f(x)]} slope={d} color="var(--accent)" weight={tan.on ? 5 : 2} opacity={h < 0.05 ? 1 : 0.5} />
        </g>
        <g {...(hL.props as React.SVGProps<SVGGElement>)}>
          <Line.Segment point1={[x, f(x)]} point2={[x + h, f(x)]} color="var(--link-3)" weight={hL.on ? 5 : 2} />
          <Point x={x + h} y={f(x + h)} color="var(--link-1)" />
        </g>
        {showDerivative && <Point x={x} y={d} color="var(--link-2)" />}
        <MovablePoint point={[x, f(x)]} constrain={([px]) => [px, f(px)]} onMove={([px]) => setX(Number(px.toFixed(2)))} color="var(--accent)" />
      </Plane>
    </Frame>
  );
}

export const demo: SecantTangentProps = { showDerivative: true };
