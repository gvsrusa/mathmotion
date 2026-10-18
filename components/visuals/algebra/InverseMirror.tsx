"use client";
// @visual view
// @height 540
import { useState } from "react";
import { Line, MovablePoint, Plot, Point } from "mafs";
import { animate } from "motion";
import { Button, Frame, Slider, fmt } from "../shared";
import { Plane, type View } from "../Plane";
import { useExprFn } from "@/lib/math/useExpr";
import { failsHorizontalLineTest, mirrorPoint } from "@/lib/math/algebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type InverseMirrorProps = {
  /** f(x) as a mathjs expression, drawn on [a, b]. */
  expr?: string;
  a?: number;
  b?: number;
  /** Starting x of the draggable point on f. */
  x?: number;
  /** Labels for f and its mirror image, e.g. "2x + 1" and "(x − 1)/2". */
  label?: string;
  invLabel?: string;
  view?: View;
  title?: string;
  /** on: "x" (point's input) | "y" (point's output f(x)) | "fold" (0 = graph of f, 1 = fully mirrored). */
  task?: TaskSpec & { on: "x" | "y" | "fold" };
};

/**
 * Inverse functions as a mirror: the graph of f (blue) is reflected in the line y = x (dashed).
 * A draggable point P = (x, f(x)) has a twin P′ = (f(x), x) on the mirror image (green); the
 * segment between them crosses y = x at a right angle. "Fold" animates the reflection — every
 * point slides straight across the mirror. If f fails the horizontal-line test the mirror image
 * is not a function and the visual says so (restrict the domain to fix it).
 * Links: "f" (slot 1), "inv" (slot 2, mirror image f⁻¹), "mirror" (slot 5, the line y = x), "P" (slot 3, the twin points).
 */
export function InverseMirror({
  expr = "2*x+1",
  a = -3,
  b = 2.5,
  x: x0 = 1,
  label,
  invLabel,
  view = { x: [-5, 6], y: [-5, 6] },
  title = "The mirror y = x",
  task,
}: InverseMirrorProps) {
  const f = useExprFn(expr);
  const [px, setPx] = useState(x0);
  const [fold, setFold] = useState(1);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lf = useLink("f");
  const li = useLink("inv");
  const lm = useLink("mirror");
  const lp = useLink("P");
  const py = f ? f(px) : NaN;
  const done = useTask(task, task?.on === "x" ? px : task?.on === "fold" ? fold : py);
  const notOne = !!f && failsHorizontalLineTest(f, a, b);
  const nm = label ?? expr;

  const runFold = () => {
    const to = fold > 0.5 ? 0 : 1;
    announce(to ? "Folding the graph across y = x." : "Unfolding back to f.");
    if (reduced) return setFold(to);
    setFold(0);
    if (to) animate(0, 1, { duration: 1.6, ease: "easeInOut", onUpdate: setFold });
  };
  const P: [number, number] = [px, py];
  const Q = mirrorPoint(P, fold);
  const ok = Number.isFinite(py);

  return (
    <Frame
      title={title}
      desc={`f(x) = ${nm} in blue on ${fmt(a)} ≤ x ≤ ${fmt(b)}; its mirror image in y = x in green${invLabel ? `, which is f⁻¹(x) = ${invLabel}` : ""}. Point P = (${fmt(px)}, ${fmt(py)}) reflects to (${fmt(py)}, ${fmt(px)}).${notOne ? " f is not one-to-one, so the mirror image is not a function." : ""}`}
      controls={
        <>
          <Button onClick={runFold} pressed={fold > 0.5}>{fold > 0.5 ? "↺ Unfold" : "⟲ Fold across y = x"}</Button>
          <Slider label="fold" value={fold} min={0} max={1} step={0.05} onChange={setFold} format={(v) => `${Math.round(v * 100)}%`} color="var(--link-5)" />
          <p className="w-full font-mono text-sm tabular-nums sm:text-base">
            <span style={{ color: "var(--link-3)" }}>P = ({fmt(px)}, {fmt(py)})</span> → <span style={{ color: "var(--link-3)" }}>P′ = ({fmt(py)}, {fmt(px)})</span>
            <span className="text-muted"> · inputs and outputs swap</span>
          </p>
          {notOne && (
            <p className="w-full text-sm text-bad">
              Two inputs share an output, so the mirror image fails the vertical-line test: no inverse on this domain.
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mx-auto max-w-[420px]">
      <Plane view={view} height={380} square>
        <g {...lm.props}>
          <Plot.OfX y={(x) => x} color="var(--link-5)" weight={lm.on ? 4 : 2} style="dashed" />
        </g>
        {f && (
          <>
            <g {...lf.props}>
              <Plot.OfX y={f} domain={[a, b]} color="var(--link-1)" weight={lf.on ? 5 : 3} opacity={fold > 0 && fold < 1 ? 0.45 : 1} />
            </g>
            {fold > 0 && (
              <g {...li.props}>
                <Plot.Parametric xy={(t) => mirrorPoint([t, f(t)], fold)} domain={[a, b]} color="var(--link-2)" weight={li.on ? 5 : 3} />
              </g>
            )}
            {ok && (
              <g {...lp.props}>
                <Line.Segment point1={P} point2={Q} color="var(--link-3)" weight={lp.on ? 3 : 1.5} style="dashed" />
                <Point x={Q[0]} y={Q[1]} color="var(--link-2)" />
              </g>
            )}
            <MovablePoint
              point={ok ? P : [px, 0]}
              color="var(--link-3)"
              constrain={([x]) => {
                const cx = Math.max(a, Math.min(b, Math.round(x * 4) / 4));
                const y = f(cx);
                return Number.isFinite(y) ? [cx, y] : P;
              }}
              onMove={([x]) => {
                if (x !== px) {
                  setPx(x);
                  announce(`P = (${fmt(x)}, ${fmt(f(x))}); mirror point (${fmt(f(x))}, ${fmt(x)}).`);
                }
              }}
            />
          </>
        )}
      </Plane>
      </div>
    </Frame>
  );
}

export const demo: InverseMirrorProps = { expr: "x^2", a: -2, b: 2, label: "x²" };
