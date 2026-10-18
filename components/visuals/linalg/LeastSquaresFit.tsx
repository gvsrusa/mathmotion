"use client";
// @visual view
// @height 640
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Handle, InfiniteLine, Poly, Seg, Stage, type P2 } from "./kit";
import { fitLine, lineErrors } from "@/lib/math/linalg";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce } from "@/components/ui/Providers";

export type LeastSquaresFitProps = {
  title?: string;
  /** Data points (draggable, snap 0.25). Default: five points along a rough upward trend. */
  points?: [number, number][];
  /** Start with your own line (sliders m, b) instead of the best fit (default false). The best line is hidden until "best line" is pressed once. */
  tryYourOwn?: boolean;
  /** Your line's starting slope and intercept (default [0, 0]). */
  line?: [number, number];
  /** Draw each residual as a literal square (area = r²) (default true). */
  squares?: boolean;
  /** Half-width of view (default 5). */
  range?: number;
  /** on: sse (your line's sum of squared errors) | gap (your SSE − best SSE) | m | b (best-fit slope / intercept). */
  task?: TaskSpec & { on: "sse" | "gap" | "m" | "b" };
};

/**
 * Least squares as a game: drag data points, try your own line (link "yours", slot 3 yellow), and
 * compare with the best-fit line (link "fit", slot 5 accent). Residuals r = y − ŷ are vertical
 * segments (link "r", slot 1 blue), optionally drawn as squares whose total area is the SSE (link
 * "sse", slot 4). The best line is the projection of y onto the column space of [x 1], so its
 * residuals sum to 0 and are orthogonal to x — shown live as Σr and Σxr.
 */
export function LeastSquaresFit({
  title = "Find the best line",
  points: p0 = [[-3.5, -2], [-2, -0.5], [-0.5, -1], [1, 1.5], [3, 2]],
  tryYourOwn = false,
  line = [0, 0],
  squares = true,
  range = 5,
  task,
}: LeastSquaresFitProps) {
  const [pts, setPts] = useState<P2[]>(p0 as P2[]);
  const [mine, setMine] = useState(tryYourOwn);
  const [mb, setMb] = useState<[number, number]>(line);
  // in "try your own" mode the best line stays hidden until the learner asks for it once
  const [revealed, setRevealed] = useState(!tryYourOwn);
  const announce = useAnnounce();
  const best = fitLine(pts);
  const yours = lineErrors(pts, mb[0], mb[1]);
  const active = mine ? { m: mb[0], b: mb[1], ...yours } : best;
  const gap = best ? yours.sse - best.sse : NaN;
  const value = !task ? NaN : { sse: yours.sse, gap, m: best?.m ?? NaN, b: best?.b ?? NaN }[task.on];
  const done = useTask(task, value);
  const sumR = best ? best.residuals.reduce((a, r) => a + r, 0) : NaN;
  const sumXR = best ? best.residuals.reduce((a, r, i) => a + r * pts[i][0], 0) : NaN;

  const lineColor = mine ? "var(--link-3)" : "var(--accent)";
  return (
    <Frame
      title={title}
      desc={
        best
          ? mine && !revealed
            ? `Your line y = ${fmt(mb[0])}x + ${fmt(mb[1])} has squared error ${fmt(yours.sse)}. Press best line to see the best fit.`
            : `Best-fit line y = ${fmt(best.m)}x + ${fmt(best.b)}, sum of squared errors ${fmt(best.sse)}.${mine ? ` Your line has error ${fmt(yours.sse)}.` : ""}`
          : "Need two points with different x."
      }
      controls={
        <>
          <div className="flex w-full flex-wrap gap-2" role="group" aria-label="Which line">
            <Button pressed={mine} onClick={() => setMine(true)}>
              your line
            </Button>
            <Button pressed={!mine} onClick={() => { setMine(false); setRevealed(true); }}>
              best line
            </Button>
          </div>
          {mine && (
            <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
              <Slider label="m" value={mb[0]} min={-3} max={3} step={0.05} onChange={(x) => setMb([x, mb[1]])} format={fmt} color="var(--link-3)" />
              <Slider label="b" value={mb[1]} min={-4} max={4} step={0.05} onChange={(x) => setMb([mb[0], x])} format={fmt} color="var(--link-3)" />
            </div>
          )}
          <div className="w-full space-y-1 font-mono text-sm tabular-nums" aria-live="polite">
            {mine && (
              <p style={{ color: "var(--link-3)" }}>
                your line: y = {fmt(mb[0])}x + {fmt(mb[1])}, squared error = {fmt(yours.sse)}
              </p>
            )}
            {best && revealed && (
              <p style={{ color: "var(--accent)" }}>
                best line: y = {fmt(best.m)}x + {fmt(best.b)}, squared error = {fmt(best.sse)}
                {mine && <span className="text-muted">{"  "}(you are {fmt(gap)} worse)</span>}
              </p>
            )}
            {best && !mine && (
              <p className="text-muted">
                residuals: Σr = {fmt(sumR)}, Σx·r = {fmt(sumXR)} → r is perpendicular to both columns
              </p>
            )}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Stage R={range} label="Scatter plot with a line and vertical error bars.">
        {active && squares &&
          pts.map(([x, y], i) => {
            const r = active.residuals[i];
            const side = Math.min(Math.abs(r), range);
            const yh = y - r;
            return (
              <Poly
                key={`s${i}`}
                pts={[
                  [x, yh],
                  [x + side, yh],
                  [x + side, y],
                  [x, y],
                ]}
                fill="var(--link-4)"
                opacity={0.18}
                link="sse"
              />
            );
          })}
        {mine && best && revealed && <InfiniteLine p={[0, best.b]} d={[1, best.m]} color="var(--accent)" width={1.5} dash="6 6" opacity={0.6} />}
        {active && <InfiniteLine p={[0, active.b]} d={[1, active.m]} color={lineColor} width={3.5} link={mine ? "yours" : "fit"} />}
        {active &&
          pts.map(([x, y], i) => <Seg key={`r${i}`} a={[x, y]} b={[x, y - active.residuals[i]]} color="var(--link-1)" width={2.5} link="r" />)}
        {pts.map((p, i) => (
          <Handle
            key={i}
            at={p}
            snap={0.25}
            r={7}
            color="var(--ink)"
            label={`Data point ${i + 1}`}
            onMove={(q) => setPts((ps) => ps.map((o, j) => (j === i ? q : o)))}
            onEnd={() => {
              const f = fitLine(pts);
              if (f) announce(`Best line y = ${fmt(f.m)}x + ${fmt(f.b)}, error ${fmt(f.sse)}.`);
            }}
          />
        ))}
      </Stage>
    </Frame>
  );
}

export const demo: LeastSquaresFitProps = { tryYourOwn: true };
