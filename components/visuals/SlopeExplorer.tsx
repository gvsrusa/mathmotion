"use client";
// @visual view
import { useState } from "react";
import { Line, MovablePoint, Polyline, Text } from "mafs";
import { Frame, fmt } from "./shared";
import { Plane } from "./Plane";
import { lineThrough } from "@/lib/math/numbers";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type P = [number, number];
const snap = (v: P): P => [Math.round(v[0]), Math.round(v[1])];

export type SlopeExplorerProps = { p?: P; q?: P; title?: string; angle?: boolean; task?: TaskSpec & { on: "m" | "b" } };

/**
 * Two draggable points define a line; slope drawn as a staircase. `angle` (default off) also marks
 * the angle θ the line makes with the horizontal at the first point and reads out tan θ = slope.
 * Links: "m" (rise/run), "b" (intercept), "rise", "run", "theta" (the angle, slot 3).
 */
export function SlopeExplorer({ p: p0 = [-2, -1], q: q0 = [2, 1], title = "Slope as stairs", angle = false, task }: SlopeExplorerProps) {
  const [p, setP] = useState<P>(p0);
  const [q, setQ] = useState<P>(q0);
  const announce = useAnnounce();
  const line = lineThrough(p, q);
  const done = useTask(task, line ? (task?.on === "b" ? line.b : line.m) : NaN);
  const rise = useLink("rise");
  const run = useLink("run");
  const bL = useLink("b");
  const mL = useLink("m");
  const thL = useLink("theta");
  const th = line ? Math.atan(line.m) : NaN; // angle with the horizontal, (−90°, 90°)
  const arc: P[] = line && angle ? Array.from({ length: 25 }, (_, i) => {
    const t = (th * i) / 24;
    return [p[0] + 1.2 * Math.cos(t), p[1] + 1.2 * Math.sin(t)];
  }) : [];

  const same = p[0] === q[0] && p[1] === q[1];
  const moved = (np: P, nq: P) => {
    const l = lineThrough(np, nq);
    announce(
      l
        ? `Slope ${fmt(l.m)}, crosses the y-axis at ${fmt(l.b)}.`
        : np[1] === nq[1]
          ? "Both points are on the same spot: pull them apart to make a line."
          : "Vertical line: the slope is undefined.",
    );
  };
  // staircase of unit "run" steps from p to q
  const steps: P[] = [];
  if (line && q[0] !== p[0]) {
    const dir = Math.sign(q[0] - p[0]);
    let x = p[0];
    steps.push([x, p[1]]);
    while (x !== q[0]) {
      const y = p[1] + line.m * (x - p[0]);
      steps.push([x + dir, y]);
      steps.push([x + dir, y + line.m * dir]);
      x += dir;
    }
  }

  return (
    <Frame
      title={title}
      desc={line ? `Line through (${p}) and (${q}): y = ${fmt(line.m)}x + ${fmt(line.b)}.` : same ? "Both points on the same spot." : "Vertical line."}
      controls={
        <p className="font-mono text-base tabular-nums">
          {line ? (
            <>
              <span className="whitespace-nowrap">
                y ={" "}
                <span style={{ color: "var(--link-5)" }} className={mL.on ? "underline" : ""}>
                  {fmt(line.m)}
                </span>
                x {line.b < 0 ? "−" : "+"}{" "}
                <span style={{ color: "var(--link-4)" }} className={bL.on ? "underline" : ""}>
                  {fmt(Math.abs(line.b))}
                </span>
              </span>{" "}
              <span className="whitespace-nowrap text-muted">
                slope = <span style={{ color: "var(--link-2)" }}>rise {fmt(q[1] - p[1])}</span> /{" "}
                <span style={{ color: "var(--link-1)" }}>run {fmt(q[0] - p[0])}</span>
              </span>
              {angle && (
                <span className="text-muted">
                  {"   "}<span style={{ color: "var(--link-3)" }}>θ = {fmt((th * 180) / Math.PI, 1)}°</span>, tan θ = {fmt(Math.tan(th), 3)}
                </span>
              )}
            </>
          ) : (
            <span className="text-bad">{same ? "Both points are on the same spot — drag one away" : "Vertical line — slope undefined (run = 0)"}</span>
          )}
        </p>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plane view={{ x: [-6, 6], y: [-5, 5] }}>
        {line && <Line.ThroughPoints point1={p} point2={q} color="var(--link-5)" weight={mL.on ? 5 : 3} />}
        {steps.length > 1 && <Polyline points={steps} color="var(--muted)" weight={1.5} />}
        {line && (
          <>
            <g {...(run.props as React.SVGProps<SVGGElement>)}>
              <Line.Segment point1={p} point2={[q[0], p[1]]} color="var(--link-1)" weight={run.on ? 6 : 3} />
            </g>
            <g {...(rise.props as React.SVGProps<SVGGElement>)}>
              <Line.Segment point1={[q[0], p[1]]} point2={q} color="var(--link-2)" weight={rise.on ? 6 : 3} />
            </g>
            <g {...(bL.props as React.SVGProps<SVGGElement>)}>
              <Text x={0} y={line.b} attach="w" size={13} color="var(--link-4)">
                b
              </Text>
            </g>
          </>
        )}
        {arc.length > 1 && (
          <g {...(thL.props as React.SVGProps<SVGGElement>)}>
            <Line.Segment point1={p} point2={[p[0] + 1.8, p[1]]} color="var(--muted)" weight={1.5} />
            <Polyline points={arc} color="var(--link-3)" weight={thL.on ? 5 : 3} />
            <Text x={p[0] + 1.6 * Math.cos(th / 2)} y={p[1] + 1.6 * Math.sin(th / 2)} attach="e" size={14} color="var(--link-3)">θ</Text>
          </g>
        )}
        <MovablePoint point={p} constrain={(v) => snap(v as P)} onMove={(v) => { const s = snap(v); setP(s); moved(s, q); }} color="var(--accent)" />
        <MovablePoint point={q} constrain={(v) => snap(v as P)} onMove={(v) => { const s = snap(v); setQ(s); moved(p, s); }} color="var(--accent)" />
      </Plane>
    </Frame>
  );
}

export const demo: SlopeExplorerProps = {};
