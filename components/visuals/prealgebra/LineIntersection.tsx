"use client";
// @visual view
// @height 560
import { useState } from "react";
import { Line, MovablePoint, Point, Text } from "mafs";
import { Frame, Slider, fmt } from "../shared";
import { Plane } from "../Plane";
import { intersect } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type P = [number, number];

export type LineIntersectionProps = {
  /** Two lines y = m·x + b as [[m1, b1], [m2, b2]]. */
  lines?: [[number, number], [number, number]];
  /** Show sliders for m and b of both lines. */
  editable?: boolean;
  /** Hide the intersection marker (so learners find it with the test point). */
  hideAnswer?: boolean;
  /** Starting position of the draggable test point. */
  probe?: P;
  title?: string;
  /** on "x"/"y": intersection coordinates; "kind": 0 none (parallel), 1 one point, 2 infinitely many; "onBoth": 1 when the test point lies on both lines. */
  task?: TaskSpec & { on: "x" | "y" | "kind" | "onBoth" };
};

/** Snap to halves (as `constrain`, so Mafs's arrow keys step half a unit at a time). */
const half = (v: [number, number]): P => [Math.round(v[0] * 2) / 2, Math.round(v[1] * 2) / 2];
const onLine = (m: number, b: number, p: P) => Math.abs(m * p[0] + b - p[1]) < 1e-9;

/**
 * A system of two linear equations is two lines; a solution is a point on both. Slide m and b for
 * each line (blue and green) and watch the crossing point move; parallel lines never meet (no
 * solution) and identical lines meet everywhere (infinitely many). Drag the pink test point
 * (snaps to halves): it reports which equations it satisfies.
 * Links: "line1" (1, blue), "line2" (2, green), "sol" (5, accent — the intersection), "probe" (4, pink).
 */
export function LineIntersection({ lines = [[1, 1], [-1, 5]], editable = true, hideAnswer = false, probe = [0, 0], title = "Two lines, one point", task }: LineIntersectionProps) {
  const [[m1, b1], setL1] = useState<[number, number]>(lines[0]);
  const [[m2, b2], setL2] = useState<[number, number]>(lines[1]);
  const [pt, setPt] = useState<P>(probe);
  const announce = useAnnounce();
  const sol = intersect(m1, b1, m2, b2);
  const kind = sol === "parallel" ? 0 : sol === "same" ? 2 : 1;
  const on1 = onLine(m1, b1, pt);
  const on2 = onLine(m2, b2, pt);
  const val = task?.on === "kind" ? kind : task?.on === "onBoth" ? (on1 && on2 ? 1 : 0) : typeof sol === "object" ? (task?.on === "y" ? sol.y : sol.x) : NaN;
  const done = useTask(task, val);
  const l1 = useLink("line1");
  const l2 = useLink("line2");
  const ls = useLink("sol");
  const lp = useLink("probe");
  const eq = (m: number, b: number) => `y = ${m === 0 ? "" : `${m === 1 ? "" : m === -1 ? "−" : fmt(m)}x`}${b === 0 && m !== 0 ? "" : `${m === 0 ? "" : b < 0 ? " − " : " + "}${fmt(m === 0 ? b : Math.abs(b))}`}`;
  const say = (a: [number, number], c: [number, number]) => {
    const s = intersect(a[0], a[1], c[0], c[1]);
    announce(s === "parallel" ? "Parallel: no solution." : s === "same" ? "Same line: infinitely many solutions." : `They cross at (${fmt(s.x)}, ${fmt(s.y)}).`);
  };

  return (
    <Frame
      title={title}
      desc={`Line 1: ${eq(m1, b1)}. Line 2: ${eq(m2, b2)}. ${kind === 0 ? "Parallel, no solution." : kind === 2 ? "Same line." : hideAnswer ? "They cross once." : `Cross at (${fmt((sol as { x: number }).x)}, ${fmt((sol as { y: number }).y)}).`} Test point (${pt[0]}, ${pt[1]}).`}
      controls={
        editable && (
          <>
            <Slider label="m₁" value={m1} min={-3} max={3} step={0.5} onChange={(v) => { setL1([v, b1]); say([v, b1], [m2, b2]); }} format={(v) => fmt(v)} color="var(--link-1)" />
            <Slider label="b₁" value={b1} min={-5} max={5} step={0.5} onChange={(v) => { setL1([m1, v]); say([m1, v], [m2, b2]); }} format={(v) => fmt(v)} color="var(--link-1)" />
            <Slider label="m₂" value={m2} min={-3} max={3} step={0.5} onChange={(v) => { setL2([v, b2]); say([m1, b1], [v, b2]); }} format={(v) => fmt(v)} color="var(--link-2)" />
            <Slider label="b₂" value={b2} min={-5} max={5} step={0.5} onChange={(v) => { setL2([m2, v]); say([m1, b1], [m2, v]); }} format={(v) => fmt(v)} color="var(--link-2)" />
          </>
        )
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-1 flex flex-wrap justify-center gap-x-6 gap-y-1 font-mono text-base sm:text-lg">
        <span style={{ color: "var(--link-1)" }} {...l1.props} className={l1.on ? "underline" : ""}>
          {eq(m1, b1)}
        </span>
        <span style={{ color: "var(--link-2)" }} {...l2.props} className={l2.on ? "underline" : ""}>
          {eq(m2, b2)}
        </span>
        <span style={{ color: kind === 1 ? "var(--accent)" : "var(--bad)" }} {...ls.props} className={ls.on ? "underline" : ""}>
          {kind === 0 ? "parallel → no solution" : kind === 2 ? "same line → infinitely many" : hideAnswer ? "one crossing point" : `solution (${fmt((sol as { x: number }).x)}, ${fmt((sol as { y: number }).y)})`}
        </span>
      </div>
      <p className="mb-1 text-center font-mono text-sm" style={{ color: "var(--link-4)" }} {...lp.props}>
        test point ({fmt(pt[0])}, {fmt(pt[1])}): <span className="whitespace-nowrap">line 1 {on1 ? "✓" : "✗"}</span> · <span className="whitespace-nowrap">line 2 {on2 ? "✓" : "✗"}</span>
        {on1 && on2 && <b className="ml-2 text-ok">on both — a solution!</b>}
      </p>
      <Plane view={{ x: [-7, 7], y: [-6, 8] }} height={380}>
        <Line.ThroughPoints point1={[0, b1]} point2={[1, m1 + b1]} color="var(--link-1)" weight={l1.on ? 6 : 3} />
        <Line.ThroughPoints point1={[0, b2]} point2={[1, m2 + b2]} color="var(--link-2)" weight={l2.on ? 6 : kind === 2 ? 7 : 3} opacity={kind === 2 ? 0.5 : 1} />
        {kind === 1 && !hideAnswer && (
          <>
            <Point x={(sol as { x: number }).x} y={(sol as { y: number }).y} color="var(--accent)" svgCircleProps={{ r: ls.on ? 10 : 7 }} />
            <Text x={(sol as { x: number }).x} y={(sol as { y: number }).y} attach="ne" size={14} color="var(--accent)">
              ({fmt((sol as { x: number }).x)}, {fmt((sol as { y: number }).y)})
            </Text>
          </>
        )}
        <MovablePoint
          point={pt}
          color="var(--link-4)"
          constrain={half}
          onMove={(v) => {
            const s = half(v);
            setPt(s);
            const a = onLine(m1, b1, s);
            const c = onLine(m2, b2, s);
            announce(`Test point (${fmt(s[0])}, ${fmt(s[1])}): ${a && c ? "on both lines, a solution" : a ? "on line 1 only" : c ? "on line 2 only" : "on neither line"}.`);
          }}
        />
      </Plane>
    </Frame>
  );
}

export const demo: LineIntersectionProps = { lines: [[1, 1], [-1, 5]] };
