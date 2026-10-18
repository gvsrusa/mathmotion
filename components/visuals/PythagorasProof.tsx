"use client";
// @visual ssr
import { useState } from "react";
import { animate } from "motion";
import { Button, Frame, Slider, fmt } from "./shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type V = [number, number];
type Pose = { r: V; phi: number };

/**
 * Rearrangement proof. A square of side a+b holds four copies of the right triangle.
 * Arrangement 0 leaves a tilted c×c hole; arrangement 1 leaves an a×a and a b×b hole.
 * Same big square minus the same four triangles ⇒ c² = a² + b².
 */
function poses(a: number, b: number): [Pose[], Pose[]] {
  const S = a + b;
  const pose = (r: V, A: V): Pose => ({ r, phi: Math.atan2(A[1] - r[1], A[0] - r[0]) });
  const tilted = [pose([0, 0], [a, 0]), pose([S, 0], [S, a]), pose([S, S], [b, S]), pose([0, S], [0, b])];
  const split = [pose([0, a], [a, a]), pose([S, 0], [S, a]), pose([a, S], [0, S]), pose([a, a], [a, 0])];
  return [tilted, split];
}

function lerpAngle(a: number, b: number, t: number) {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return a + d * t;
}

export function trianglePoints(p: Pose, a: number, b: number): V[] {
  const [x, y] = p.r;
  const [c, s] = [Math.cos(p.phi), Math.sin(p.phi)];
  return [
    [x, y],
    [x + a * c, y + a * s],
    [x - b * s, y + b * c],
  ];
}

export type PythagorasProofProps = { a?: number; b?: number; title?: string; task?: TaskSpec & { on?: "c" } };

/** Links: "a", "b", "c" (squares light up). */
export function PythagorasProof({ a: a0 = 3, b: b0 = 4, title = "Rearrangement proof", task }: PythagorasProofProps) {
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const [t, setT] = useState(0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const c = Math.hypot(a, b);
  const done = useTask(task, c);
  const L = { a: useLink("a"), b: useLink("b"), c: useLink("c") };
  const S = a + b;
  const [P0, P1] = poses(a, b);
  const scale = 300 / S;
  const pt = ([x, y]: V) => `${(10 + x * scale).toFixed(2)},${(310 - y * scale).toFixed(2)}`;

  const go = () => {
    const to = t < 0.5 ? 1 : 0;
    announce(to ? "Triangles slide into two rectangles, leaving squares a squared and b squared." : "Triangles slide back, leaving one tilted square c squared.");
    if (reduced) return setT(to);
    animate(t, to, { duration: 1.4, ease: "easeInOut", onUpdate: setT });
  };

  const sq = (corners: V[]) => corners.map(pt).join(" ");
  const tilted: V[] = [[a, 0], [S, a], [b, S], [0, b]];

  return (
    <Frame
      title={title}
      desc={`Right triangle with legs a = ${a} and b = ${b}. Hypotenuse c = ${fmt(c, 3)}. a² + b² = ${a * a + b * b} = c².`}
      controls={
        <>
          <Button onClick={go}>{t < 0.5 ? "Rearrange →" : "← Back"}</Button>
          <Slider label="a" value={a} min={1} max={8} onChange={setA} color="var(--link-1)" />
          <Slider label="b" value={b} min={1} max={8} onChange={setB} color="var(--link-2)" />
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>a² = {a * a}</span> + <span style={{ color: "var(--link-2)" }}>b² = {b * b}</span> ={" "}
            <span style={{ color: "var(--link-5)" }}>c² = {fmt(c * c, 3)}</span>
            <span className="text-muted"> → c = {fmt(c, 3)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 320 320" className="mx-auto w-full max-w-sm">
        <rect x={10} y={10} width={300} height={300} fill="none" stroke="var(--muted)" />
        {/* the holes */}
        <polygon points={sq(tilted)} fill="var(--link-5)" fillOpacity={(1 - t) * (L.c.on ? 0.7 : 0.4)} {...L.c.props} />
        <polygon points={sq([[0, 0], [a, 0], [a, a], [0, a]])} fill="var(--link-1)" fillOpacity={t * (L.a.on ? 0.8 : 0.45)} {...L.a.props} />
        <polygon points={sq([[a, a], [S, a], [S, S], [a, S]])} fill="var(--link-2)" fillOpacity={t * (L.b.on ? 0.8 : 0.45)} {...L.b.props} />
        {t < 0.05 && (
          <text x={160} y={167} textAnchor="middle" fill="var(--ink)" fontSize={20}>
            c²
          </text>
        )}
        {t > 0.95 && (
          <>
            <text x={10 + (a / 2) * scale} y={310 - (a / 2) * scale + 6} textAnchor="middle" fill="var(--ink)" fontSize={18}>a²</text>
            <text x={10 + (a + b / 2) * scale} y={310 - (a + b / 2) * scale + 6} textAnchor="middle" fill="var(--ink)" fontSize={18}>b²</text>
          </>
        )}
        {/* four triangles, moved rigidly */}
        {P0.map((p0, i) => {
          const p1 = P1[i];
          const pose: Pose = {
            r: [p0.r[0] + (p1.r[0] - p0.r[0]) * t, p0.r[1] + (p1.r[1] - p0.r[1]) * t],
            phi: lerpAngle(p0.phi, p1.phi, t),
          };
          return (
            <polygon
              key={i}
              points={trianglePoints(pose, a, b).map(pt).join(" ")}
              fill="var(--muted)"
              fillOpacity={0.55}
              stroke="var(--ink)"
              strokeWidth={2}
            />
          );
        })}
      </svg>
    </Frame>
  );
}

export const demo: PythagorasProofProps = { a: 3, b: 4 };
