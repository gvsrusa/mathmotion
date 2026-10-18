"use client";
// @visual view
// @height 520
import { useState } from "react";
import { Circle, Line, MovablePoint, Point, Polyline, Text } from "mafs";
import { Button, Frame, fmt, useRaf } from "../shared";
import { Plane } from "../Plane";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { dist, midpoint, type V2 } from "@/lib/math/geometry";

export type DistanceMidpointProps = {
  a?: V2;
  b?: V2;
  circle?: boolean;
  midpoint?: boolean;
  title?: string;
  task?: TaskSpec & { on?: "d" | "dx" | "dy" | "mx" | "my" | "r2" };
};

const snap = ([x, y]: V2): V2 => [Math.round(x), Math.round(y)];
const sgn = (v: number) => (v < 0 ? `− ${fmt(-v)}` : `+ ${fmt(v)}`);
/** "(x − 2)²", or just "x²" when the shift is 0 */
const sq = (name: string, h: number) => (h === 0 ? `${name}²` : `(${name} ${sgn(-h)})²`);
/** a number to be squared: negatives get brackets, (−4)² not −4² */
const par = (v: number) => (v < 0 ? `(${fmt(v)})` : fmt(v));
const TAU = Math.PI * 2;

/**
 * Distance as a hypotenuse. Drag two integer points A and B: the run Δx (slot 1) and rise Δy
 * (slot 2) are the legs of a right triangle whose hypotenuse is the distance d (slot 5).
 * `midpoint` shows M (slot 3) halfway along. `circle` draws the circle round A through B, showing
 * (x − h)² + (y − k)² = r² (slot 4); with it on, "Swing B round A" animates B once round the
 * circle, tracing it out. Props: a, b, circle, midpoint, title.
 * Task `on`: "d", "dx", "dy", "mx", "my" (midpoint coords), "r2" (d²).
 * Links: dx(1) dy(2) d(5) mid(3) circle(4).
 */
export function DistanceMidpoint({ a: a0 = [-3, -2], b: b0 = [3, 2], circle: c0 = false, midpoint: m0 = true, title = "Distance is a hypotenuse", task }: DistanceMidpointProps) {
  const [A, setA] = useState<V2>(a0);
  const [B, setB] = useState<V2>(b0);
  const [showC, setShowC] = useState(c0);
  const [showM, setShowM] = useState(m0);
  const [phi, setPhi] = useState<number | null>(null); // swing progress (radians), null = idle
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { dx: useLink("dx"), dy: useLink("dy"), d: useLink("d"), mid: useLink("mid"), circle: useLink("circle") };
  const dx = B[0] - A[0];
  const dy = B[1] - A[1];
  const d = dist(A, B);
  const M = midpoint(A, B);
  const value = { d, dx, dy, mx: M[0], my: M[1], r2: d * d }[task?.on ?? "d"];
  const done = useTask(task, value);
  const corner: V2 = [B[0], A[1]];
  const th0 = Math.atan2(dy, dx);
  useRaf(phi !== null, (dt) => setPhi((p) => (p === null || p + dt * 1.8 >= TAU ? null : p + dt * 1.8)));
  const swing = () => {
    setShowC(true);
    if (d === 0) return;
    if (!reduced) setPhi(0);
    announce(`B swings round A, always ${fmt(d, 3)} away: it traces a circle.`);
  };
  const trail: V2[] = phi === null ? [] : Array.from({ length: 61 }, (_, i) => {
    const t = th0 + (phi * i) / 60;
    return [A[0] + d * Math.cos(t), A[1] + d * Math.sin(t)];
  });

  const moved = (na: V2, nb: V2) => {
    const ddx = nb[0] - na[0];
    const ddy = nb[1] - na[1];
    const nd = Math.hypot(ddx, ddy);
    const nm = midpoint(na, nb);
    announce(`Across ${ddx}, up ${ddy}. Distance square root of ${ddx * ddx + ddy * ddy}, about ${fmt(nd, 3)}. Midpoint (${fmt(nm[0])}, ${fmt(nm[1])}).`);
  };
  const g = (l: { props: object }) => l.props as React.SVGProps<SVGGElement>;
  const w = (on: boolean, base: number) => (on ? base + 3 : base);

  return (
    <Frame
      title={title}
      desc={`A (${A}), B (${B}). Δx = ${dx}, Δy = ${dy}, distance = ${fmt(d, 3)}. Midpoint (${fmt(M[0])}, ${fmt(M[1])}).`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <Button pressed={showM} onClick={() => setShowM((v) => !v)}>Midpoint</Button>
            <Button pressed={showC} onClick={() => setShowC((v) => !v)}>Circle round A</Button>
            {showC && <Button pressed={phi !== null} onClick={swing}>Swing B round A</Button>}
          </div>
          <div className="w-full font-mono text-sm tabular-nums">
            <p>
              <span style={{ color: "var(--link-5)" }}>d</span> = √(<span style={{ color: "var(--link-1)" }}>{par(dx)}²</span> +{" "}
              <span style={{ color: "var(--link-2)" }}>{par(dy)}²</span>) = √{dx * dx + dy * dy} ≈ <span style={{ color: "var(--link-5)" }}>{fmt(d, 3)}</span>
            </p>
            {showM && (
              <p>
                <span style={{ color: "var(--link-3)" }}>M</span> = (({fmt(A[0])} + {fmt(B[0])})/2, ({fmt(A[1])} + {fmt(B[1])})/2) = <span style={{ color: "var(--link-3)" }}>({fmt(M[0])}, {fmt(M[1])})</span>
              </p>
            )}
            {showC && (
              <p style={{ color: "var(--link-4)" }}>
                {sq("x", A[0])} + {sq("y", A[1])} = {dx * dx + dy * dy}
              </p>
            )}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mx-auto w-full max-w-lg">
      <Plane view={{ x: [-7, 7], y: [-6, 6] }} square height={380}>
        {showC && (
          <g {...g(L.circle)}>
            <Circle center={A} radius={d} color="var(--link-4)" fillOpacity={0.06} weight={w(L.circle.on, 2)} strokeOpacity={phi === null ? 1 : 0.3} />
          </g>
        )}
        {trail.length > 1 && (
          <>
            <Polyline points={trail} color="var(--link-4)" weight={4} />
            <Point x={trail[trail.length - 1][0]} y={trail[trail.length - 1][1]} color="var(--accent)" />
          </>
        )}
        {dx !== 0 && (
          <g {...g(L.dx)}>
            <Line.Segment point1={A} point2={corner} color="var(--link-1)" weight={w(L.dx.on, 3)} />
            <Text x={(A[0] + B[0]) / 2} y={A[1]} attach={dy >= 0 ? "s" : "n"} size={13} color="var(--link-1)">
              {`Δx = ${fmt(dx)}`}
            </Text>
          </g>
        )}
        {dy !== 0 && (
          <g {...g(L.dy)}>
            <Line.Segment point1={corner} point2={B} color="var(--link-2)" weight={w(L.dy.on, 3)} />
            <Text x={B[0]} y={(A[1] + B[1]) / 2} attach={dx >= 0 ? "e" : "w"} size={13} color="var(--link-2)">
              {`Δy = ${fmt(dy)}`}
            </Text>
          </g>
        )}
        <g {...g(L.d)}>
          <Line.Segment point1={A} point2={B} color="var(--link-5)" weight={w(L.d.on, 3.5)} />
        </g>
        {showM && (
          <g {...g(L.mid)}>
            <Point x={M[0]} y={M[1]} color="var(--link-3)" />
            <Text x={M[0]} y={M[1]} attach={dx * dy >= 0 ? "nw" : "ne"} size={13} color="var(--link-3)">M</Text>
          </g>
        )}
        <MovablePoint point={A} constrain={(v) => snap(v as V2)} onMove={(p) => { const s = snap(p as V2); setA(s); moved(s, B); }} color="var(--ink)" />
        <MovablePoint point={B} constrain={(v) => snap(v as V2)} onMove={(p) => { const s = snap(p as V2); setB(s); moved(A, s); }} color="var(--accent)" />
        <Text x={A[0]} y={A[1]} attach="sw" size={14} color="var(--ink)">A</Text>
        <Text x={B[0]} y={B[1]} attach="ne" size={14} color="var(--ink)">B</Text>
      </Plane>
      </div>
    </Frame>
  );
}

export const demo: DistanceMidpointProps = {};
