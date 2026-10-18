"use client";
// @visual view
import { useState } from "react";
import { Circle, MovablePoint, Point, Text, Vector, Line } from "mafs";
import { Button, Frame, fmt } from "./shared";
import { Plane } from "./Plane";
import { abs, c, mul } from "@/lib/math/complex";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type ComplexPlaneProps = {
  z?: [number, number];
  /** Multiplier w; default i (a quarter turn). Set movableW to let learners drag it. */
  w?: [number, number];
  movableW?: boolean;
  title?: string;
  task?: TaskSpec & { on: "re" | "im" | "angle" | "turns" };
};

// Snap float noise so a product on the negative real axis reads 180°, not −180°.
const angleOf = (z: { re: number; im: number }) => Math.round((Math.atan2(Math.abs(z.im) < 1e-9 ? 0 : z.im, z.re) * 180) / Math.PI);
// Snap a dragged point to a 1/k grid inside the view. Used as Mafs `constrain` too, so arrow keys
// step to the next grid point instead of being rounded back to where they started.
const grid = (v: [number, number], k: number): [number, number] => [
  Math.max(-5, Math.min(5, Math.round(v[0] * k) / k)),
  Math.max(-4, Math.min(4, Math.round(v[1] * k) / k)),
];
const show = (re: number, im: number) => `${fmt(re)} ${im < 0 ? "−" : "+"} ${fmt(Math.abs(im))}i`;

/** Drag z; see z·w. With w = i every product is a 90° turn. Links: "z", "w", "zw". */
export function ComplexPlane({ z: z0 = [2, 1], w: w0 = [0, 1], movableW = false, title = "Multiplying in the complex plane", task }: ComplexPlaneProps) {
  const [z, setZ] = useState<[number, number]>(z0);
  const [w, setW] = useState<[number, number]>(w0);
  const [turns, setTurns] = useState(0);
  const announce = useAnnounce();
  const zc = c(z[0], z[1]);
  const wc = c(w[0], w[1]);
  const p = mul(zc, wc);
  const isI = w[0] === 0 && w[1] === 1;
  const done = useTask(task, task?.on === "re" ? p.re : task?.on === "im" ? p.im : task?.on === "turns" ? turns : angleOf(p));
  const zL = useLink("z");
  const wL = useLink("w");
  const pL = useLink("zw");

  const timesW = () => {
    setZ([p.re, p.im]);
    setTurns((t) => t + 1);
    announce(`Multiplied by ${show(w[0], w[1])}. z is now ${show(p.re, p.im)}.`);
  };

  return (
    <Frame
      title={title}
      desc={`z = ${show(z[0], z[1])}, w = ${show(w[0], w[1])}, z times w = ${show(p.re, p.im)}. Length multiplies, angles add.`}
      controls={
        <>
          <Button onClick={timesW}>× {isI ? "i" : "w"}</Button>
          <Button
            onClick={() => {
              setZ(z0);
              setTurns(0);
            }}
          >
            Reset
          </Button>
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>z = {show(z[0], z[1])}</span>{" "}
            <span className="text-muted">
              (|z| {fmt(abs(zc))}, {angleOf(zc)}°)
            </span>{" "}
            <span style={{ color: "var(--accent)" }}>z·w = {show(p.re, p.im)}</span>{" "}
            <span className="text-muted">({angleOf(p)}°)</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plane view={{ x: [-5, 5], y: [-4, 4] }} height={360} square>
        <Text x={4.6} y={0.3} size={13} color="var(--muted)">Re</Text>
        <Text x={0.35} y={3.7} size={13} color="var(--muted)">Im</Text>
        <Circle center={[0, 0]} radius={abs(zc)} color="var(--muted)" fillOpacity={0} strokeStyle="dashed" weight={1} />
        <g {...(pL.props as React.SVGProps<SVGGElement>)}>
          <Vector tip={[p.re, p.im]} color="var(--accent)" weight={pL.on ? 5 : 3} />
          <Text x={p.re} y={p.im} attach="ne" size={14} color="var(--accent)">z·w</Text>
        </g>
        <g {...(zL.props as React.SVGProps<SVGGElement>)}>
          <Vector tip={z} color="var(--link-1)" weight={zL.on ? 5 : 3} />
          <Text x={z[0]} y={z[1]} attach={z[1] < 0 ? "se" : "nw"} attachDistance={22} size={14} color="var(--link-1)">z</Text>
        </g>
        {movableW ? (
          <g {...(wL.props as React.SVGProps<SVGGElement>)}>
            <Vector tip={w} color="var(--link-2)" weight={wL.on ? 4 : 2} opacity={0.7} />
            <Text x={w[0]} y={w[1]} attach="e" size={13} color="var(--link-2)">w</Text>
            <MovablePoint point={w} constrain={(v) => grid(v, 4)} onMove={(v) => setW(grid(v, 4))} color="var(--link-2)" />
          </g>
        ) : (
          <g {...(wL.props as React.SVGProps<SVGGElement>)}>
            <Point x={w[0]} y={w[1]} color="var(--link-2)" />
            <Text x={w[0]} y={w[1]} attach="w" attachDistance={12} size={13} color="var(--link-2)">{isI ? "i" : "w"}</Text>
          </g>
        )}
        <Line.Segment point1={[0, 0]} point2={[1, 0]} color="var(--muted)" opacity={0.6} />
        <MovablePoint
          point={z}
          constrain={(v) => grid(v, 2)}
          onMove={(v) => {
            const s = grid(v, 2);
            setZ(s);
            setTurns(0);
            announce(`z = ${show(s[0], s[1])}. z times w = ${show(mul(c(...s), wc).re, mul(c(...s), wc).im)}.`);
          }}
          color="var(--link-1)"
        />
      </Plane>
    </Frame>
  );
}

export const demo: ComplexPlaneProps = { movableW: true };
