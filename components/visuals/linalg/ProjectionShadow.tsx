"use client";
// @visual view
// @height 600
import { useState } from "react";
import { Frame, fmt } from "../shared";

const fp = (x: number) => (x < 0 ? `(${fmt(x)})` : fmt(x));
import { Arrow, Handle, InfiniteLine, Label, PolyLine, Seg, Stage, type P2 } from "./kit";
import { angleBetween, dot, norm, proj } from "@/lib/math/linalg";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce } from "@/components/ui/Providers";

export type ProjectionShadowProps = {
  title?: string;
  /** Direction u that defines the line (default [3, 1]). Draggable. */
  u?: [number, number];
  /** Vector v whose shadow is cast (default [1, 2.5]). Draggable. */
  v?: [number, number];
  /** Draw "sunlight" rays perpendicular to the line (default true). */
  light?: boolean;
  /** Half-width of view (default 4). */
  range?: number;
  /** on: dot (u·v) | comp (signed shadow length v·u/|u|) | angle (degrees between u and v) | perp (length of v − proj). */
  task?: TaskSpec & { on: "dot" | "comp" | "angle" | "perp" };
};

/**
 * The projection of v onto the line through u is v's shadow when light falls straight down onto
 * that line. Shows u (link "u", slot 2), v (link "v", slot 4), the shadow p = (v·u / u·u) u (link
 * "proj", slot 5 accent), the leftover v − p at a right angle (link "perp", slot 1 blue) and the
 * angle θ (link "theta", slot 3). Readouts: u·v = |u||v|cos θ.
 */
export function ProjectionShadow({ title = "A vector's shadow on a line", u: u0 = [3, 1], v: v0 = [1, 2.5], light = true, range = 4, task }: ProjectionShadowProps) {
  const [u, setU] = useState<P2>(u0);
  const [v, setV] = useState<P2>(v0);
  const announce = useAnnounce();
  const p = proj(v, u) as P2;
  const r: P2 = [v[0] - p[0], v[1] - p[1]];
  const d = dot(u, v);
  const nu = norm(u);
  const comp = nu > 1e-9 ? d / nu : NaN;
  const ang = (angleBetween(u, v) * 180) / Math.PI;
  const value = !task ? NaN : { dot: d, comp, angle: ang, perp: norm(r) }[task.on];
  const done = useTask(task, value);

  // right-angle marker at p
  const uh: P2 = nu > 1e-9 ? [u[0] / nu, u[1] / nu] : [1, 0];
  const nr = norm(r);
  const rh: P2 = nr > 1e-9 ? [r[0] / nr, r[1] / nr] : [-uh[1], uh[0]];
  const k = 0.22;
  const sq: P2[] = [
    [p[0] + rh[0] * k, p[1] + rh[1] * k],
    [p[0] + rh[0] * k - uh[0] * k * Math.sign(comp || 1), p[1] + rh[1] * k - uh[1] * k * Math.sign(comp || 1)],
    [p[0] - uh[0] * k * Math.sign(comp || 1), p[1] - uh[1] * k * Math.sign(comp || 1)],
  ];
  // angle arc
  const a0 = Math.atan2(u[1], u[0]);
  const a1 = Math.atan2(v[1], v[0]);
  let da = a1 - a0;
  while (da > Math.PI) da -= 2 * Math.PI;
  while (da < -Math.PI) da += 2 * Math.PI;
  const arc: P2[] = Array.from({ length: 21 }, (_, i) => {
    const a = a0 + (da * i) / 20;
    return [0.7 * Math.cos(a), 0.7 * Math.sin(a)];
  });
  const sign = Math.abs(d) < 1e-9 ? "zero: perpendicular, no shadow" : d > 0 ? "positive: shadow points along u" : "negative: shadow points against u";

  return (
    <Frame
      title={title}
      desc={`u·v = ${fmt(d)}, angle ${fmt(ang, 0)} degrees. The shadow of v on u's line has signed length ${fmt(comp)}.`}
      controls={
        <div className="w-full space-y-1 font-mono text-sm tabular-nums" aria-live="polite">
          <p>
            <span style={{ color: "var(--link-2)" }}>u</span>·<span style={{ color: "var(--link-4)" }}>v</span> = {fmt(u[0])}·{fp(v[0])} + {fp(u[1])}·{fp(v[1])} ={" "}
            <b>{fmt(d)}</b> <span className="text-muted">({sign})</span>
          </p>
          <p>
            |u| = {fmt(nu)}, |v| = {fmt(norm(v))}, <span style={{ color: "var(--link-3)" }}>θ = {fmt(ang, 1)}°</span>, |u||v|cos θ = {fmt(nu * norm(v) * Math.cos((ang * Math.PI) / 180))}
          </p>
          <p>
            <span style={{ color: "var(--accent)" }}>shadow p = (u·v / u·u)·u = {fmt(nu > 1e-9 ? d / (nu * nu) : 0)}·u = ({fmt(p[0])}, {fmt(p[1])})</span>
            <span style={{ color: "var(--link-1)" }}>{"  "}|v − p| = {fmt(nr)}</span>
          </p>
        </div>
      }
    >
      <TaskBanner task={task} done={done} />
      <Stage R={range} label={`Projection of v onto the line through u, signed length ${fmt(comp)}.`}>
        <InfiniteLine p={[0, 0]} d={u} color="var(--muted)" width={1.5} opacity={0.8} />
        {light &&
          nr > 0.05 &&
          [-2.4, -1.2, 1.2, 2.4].map((s) => {
            const base: P2 = [p[0] + uh[0] * s, p[1] + uh[1] * s];
            return <Seg key={s} a={[base[0] + rh[0] * 3, base[1] + rh[1] * 3]} b={base} color="var(--link-3)" width={1} dash="2 6" opacity={0.6} />;
          })}
        <PolyLine pts={arc} color="var(--link-3)" width={2} link="theta" />
        {nr > 0.05 && <PolyLine pts={sq} color="var(--muted)" width={1.5} />}
        <Seg a={v} b={p} color="var(--link-1)" width={2.5} dash="6 4" link="perp" />
        <Arrow to={p} color="var(--accent)" width={6} link="proj" />
        <Arrow to={u} color="var(--link-2)" width={3.5} label="u" link="u" />
        <Arrow to={v} color="var(--link-4)" width={3.5} label="v" link="v" />
        <Label at={[p[0], p[1]]} dy={22} color="var(--accent)" size={13}>
          p
        </Label>
        <Handle at={u} onMove={setU} onEnd={() => announce(`u·v = ${fmt(dot(u, v))}`)} label="Tip of u" color="var(--link-2)" snap={0.25} />
        <Handle at={v} onMove={setV} onEnd={() => announce(`u·v = ${fmt(dot(u, v))}`)} label="Tip of v" color="var(--link-4)" snap={0.25} />
      </Stage>
    </Frame>
  );
}

export const demo: ProjectionShadowProps = {};
