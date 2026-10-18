"use client";
// @visual view
// @height 600
import { useState } from "react";
import { Frame, Slider, fmt } from "../shared";
import { Arrow, Handle, InfiniteLine, Label, Pt, Ring, Stage, type P2 } from "./kit";
import { det2 } from "@/lib/math/linalg";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce } from "@/components/ui/Providers";

export type SpanGridProps = {
  title?: string;
  /** First generator u (default [2, 1]). Draggable, snaps to 0.5. */
  u?: [number, number];
  /** Second generator v (default [-1, 1]). */
  v?: [number, number];
  /** Starting coefficients of the combination c₁u + c₂v (default [1, 1]). */
  coeffs?: [number, number];
  /** Optional target point to reach with c₁u + c₂v (drawn as a ring). */
  target?: [number, number];
  /** Show the coefficient sliders and the combination arrow (default true). */
  combo?: boolean;
  /** Half-width of the view (default 5). */
  range?: number;
  /** on: c1 | c2 | det (det[u v]) | dim (dimension of the span: 0, 1 or 2) | dist (distance from c₁u + c₂v to target). */
  task?: TaskSpec & { on: "c1" | "c2" | "det" | "dim" | "dist" };
};

/**
 * Two arrows u (link "u", slot 2 green) and v (link "v", slot 4 pink) generate a grid: every
 * crossing is a combination c₁u + c₂v with whole-number coefficients, and sliders reach every
 * point in between (link "combo", slot 5 accent). Drag u onto v's line and the grid collapses to a
 * single line (link "span", slot 3 yellow): the vectors are dependent and the span is 1-dimensional.
 */
export function SpanGrid({
  title = "Two arrows build a grid",
  u: u0 = [2, 1],
  v: v0 = [-1, 1],
  coeffs = [1, 1],
  target,
  combo = true,
  range = 5,
  task,
}: SpanGridProps) {
  const [u, setU] = useState<P2>(u0);
  const [v, setV] = useState<P2>(v0);
  const [c, setC] = useState<[number, number]>(coeffs);
  const announce = useAnnounce();
  const d = det2([[u[0], v[0]], [u[1], v[1]]]);
  const zu = Math.hypot(...u) < 1e-9;
  const zv = Math.hypot(...v) < 1e-9;
  const dim = Math.abs(d) > 1e-9 ? 2 : zu && zv ? 0 : 1;
  const w: P2 = [c[0] * u[0] + c[1] * v[0], c[0] * u[1] + c[1] * v[1]];
  const dist = target ? Math.hypot(w[0] - target[0], w[1] - target[1]) : NaN;
  const value = !task ? NaN : { c1: c[0], c2: c[1], det: d, dim, dist }[task.on];
  const done = useTask(task, value);

  const say = (nu: P2, nv: P2) => {
    const nd = det2([[nu[0], nv[0]], [nu[1], nv[1]]]);
    announce(Math.abs(nd) > 1e-9 ? "Independent: the two arrows reach the whole plane." : "Dependent: both arrows lie on one line, so the span is only that line.");
  };

  const N = 12;
  const lines: { p: P2; d: P2 }[] = [];
  if (dim === 2)
    for (let k = -N; k <= N; k++) {
      lines.push({ p: [u[0] * k, u[1] * k], d: v });
      lines.push({ p: [v[0] * k, v[1] * k], d: u });
    }
  const spanDir: P2 | null = dim === 1 ? (zu ? v : u) : null;
  const status =
    dim === 2 ? "Independent → span = the whole plane (a basis!)" : dim === 1 ? "Dependent → span collapses to a line" : "Both zero → span is just the origin";

  return (
    <Frame
      title={title}
      desc={`u = (${fmt(u[0])}, ${fmt(u[1])}), v = (${fmt(v[0])}, ${fmt(v[1])}). ${status}.`}
      controls={
        <>
          {combo && (
            <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
              <Slider label="c₁" value={c[0]} min={-3} max={3} step={0.1} onChange={(x) => setC([x, c[1]])} format={fmt} color="var(--link-2)" />
              <Slider label="c₂" value={c[1]} min={-3} max={3} step={0.1} onChange={(x) => setC([c[0], x])} format={fmt} color="var(--link-4)" />
            </div>
          )}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            {combo && (
              <span style={{ color: "var(--accent)" }}>
                {fmt(c[0])}·<span style={{ color: "var(--link-2)" }}>u</span> + {fmt(c[1])}·<span style={{ color: "var(--link-4)" }}>v</span> = ({fmt(w[0])}, {fmt(w[1])})
              </span>
            )}
            {target && <span className="text-muted">{"  "}target ({fmt(target[0])}, {fmt(target[1])}), off by {fmt(dist)}</span>}
          </p>
          <p className={`w-full text-sm ${dim === 2 ? "text-ok" : "text-bad"}`}>{status}</p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Stage R={range} label={status}>
        {lines.map((l, i) => (
          <InfiniteLine key={i} p={l.p} d={l.d} color="var(--link-1)" width={1.1} opacity={0.5} />
        ))}
        {spanDir && <InfiniteLine p={[0, 0]} d={spanDir} color="var(--link-3)" width={4} opacity={0.85} link="span" />}
        {target && (
          <Ring at={target} />
        )}
        {combo && (
          <>
            <Arrow to={[c[0] * u[0], c[0] * u[1]]} color="var(--link-2)" width={2} dash="5 4" opacity={0.8} />
            <Arrow from={[c[0] * u[0], c[0] * u[1]]} to={w} color="var(--link-4)" width={2} dash="5 4" opacity={0.8} />
            <Arrow to={w} color="var(--accent)" width={4} link="combo" />
            <Pt at={w} color="var(--accent)" r={4} />
          </>
        )}
        <Arrow to={u} color="var(--link-2)" width={4} label="u" link="u" />
        <Arrow to={v} color="var(--link-4)" width={4} label="v" link="v" />
        <Handle at={u} snap={0.5} onMove={setU} onEnd={() => say(u, v)} label="Tip of arrow u" color="var(--link-2)" />
        <Handle at={v} snap={0.5} onMove={setV} onEnd={() => say(u, v)} label="Tip of arrow v" color="var(--link-4)" />
        <Label at={[-range + 0.2, range - 0.5]} anchor="start" color="var(--muted)" size={12}>
          det[u v] = {fmt(d)}
        </Label>
      </Stage>
    </Frame>
  );
}

export const demo: SpanGridProps = { target: [1, 3] };
