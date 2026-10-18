"use client";
// @visual view
// @height 640
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Arrow, Handle, InfiniteLine, Label, Stage, type P2 } from "./kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce } from "@/components/ui/Providers";

const fp = (x: number) => (x < 0 ? `(${fmt(x)})` : fmt(x));

export type DualLevelLinesProps = {
  title?: string;
  /** The covector α = (α₁, α₂): α(v) = α₁v₁ + α₂v₂ (default [1, 0.5]). Sliders. */
  alpha?: [number, number];
  /** The vector v being measured (default [2, 1]). Draggable. */
  v?: [number, number];
  /** Second vector w; adds the v + w arrow to show α(v + w) = α(v) + α(w). */
  w?: [number, number];
  /** Show the arrow perpendicular to the stack (the direction α increases fastest). Default false. */
  showNormal?: boolean;
  /** Half-width of view (default 4). */
  range?: number;
  /** on: value (α(v)) | a1 | a2 | crossed (whole lines crossed going from 0 to v). */
  task?: TaskSpec & { on: "value" | "a1" | "a2" | "crossed" };
};

/**
 * A covector (dual vector) drawn as a stack of parallel level lines α(x) = k, k ∈ ℤ (link "alpha",
 * slot 5 accent). It measures a vector v (link "v", slot 1 blue) by counting how many lines the
 * arrow pierces: α(v) (read out in slot 3 yellow). Denser stacks give bigger numbers; arrows
 * along the lines get 0. With `w`, the arrows w (slot 2) and v + w (slot 4) show linearity.
 */
export function DualLevelLines({ title = "A covector is a stack of lines", alpha = [1, 0.5], v: v0 = [2, 1], w: w0, showNormal = false, range = 4, task }: DualLevelLinesProps) {
  const [a, setA] = useState<[number, number]>(alpha);
  const [v, setV] = useState<P2>(v0);
  const [w, setW] = useState<P2 | undefined>(w0);
  const [normal, setNormal] = useState(showNormal);
  const announce = useAnnounce();
  const ev = (x: P2) => a[0] * x[0] + a[1] * x[1];
  const val = ev(v);
  const crossed = Math.floor(Math.abs(val) + 1e-9);
  const value = !task ? NaN : { value: val, a1: a[0], a2: a[1], crossed }[task.on];
  const done = useTask(task, value);
  const na = Math.hypot(...a);
  const dir: P2 = [-a[1], a[0]]; // lines run along this direction
  const kMax = Math.ceil(na * range * 1.5);
  const ks = na < 1e-9 ? [] : Array.from({ length: 2 * kMax + 1 }, (_, i) => i - kMax);
  const base = (k: number): P2 => [(a[0] * k) / (na * na), (a[1] * k) / (na * na)];
  const vw: P2 | null = w ? [v[0] + w[0], v[1] + w[1]] : null;

  return (
    <Frame
      title={title}
      desc={`α = (${fmt(a[0])}, ${fmt(a[1])}). v = (${fmt(v[0])}, ${fmt(v[1])}) pierces ${crossed} lines: α(v) = ${fmt(val)}.`}
      controls={
        <>
          <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
            <Slider label="α₁" value={a[0]} min={-2} max={2} step={0.1} onChange={(x) => setA([x, a[1]])} format={fmt} color="var(--accent)" />
            <Slider label="α₂" value={a[1]} min={-2} max={2} step={0.1} onChange={(x) => setA([a[0], x])} format={fmt} color="var(--accent)" />
          </div>
          <div className="flex w-full flex-wrap gap-2">
            <Button pressed={normal} onClick={() => setNormal((x) => !x)}>
              show steepest direction
            </Button>
            <Button pressed={!!w} onClick={() => setW((x) => (x ? undefined : [1, -1.5]))}>
              add a second vector w
            </Button>
          </div>
          <div className="w-full space-y-1 font-mono text-sm tabular-nums" aria-live="polite">
            <p>
              <span style={{ color: "var(--link-3)" }}>
                α(v) = {fmt(a[0])}·{fp(v[0])} + {fp(a[1])}·{fp(v[1])} = <b>{fmt(val)}</b>
              </span>
              <span className="text-muted">{"  "}(v crosses {crossed} whole line{crossed === 1 ? "" : "s"})</span>
            </p>
            {w && vw && (
              <p className="text-muted">
                α(w) = {fmt(ev(w))}, α(v + w) = {fmt(ev(vw))} = α(v) + α(w) ✓
              </p>
            )}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Stage R={range} grid={false} label="Parallel level lines, numbered, with an arrow crossing them.">
        {ks.map((k) => (
          <InfiniteLine key={k} p={base(k)} d={dir} color="var(--accent)" width={k === 0 ? 2.5 : 1.6} opacity={k === 0 ? 0.9 : 0.6} link="alpha" />
        ))}
        {ks
          .filter((k) => {
            const p = base(k);
            return Math.abs(p[0]) < range - 0.3 && Math.abs(p[1]) < range - 0.3 && k !== 0;
          })
          .map((k) => {
            const p = base(k);
            const off = 0.28 / (na || 1);
            return (
              <Label key={`l${k}`} at={[p[0] + dir[0] * off * 3 + 0.05, p[1] + dir[1] * off * 3 + 0.05]} color="var(--accent)" size={14}>
                {k}
              </Label>
            );
          })}
        {normal && na > 1e-9 && <Arrow to={a} color="var(--accent)" width={2} dash="4 4" label="α♯" />}
        {w && vw && (
          <>
            <Arrow to={w} color="var(--link-2)" width={3} label="w" />
            <Arrow from={v} to={vw} color="var(--link-2)" width={1.5} dash="4 4" opacity={0.6} />
            <Arrow to={vw} color="var(--link-4)" width={3} label="v+w" />
            <Handle at={w} onMove={setW} label="Tip of w" color="var(--link-2)" snap={0.25} />
          </>
        )}
        <Arrow to={v} color="var(--link-1)" width={4} label="v" link="v" />
        <Handle at={v} onMove={setV} onEnd={() => announce(`α(v) = ${fmt(ev(v))}`)} label="Tip of v" color="var(--link-1)" snap={0.25} />
        <Label at={[-range + 0.15, range - 0.45]} anchor="start" color="var(--link-3)" size={14}>
          α(v) = {fmt(val)}
        </Label>
      </Stage>
    </Frame>
  );
}

export const demo: DualLevelLinesProps = { w: [1, -1.5] };
