"use client";
// @visual view
// @height 660
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Arrow, InfiniteLine, PolyLine, Pt, Seg, Stage, type P2 } from "./kit";
import { makeCloud, pca2, varianceAlong } from "@/lib/math/linalg";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";

export type PCACloudProps = {
  title?: string;
  /** Number of points (default 60). */
  n?: number;
  /** Tilt of the cloud's long direction in degrees (default 30). Slider. */
  tilt?: number;
  /** Spread along the long and short directions (std devs), default [1.6, 0.5]. "spread" slider changes the short one. */
  spread?: [number, number];
  /** Random seed for reproducible clouds (default 7). */
  seed?: number;
  /** Starting angle (degrees) of your trial axis (default 100). */
  axis?: number;
  /** Show the principal axes from the start (default false: the learner hunts first). */
  showAxes?: boolean;
  /** on: captured (fraction of variance along your axis, 0–1) | explained (PC1 fraction) | angle (your axis, degrees). */
  task?: TaskSpec & { on: "captured" | "explained" | "angle" };
};

/**
 * Principal component analysis of a 2D point cloud. Turn a trial axis (link "axis", slot 3 yellow)
 * and watch the variance of the points' shadows on it; the maximum is PC1 (link "pc1", slot 5
 * accent), the leftover direction is PC2 (link "pc2", slot 1 blue), both drawn from the mean with
 * length 2σ along a 2σ ellipse. "Squash to 1D" projects every point onto the trial axis.
 */
export function PCACloud({ title = "Find the direction of most spread", n = 60, tilt: tilt0 = 30, spread = [1.6, 0.5], seed = 7, axis = 100, showAxes = false, task }: PCACloudProps) {
  const [tilt, setTilt] = useState(tilt0);
  const [short, setShort] = useState(spread[1]);
  const [theta, setTheta] = useState(axis);
  const [axes, setAxes] = useState(showAxes);
  const [flat, setFlat] = useState(false);
  const long = spread[0];
  const pts = useMemo(() => makeCloud(n, long, short, (tilt * Math.PI) / 180, seed, [0.3, -0.2]), [n, long, short, tilt, seed]);
  const pca = useMemo(() => pca2(pts), [pts]);
  const u: P2 = [Math.cos((theta * Math.PI) / 180), Math.sin((theta * Math.PI) / 180)];
  const vu = varianceAlong(pts, u);
  const total = pca.variances[0] + pca.variances[1];
  const captured = vu / total;
  const value = !task ? NaN : { captured, explained: pca.explained[0], angle: theta }[task.on];
  const done = useTask(task, value);
  const m = pca.mean;
  const [a1, a2] = pca.axes;
  const [l1, l2] = pca.variances.map((v) => 2 * Math.sqrt(Math.max(0, v)));
  const ellipse: P2[] = Array.from({ length: 61 }, (_, i) => {
    const t = (i / 60) * 2 * Math.PI;
    return [m[0] + a1[0] * l1 * Math.cos(t) + a2[0] * l2 * Math.sin(t), m[1] + a1[1] * l1 * Math.cos(t) + a2[1] * l2 * Math.sin(t)];
  });
  const projOn = (p: P2): P2 => {
    const k = (p[0] - m[0]) * u[0] + (p[1] - m[1]) * u[1];
    return [m[0] + k * u[0], m[1] + k * u[1]];
  };
  const pcAngle = ((Math.atan2(a1[1], a1[0]) * 180) / Math.PI + 180) % 180;

  return (
    <Frame
      title={title}
      desc={`Your axis at ${fmt(theta, 0)} degrees keeps ${fmt(captured * 100, 0)} percent of the spread. PC1 keeps ${fmt(pca.explained[0] * 100, 0)} percent.`}
      controls={
        <>
          <Slider label="your axis" value={theta} min={0} max={180} step={1} onChange={setTheta} format={(v) => `${v}°`} color="var(--link-3)" />
          <div className="flex w-full flex-wrap gap-2">
            <Button pressed={flat} onClick={() => setFlat((f) => !f)}>
              squash to 1D
            </Button>
            <Button pressed={axes} onClick={() => setAxes((a) => !a)}>
              show principal axes
            </Button>
          </div>
          <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
            <Slider label="tilt" value={tilt} min={-90} max={90} step={1} onChange={setTilt} format={(v) => `${v}°`} />
            <Slider label="thickness" value={short} min={0.05} max={1.6} step={0.05} onChange={setShort} format={fmt} />
          </div>
          <div className="w-full space-y-1 font-mono text-sm tabular-nums" aria-live="polite">
            <p style={{ color: "var(--link-3)" }}>
              spread along your axis: {fmt(vu)} of {fmt(total)} total = {fmt(captured * 100, 1)}%
            </p>
            {axes && (
              <p>
                <span style={{ color: "var(--accent)" }}>
                  PC1 at {fmt(pcAngle, 0)}°: λ₁ = {fmt(pca.variances[0])} ({fmt(pca.explained[0] * 100, 1)}%)
                </span>
                {"   "}
                <span style={{ color: "var(--link-1)" }}>
                  PC2: λ₂ = {fmt(pca.variances[1])} ({fmt(pca.explained[1] * 100, 1)}%)
                </span>
              </p>
            )}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Stage R={4.5} label="Scatter of points with a trial axis through their centre.">
        {axes && <PolyLine pts={ellipse} color="var(--muted)" width={1.2} dash="4 4" />}
        <InfiniteLine p={m} d={u} color="var(--link-3)" width={2.5} opacity={0.9} link="axis" />
        {pts.map((p, i) => {
          const q = projOn(p);
          return (
            <g key={i}>
              {flat && <Seg a={p} b={q} color="var(--link-3)" width={0.8} opacity={0.35} />}
              <Pt at={flat ? q : p} r={3.2} color={flat ? "var(--link-3)" : "var(--ink)"} />
              {flat && <Pt at={p} r={2} color="var(--muted)" />}
            </g>
          );
        })}
        {axes && (
          <>
            <Arrow from={m} to={[m[0] + a1[0] * l1, m[1] + a1[1] * l1]} color="var(--accent)" width={4} label="PC1" link="pc1" labelOffset={22} />
            <Arrow from={m} to={[m[0] + a2[0] * l2, m[1] + a2[1] * l2]} color="var(--link-1)" width={4} label="PC2" link="pc2" labelOffset={22} />
          </>
        )}
        <Pt at={m} r={5} color="var(--accent)" />
      </Stage>
    </Frame>
  );
}

export const demo: PCACloudProps = { showAxes: true };
