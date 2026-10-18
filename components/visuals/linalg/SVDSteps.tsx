"use client";
// @visual view
// @height 660
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow, InfiniteLine, Label, MatrixChip, PolyLine, Stage, type P2 } from "./kit";
import { apply2, matMul, rot, svd2Rotations, type Mat } from "@/lib/math/linalg";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type SVDStepsProps = {
  title?: string;
  /** The 2×2 matrix A (rows), default [[1.5, 1], [0, 1]]. */
  matrix?: number[][];
  /** Show a b c d sliders (default true). */
  editable?: boolean;
  /** Starting progress 0–3 (0 = circle, 3 = finished ellipse). Default 0. */
  progress?: number;
  /** on: s1 | s2 (singular values) | ratio (σ₁/σ₂) | progress (0–3). */
  task?: TaskSpec & { on: "s1" | "s2" | "ratio" | "progress" };
};

const CAPTIONS = ["The unit circle and two special perpendicular arrows v₁, v₂.", "Vᵀ: rotate so v₁, v₂ lie on the axes.", "Σ: stretch along the axes by σ₁ and σ₂.", "U: rotate into place. The circle is now A's ellipse."];
const ease = (x: number) => (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2);

/**
 * Every 2×2 matrix is rotate → stretch → rotate: A = U Σ Vᵀ. The unit circle with the right
 * singular vectors v₁, v₂ (link "v", slot 1 blue) is rotated by Vᵀ, stretched by σ₁, σ₂ (link
 * "sigma", slot 5 accent), and rotated by U (link "u", slot 2 green) onto the ellipse A·circle
 * (dashed preview, always visible). If det A < 0 the stretch step includes a flip (σ₂ drawn
 * negative). Progress slider and step buttons scrub through the three stages.
 */
export function SVDSteps({ title = "Rotate, stretch, rotate", matrix = [[1.5, 1], [0, 1]], editable = true, progress = 0, task }: SVDStepsProps) {
  const [A, setA] = useState<Mat>(matrix.map((r) => [...r]));
  const [p, setP] = useState(progress);
  const [goal, setGoal] = useState(progress);
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  useRaf(playing, (dt) =>
    setP((x) => {
      const n = x + dt * 0.7;
      if (n >= goal) {
        setPlaying(false);
        return goal;
      }
      return n;
    }),
  );
  const { phiU, phiV, s1, s2 } = svd2Rotations(A);
  const k1 = ease(Math.min(1, Math.max(0, p)));
  const k2 = ease(Math.min(1, Math.max(0, p - 1)));
  const k3 = ease(Math.min(1, Math.max(0, p - 2)));
  const M = matMul(matMul(rot(phiU * k3), [[1 + (s1 - 1) * k2, 0], [0, 1 + (s2 - 1) * k2]]), rot(-phiV * k1));
  const stage = Math.min(3, Math.floor(p + 1e-9));
  const circle: P2[] = Array.from({ length: 73 }, (_, i) => {
    const a = (i / 72) * 2 * Math.PI;
    return apply2(M, [Math.cos(a), Math.sin(a)]);
  });
  const target: P2[] = Array.from({ length: 73 }, (_, i) => {
    const a = (i / 72) * 2 * Math.PI;
    return apply2(A, [Math.cos(a), Math.sin(a)]);
  });
  const v1: P2 = [Math.cos(phiV), Math.sin(phiV)];
  const v2: P2 = [-Math.sin(phiV), Math.cos(phiV)];
  const Mv1 = apply2(M, v1);
  const Mv2 = apply2(M, v2);
  const value = !task ? NaN : { s1, s2: Math.abs(s2), ratio: Math.abs(s2) > 1e-9 ? s1 / Math.abs(s2) : Infinity, progress: p }[task.on];
  const done = useTask(task, value);
  const set = (i: number, j: number, v: number) => setA((m) => m.map((r, ri) => r.map((x, ci) => (ri === i && ci === j ? v : x))));
  const go = (g: number) => {
    setGoal(g);
    if (g < p || reduced) setP(g);
    else setPlaying(true);
    announce(CAPTIONS[Math.min(3, Math.round(g))]);
  };
  const deg = (r: number) => `${fmt((r * 180) / Math.PI, 0)}°`;
  const anyRect = 3.2;

  return (
    <Frame
      title={title}
      desc={`${CAPTIONS[stage]} Singular values ${fmt(s1)} and ${fmt(Math.abs(s2))}.`}
      controls={
        <>
          <div className="flex w-full flex-wrap items-center gap-2">
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (playing) return setPlaying(false);
                if (p >= 3) setP(0);
                setGoal(3);
                if (reduced) setP(3);
                else setPlaying(true);
              }}
            />
            {[0, 1, 2, 3].map((n) => (
              <Button key={n} pressed={Math.abs(p - n) < 1e-6} onClick={() => go(n)}>
                {["circle", "1 · Vᵀ", "2 · Σ", "3 · U"][n]}
              </Button>
            ))}
          </div>
          <Slider label="progress" value={Number(p.toFixed(2))} min={0} max={3} step={0.01} onChange={(x) => { setPlaying(false); setP(x); setGoal(x); }} format={(x) => fmt(x, 2)} />
          {editable && (
            <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
              <Slider label="a" value={A[0][0]} min={-2} max={2} step={0.1} onChange={(v) => set(0, 0, v)} format={fmt} />
              <Slider label="b" value={A[0][1]} min={-2} max={2} step={0.1} onChange={(v) => set(0, 1, v)} format={fmt} />
              <Slider label="c" value={A[1][0]} min={-2} max={2} step={0.1} onChange={(v) => set(1, 0, v)} format={fmt} />
              <Slider label="d" value={A[1][1]} min={-2} max={2} step={0.1} onChange={(v) => set(1, 1, v)} format={fmt} />
            </div>
          )}
          <div className="flex w-full flex-wrap items-center gap-x-5 gap-y-1 font-mono text-sm tabular-nums" aria-live="polite">
            <MatrixChip m={A} name="A" colors={["var(--ink)", "var(--ink)"]} />
            <span style={{ color: "var(--link-1)" }}>V turns {deg(phiV)}</span>
            <span style={{ color: "var(--accent)" }}>
              σ₁ = {fmt(s1)}, σ₂ = {fmt(Math.abs(s2))}
              {s2 < -1e-9 ? " (with a flip)" : ""}
            </span>
            <span style={{ color: "var(--link-2)" }}>U turns {deg(phiU)}</span>
          </div>
          <p className="w-full text-sm text-muted">{CAPTIONS[stage]}</p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Stage R={anyRect} label={CAPTIONS[stage]}>
        <PolyLine pts={target} color="var(--ink)" width={1.5} dash="4 5" opacity={0.6} />
        {stage >= 2 && <InfiniteLine p={[0, 0]} d={apply2(rot(phiU * k3), [1, 0])} color="var(--accent)" width={1} dash="3 5" opacity={0.6} />}
        <PolyLine pts={circle} color="var(--accent)" width={3} link="sigma" />
        <Arrow to={Mv1} color={p >= 2.999 ? "var(--link-2)" : "var(--link-1)"} width={4} label={p >= 2.999 ? "σ₁u₁" : "v₁"} link={p >= 2.999 ? "u" : "v"} />
        <Arrow to={Mv2} color={p >= 2.999 ? "var(--link-2)" : "var(--link-1)"} width={4} label={p >= 2.999 ? "σ₂u₂" : "v₂"} link={p >= 2.999 ? "u" : "v"} />
        <Label at={[-anyRect + 0.1, anyRect - 0.3]} anchor="start" color="var(--muted)" size={12}>
          dashed = where A sends the circle
        </Label>
      </Stage>
    </Frame>
  );
}

export const demo: SVDStepsProps = { progress: 1.5 };
