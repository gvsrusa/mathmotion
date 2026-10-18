"use client";
// @visual view
// @height 620
import { useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../shared";
import { Arrow, Handle, InfiniteLine, Label, Seg, Stage, type P2 } from "./kit";
import { dot, gramSchmidtSteps, norm } from "@/lib/math/linalg";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type GramSchmidtStepsProps = {
  title?: string;
  /** First input vector (default [3, 1]). Draggable at step 0. */
  v1?: [number, number];
  /** Second input vector (default [2, 2.5]). */
  v2?: [number, number];
  /** Step to start on, 0–3 (default 0). */
  step?: number;
  /** on: step (current step 0–3) | dot (e₁·e₂, 0 when finished) | w2 (length of w₂ = v₂ − its shadow). */
  task?: TaskSpec & { on: "step" | "dot" | "w2" };
};

const STEPS = [
  "Two arrows, tilted any old way.",
  "Step 1: shrink v₁ to length 1. That is e₁.",
  "Step 2: subtract v₂'s shadow on e₁. What is left, w₂, stands at a right angle.",
  "Step 3: shrink w₂ to length 1. That is e₂. Done: e₁, e₂ are orthonormal.",
];

/**
 * Gram–Schmidt in the plane as four animated steps: v₁ (link "v1", slot 2) is normalised to e₁
 * (link "e1", slot 1 blue); the shadow of v₂ (link "v2", slot 4) on e₁ (link "proj", slot 5 accent)
 * is subtracted leaving w₂ ⟂ e₁ (link "w2", slot 3 yellow), which is normalised to e₂ (link "e2",
 * slot 1). Handles are draggable at step 0; arrow keys work too.
 */
export function GramSchmidtSteps({ title = "Straightening two arrows", v1: a0 = [3, 1], v2: b0 = [2, 2.5], step: s0 = 0, task }: GramSchmidtStepsProps) {
  const [v1, setV1] = useState<P2>(a0);
  const [v2, setV2] = useState<P2>(b0);
  const [step, setStep] = useState(s0);
  const [t, setT] = useState(1); // progress within the current step
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const shown = reduced ? 1 : t;
  useRaf(playing, (dt) =>
    setT((x) => {
      const n = x + dt * 0.9;
      if (n < 1) return n;
      if (step < 3) {
        setStep((s) => s + 1);
        return 0;
      }
      setPlaying(false);
      return 1;
    }),
  );

  const [s1, s2] = gramSchmidtSteps([v1, v2]);
  const e1 = (s1.e ?? [0, 0]) as P2;
  const pr = (s2.projections[0] ?? [0, 0]) as P2;
  const w2 = s2.w as P2;
  const e2 = (s2.e ?? [0, 0]) as P2;
  const L = (a: P2, b: P2, k: number): P2 => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
  const ease = (x: number) => (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2);
  const k = ease(shown);

  const first: P2 = step === 0 ? v1 : step === 1 ? L(v1, e1, k) : e1;
  const second: P2 = step <= 1 ? v2 : step === 2 ? L(v2, w2, k) : L(w2, e2, k);
  const finalDot = dot(first, second);
  const value = !task ? NaN : { step, dot: step === 3 && shown >= 1 ? dot(e1, e2) : finalDot, w2: norm(w2) }[task.on];
  const done = useTask(task, value);
  const dependent = !s2.e;

  const go = (n: number) => {
    setStep(n);
    setT(reduced ? 1 : 0);
    setPlaying(!reduced);
    announce(STEPS[n]);
  };

  return (
    <Frame
      title={title}
      desc={`${STEPS[step]} e₁ = (${fmt(e1[0])}, ${fmt(e1[1])}), e₂ = (${fmt(e2[0])}, ${fmt(e2[1])}).`}
      controls={
        <>
          <div className="flex w-full flex-wrap items-center gap-2">
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (playing) return setPlaying(false);
                if (step === 3 && t >= 1) {
                  setStep(1);
                  setT(0);
                } else if (step === 0) {
                  setStep(1);
                  setT(0);
                }
                setPlaying(true);
              }}
            />
            {[0, 1, 2, 3].map((n) => (
              <Button key={n} pressed={step === n} onClick={() => go(n)}>
                {n === 0 ? "start" : `step ${n}`}
              </Button>
            ))}
          </div>
          <p className="w-full text-sm" aria-live="polite">
            {dependent ? <span className="text-bad">v₂ lies on v₁&apos;s line: nothing is left after removing the shadow (dependent).</span> : STEPS[step]}
          </p>
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>e₁ = ({fmt(e1[0])}, {fmt(e1[1])})</span>
            {"   "}
            <span style={{ color: "var(--accent)" }}>shadow = (v₂·e₁)e₁ = {fmt(dot(v2, e1))}·e₁</span>
            {"   "}
            <span style={{ color: "var(--link-3)" }}>w₂ = ({fmt(w2[0])}, {fmt(w2[1])})</span>
            {"   "}
            angle between arrows = {fmt((Math.acos(Math.max(-1, Math.min(1, finalDot / (norm(first) * norm(second) || 1)))) * 180) / Math.PI, 1)}°
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Stage R={4} label={STEPS[step]}>
        <circle cx={0} cy={0} r={50} fill="none" stroke="var(--muted)" strokeDasharray="3 4" strokeOpacity={0.7} />
        {step >= 2 && <InfiniteLine p={[0, 0]} d={e1} color="var(--muted)" width={1.2} />}
        {step === 2 && (
          <>
            <Arrow to={pr} color="var(--accent)" width={5} opacity={1 - 0.6 * k} link="proj" />
            <Seg a={v2} b={pr} color="var(--accent)" width={1.5} dash="4 4" opacity={0.8} />
            <Arrow to={v2} color="var(--link-4)" width={2} dash="5 4" opacity={0.5} />
          </>
        )}
        {step === 1 && <Arrow to={v1} color="var(--link-2)" width={2} dash="5 4" opacity={0.5} />}
        <Arrow to={first} color={step === 0 ? "var(--link-2)" : "var(--link-1)"} width={4} label={step === 0 ? "v₁" : "e₁"} link={step === 0 ? "v1" : "e1"} />
        <Arrow
          to={second}
          color={step <= 1 ? "var(--link-4)" : step === 2 ? "var(--link-3)" : "var(--link-1)"}
          width={4}
          label={step <= 1 ? "v₂" : step === 2 ? "w₂" : "e₂"}
          link={step <= 1 ? "v2" : step === 2 ? "w2" : "e2"}
        />
        {step === 0 && (
          <>
            <Handle at={v1} onMove={setV1} label="Tip of v₁" color="var(--link-2)" snap={0.25} />
            <Handle at={v2} onMove={setV2} label="Tip of v₂" color="var(--link-4)" snap={0.25} />
          </>
        )}
        <Label at={[-3.85, 3.5]} anchor="start" color="var(--muted)" size={14}>
          dashed circle = length 1
        </Label>
      </Stage>
    </Frame>
  );
}

export const demo: GramSchmidtStepsProps = {};
