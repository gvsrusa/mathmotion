"use client";
// @visual view
// @height 820
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { TOY, lrAt, toyRun, type SchedName } from "@/lib/ml/optim";
import { LineChart } from "./parts";

export type ScheduleLabProps = {
  /** Schedule shape: "constant", "step" (÷10 at ½ and ¾), "cosine", "linear" (decay to 0), "wsd" (warmup–stable–decay). Default "cosine". */
  schedule?: SchedName;
  /** Peak learning rate (default 0.5). */
  peak?: number;
  /** Warmup steps, 0–60 (default 20). */
  warmup?: number;
  /** Show the six "bowls" with their jiggling balls (default true). */
  bowls?: boolean;
  seed?: number;
  title?: string;
  /** on: "final" (mean loss over the last 10 steps; ∞ if training exploded), "peak", "warmup" */
  task?: TaskSpec & { on?: "final" | "peak" | "warmup" };
};

const T = 300;
const NAMES: Record<SchedName, string> = { constant: "Constant", step: "Step decay", cosine: "Cosine", linear: "Linear decay", wsd: "Warmup–stable–decay" };
const BW = 60;
const BH = 70;

/**
 * ScheduleLab — a learning-rate schedule drives a real (tiny) noisy training run. Top: the schedule η(t) over 300 steps
 * (pick the shape, the peak and the warmup length). Middle: six balls, one per weight, each in its own bowl (narrow
 * bowls = sharp directions, wide = flat), jiggling with gradient noise as the run plays. Bottom: the loss on a log scale,
 * live, against a dashed ghost of your previous try. Too big a start without warmup makes the balls fly out of their
 * bowls; a constant rate leaves them jiggling; decaying the rate lets them settle. Model: noisy SGD on
 * Σ λᵢθᵢ²/2 + γ/4 Σ θᵢ⁴ (λ from 1 to 0.02), gradient noise σ = 0.1. Links: "eta" (2 green, the schedule), "loss"
 * (5 accent, the loss curve), "warm" (3 yellow, the warmup region), "noise" (4 pink, the balls' jiggle).
 */
export function ScheduleLab({ schedule = "cosine", peak: p0 = 0.5, warmup: w0 = 20, bowls = true, seed: s0 = 3, title = "Schedule lab: slow down to land", task }: ScheduleLabProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [name, setName] = useState<SchedName>(schedule);
  const [peak, setPeak] = useState(p0);
  const [warmup, setWarmup] = useState(w0);
  const [seed, setSeed] = useState(s0);
  const [t, setT] = useState(reduced ? T : 0);
  const [playing, setPlaying] = useState(!reduced);
  const [ghost, setGhost] = useState<{ label: string; loss: number[] } | null>(null);
  const acc = useRef(0);
  const lE = useLink("eta");
  const lL = useLink("loss");
  const lW = useLink("warm");
  const lN = useLink("noise");
  const sched = useMemo(() => ({ name, peak, warmup, T }), [name, peak, warmup]);
  const run = useMemo(() => toyRun(sched, seed), [sched, seed]);
  const lrs = useMemo(() => Array.from({ length: T }, (_, k) => lrAt(sched, k)), [sched]);
  const end = run.loss.length - 1;
  const tt = Math.min(t, end);
  const tail = run.loss.slice(-10);
  const final = run.diverged ? Infinity : tail.reduce((a, v) => a + v, 0) / tail.length;
  const value = task?.on === "peak" ? peak : task?.on === "warmup" ? warmup : final;
  const done = useTask(task, value);
  const label = `${NAMES[name]}, peak ${fmt(peak, 2)}, warmup ${warmup}`;

  useRaf(playing && tt < (run.diverged ? end : T), (dt) => {
    acc.current += dt * 180;
    if (acc.current >= 1) {
      const n = Math.floor(acc.current);
      acc.current -= n;
      setT((v) => {
        const nv = Math.min(run.diverged ? end : T, v + n);
        if (nv >= end && run.diverged) announce(`Training exploded at step ${end}.`);
        return nv;
      });
    }
  });
  const change = (fn: () => void) => {
    if (!run.diverged || end > 3) setGhost({ label, loss: run.loss });
    fn();
    setT(reduced ? T : 0);
    setPlaying(!reduced);
  };
  const th = run.trace[Math.min(tt, run.trace.length - 1)];
  const flying = run.diverged && tt >= end;

  return (
    <Frame
      title={title}
      desc={`${label}. ${run.diverged ? `Training exploded at step ${end}.` : `Final loss ${fmt(final, 4)}.`}${ghost ? ` Previous try (${ghost.label}): ${fmt(ghost.loss.slice(-10).reduce((a, v) => a + v, 0) / Math.min(10, ghost.loss.length), 4)}.` : ""}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Schedule">
            {(Object.keys(NAMES) as SchedName[]).map((n) => (
              <Button key={n} pressed={name === n} onClick={() => change(() => setName(n))}>
                {NAMES[n]}
              </Button>
            ))}
          </div>
          <Slider label="peak η" value={peak} min={0.05} max={0.8} step={0.05} onChange={(v) => change(() => setPeak(v))} format={(v) => fmt(v, 2)} color="var(--link-2)" />
          <Slider label="warmup steps" value={warmup} min={0} max={60} step={5} onChange={(v) => change(() => setWarmup(v))} color="var(--link-3)" />
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing && tt < T} onToggle={() => (tt >= end ? (setT(0), setPlaying(true)) : setPlaying(!playing))} />
            <Button onClick={() => change(() => setSeed(seed + 1))}>New noise</Button>
          </div>
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            step {tt} · η = {fmt(lrs[Math.min(tt, T - 1)], 3)} ·{" "}
            {run.diverged ? (
              <span style={{ color: "var(--bad)" }}>exploded at step {end}</span>
            ) : (
              <span style={{ color: "var(--link-5)" }}>loss {fmt(run.loss[tt], 4)}{tt >= T ? ` · final ${fmt(final, 4)}` : ""}</span>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-3 md:grid-cols-2">
        <div {...lE.props}>
          <p className="mb-1 font-mono text-xs text-muted">learning rate η(t)</p>
          <div className="relative">
            <LineChart label={`Schedule: ${label}`} series={[{ label: "η", pts: lrs, color: "var(--link-2)", width: lE.on ? 4 : 2.5 }]} xMax={T} yMin={0} yMax={0.8} marker={tt} yLabel="η" height={130} legend={false} />
            {warmup > 0 && <div {...lW.props} className="pointer-events-auto absolute top-2 bottom-7 rounded-sm" style={{ left: `${(44 / 360) * 100}%`, width: `${((warmup / T) * 308 / 360) * 100}%`, background: "var(--link-3)", opacity: lW.on ? 0.35 : 0.15 }} aria-hidden="true" />}
          </div>
        </div>
        <div {...lL.props}>
          <p className="mb-1 font-mono text-xs text-muted">loss (log scale)</p>
          <LineChart
            label={`Loss curve. ${run.diverged ? "Exploded." : `Final ${fmt(final, 4)}.`}`}
            series={[
              ...(ghost ? [{ label: `previous: ${ghost.label}`, pts: ghost.loss, color: "var(--link-1)", dash: "5 4", width: 1.5 }] : []),
              { label: "this run", pts: run.loss.slice(0, tt + 1), color: "var(--link-5)", width: lL.on ? 4 : 2.5 },
            ]}
            xMax={T}
            log
            yMin={3e-4}
            yMax={300}
            marker={tt}
            height={130}
          />
        </div>
      </div>
      {bowls && (
        <div {...lN.props}>
          <p className="mt-3 mb-1 font-mono text-xs text-muted">six weights, six bowls (narrow = sharp direction, wide = flat)</p>
          <svg viewBox={`0 0 ${BW * 6} ${BH}`} className="w-full max-w-xl" role="img" aria-label={`Six balls in six bowls. ${flying ? "They have flown out." : "Each ball is one weight jiggling with noise."}`}>
            {TOY.lambdas.map((lam, i) => {
              const f = (v: number) => 0.5 * lam * v * v + 0.25 * TOY.gamma * v ** 4;
              const xs = (v: number) => i * BW + BW / 2 + (v / 3) * (BW / 2 - 4);
              const ys = (v: number) => BH - 6 - Math.min(BH - 12, (f(v) / 8.55) * (BH - 12));
              let d = "";
              for (let k = -30; k <= 30; k++) d += `${d ? "L" : "M"}${xs(k / 10).toFixed(1)} ${ys(k / 10).toFixed(1)}`;
              const v = Math.max(-3, Math.min(3, th[i]));
              return (
                <g key={i}>
                  <path d={d} fill="none" stroke="var(--muted)" strokeWidth={1.4} />
                  <circle cx={xs(v)} cy={flying ? 4 : ys(v) - 5} r={4.5} fill={flying ? "var(--bad)" : "var(--link-4)"} />
                </g>
              );
            })}
          </svg>
        </div>
      )}
    </Frame>
  );
}

export const demo: ScheduleLabProps = {};
