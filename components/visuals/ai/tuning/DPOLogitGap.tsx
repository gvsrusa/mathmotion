"use client";
// @visual view
// @height 860
// Live Direct Preference Optimization of the instruction-tuned TinyGPT in a Web Worker
// (Rafailov et al. 2023). Shows, per training step, how far the policy has moved the chosen and
// the rejected answers from the frozen reference (log π/π_ref), their gap (the margin), the DPO
// loss curve −log σ(β·m) with the current point, and what the model now says to requests it never
// trained on. The "reckless" learning rate reproduces a known failure: both answers lose
// probability and the model drifts into nonsense (Pal et al. 2024).
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { logSigmoid } from "@/lib/ml/tuning";
import { preferencePairs } from "@/lib/ml/tuneData";
import { Pills } from "../aiKit";
import { LineChart, Stat, useTuneSession, useTuning } from "./tuneKit";

export type DPOLogitGapProps = {
  /** Starting β (default 1). */
  beta?: number;
  /** Learning rate (default 0.0001). */
  lr?: number;
  /** Training steps per run (default 60). */
  steps?: number;
  /** Show the loss-curve panel (default true). */
  curve?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "step", "margin" (mean log-ratio gap m, 1 dp), "kind" (% kind answers on
   * new requests, 0 dp), "odd" (% nonsense answers, 0 dp), "beta", "loss" (2 dp), "chosen" (mean
   * log π/π_ref of the chosen answers, 1 dp).
   */
  task?: TaskSpec & { on?: "step" | "margin" | "kind" | "odd" | "beta" | "loss" | "chosen" };
};

/**
 * DPOLogitGap — teach the instruction-tuned TinyGPT to be kind with DPO, live. Six training pairs
 * (same request: a kind answer ✓ and a grumpy one ✗). Press Train: each step raises
 * log π(✓)/π_ref(✓) (green) and lowers log π(✗)/π_ref(✗) (pink); their gap is the margin m
 * (accent). The loss −log σ(β·m) flattens once the gap is big enough, so β sets how far the model
 * is pushed. A meter samples answers to two requests the model never trained on. Break it with the
 * reckless learning rate. Links: "chosen" (2 green), "rejected" (4 pink), "margin" (5 accent),
 * "beta" (3 yellow), "ref" (1 blue: the frozen reference).
 */
export function DPOLogitGap({ beta: b0 = 1, lr: lr0 = 1e-4, steps = 60, curve = true, title = "Push the kind answer up, the grumpy one down (live DPO)", task }: DPOLogitGapProps) {
  const announce = useAnnounce();
  const t = useTuning(true);
  const ref = useMemo(() => (t.bundle ? t.bundle.sft(t.bundle.adapters.length - 1) : undefined), [t.bundle]);
  const [logBeta, setLogBeta] = useState(Math.log10(b0));
  const beta = Math.round(10 ** logBeta * 100) / 100;
  const [lr, setLr] = useState(lr0);
  const cfg = useMemo(() => ({ mode: "dpo" as const, rank: 4, where: "both" as const, layers: [0, 1], lr, beta, maxSteps: steps }), [lr, beta, steps]);
  const run = useTuneSession(ref, cfg);
  const s = run.snap;
  const lC = useLink("chosen"), lRj = useLink("rejected"), lM = useLink("margin"), lB = useLink("beta"), lRef = useLink("ref");
  const pairs = useMemo(() => preferencePairs("train"), []);

  const n = s?.chosen.length ?? 0;
  const ch = n ? s!.chosen[n - 1] : 0, rj = n ? s!.rejected[n - 1] : 0, m = ch - rj;
  const loss = n ? s!.loss[n - 1] : Math.log(2);
  const kind = s?.kind[s.kind.length - 1];
  const value = { step: s?.step ?? 0, margin: Math.round(m * 10) / 10, kind: kind ? Math.round(kind[1] * 100) : NaN, odd: kind ? Math.round(kind[2] * 100) : NaN, beta, loss: Math.round(loss * 100) / 100, chosen: Math.round(ch * 10) / 10 }[task?.on ?? "step"];
  const done = useTask(task, s ? value : NaN);

  const controls = (
    <>
      <PlayButton playing={run.playing} onToggle={() => { run.toggle(); announce(run.playing ? "Paused." : "DPO training started."); }} />
      <Button onClick={() => run.step(5)}>+5 steps</Button>
      <Button onClick={run.reset}>Reset</Button>
      <span className="contents" {...lB.props}>
        <Slider label="β" value={logBeta} min={-1.3} max={0.7} step={0.05} onChange={setLogBeta} format={(v) => fmt(10 ** v, 2)} color="var(--link-3)" />
      </span>
      <Pills label="learning rate" value={lr} options={[{ v: 1e-4, label: "careful" }, { v: 1e-3, label: "reckless" }]} onChange={setLr} />
      <span className="font-mono text-xs text-muted" aria-live="polite">{t.error ? `failed to load (${t.error})` : ref ? (run.threaded ? "live · Web Worker" : "live") : "loading TinyGPT…"}</span>
    </>
  );
  const desc = s
    ? `Step ${s.step} of ${s.maxSteps}, beta ${beta}. Chosen answers moved ${fmt(ch, 1)} nats from the reference, rejected ${fmt(rj, 1)}; margin ${fmt(m, 1)}; loss ${fmt(loss, 2)}. On new requests: ${kind ? `${fmt(kind[1] * 100, 0)}% kind, ${fmt(kind[2] * 100, 0)}% nonsense` : "not measured yet"}.`
    : "Loading the instruction-tuned TinyGPT.";

  // loss curve −log σ(β m) for m ∈ [−4/β.. 8/β] → draw on a fixed m range [−10, 30]
  const M0 = -10, M1 = 30;
  const X = (mm: number) => 30 + ((mm - M0) / (M1 - M0)) * 270;
  const lmax = -logSigmoid(beta * M0);
  const Y = (l: number) => 8 + (1 - Math.min(l, lmax) / lmax) * 80;
  const curvePath = Array.from({ length: 81 }, (_, k) => M0 + (k / 80) * (M1 - M0)).map((mm, k) => `${k ? "L" : "M"}${X(mm).toFixed(1)},${Y(-logSigmoid(beta * mm)).toFixed(1)}`).join("");
  const mClamped = Math.max(M0, Math.min(M1, m));

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <ul className="mb-3 grid gap-1 sm:grid-cols-2">
        {pairs.map((p) => (
          <li key={p.prompt} className="rounded-lg border border-line bg-surface-2 px-2 py-1 font-mono text-xs break-words">
            <span className="text-muted">you: {p.prompt}</span>
            <br />
            <span style={{ color: "var(--link-2)" }} {...lC.props}>✓ {p.chosen}</span> <span style={{ color: "var(--link-4)" }} {...lRj.props}>✗ {p.rejected}</span>
          </li>
        ))}
      </ul>
      <div className="grid gap-3 md:grid-cols-2">
        <div className="min-w-0">
          <LineChart
            label="Log-ratio of chosen and rejected answers against the reference, and their gap, per step"
            xMax={s?.maxSteps ?? steps}
            yLabel="log π/π_ref (nats)"
            zero
            series={[
              { values: (s?.chosen ?? []).map((v, i) => [i + 1, v]), color: "var(--link-2)", label: "✓ chosen" },
              { values: (s?.rejected ?? []).map((v, i) => [i + 1, v]), color: "var(--link-4)", label: "✗ rejected" },
              { values: (s?.chosen ?? []).map((v, i) => [i + 1, v - s!.rejected[i]]), color: "var(--accent)", label: "margin m = ✓ − ✗", dashed: true },
            ]}
          />
          <p className="mt-1 text-xs text-muted" {...lRef.props}>0 = same as the frozen reference (the instruction-tuned model).</p>
        </div>
        {curve && (
          <div className="min-w-0" {...lM.props}>
            <svg viewBox="0 0 310 112" className="w-full" role="img" aria-label={`DPO loss against the margin for beta ${beta}; current margin ${fmt(m, 1)}, loss ${fmt(loss, 2)}`}>
              <path d={`M30,8V88H300`} fill="none" stroke="var(--line)" />
              <path d={`M${X(0)},8V88`} stroke="var(--muted)" strokeDasharray="2 3" />
              <path d={curvePath} fill="none" stroke="var(--link-3)" strokeWidth={2} />
              <circle cx={X(mClamped)} cy={Y(-logSigmoid(beta * mClamped))} r={5} fill="var(--accent)" />
              <text x={X(0) + 3} y={100} fontSize={9} fill="var(--muted)">m = 0</text>
              <text x={300} y={100} textAnchor="end" fontSize={9} fill="var(--muted)">margin m →</text>
              <text x={300} y={40} textAnchor="end" fontSize={10} fill="var(--link-3)">loss = −log σ(β·m)</text>
            </svg>
            <div className="mt-1 grid grid-cols-3 gap-2">
              <Stat label="margin m" value={fmt(m, 1)} color="var(--accent)" />
              <Stat label="implicit reward gap β·m" value={fmt(beta * m, 1)} />
              <Stat label="loss" value={fmt(loss, 2)} />
            </div>
          </div>
        )}
      </div>
      <div className="mt-3">
        <p className="mb-1 text-xs text-muted">Answers to requests it never trained on (12 samples each check)</p>
        <div className="flex h-4 w-full overflow-hidden rounded bg-surface-2" aria-hidden="true">
          <span style={{ width: `${(kind?.[1] ?? 0) * 100}%`, background: "var(--link-2)" }} />
          <span style={{ width: `${(1 - (kind?.[1] ?? 0) - (kind?.[2] ?? 0)) * 100}%`, background: "var(--link-4)" }} />
          <span style={{ width: `${(kind?.[2] ?? 0) * 100}%`, background: "var(--muted)" }} />
        </div>
        <p className="mt-1 text-xs">
          <span style={{ color: "var(--link-2)" }}>kind {kind ? fmt(kind[1] * 100, 0) : "–"}%</span> · <span style={{ color: "var(--link-4)" }}>grumpy {kind ? fmt((1 - kind[1] - kind[2]) * 100, 0) : "–"}%</span> · <span className="text-muted">nonsense {kind ? fmt(kind[2] * 100, 0) : "–"}%</span>
        </p>
        <div className="mt-2 grid gap-2 sm:grid-cols-3">
          {(s?.samples ?? []).map((x) => (
            <div key={x.prompt} className="min-w-0 rounded-lg border border-line bg-surface-2 p-2 font-mono text-xs break-words">
              <div className="text-muted">you: {x.prompt}</div>
              <div className="mt-1 text-muted"><span className="mr-1 rounded bg-surface px-1 text-[10px] uppercase">before</span>{x.before}</div>
              <div className="mt-1"><span className="mr-1 rounded bg-surface px-1 text-[10px] text-accent uppercase">now</span>{x.after}</div>
            </div>
          ))}
        </div>
      </div>
    </Frame>
  );
}

export const demo: DPOLogitGapProps = { beta: 1 };
