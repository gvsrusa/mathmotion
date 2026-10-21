"use client";
// @visual view
// @height 760
// Live LoRA fine-tuning of the real TinyGPT in a Web Worker: the frozen model learns Dot's habit
// (every hero is named "dot" and every story ends "dot did a happy flip!") through a rank-r update
// ΔW = B·A on chosen matrices of the last block. Shows trainable numbers, the new-habit loss and the
// old-story loss (forgetting), and before/after completions. LoRA: Hu et al. 2021.
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { Pills } from "../aiKit";
import { ModelStatus, useTinyGPT } from "../gptKit";
import { adapterParamCount } from "@/lib/ml/tuning";
import { targetsFor, type Where } from "@/lib/ml/tuneSession";
import { dotStyle } from "@/lib/ml/tuneData";
import { Highlight, LineChart, Stat, useTuneSession } from "./tuneKit";

export type TuneTinyGPTProps = {
  /** LoRA rank r (default 4). */
  rank?: number;
  /** Which matrices of the last block get adapters: "attn" (W_q, W_v, as in Hu et al.), "mlp" (W_1, W_2) or "both" (default). */
  where?: Where;
  /** Learning rate (default 0.003). */
  lr?: number;
  /** Mix old-style stories into every batch (default false). */
  replay?: boolean;
  /** Training steps per run (default 150). */
  steps?: number;
  /** Which controls to show (default all). */
  knobs?: ("rank" | "where" | "lr" | "replay")[];
  /** Show the ΔW = B·A shape strip (default true). */
  shapes?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "step" (training steps done), "dot" (how many of the 3 test stories now
   * name the hero dot), "newLoss" / "oldLoss" (latest losses, nats per character, 2 dp), "rank",
   * "params" (trainable numbers), "forgetting" (old-story loss now minus at the start, 2 dp).
   */
  task?: TaskSpec & { on?: "step" | "dot" | "newLoss" | "oldLoss" | "rank" | "params" | "forgetting" };
};

const LR_OPTIONS = [
  { v: 0.003, label: "gentle" },
  { v: 0.01, label: "fast" },
  { v: 0.08, label: "reckless" },
];

/**
 * TuneTinyGPT — fine-tune the real 106k-weight TinyGPT live with LoRA. Press Train: a Web Worker runs
 * Adam on the low-rank factors only (the model stays frozen), every 10 steps re-samples three test
 * stories ("before" in grey, "after" in ink, "dot" highlighted) and measures two losses: the new
 * habit (accent) and old-style stories (blue dashed — rising = forgetting). Knobs: rank r (1–16),
 * where (attention W_q, W_v / MLP / both), learning rate (gentle, fast, reckless = break it),
 * replay (mix old stories in). Links: "W" (1 blue: frozen weights), "B" (2 green), "A" (3 yellow),
 * "delta" (5 accent: ΔW and the new habit), "rank" (4 pink), "old" (1 blue: old-story loss).
 */
export function TuneTinyGPT({ rank: r0 = 4, where: w0 = "both", lr: lr0 = 0.003, replay: rp0 = false, steps = 150, knobs = ["rank", "where", "lr", "replay"], shapes = true, title = "Teach TinyGPT a new habit (live LoRA)", task }: TuneTinyGPTProps) {
  const announce = useAnnounce();
  const gpt = useTinyGPT(true);
  const [rank, setRank] = useState(r0);
  const [where, setWhere] = useState<Where>(w0);
  const [lr, setLr] = useState(lr0);
  const [replay, setReplay] = useState(rp0);
  const cfg = useMemo(() => ({ mode: "sft" as const, rank, where, lr, replay, maxSteps: steps }), [rank, where, lr, replay, steps]);
  const run = useTuneSession(gpt.model, cfg);
  const s = run.snap;
  const lW = useLink("W"), lB = useLink("B"), lA = useLink("A"), lD = useLink("delta"), lR = useLink("rank"), lO = useLink("old");

  const total = s?.total ?? 106304;
  const trainable = s?.trainable ?? adapterParamCount({ dModel: 64, dFF: 256 }, targetsFor(where, [1]), rank);
  const ev = s?.evals ?? [];
  const lastEv = ev[ev.length - 1];
  const dotCount = s ? s.samples.filter((x) => /^dot\b/.test(x.after)).length : 0;
  const forgetting = lastEv && ev[0] ? lastEv[2] - ev[0][2] : 0;
  const value = { step: s?.step ?? 0, dot: dotCount, newLoss: lastEv ? Math.round(lastEv[1] * 100) / 100 : NaN, oldLoss: lastEv ? Math.round(lastEv[2] * 100) / 100 : NaN, rank, params: trainable, forgetting: Math.round(forgetting * 100) / 100 }[task?.on ?? "step"];
  const done = useTask(task, s ? value : NaN);
  const cards = useMemo(() => dotStyle(2, 5).map((x) => x.trim()), []);

  const say = (msg: string) => announce(msg);
  const controls = (
    <>
      <PlayButton playing={run.playing} onToggle={() => { run.toggle(); say(run.playing ? "Paused training." : "Training started."); }} />
      <Button onClick={() => run.step(10)}>+10 steps</Button>
      <Button onClick={run.reset}>Reset</Button>
      {knobs.includes("rank") && (
        <span className="contents" {...lR.props}>
          <Slider label="rank r" value={rank} min={1} max={16} onChange={setRank} color="var(--link-4)" />
        </span>
      )}
      {knobs.includes("where") && <Pills label="adapt" value={where} options={[{ v: "attn", label: "attention (q, v)" }, { v: "mlp", label: "MLP" }, { v: "both", label: "both" }]} onChange={setWhere} />}
      {knobs.includes("lr") && <Pills label="learning rate" value={lr} options={LR_OPTIONS} onChange={setLr} />}
      {knobs.includes("replay") && <Button pressed={replay} onClick={() => setReplay((x) => !x)}>Mix in old stories</Button>}
      <ModelStatus state={gpt} />
    </>
  );

  const desc = s
    ? `Step ${s.step} of ${s.maxSteps}. Training ${trainable} of ${total} numbers (rank ${rank}). New-habit loss ${lastEv ? fmt(lastEv[1], 2) : "–"}, old-story loss ${lastEv ? fmt(lastEv[2], 2) : "–"}. ${dotCount} of 3 test stories now name the hero dot.${s.diverged ? " Training blew up." : ""}`
    : "Loading TinyGPT.";

  // ΔW = B·A shape strip: W is d×d (64), B is d×r, A is r×d; drawn to scale (1 unit = 1.4 px)
  const u = 1.4, d = 64, rr = Math.min(16, rank);
  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <div className="grid gap-3 md:grid-cols-[1fr_1.2fr]">
        <div className="min-w-0">
          <p className="mb-1 text-xs text-muted">Training cards (40 like these)</p>
          <ul className="mb-3 space-y-1 font-mono text-xs">
            {cards.map((c) => (
              <li key={c} className="rounded-md border border-line bg-surface-2 px-2 py-1 break-words">
                <Highlight text={c} word="dot" />
              </li>
            ))}
          </ul>
          {shapes && (
            <svg viewBox="0 0 300 108" className="w-full" role="img" aria-label={`Frozen W is 64 by 64 (4096 numbers). B is 64 by ${rank} and A is ${rank} by 64: ${loraCount(rank)} numbers.`}>
              <g {...lW.props}>
                <rect x={4} y={8} width={d * u} height={d * u} rx={3} fill="color-mix(in srgb, var(--link-1) 18%, var(--surface))" stroke="var(--link-1)" strokeWidth={lW.on ? 2.5 : 1} />
                <text x={4 + (d * u) / 2} y={8 + (d * u) / 2 + 4} textAnchor="middle" fontSize={13} fill="var(--ink)">W 🔒</text>
              </g>
              <text x={102} y={60} fontSize={16} fill="var(--muted)">+</text>
              <g {...lB.props}>
                <rect x={118} y={8} width={rr * u * 1.5} height={d * u} rx={2} fill="color-mix(in srgb, var(--link-2) 35%, var(--surface))" stroke="var(--link-2)" strokeWidth={lB.on ? 2.5 : 1} />
                <text x={118 + (rr * u * 1.5) / 2} y={104} textAnchor="middle" fontSize={10} fill="var(--link-2)">B</text>
              </g>
              <text x={124 + rr * u * 1.5} y={30} fontSize={12} fill="var(--muted)">·</text>
              <g {...lA.props}>
                <rect x={134 + rr * u * 1.5} y={8} width={d * u} height={rr * u * 1.5} rx={2} fill="color-mix(in srgb, var(--link-3) 35%, var(--surface))" stroke="var(--link-3)" strokeWidth={lA.on ? 2.5 : 1} />
                <text x={134 + rr * u * 1.5 + (d * u) / 2} y={8 + rr * u * 1.5 + 12} textAnchor="middle" fontSize={10} fill="var(--link-3)">A</text>
              </g>
              <text x={150 + rr * u * 1.5} y={96} fontSize={11} fill="var(--ink)" {...lD.props}>
                ΔW = B·A, r = <tspan fill="var(--link-4)">{rank}</tspan>
              </text>
            </svg>
          )}
          <div className="mt-2 grid grid-cols-2 gap-2">
            <Stat label={`numbers trained (of ${total.toLocaleString("en")})`} value={`${trainable.toLocaleString("en")} · ${fmt((100 * trainable) / total, 1)}%`} color="var(--accent)" />
            <Stat label={`steps (of ${s?.maxSteps ?? steps})`} value={s ? String(s.step) : "–"} />
          </div>
        </div>
        <div className="min-w-0">
          <LineChart
            label="Loss on the new habit and on old stories during training"
            xMax={s?.maxSteps ?? steps}
            yLabel="loss (nats/char)"
            yMin={0}
            series={[
              { values: ev.map((e) => [e[0], e[1]]), color: "var(--accent)", label: "new habit (Dot stories)" },
              { values: ev.map((e) => [e[0], e[2]]), color: "var(--link-1)", label: "old stories (forgetting ↑)", dashed: true },
            ]}
          />
          <span {...lO.props} className="sr-only">old-story loss</span>
          {s?.diverged && <p className="mt-2 rounded-md border border-[var(--bad)] px-2 py-1 text-sm text-[var(--bad)]">💥 The steps were too big: the loss blew up. Pick a gentler learning rate and Reset.</p>}
        </div>
      </div>
      <div className="mt-3 grid gap-2 md:grid-cols-3">
        {(s?.samples ?? []).map((x) => (
          <div key={x.prompt} className="min-w-0 rounded-lg border border-line bg-surface-2 p-2 font-mono text-xs break-words">
            <div className="text-muted">{x.prompt}…</div>
            <div className="mt-1 text-muted"><span className="mr-1 rounded bg-surface px-1 text-[10px] uppercase">before</span>{x.before || "…"}</div>
            <div className="mt-1 text-ink" aria-live="off">
              <span className="mr-1 rounded bg-surface px-1 text-[10px] text-accent uppercase">now</span>
              <Highlight text={x.after || "…"} word="dot" />
            </div>
          </div>
        ))}
      </div>
    </Frame>
  );
}

const loraCount = (r: number) => r * 128;

export const demo: TuneTinyGPTProps = { rank: 4 };
