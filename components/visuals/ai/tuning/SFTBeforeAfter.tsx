"use client";
// @visual view
// @height 700
// Base vs instruction-tuned TinyGPT, side by side, generating live in the browser. The SFT model is
// the pretrained TinyGPT plus a rank-8 LoRA trained offline (scripts/ml/tune-gpt.mjs) on
// "you: … / dot: …" pairs with the loss on the response only. A checkpoint slider scrubs through
// training; a training card shows which tokens carry loss; a scoreboard shows held-out accuracy.
// Instruction tuning: Wei et al. 2022 (FLAN), Ouyang et al. 2022 (InstructGPT).
import { useMemo, useState } from "react";
import { Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { decodeTokens, encodeChars, generate, type GPT } from "@/lib/ml/gpt";
import { chat } from "@/lib/ml/tuneData";
import { tokLabel } from "../gptKit";
import { useTuning } from "./tuneKit";

export type SFTBeforeAfterProps = {
  /** Starting instruction (default "count to five."). */
  prompt?: string;
  /** Extra instruction chips (the trained showcase prompts are always offered). */
  chips?: string[];
  /** Starting checkpoint index (default: last = fully trained). */
  checkpoint?: number;
  /** Show the loss-mask training card (default true). */
  card?: boolean;
  /** Show the held-out scoreboard (default true). */
  scores?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "checkpoint" (index of the training checkpoint shown), "step" (its training
   * step), "tried" (how many different instructions were asked), "length" (characters in the SFT reply).
   */
  task?: TaskSpec & { on?: "checkpoint" | "step" | "tried" | "length" };
};

const NEW_TASKS = ["spell cat backwards.", "what is two plus two?"];

const reply = (m: GPT, prompt: string) => {
  const v = m.config.vocab;
  const ids = encodeChars(v, chat(prompt));
  return decodeTokens(v, generate(m, ids, 48, { temperature: 0, stop: v.indexOf("\n") }).tokens).replace(/\n$/, "");
};

/**
 * SFTBeforeAfter — ask the same instruction to the pretrained TinyGPT (left: it just continues the
 * text like a story) and to the instruction-tuned one (right: it answers). Chips offer trained task
 * types and two never-trained ones ("new"); you can also type your own. The checkpoint slider shows
 * the SFT model after 0, 40, 150, … training steps. The training card shades the prompt (no loss)
 * and lights the answer characters (loss). Links: "prompt" (1 blue: instruction / masked tokens),
 * "response" (5 accent: answer tokens that carry the loss), "base" (4 pink: base-model output),
 * "ckpt" (3 yellow: checkpoint).
 */
export function SFTBeforeAfter({ prompt: p0 = "count to five.", chips = [], checkpoint, card = true, scores = true, title = "Same question, two models", task }: SFTBeforeAfterProps) {
  const announce = useAnnounce();
  const t = useTuning(true);
  const b = t.bundle;
  const [prompt, setPrompt] = useState(p0);
  const [tried, setTried] = useState<string[]>([p0]);
  const nck = b?.report.checkpoints.length ?? 4;
  const [ck, setCk] = useState<number | null>(checkpoint ?? null);
  const k = ck ?? nck - 1;
  const lP = useLink("prompt"), lR = useLink("response"), lB = useLink("base"), lC = useLink("ckpt");

  const allChips = useMemo(() => [...new Set([...(b?.report.showcase ?? []).map((s) => s.prompt), ...chips])], [b, chips]);
  const out = useMemo(() => {
    if (!b) return null;
    const clean = prompt.toLowerCase().trim();
    if (!clean) return { base: "", sft: "" };
    return { base: reply(b.sft(0), clean), sft: reply(b.sft(k), clean) };
  }, [b, prompt, k]);

  const ask = (p: string) => {
    setPrompt(p);
    setTried((x) => (x.includes(p) ? x : [...x, p]));
    announce(`Asked: ${p}`);
  };
  const step = b?.report.checkpoints[k] ?? 0;
  const value = { checkpoint: k, step, tried: tried.length, length: out?.sft.length ?? 0 }[task?.on ?? "checkpoint"];
  const done = useTask(task, out ? value : NaN);

  // training card: one real training example with its loss mask
  const cardPrompt = "count to three.", cardReply = "one, two, three.";
  const cardChars = [...chat(cardPrompt)].map((c) => ({ c, loss: false })).concat([...(cardReply + "\n")].map((c) => ({ c, loss: true })));

  const controls = (
    <>
      <span className="contents" {...lC.props}>
        <Slider label="training step" value={k} min={0} max={nck - 1} onChange={(v) => { setCk(v); announce(`Checkpoint after ${b?.report.checkpoints[v] ?? v} steps.`); }} format={(v) => String(b?.report.checkpoints[v] ?? v)} color="var(--link-3)" />
      </span>
      <span className="font-mono text-xs text-muted" aria-live="polite">{t.error ? `failed to load (${t.error})` : b ? `live: base TinyGPT + LoRA r = ${b.report.adapter.rank}` : "loading TinyGPT…"}</span>
    </>
  );
  const desc = out ? `Instruction: ${prompt}. Base model wrote: ${out.base || "nothing"}. Instruction-tuned model (step ${step}) answered: ${out.sft || "nothing"}.` : "Loading the models.";
  const heldOut = b?.report.heldOut;

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <div className="mb-2 flex flex-wrap gap-1.5" role="group" aria-label="Instructions to try">
        {allChips.map((c) => (
          <button key={c} type="button" aria-pressed={c === prompt} onClick={() => ask(c)} className="min-h-9 rounded-full border border-line px-3 py-1 text-xs hover:border-accent aria-pressed:border-accent aria-pressed:text-accent">
            {c}
          </button>
        ))}
        {NEW_TASKS.map((c) => (
          <button key={c} type="button" aria-pressed={c === prompt} onClick={() => ask(c)} className="min-h-9 rounded-full border border-dashed border-line px-3 py-1 text-xs hover:border-accent aria-pressed:border-accent aria-pressed:text-accent">
            {c} <span className="text-[10px] text-muted">new</span>
          </button>
        ))}
      </div>
      <label className="mb-3 flex items-center gap-2 text-sm">
        <span className="shrink-0 font-mono" style={{ color: "var(--link-1)" }} {...lP.props}>you:</span>
        <input value={prompt} maxLength={48} spellCheck={false} onChange={(e) => setPrompt(e.target.value.toLowerCase())} onBlur={() => ask(prompt)} className="min-h-11 min-w-0 flex-1 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink" aria-label="Your instruction" />
      </label>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="min-w-0 rounded-xl border p-3" style={{ borderColor: lB.on ? "var(--link-4)" : "var(--line)" }} {...lB.props}>
          <p className="mb-1 text-xs text-muted">🧱 pretrained only (just continues text)</p>
          <p className="min-h-12 font-mono text-sm break-words" style={{ color: "var(--link-4)" }}>
            <span className="text-muted">dot: </span>
            {out ? out.base || "…" : "…"}
          </p>
        </div>
        <div className="min-w-0 rounded-xl border p-3" style={{ borderColor: lR.on ? "var(--accent)" : "var(--line)" }} {...lR.props}>
          <p className="mb-1 text-xs text-muted">🎓 instruction-tuned, after <span style={{ color: "var(--link-3)" }}>{step}</span> steps</p>
          <p className="min-h-12 font-mono text-sm break-words text-ink">
            <span className="text-muted">dot: </span>
            <span style={{ color: "var(--accent)" }}>{out ? out.sft || "…" : "…"}</span>
          </p>
        </div>
      </div>
      {card && (
        <div className="mt-3">
          <p className="mb-1 text-xs text-muted">One training card. Grey = the instruction (no loss); orange = the answer (the model is graded only here).</p>
          <div className="flex flex-wrap gap-0.5 font-mono text-xs" aria-label="Training example with loss mask">
            {cardChars.map((x, i) => (
              <span key={i} className="rounded px-1 py-0.5" style={{ background: x.loss ? "color-mix(in srgb, var(--accent) 30%, var(--surface))" : "color-mix(in srgb, var(--link-1) 12%, var(--surface))", color: x.loss ? "var(--ink)" : "var(--muted)" }}>
                {tokLabel(x.c)}
              </span>
            ))}
          </div>
        </div>
      )}
      {scores && heldOut && (
        <div className="mt-3">
          <p className="mb-1 text-xs text-muted">Held-out test: {heldOut.n} instructions with new words and numbers (exact answer needed)</p>
          <div className="grid grid-cols-[auto_1fr_auto] items-center gap-x-2 gap-y-1 text-xs">
            {Object.entries(heldOut.sft.byTask).map(([task, s]) => {
              const base = heldOut.base.byTask[task] ?? { ok: 0, n: s.n };
              return (
                <Row key={task} label={task} base={base.ok / base.n} sft={s.ok / s.n} />
              );
            })}
            <Row label="all" base={heldOut.base.accuracy} sft={heldOut.sft.accuracy} bold />
          </div>
        </div>
      )}
    </Frame>
  );
}

function Row({ label, base, sft, bold }: { label: string; base: number; sft: number; bold?: boolean }) {
  return (
    <>
      <span className={bold ? "font-semibold" : "text-muted"}>{label}</span>
      <span className="relative h-3 rounded bg-surface-2" aria-hidden="true">
        <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${sft * 100}%`, background: "var(--accent)" }} />
        <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${Math.max(base * 100, 0.8)}%`, background: "var(--link-4)" }} />
      </span>
      <span className="font-mono tabular-nums">
        <span style={{ color: "var(--link-4)" }}>{fmt(base * 100, 0)}%</span> → <span style={{ color: "var(--accent)" }}>{fmt(sft * 100, 0)}%</span>
      </span>
    </>
  );
}

export const demo: SFTBeforeAfterProps = { prompt: "count to five." };
