"use client";
// @visual view
// @height 560
// Next-token probabilities from the real TinyGPT, with the three sampling knobs every LLM API
// exposes (temperature, top-k, top-p) and a sample button that streams text one token at a time.
// The "ghost bar = before filtering, solid bar = what is actually sampled" presentation follows
// Poloclub's Transformer Explainer (MIT); code written from scratch.
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { encodeChars, forward, mulberry32, rank, samplingDistribution, sampleIndex } from "@/lib/ml/gpt";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { ModelStatus, tokLabel, tokName, useTinyGPT } from "./gptKit";

export type NextTokenBarsProps = {
  /** Text the model continues (default "once there was a "). */
  prompt?: string;
  temperature?: number;
  /** 0 = off. */
  topK?: number;
  /** 1 = off. */
  topP?: number;
  /** Number of bars shown (default 10). */
  bars?: number;
  /** Which sliders to show (default all three). */
  knobs?: ("temperature" | "topK" | "topP")[];
  /** Random seed for sampling (default 1): same seed + same settings → same text. */
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "temperature", "topK", "topP", "kept" (tokens left after filtering),
   * "top" (probability of the most likely token after temperature + filters), "generated" (tokens sampled).
   */
  task?: TaskSpec & { on?: "temperature" | "topK" | "topP" | "kept" | "top" | "generated" };
};

/**
 * NextTokenBars — the model's guesses for the next character as bars. Ghost outline = the raw
 * softmax (temperature 1); solid accent bar = the distribution actually sampled after
 * temperature, top-k and top-p; struck-through rows are cut by the filters. "Sample" draws one
 * token (seeded), appends it and recomputes, so the text streams; Play keeps going; temperature 0
 * = greedy. Links: "logits" (1 blue: raw softmax), "probs" (5 accent: sampled distribution),
 * "temperature" (3 yellow), "cut" (4 pink: filtered-out tokens).
 */
export function NextTokenBars({ prompt: p0 = "once there was a ", temperature: t0 = 1, topK: k0 = 0, topP: pp0 = 1, bars = 10, knobs = ["temperature", "topK", "topP"], seed = 1, title = "What comes next? The model's guesses", task }: NextTokenBarsProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const gpt = useTinyGPT(true);
  const [prompt, setPrompt] = useState(p0);
  const [gen, setGen] = useState<number[]>([]);
  const [temp, setTemp] = useState(t0);
  const [topK, setTopK] = useState(k0);
  const [topP, setTopP] = useState(pp0);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const [last, setLast] = useState<{ id: number; p: number } | null>(null);
  const lL = useLink("logits"), pL = useLink("probs"), tL = useLink("temperature"), cL = useLink("cut");

  const model = gpt.model;
  const vocab = useMemo(() => model?.config.vocab ?? [], [model]);
  const ids = useMemo(() => (model ? [...encodeChars(vocab, prompt), ...gen] : []), [model, vocab, prompt, gen]);
  const dist = useMemo(() => {
    if (!model || !ids.length) return null;
    const ctx = ids.slice(-model.config.ctx);
    const logits = forward(model, ctx).logits[ctx.length - 1];
    return samplingDistribution(logits, { temperature: temp, topK, topP });
  }, [model, ids, temp, topK, topP]);

  const drawOne = () => {
    if (!dist) return;
    const r = mulberry32(seed * 7919 + gen.length * 104729);
    const t = sampleIndex(dist.probs, r());
    setGen((g) => [...g, t]);
    setLast({ id: t, p: dist.probs[t] });
    if (!playing) announce(`Sampled ${tokName(vocab[t])} with probability ${fmt(dist.probs[t] * 100, 0)} percent.`);
  };
  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a < 0.12) return setAcc(a);
    setAcc(0);
    if (gen.length >= 160) return setPlaying(false);
    drawOne();
  });

  const order = dist ? rank(dist.raw).slice(0, bars) : [];
  const kept = dist ? dist.kept.filter(Boolean).length : 0;
  const topProb = dist ? Math.max(...dist.probs) : 0;
  const value = { temperature: temp, topK, topP, kept, top: Math.round(topProb * 100) / 100, generated: gen.length }[task?.on ?? "kept"];
  const done = useTask(task, dist ? value : NaN);
  const text = prompt + gen.map((t) => vocab[t]).join("");

  const desc = dist
    ? `Most likely next: ${order.slice(0, 3).map((i) => `${tokName(vocab[i])} ${fmt(dist.probs[i] * 100, 0)}%`).join(", ")}. ${kept} tokens can be sampled. Text so far: ${text}`
    : "Loading the model.";
  const controls = (
    <>
      <Button onClick={drawOne}>Sample next</Button>
      <PlayButton playing={playing} onToggle={() => (reduced ? drawOne() : setPlaying((p) => !p))} />
      <Button onClick={() => { setGen([]); setLast(null); setPlaying(false); }}>Reset</Button>
      {knobs.includes("temperature") && (
        <span className="contents" {...tL.props}>
          <Slider label="temperature" value={temp} min={0} max={2} step={0.05} onChange={setTemp} format={(v) => (v === 0 ? "greedy" : fmt(v, 2))} color="var(--link-3)" />
        </span>
      )}
      {knobs.includes("topK") && <Slider label="top-k" value={topK} min={0} max={20} onChange={setTopK} format={(v) => (v === 0 ? "off" : String(v))} />}
      {knobs.includes("topP") && <Slider label="top-p" value={topP} min={0.05} max={1} step={0.05} onChange={setTopP} format={(v) => (v >= 1 ? "off" : fmt(v, 2))} />}
      <ModelStatus state={gpt} />
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <label className="mb-2 flex flex-col gap-1 text-sm">
        <span className="text-muted">Start the story</span>
        <input value={prompt} maxLength={60} spellCheck={false} onChange={(e) => { setPrompt(e.target.value.toLowerCase()); setGen([]); setLast(null); }} className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink" />
      </label>
      <p className="mb-3 min-h-[4.5rem] rounded-lg border border-line bg-surface-2 p-3 font-mono text-sm break-words whitespace-pre-wrap" aria-live="off">
        <span className="text-muted">{prompt}</span>
        <span className="text-accent">{gen.map((t) => vocab[t]).join("")}</span>
        <span className="ml-px inline-block h-4 w-2 translate-y-0.5 bg-accent motion-safe:animate-pulse" aria-hidden />
      </p>
      <p className="-mt-2 mb-2 min-h-5 font-mono text-xs text-muted">
        {last ? `last pick: “${tokLabel(vocab[last.id])}” (it had ${fmt(last.p * 100, 1)}%) · now guessing the next one:` : "Press Sample next: the model rolls a die weighted by these bars."}
      </p>
      {!dist ? (
        <div className="grid h-60 place-items-center text-sm text-muted">{gpt.error ?? "loading TinyGPT…"}</div>
      ) : (
        <ol className="flex flex-col gap-1" aria-label="Next-token probabilities">
          {order.map((i) => {
            const cut = !dist.kept[i];
            return (
              <li key={i} className="flex items-center gap-2" {...(cut ? cL.props : {})}>
                <span className="w-8 shrink-0 rounded bg-surface-2 text-center font-mono text-sm" aria-label={tokName(vocab[i])}>
                  {tokLabel(vocab[i])}
                </span>
                <div className="relative h-5 min-w-0 flex-1 rounded bg-surface-2">
                  <div className="absolute inset-y-0 left-0 rounded border" style={{ width: `${dist.raw[i] * 100}%`, borderColor: "var(--link-1)", borderWidth: lL.on ? 2 : 1 }} {...lL.props} />
                  {!cut && <div className="absolute inset-y-1 left-0 rounded transition-[width] duration-200 motion-reduce:transition-none" style={{ width: `${dist.probs[i] * 100}%`, background: "var(--accent)", opacity: pL.on ? 1 : 0.85 }} {...pL.props} />}
                </div>
                <span className={`w-20 shrink-0 text-right font-mono text-xs tabular-nums ${cut ? "text-muted line-through" : ""}`} style={cut && cL.on ? { color: "var(--link-4)" } : undefined}>
                  {cut ? `cut · ${fmt(dist.raw[i] * 100, 1)}%` : `${fmt(dist.probs[i] * 100, 1)}%`}
                </span>
              </li>
            );
          })}
        </ol>
      )}
      <p className="mt-2 text-xs text-muted">
        <span style={{ color: "var(--link-1)" }}>outline</span> = raw softmax · <span className="text-accent">solid</span> = after temperature, top-k, top-p · {kept} of {vocab.length || "…"} tokens can be picked
      </p>
    </Frame>
  );
}

export const demo: NextTokenBarsProps = {};
