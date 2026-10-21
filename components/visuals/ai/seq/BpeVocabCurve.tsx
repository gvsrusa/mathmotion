"use client";
// @visual view
// @height 560
// The BPE trade-off (Sennrich, Haddow & Birch 2016): more merges = a bigger vocabulary but shorter
// token sequences. Trains lib/ml/bpe.ts live on the story corpus and measures tokens per 100
// characters on the training text and on unseen text.
import { useEffect, useMemo, useState } from "react";
import { Frame, Slider } from "../../shared";
import { tokLabel, tokName, tokTint } from "../gptKit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { encodeBPE, trainBPE, type BPEModel } from "@/lib/ml/bpe";
import { loadStories } from "@/lib/ml/loadSeq";

const MAX_MERGES = 400;
const STEPS = [0, 10, 25, 50, 75, 100, 150, 200, 250, 300, 350, 400];
const UNSEEN = "the brave snail sailed a tiny boat across the misty lake at dawn, humming a song about seven sleepy turtles.";

export type BpeVocabCurveProps = {
  /** Starting number of merges (default 50). */
  merges?: number;
  /** Text tokenized below the chart (default: a sentence the tokenizer never saw). */
  text?: string;
  title?: string;
  /** on: "merges"; "vocab" (vocabulary size); "tokens" (tokens in `text`); "per100" (tokens per 100 characters of unseen text, 1 dp). */
  task?: TaskSpec & { on?: "merges" | "vocab" | "tokens" | "per100" };
};

const truncate = (m: BPEModel, k: number): BPEModel => ({ merges: m.merges.slice(0, k), vocab: m.vocab.slice(0, m.vocab.length - m.merges.length + k) });

/**
 * BpeVocabCurve — trains a byte-pair-encoding tokenizer on 12 KB of the story corpus, then asks:
 * with k merges, how many tokens does it take to write 100 characters? Orange = the training
 * stories, blue dashed = a sentence it never saw. Slide the merges: the vocabulary grows by one
 * token per merge while sequences shrink fast at first, then slowly (diminishing returns), and the
 * unseen text always needs more tokens than the training text. The chips show the unseen sentence
 * cut up with the current vocabulary; words the tokenizer has never seen fall back to small pieces.
 * Links: "vocab" (3 yellow, vocabulary size), "train" (5 accent), "unseen" (1 blue).
 */
export function BpeVocabCurve({ merges: m0 = 50, text = UNSEEN, title = "Bigger vocabulary, shorter sequences: find the sweet spot", task }: BpeVocabCurveProps) {
  const [corpus, setCorpus] = useState<string | null>(null);
  const [k, setK] = useState(m0);
  const lV = useLink("vocab"), lT = useLink("train"), lU = useLink("unseen");
  useEffect(() => {
    loadStories().then((s) => setCorpus(s.slice(0, 12000)), () => setCorpus(UNSEEN));
  }, []);
  const full = useMemo(() => (corpus ? trainBPE(corpus, MAX_MERGES) : null), [corpus]);
  const sample = useMemo(() => corpus?.slice(0, 3000) ?? "", [corpus]);
  const curve = useMemo(() => {
    if (!full) return null;
    const max = full.merges.length;
    return STEPS.filter((s) => s <= max).map((s) => {
      const m = truncate(full, s);
      return { k: s, train: (100 * encodeBPE(m, sample).tokens.length) / sample.length, unseen: (100 * encodeBPE(m, text).tokens.length) / text.length };
    });
  }, [full, sample, text]);
  const kk = full ? Math.min(k, full.merges.length) : 0;
  const cur = useMemo(() => (full ? encodeBPE(truncate(full, kk), text) : null), [full, kk, text]);
  const vocab = full ? full.vocab.length - full.merges.length + kk : 0;
  const per100 = cur ? (100 * cur.tokens.length) / text.length : NaN;
  const value = task?.on === "merges" ? kk : task?.on === "vocab" ? vocab : task?.on === "tokens" ? cur?.tokens.length ?? NaN : Math.round(per100 * 10) / 10;
  const done = useTask(task, value);

  const W = 400, H = 170, PL = 36, PB = 26;
  const X = (m: number) => PL + (m / MAX_MERGES) * (W - PL - 10);
  const Y = (v: number) => 8 + (1 - v / 100) * (H - PB - 8);
  const path = (key: "train" | "unseen") => curve?.map((p, i) => `${i ? "L" : "M"}${X(p.k)},${Y(p[key])}`).join("") ?? "";

  return (
    <Frame
      title={title}
      desc={cur ? `${kk} merges, vocabulary ${vocab} tokens. The unseen sentence takes ${cur.tokens.length} tokens (${per100.toFixed(1)} per 100 characters).` : "Training the tokenizer."}
      controls={
        <>
          <Slider label="merges" value={kk} min={0} max={full?.merges.length ?? MAX_MERGES} step={5} format={(v) => String(v)} onChange={(v) => { setK(v); }} />
          {cur && (
            <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
              <span {...lV.props} style={{ color: "var(--link-3)" }}>vocabulary {vocab}</span> · unseen sentence: <b style={{ color: "var(--link-1)" }}>{cur.tokens.length}</b> tokens for {text.length} characters
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {!curve && <p className="text-sm text-muted">Training the tokenizer on the storybook…</p>}
      {curve && (
        <p className="mb-1 flex flex-wrap gap-x-4 text-xs text-muted">
          <span>tokens per 100 characters</span>
          <span style={{ color: "var(--accent)" }}>━ storybook (training)</span>
          <span style={{ color: "var(--link-1)" }}>╍ sentence it never saw</span>
        </p>
      )}
      {curve && (
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Tokens per 100 characters as merges grow: ${curve.map((p) => `${p.k} merges: ${p.train.toFixed(0)} (training), ${p.unseen.toFixed(0)} (unseen)`).join("; ")}.`}>
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PL} x2={W - 10} y1={Y(v)} y2={Y(v)} stroke="var(--line)" />
              <text x={PL - 4} y={Y(v) + 4} fontSize={10} textAnchor="end" fill="var(--muted)">{v}</text>
            </g>
          ))}
          <text x={PL} y={H - 6} fontSize={10} fill="var(--muted)">0 merges (letters)</text>
          <text x={W - 10} y={H - 6} fontSize={10} textAnchor="end" fill="var(--muted)">{MAX_MERGES} merges</text>
          <g {...lT.props}><path d={path("train")} fill="none" stroke="var(--accent)" strokeWidth={lT.on ? 4 : 2.5} /></g>
          <g {...lU.props}><path d={path("unseen")} fill="none" stroke="var(--link-1)" strokeWidth={lU.on ? 4 : 2.5} strokeDasharray="6 4" /></g>
          <line x1={X(kk)} x2={X(kk)} y1={8} y2={H - PB} stroke="var(--link-3)" strokeWidth={2} />
          <circle cx={X(kk)} cy={Y(per100)} r={5} fill="var(--link-1)" />

        </svg>
      )}
      {cur && (
        <ul className="mt-2 flex flex-wrap gap-1" aria-label="Unseen sentence as tokens">
          {cur.tokens.map((t, i) => (
            <li key={i} className="rounded-md border border-line px-1 py-0.5 font-mono text-sm" style={{ background: tokTint(cur.ids[i]) }}>
              <span aria-hidden className="whitespace-pre">{tokLabel(t)}</span>
              <span className="sr-only">{tokName(t)}</span>
            </li>
          ))}
        </ul>
      )}
    </Frame>
  );
}

export const demo: BpeVocabCurveProps = {};
