"use client";
// @visual view
// @height 300
// Token chips with ids, plus an optional live byte-pair-encoding (BPE) animation: characters
// fuse pair by pair, most frequent pair first, exactly as lib/ml/bpe.ts trains and encodes.
// The fixed-colour, hover-linked token idea follows Poloclub's Transformer Explainer (MIT).
import { useEffect, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, useRaf } from "../shared";
import { encodeBPE, trainBPE } from "@/lib/ml/bpe";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { tinyId, tokLabel, tokName, tokTint, useTokenHover } from "./gptKit";

export type TokenStripProps = {
  /** Text to tokenize (default: a short story line). */
  text?: string;
  /** "char" = one token per character (TinyGPT's vocabulary); "bpe" = byte-pair merges learned from `train`. */
  mode?: "char" | "bpe";
  /** BPE training text (default: `text` itself). */
  train?: string;
  /** Number of BPE merges to learn (default 24). */
  merges?: number;
  /** Starting merge step for the animation; "end" (default) = fully merged. */
  step?: number | "end";
  /** Let the learner type their own text (default true). */
  editable?: boolean;
  /** Show the id under each chip (default true). */
  ids?: boolean;
  autoplay?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "tokens" (token count, the default), "step" (merges applied),
   * "chars" (character count), "ratio" (characters per token, 2 dp).
   */
  task?: TaskSpec & { on?: "tokens" | "step" | "chars" | "ratio" };
};

const DEFAULT = "pim the fox hid the red hat in the den, then pim the fox ran to the pond.";

/**
 * TokenStrip — turns text into coloured token chips with their ids (same id → same colour).
 * mode "char": TinyGPT's 33-character vocabulary (lower-cased; "–" = not in the vocabulary, dropped). mode "bpe": a
 * tokenizer is trained live on `train` (or the text); a merge slider / Play button replays the
 * encoding — each step fuses the lowest-rank learned pair (highlighted in accent) and the caption
 * shows the merge rule and how often the pair occurred. Hovering or focusing a chip publishes
 * link id "tok:<position>" so other kits (AttentionMatrix, TinyGPTPlayground) highlight the same
 * position. Links: "tok:<i>" (accent outline). Keyboard: chips are buttons; slider for steps.
 */
export function TokenStrip({ text: text0 = DEFAULT, mode = "char", train, merges = 24, step: step0 = "end", editable = true, ids = true, autoplay = false, title, task }: TokenStripProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [text, setText] = useState(text0);
  const model = useMemo(() => (mode === "bpe" ? trainBPE(train ?? text, merges) : null), [mode, train, text, merges]);
  const enc = useMemo(() => (model ? encodeBPE(model, text) : null), [model, text]);
  const total = enc?.trace.length ?? 0;
  const [stepRaw, setStep] = useState<number>(step0 === "end" ? Infinity : step0);
  const step = Math.min(stepRaw, total);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [acc, setAcc] = useState(0);
  useRaf(playing && mode === "bpe", (dt) => {
    const a = acc + dt;
    if (a < 0.7) return setAcc(a);
    setAcc(0);
    if (step >= total) return setPlaying(false);
    setStep(step + 1);
  });
  const { hovered, set } = useTokenHover();

  // tokens at this step (char mode: characters)
  const chars = [...text];
  const tokens = mode === "char" ? chars : step === 0 ? enc!.chars : enc!.trace[step - 1].tokens;
  const idOf = (t: string) => (model ? model.vocab.indexOf(t) : tinyId(t));
  const fresh = mode === "bpe" && step > 0 ? enc!.trace[step - 1].merge.token : null;
  const value = { tokens: tokens.length, step, chars: chars.length, ratio: Math.round((chars.length / Math.max(1, tokens.length)) * 100) / 100 }[task?.on ?? "tokens"];
  const done = useTask(task, value);

  useEffect(() => {
    if (fresh && !playing) announce(`Merge ${step}: "${tokName(fresh)}". ${tokens.length} tokens.`);
  }, [step]); // eslint-disable-line react-hooks/exhaustive-deps

  const m = mode === "bpe" && step > 0 ? enc!.trace[step - 1].merge : null;
  const desc = `${tokens.length} tokens from ${chars.length} characters${m ? `, after ${step} merges; latest merge ${tokName(m.a)} + ${tokName(m.b)}` : ""}.`;
  const controls = (
    <>
      {mode === "bpe" && (
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (reduced) return setStep(total);
              if (!playing && step >= total) setStep(0);
              setPlaying((p) => !p);
            }}
          />
          <Slider label="merges" value={step} min={0} max={total} onChange={(v) => { setPlaying(false); setStep(v); }} format={(v) => `${v}/${total}`} />
          <Button onClick={() => { setPlaying(false); setStep(Math.min(total, step + 1)); }}>+1 merge</Button>
        </>
      )}
      <span className="font-mono text-sm text-muted">
        {chars.length} chars → <span className="text-accent">{tokens.length}</span> tokens
      </span>
    </>
  );

  return (
    <Frame title={title ?? (mode === "bpe" ? "Tokenizer: pairs fuse into tokens" : "Text → tokens")} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      {editable && (
        <label className="mb-3 flex flex-col gap-1 text-sm">
          <span className="text-muted">Type anything</span>
          <input
            value={text}
            maxLength={160}
            onChange={(e) => { setText(e.target.value); if (stepRaw !== Infinity && mode === "bpe") setStep(Infinity); }}
            className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink"
          />
        </label>
      )}
      <ul className="flex flex-wrap gap-1" aria-label="Tokens">
        {tokens.map((t, i) => {
          const id = idOf(t);
          const isFresh = fresh !== null && t === fresh;
          const hot = hovered === i;
          return (
            <li key={`${i}-${t}`}>
              <button
                type="button"
                onPointerEnter={() => set(i)}
                onPointerLeave={() => set(null)}
                onFocus={() => set(i)}
                onBlur={() => set(null)}
                className="flex min-h-11 min-w-7 flex-col items-center justify-center rounded-md border px-1.5 py-0.5 font-mono transition-transform motion-reduce:transition-none"
                style={{
                  background: tokTint(id),
                  borderColor: hot || isFresh ? "var(--accent)" : "var(--line)",
                  boxShadow: hot ? "0 0 0 2px var(--accent)" : undefined,
                  transform: isFresh && !reduced ? "translateY(-2px)" : undefined,
                }}
              >
                <span className="whitespace-pre text-sm text-ink" aria-hidden>{tokLabel(t)}</span>
                <span className="sr-only">{tokName(t)}</span>
                {ids && <span className="text-[10px] leading-none text-muted"><span className="sr-only">, id </span>{id < 0 ? "–" : id}</span>}
              </button>
            </li>
          );
        })}
      </ul>
      {mode === "bpe" && (
        <p className="mt-3 min-h-[2.5rem] text-sm text-muted" aria-live="polite">
          {m ? (
            <>
              merge #{step}: <code className="text-ink">{tokLabel(m.a)}</code> + <code className="text-ink">{tokLabel(m.b)}</code> →{" "}
              <code className="text-accent">{tokLabel(m.token)}</code> (pair seen {m.count}× in training text)
            </>
          ) : (
            "Start: every character is its own token. Press play to fuse the most frequent pairs."
          )}
        </p>
      )}
    </Frame>
  );
}

export const demo: TokenStripProps = { mode: "bpe", step: 0 };
