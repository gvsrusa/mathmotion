"use client";
// @visual view
// @height 640
// Perplexity stream: text flows in one character at a time and the real TinyGPT (lib/ml/gpt.ts)
// says how surprised it was by each one (−log₂ p, in bits). A meter shows the running perplexity
// against a fair 33-sided die. "Guess" mode is Shannon's 1951 guessing game: you guess each next
// letter and your number of guesses is compared with the model's rank of the right answer.
// Written from scratch for MathMotion.
import { useEffect, useMemo, useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../../shared";
import { encodeChars } from "@/lib/ml/gpt";
import { meanNats, natsToBits, surprisals, type Surprise } from "@/lib/ml/llm";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { Pills } from "../aiKit";
import { ModelStatus, tokLabel, tokName, useTinyGPT } from "../gptKit";
import { BigModelNote, LogMeter } from "./llmKit";

const PRESETS: Record<string, { label: string; text: string }> = {
  story: { label: "a story it knows", text: "once there was a pink cow named jugu. jugu lived near the farm. one day jugu found a red ball. \"look!\" said jugu." },
  english: { label: "grown-up english", text: "the committee postponed its decision until further evidence arrived from the laboratory." },
  random: { label: "random letters", text: "xkzv wplo jrtu mnbe zzk vhgw prst lwmx yuio bnec" },
  code: { label: "secret code twice", text: "tavi made up a secret code: \"zemo kipu.\" nell said it back: \"zemo kipu.\"" },
};

export type PerplexityStreamProps = {
  /** Starting preset: "story" (default), "english", "random", "code". */
  preset?: "story" | "english" | "random" | "code";
  /** Custom starting text (overrides preset). */
  text?: string;
  /** Show the preset pills (default true). */
  presets?: boolean;
  /** Let the learner type their own text (default true). */
  editable?: boolean;
  /** Start in "watch" (default) or Shannon "guess" mode. */
  mode?: "watch" | "guess";
  /** Show every character immediately (default false: press Play to stream). */
  revealed?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "perplexity" (of the revealed text, 2 dp), "bits" (mean bits per char, 2 dp),
   * "shown" (characters revealed), "max" (largest single surprise in bits, 1 dp),
   * "guessed" (characters you guessed in guess mode).
   */
  task?: TaskSpec & { on?: "perplexity" | "bits" | "shown" | "max" | "guessed" };
};

const MAXB = 10; // bits shown at full bar height

/**
 * PerplexityStream — the pretraining loss made visible. Each character gets a bar whose height is
 * the model's surprise −log₂ p(char | everything before) in bits, and a tint (dark = expected,
 * bright accent = shocked). Hover or focus a character for "the model gave it 3%; its top guess was
 * ‘e’". The meter shows perplexity = 2^(mean bits) on a log scale, with a fair 33-sided die (a
 * model that knows nothing) marked. Presets show that perplexity depends on the text: its own kind of
 * story (≈1.3), grown-up English (≫ 33!), random letters, and an invented code said twice (the second
 * copy is cheap: in-context copying). Guess mode: you guess the hidden next character; your guess
 * count is compared with the model's rank of the true character. Links: "surprise" (5 accent: bars),
 * "prob" (1 blue: the probability readout), "ppl" (2 green: the perplexity meter).
 */
export function PerplexityStream({ preset = "story", text: t0, presets = true, editable = true, mode: m0 = "watch", revealed = false, title = "How surprised is the model? One character at a time", task }: PerplexityStreamProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const gpt = useTinyGPT(true);
  const [text, setText] = useState(t0 ?? PRESETS[preset].text);
  const [which, setWhich] = useState<string>(t0 ? "" : preset);
  const [mode, setMode] = useState<"watch" | "guess">(m0);
  const [shown, setShown] = useState(revealed ? 9999 : 1);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const [focus, setFocus] = useState<number | null>(null);
  // guess game
  const [tries, setTries] = useState<string[]>([]);
  const [scores, setScores] = useState<{ you: number; model: number }[]>([]);
  const sL = useLink("surprise"), pL = useLink("prob"), gL = useLink("ppl");

  const model = gpt.model;
  const vocab = useMemo(() => model?.config.vocab ?? [], [model]);
  const ids = useMemo(() => (model ? encodeChars(vocab, text).slice(0, 220) : []), [model, vocab, text]);
  const surp: Surprise[] = useMemo(() => (model && ids.length > 1 ? surprisals(model, ids) : []), [model, ids]);
  const n = Math.min(shown, ids.length);
  const visible = surp.slice(0, Math.max(0, n - 1));
  const mean = meanNats(visible.map((s) => s.nats));
  const ppl = visible.length ? Math.exp(mean) : 1;
  const bits = natsToBits(mean);
  const maxBits = visible.length ? Math.max(...visible.map((s) => natsToBits(s.nats))) : 0;

  useEffect(() => {
    if (reduced && mode === "watch") setShown(9999); // eslint-disable-line react-hooks/set-state-in-effect -- reduced motion: show the final frame
  }, [reduced, mode]);

  useRaf(playing && mode === "watch", (dt) => {
    const a = acc + dt;
    if (a < 0.09) return setAcc(a);
    setAcc(0);
    if (shown >= ids.length) {
      setPlaying(false);
      announce(`Done. Perplexity ${fmt(ppl, 2)}.`);
      return;
    }
    setShown((s) => s + 1);
  });

  const reset = (txt?: string) => {
    if (txt !== undefined) setText(txt);
    setShown(mode === "guess" ? 1 : reduced ? 9999 : 1);
    setPlaying(false);
    setTries([]);
    setScores([]);
    setFocus(null);
  };

  // guess mode: the hidden character is ids[n]
  const target = n < ids.length ? ids[n] : -1;
  const guess = (ch: string) => {
    if (target < 0 || !model) return;
    const id = vocab.indexOf(ch.toLowerCase());
    if (id < 0 || tries.includes(ch)) return;
    const nt = [...tries, ch];
    if (id === target) {
      const s = surp[n - 1];
      setScores((sc) => [...sc, { you: nt.length, model: s.rank }]);
      setTries([]);
      setShown(n + 1);
      announce(`Right! ${tokName(ch)} after ${nt.length} ${nt.length === 1 ? "guess" : "guesses"}. The model ranked it number ${s.rank}.`);
    } else setTries(nt);
  };
  const youAvg = scores.length ? scores.reduce((a, s) => a + s.you, 0) / scores.length : 0;
  const modelAvg = scores.length ? scores.reduce((a, s) => a + s.model, 0) / scores.length : 0;

  const value = { perplexity: Math.round(ppl * 100) / 100, bits: Math.round(bits * 100) / 100, shown: n, max: Math.round(maxBits * 10) / 10, guessed: scores.length }[task?.on ?? "perplexity"];
  const done = useTask(task, model ? value : NaN);

  const f = focus !== null && focus >= 1 && focus < n ? surp[focus - 1] : null;
  const W = 640, H = 132, bw = Math.max(2, Math.min(14, W / Math.max(40, ids.length)));
  const desc = model
    ? `${n} of ${ids.length} characters shown. Mean surprise ${fmt(bits, 2)} bits per character, perplexity ${fmt(ppl, 2)}. A fair 33-sided die would score 33.`
    : "Loading the model.";

  const controls = (
    <>
      <Pills label="mode" value={mode} options={[{ v: "watch", label: "watch the model" }, { v: "guess", label: "you guess (Shannon game)" }]} onChange={(v) => { setMode(v); setShown(v === "guess" ? 1 : 1); setTries([]); setScores([]); setPlaying(false); }} />
      {mode === "watch" && (
        <>
          <PlayButton playing={playing} onToggle={() => { if (reduced) return setShown(9999); if (shown >= ids.length) setShown(1); setPlaying((p) => !p); }} />
          <Button onClick={() => setShown((s) => Math.min(ids.length, s + 1))}>+1 char</Button>
          <Button onClick={() => setShown(9999)}>Show all</Button>
        </>
      )}
      <Button onClick={() => reset()}>Reset</Button>
      <ModelStatus state={gpt} />
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      {presets && (
        <div className="mb-2">
          <Pills label="text" value={which} options={Object.entries(PRESETS).map(([k, p]) => ({ v: k, label: p.label }))} onChange={(k) => { setWhich(k); reset(PRESETS[k].text); }} />
        </div>
      )}
      {editable && (
        <label className="mb-2 flex flex-col gap-1 text-sm">
          <span className="text-muted">Text to read (letters it knows: a–z without q, space and . , ! ? : &quot;)</span>
          <input value={text} maxLength={220} spellCheck={false} onChange={(e) => { setWhich(""); reset(e.target.value.toLowerCase()); }} className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink" />
        </label>
      )}
      {!model ? (
        <div className="grid h-60 place-items-center text-sm text-muted">{gpt.error ?? "loading TinyGPT…"}</div>
      ) : (
        <>
          <div className="mb-2 flex flex-wrap gap-y-1 rounded-lg border border-line bg-surface-2 p-2 font-mono text-sm" aria-label="Characters coloured by surprise">
            {ids.slice(0, n).map((id, i) => {
              const s = i ? surp[i - 1] : null;
              const b = s ? natsToBits(s.nats) : 0;
              const pct = Math.round(6 + 80 * Math.min(1, b / MAXB));
              return (
                <button
                  key={i}
                  type="button"
                  onMouseEnter={() => setFocus(i)}
                  onFocus={() => setFocus(i)}
                  onClick={() => setFocus(i)}
                  aria-label={s ? `${tokName(vocab[id])}: ${fmt(b, 1)} bits` : `${tokName(vocab[id])}: first character, no guess`}
                  className="min-w-[1.05em] rounded-sm px-px text-center"
                  style={{ background: s ? `color-mix(in srgb, var(--accent) ${pct}%, var(--surface))` : "transparent", outline: focus === i ? "2px solid var(--ink)" : undefined, color: b > 6 ? "var(--accent-ink, #000)" : undefined }}
                >
                  {tokLabel(vocab[id])}
                </button>
              );
            })}
            {mode === "guess" && target >= 0 && <span className="ml-0.5 animate-pulse rounded-sm border border-accent px-1 text-accent motion-reduce:animate-none">?</span>}
          </div>

          <svg viewBox={`0 0 ${W} ${H + 18}`} className="w-full" role="img" aria-label={`Surprise per character in bits; mean ${fmt(bits, 2)} bits`} {...sL.props}>
            {[0, 2, 4, 6, 8, 10].map((y) => (
              <g key={y}>
                <line x1={26} x2={W} y1={H - (y / MAXB) * (H - 20)} y2={H - (y / MAXB) * (H - 20)} stroke="var(--line)" strokeWidth={0.6} />
                <text x={22} y={H - (y / MAXB) * (H - 20) + 3} fontSize={9} textAnchor="end" fill="var(--muted)">{y}</text>
              </g>
            ))}
            <text x={30} y={9} fontSize={10} fill="var(--muted)">bits of surprise</text>
            <line x1={W - 210} x2={W - 190} y1={6} y2={6} stroke="var(--link-2)" strokeDasharray="4 3" />
            <text x={W - 4} y={9} fontSize={9.5} textAnchor="end" fill="var(--link-2)">fair 33-sided die = 5.04 bits</text>
            {/* fair-die line: log2 33 */}
            <line x1={26} x2={W} y1={H - (Math.log2(33) / MAXB) * (H - 20)} y2={H - (Math.log2(33) / MAXB) * (H - 20)} stroke="var(--link-2)" strokeDasharray="4 3" strokeWidth={1} />
            {visible.map((s, i) => {
              const b = Math.min(MAXB, natsToBits(s.nats));
              const h = (b / MAXB) * (H - 20);
              return <rect key={i} x={28 + (i + 1) * bw} y={H - h} width={Math.max(1, bw - 1)} height={Math.max(0.5, h)} fill="var(--accent)" opacity={focus === i + 1 ? 1 : sL.on ? 0.95 : 0.75} />;
            })}
            <line x1={26} x2={W} y1={H} y2={H} stroke="var(--muted)" strokeWidth={0.8} />
            <text x={30} y={H + 13} fontSize={9} fill="var(--muted)">characters →</text>
          </svg>

          <p className="mt-1 min-h-10 text-sm" {...pL.props} style={{ color: pL.on ? "var(--link-1)" : undefined }}>
            {f ? (
              <>
                “<b>{tokLabel(vocab[f.token])}</b>”: the model gave it <b style={{ color: "var(--link-1)" }}>{fmt(f.p * 100, f.p < 0.01 ? 2 : 1)}%</b> → surprise {fmt(natsToBits(f.nats), 2)} bits. It was guess number {f.rank}
                {f.rank > 1 ? <> (its top guess was “{tokLabel(vocab[f.best])}”)</> : null}.
              </>
            ) : (
              <span className="text-muted">Hover or tap a character to see how likely the model thought it was.</span>
            )}
          </p>

          <div className="mt-2 grid gap-3 sm:grid-cols-[1fr_auto] sm:items-end" {...gL.props}>
            <LogMeter
              value={ppl}
              lo={1}
              hi={1000}
              color={gL.on ? "var(--link-2)" : "var(--accent)"}
              label="Perplexity meter"
              format={(v) => `perplexity ${fmt(v, 2)}`}
              marks={[{ v: 1, label: "1 sure" }, { v: 33, label: "33 fair die" }, { v: 1000, label: "1000" }]}
            />
            <div className="text-right font-mono text-sm tabular-nums">
              <div>
                perplexity <b className="text-lg" style={{ color: "var(--link-2)" }}>{fmt(ppl, ppl < 10 ? 2 : 0)}</b>
              </div>
              <div className="text-xs text-muted">{fmt(bits, 2)} bits/char · {fmt(mean, 3)} nats</div>
            </div>
          </div>

          {mode === "guess" && (
            <div className="mt-3 rounded-lg border border-line p-2 text-sm">
              {target < 0 ? (
                <p>Finished! You needed {fmt(youAvg, 2)} guesses per character on average; the model needed {fmt(modelAvg, 2)}.</p>
              ) : (
                <>
                  <label className="flex flex-wrap items-center gap-2">
                    <span>Guess the hidden next character:</span>
                    <input
                      value=""
                      onChange={(e) => e.target.value && guess(e.target.value.slice(-1))}
                      maxLength={1}
                      aria-label="Your guess for the next character"
                      className="min-h-11 w-14 rounded-lg border border-line bg-surface px-2 text-center font-mono text-ink"
                    />
                    <Button onClick={() => guess(" ")}>space</Button>
                    <Button onClick={() => { if (target >= 0) { const s = surp[n - 1]; setScores((sc) => [...sc, { you: tries.length + 5, model: s.rank }]); setTries([]); setShown(n + 1); } }}>Give up (+5)</Button>
                  </label>
                  <p className="mt-1 font-mono text-xs text-muted">wrong so far: {tries.length ? tries.map(tokLabel).join(" ") : "none"}</p>
                </>
              )}
              <p className="mt-1 font-mono text-xs">
                you: {scores.length ? fmt(youAvg, 2) : "–"} guesses/char · model: {scores.length ? fmt(modelAvg, 2) : "–"} · {scores.length} solved
              </p>
            </div>
          )}
          <BigModelNote>a live big model will read the same text here, so you can compare its perplexity with TinyGPT&apos;s.</BigModelNote>
        </>
      )}
    </Frame>
  );
}

export const demo: PerplexityStreamProps = { revealed: true };
