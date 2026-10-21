"use client";
// @visual view
// @height 640
// n-gram language model as a loaded die: count what followed the last n−1 words in 48 KB of
// original stories, turn the counts into a die, roll it (temperature reshapes the die), repeat.
import { useEffect, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Pills } from "../aiKit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { drawIndex, longestCopied, mulberry32, nextCounts, perplexity, storyTokens, trainNGram, withTemperature, type NGram } from "@/lib/ml/seq";
import { loadStories } from "@/lib/ml/loadSeq";

const FACE = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)"];
const MAX_N = 5;
const SHOW = 8;

export type NGramDiceProps = {
  /** Starting words (default "once there was a"). */
  prompt?: string;
  /** Order n: the die looks at the last n − 1 words (default 2). */
  n?: number;
  temperature?: number;
  /** Which order buttons to offer (default 1–4). */
  orders?: number[];
  /** Show the "surprise score" (perplexity) chart (default false). */
  perplexity?: boolean;
  seed?: number;
  title?: string;
  /**
   * on: "n", "temperature", "generated" (words rolled), "copied" (longest run of rolled words that appears word for word in
   * the stories), "faces" (how many different words the die can land on now).
   */
  task?: TaskSpec & { on?: "n" | "temperature" | "generated" | "copied" | "faces" };
};

/**
 * NGramDice — Shannon's 1948 game with a computer. The model counts, in 48 KB of original
 * mini-stories (the TinyGPT corpus), what came after the last n − 1 words, and turns those
 * counts into a loaded die: each face is a next word, its width its chance. Press Roll and a
 * marker skids across the die and lands on a word, which is added to the story; Play keeps rolling.
 * Temperature reshapes the die (low = always the favourite, high = wild). n = 1 ignores the past
 * (word soup); n = 4–5 copies whole sentences from the stories (the "copied" meter); a context that
 * never appeared has a blank die, so the model backs off to a shorter context (shown in pink).
 * Optional chart: perplexity on held-out stories by n. Links: "context" (1 blue, the words the die
 * looks at), "counts" (2 green, the count list), "die" (5 accent, the sampled distribution),
 * "temperature" (3 yellow), "backoff" (4 pink).
 */
export function NGramDice({ prompt: p0 = "once there was a", n: n0 = 2, temperature: t0 = 1, orders = [1, 2, 3, 4], perplexity: showPP = false, seed = 1, title = "Roll the word dice: write a story one word at a time", task }: NGramDiceProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [text, setText] = useState<string | null>(null);
  const [err, setErr] = useState(false);
  useEffect(() => {
    loadStories().then(setText, () => setErr(true));
  }, []);
  const data = useMemo(() => {
    if (!text) return null;
    const toks = storyTokens(text);
    const cut = Math.floor(toks.length * 0.9);
    const model: NGram = trainNGram(toks.slice(0, cut), MAX_N);
    return { toks: toks.slice(0, cut), held: toks.slice(cut), model };
  }, [text]);
  const pp = useMemo(() => (data && showPP ? [1, 2, 3, 4].map((k) => perplexity(data.model, data.held, 0.01, k)) : null), [data, showPP]);

  const [n, setN] = useState(n0);
  const [temp, setTemp] = useState(t0);
  const [prompt, setPrompt] = useState(p0);
  const [gen, setGen] = useState<string[]>([]);
  const [rolls, setRolls] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [spin, setSpin] = useState<{ t: number; u: number } | null>(null);
  const lCtx = useLink("context"), lCnt = useLink("counts"), lDie = useLink("die"), lT = useLink("temperature"), lB = useLink("backoff");

  const history = useMemo(() => [...storyTokens(prompt), ...gen], [prompt, gen]);
  // the die: counts for the longest usable context ≤ n − 1
  const die = (() => {
    if (!data) return null;
    for (let k = n; k >= 1; k--) {
      const c = nextCounts(data.model, history, k);
      if (c.size) {
        const entries = [...c.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
        const tot = entries.reduce((s, e) => s + e[1], 0);
        const raw = entries.map((e) => e[1] / tot);
        const probs = withTemperature(raw, temp);
        return { used: k, ctx: history.slice(history.length - Math.min(k - 1, history.length)), entries, tot, raw, probs };
      }
    }
    return null;
  })();

  const copied = useMemo(() => (data && gen.length ? longestCopied(data.toks, gen) : 0), [data, gen]);

  const roll = (animate: boolean) => {
    if (!die) return;
    const u = mulberry32(seed * 7919 + rolls * 104729 + n * 31)();
    const i = drawIndex(die.probs, u);
    if (i < 0) return;
    setRolls(rolls + 1);
    if (animate && !reduced) setSpin({ t: 0, u });
    else commit(die.entries[i][0], die.probs[i]);
  };
  const commit = (w: string, p: number) => {
    setGen((g) => [...g, w].slice(-120));
    if (!playing) announce(`Rolled "${w}", chance ${fmt(p * 100, 0)} percent.`);
  };
  useRaf(!!spin || playing, (dt) => {
    if (spin) {
      const t = spin.t + dt / (playing ? 0.28 : 0.75);
      if (t >= 1) {
        setSpin(null);
        if (die) {
          const i = drawIndex(die.probs, spin.u);
          if (i >= 0) commit(die.entries[i][0], die.probs[i]);
        }
      } else setSpin({ ...spin, t });
    } else if (playing) {
      if (gen.length >= 120) setPlaying(false);
      else roll(true);
    }
  });

  const faces = die ? die.probs.filter((p) => p > 0).length : 0;
  const value = task?.on === "n" ? n : task?.on === "temperature" ? temp : task?.on === "generated" ? gen.length : task?.on === "copied" ? copied : faces;
  const done = useTask(task, value);

  // die geometry (horizontal strip of faces)
  const W = 400, DH = 54;
  const shown = die ? die.entries.slice(0, SHOW).map((e, i) => ({ w: e[0], c: e[1], p: die.probs[i], raw: die.raw[i] })) : [];
  const restP = die ? die.probs.slice(SHOW).reduce((a, b) => a + b, 0) : 0;
  const segs: { w: string; c: number; p: number; raw: number; x: number; w0: number; color: string }[] = [];
  for (let i = 0, x = 0; i < shown.length; i++) {
    segs.push({ ...shown[i], x: x * W, w0: shown[i].p * W, color: FACE[i % 5] });
    x += shown[i].p;
  }
  const acc = shown.reduce((a, s) => a + s.p, 0);
  // marker position: skids back and forth, eases onto u
  const mk = spin ? Math.min(1, Math.max(0, spin.u + (1 - spin.t) ** 2 * 0.45 * Math.sin(spin.t * Math.PI * 6))) : null;
  const story = [...storyTokens(prompt), ...gen];
  const joined = (ws: string[]) => ws.join(" ").replace(/ ([.,!?:])/g, "$1");

  return (
    <Frame
      title={title}
      desc={!data ? "Loading stories." : `Order ${n}. ${die ? `Looking at: "${die.ctx.join(" ")}". ${faces} possible next words; favourite "${shown[0]?.w}" at ${fmt((shown[0]?.p ?? 0) * 100, 0)} percent.` : "No continuation."} Story so far: ${joined(story)}`}
      controls={
        <>
          <Button onClick={() => roll(true)}>🎲 roll</Button>
          <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />
          <Button onClick={() => { setGen([]); setPlaying(false); setRolls(0); }}>reset story</Button>
          <Pills label="n (words of memory + 1)" value={n} options={orders.map((k) => ({ v: k, label: `n=${k}` }))} onChange={(k) => { setN(k); announce(`n = ${k}: the die looks at the last ${k - 1} word${k === 2 ? "" : "s"}.`); }} />
          <span {...lT.props} className="contents">
            <Slider label="temperature" value={temp} min={0} max={2.5} step={0.05} format={(v) => (v < 0.001 ? "0 (greedy)" : fmt(v))} color="var(--link-3)" onChange={setTemp} />
          </span>
          <label className="flex w-full flex-col gap-1 text-sm">
            <span className="text-muted">start the story with</span>
            <input value={prompt} maxLength={80} onChange={(e) => { setPrompt(e.target.value); setGen([]); }} className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink" />
          </label>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {err && <p className="text-sm text-[var(--bad)]">Could not load the stories.</p>}
      {!data && !err && <p className="text-sm text-muted">Reading the storybook…</p>}
      {data && (
        <>
          <p className="mb-2 min-h-[4.5rem] rounded-lg border border-line p-2 font-mono text-sm leading-relaxed" aria-live="off">
            {storyTokens(prompt).map((w, i) => <span key={`p${i}`} className="text-muted">{(i && !/[.,!?:]/.test(w) ? " " : "") + w}</span>)}
            {gen.map((w, i) => <span key={i} className="text-ink">{(/[.,!?:]/.test(w) ? "" : " ") + w}</span>)}
            <span className="ml-1 inline-block w-2 animate-pulse bg-[var(--accent)] motion-reduce:animate-none">&nbsp;</span>
          </p>
          <div className="mb-2 flex flex-wrap items-center gap-1 text-sm" {...lCtx.props}>
            <span className="text-muted">die looks at:</span>
            {die && die.ctx.length ? die.ctx.map((w, i) => (
              <span key={i} className="rounded-md border px-1.5 py-0.5 font-mono" style={{ borderColor: "var(--link-1)", color: "var(--link-1)", borderWidth: lCtx.on ? 2 : 1 }}>{w}</span>
            )) : <span className="font-mono text-muted">(nothing — every word on its own)</span>}
            {die && die.used < n && (
              <span {...lB.props} className="ml-1 rounded-md px-1.5 py-0.5 text-xs" style={{ background: "color-mix(in srgb, var(--link-4) 25%, var(--surface))", color: "var(--ink)" }}>
                never seen with {n - 1} word{n === 2 ? "" : "s"} → backed off to n={die.used}
              </span>
            )}
          </div>
          <svg viewBox={`0 0 ${W} ${DH + 30}`} className="w-full" role="img" aria-label={`The die: ${shown.map((s) => `${s.w} ${fmt(s.p * 100, 0)}%`).join(", ")}${restP > 0.005 ? `, other words ${fmt(restP * 100, 0)}%` : ""}.`}>
            <g {...lDie.props}>
              {segs.map((s) => (
                <g key={s.w}>
                  <rect x={s.x + 1} y={10} width={Math.max(0, s.w0 - 2)} height={DH} rx={8} fill={`color-mix(in srgb, ${s.color} ${lDie.on ? 70 : 45}%, var(--surface))`} stroke={s.color} />
                  {s.w0 > s.w.length * 6.8 + 6 && (
                    <text x={s.x + s.w0 / 2} y={10 + DH / 2 + 5} fontSize={s.w0 > s.w.length * 9.2 + 10 ? 15 : 11} textAnchor="middle" fill="var(--ink)" fontFamily="monospace">{s.w}</text>
                  )}
                </g>
              ))}
              {restP > 0.002 && <rect x={acc * W + 1} y={10} width={Math.max(0, restP * W - 2)} height={DH} rx={6} fill="var(--line)" />}
            </g>
            {mk !== null && (
              <g transform={`translate(${mk * W} 0)`}>
                <path d="M0,8 L-7,0 L7,0 Z" fill="var(--ink)" />
                <line y1={8} y2={DH + 12} stroke="var(--ink)" strokeWidth={2.5} />
              </g>
            )}
            <text x={0} y={DH + 28} fontSize={11} fill="var(--muted)">{faces} face{faces === 1 ? "" : "s"} · wider face = more likely</text>
          </svg>
          <div className="grid gap-3 md:grid-cols-[1fr_auto]">
            <ol className="text-sm" {...lCnt.props} aria-label="What followed, and how often">
              {shown.map((s, i) => (
                <li key={s.w} className="grid grid-cols-[6.5rem_1fr_4.5rem] items-center gap-2 py-0.5">
                  <span className="truncate font-mono" style={{ color: FACE[i % 5] }}>{s.w}</span>
                  <span className="relative h-3 rounded bg-[var(--line)]">
                    <span className="absolute inset-y-0 left-0 rounded border" style={{ width: `${s.raw * 100}%`, borderColor: "var(--link-2)" }} />
                    <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${s.p * 100}%`, background: "var(--accent)", opacity: 0.85 }} />
                  </span>
                  <span className="text-right font-mono text-xs tabular-nums text-muted">{s.c}× · {fmt(s.p * 100, 0)}%</span>
                </li>
              ))}
              <li className="pt-1 text-xs text-muted">green outline = counts ÷ total ({die?.tot ?? 0} times) · orange = after temperature</li>
            </ol>
            <div className="min-w-[12rem] text-sm">
              <p className="font-mono tabular-nums">rolled <b>{gen.length}</b> words</p>
              <p className="font-mono tabular-nums" style={{ color: copied >= 8 ? "var(--accent)" : undefined }}>longest copy from the book: <b>{Math.max(0, copied)}</b> words{copied >= 8 ? " 📋" : ""}</p>
              {pp && (
                <div className="mt-2">
                  <p className="text-xs text-muted">surprise on new stories (perplexity, lower = better guesser)</p>
                  {pp.map((v, k) => (
                    <div key={k} className="flex items-center gap-2 font-mono text-xs">
                      <span className="w-8">n={k + 1}</span>
                      <span className="h-2.5 rounded" style={{ width: `${Math.min(100, (v / pp[0]) * 100)}%`, minWidth: 2, maxWidth: 140, background: k + 1 === n ? "var(--accent)" : "var(--link-1)" }} />
                      <span className="tabular-nums">{v.toFixed(1)}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </Frame>
  );
}

export const demo: NGramDiceProps = { n: 3, perplexity: true };
