"use client";
// @visual view
// @height 900
// All eight attention heads of the real TinyGPT (lib/ml/gpt.ts) side by side on one prompt, each
// nicknamed from what it measurably does (headProfile in lib/ml/transformer.ts), with a switch to
// turn any head off and a live "copy meter" (Olsson et al. 2022: induction heads). Head-view idea
// after bertviz (Vig 2019, Apache-2.0); code written from scratch.
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, fmt } from "../../shared";
import { encodeChars, forward } from "@/lib/ml/gpt";
import { headNickname, headProfile, type HeadProfile } from "@/lib/ml/transformer";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useThemeRGB } from "../../chaos/fractalCanvas";
import { ModelStatus, tokLabel, tokName, useIdle, useTinyGPT } from "../gptKit";
import { heat } from "./kit";

export type HeadsGalleryProps = {
  /** Prompt (TinyGPT characters; ≤ 64). Default: a secret code said twice. */
  prompt?: string;
  /** Head shown large at first, "layer.head" 0-based (default "1.2", the copy head). */
  head?: string;
  /** Heads switched off at the start, e.g. ["1.2"]. */
  ablate?: string[];
  /** Query position highlighted at first (default: inside the second copy). */
  query?: number;
  title?: string;
  /**
   * on: "copy" (mean probability of the right next letter on copyable positions, 2 dp), "ablated"
   * (number of heads switched off), "head" (selected head index 0–7 = layer·4 + head), "query".
   */
  task?: TaskSpec & { on?: "copy" | "ablated" | "head" | "query" };
};

const sh2 = (v: number) => fmt(v, 2).replace(/^0\./, ".");
const DEFAULT = 'tavi made a code: "zemo kipu." nell said it back: "zemo kipu.';
const NICK: Record<string, string> = { copy: "copy (induction)", previous: "previous letter", punctuation: "punctuation", "word gaps": "word gaps", mixed: "mixed" };

/** Positions t (with a next token) whose last two characters already appeared earlier: copyable. */
function copyable(chars: string[]) {
  const out: number[] = [];
  for (let t = 1; t < chars.length - 1; t++) {
    for (let k = 1; k < t - 1; k++)
      if (chars[k] === chars[t] && chars[k - 1] === chars[t - 1]) {
        out.push(t);
        break;
      }
  }
  return out;
}

/**
 * HeadsGallery — TinyGPT's 2 layers × 4 heads as eight mini heatmaps (row = query, column = key,
 * brighter = more attention), each with a measured nickname: "previous letter" (weight on t−1),
 * "copy (induction)" (weight on the letter that followed the last time this pair appeared),
 * "punctuation", "word gaps" or "mixed", plus its numbers. Click a head to open it: the prompt is
 * drawn as text with every character glowing by how much the chosen query letter attends to it
 * (click a letter to make it the query). Each head has an on/off switch; the copy meter re-runs the
 * model live and shows how well it predicts the repeated letters, so switching off L2·H3 breaks
 * copying. Links: "attn" (5 accent: attention), "copy" (2 green: copy meter), "off" (4 pink: switches).
 */
export function HeadsGallery({ prompt: p0 = DEFAULT, head = "1.2", ablate = [], query: q0, title, task }: HeadsGalleryProps) {
  const announce = useAnnounce();
  const idle = useIdle();
  const gpt = useTinyGPT(idle);
  const [prompt, setPrompt] = useState(p0);
  const [sel, setSel] = useState(head);
  const [off, setOff] = useState<string[]>(ablate);
  const [qS, setQ] = useState<number | null>(q0 ?? null);
  const la = useLink("attn"), lc = useLink("copy"), lo = useLink("off");

  const data = useMemo(() => {
    const m = gpt.model;
    if (!m) return null;
    const tokens = encodeChars(m.config.vocab, prompt).slice(0, m.config.ctx);
    if (tokens.length < 2) return null;
    const chars = tokens.map((t) => m.config.vocab[t]);
    const base = forward(m, tokens);
    const abl = off.length ? forward(m, tokens, { ablate: off }) : base;
    const cp = copyable(chars);
    const score = (tr: typeof base) => (cp.length ? cp.reduce((s, t) => s + tr.probs[t][tokens[t + 1]], 0) / cp.length : 0);
    const profiles: HeadProfile[][] = base.layers.map((L) => L.heads.map((h) => headProfile(h.weights, chars)));
    return { tokens, chars, base, abl, cp, copyBase: score(base), copyNow: score(abl), profiles };
  }, [gpt.model, prompt, off]);

  const T = data?.chars.length ?? 0;
  const query = Math.min(qS ?? (data?.cp.length ? data.cp[Math.floor(data.cp.length / 2)] : T - 1), Math.max(0, T - 1));
  const [sl, sh] = sel.split(".").map(Number);
  const value = { copy: data ? Math.round(data.copyNow * 100) / 100 : NaN, ablated: off.length, head: sl * 4 + sh, query }[task?.on ?? "copy"];
  const done = useTask(task, value);

  const toggle = (id: string) => {
    const next = off.includes(id) ? off.filter((x) => x !== id) : [...off, id];
    setOff(next);
    const [l, h] = id.split(".").map(Number);
    announce(`Head L${l + 1}·H${h + 1} ${next.includes(id) ? "switched off" : "switched on"}.`);
  };

  const desc = data
    ? `Showing layer ${sl + 1} head ${sh + 1}. ${off.length} heads off. Copy meter ${Math.round(data.copyNow * 100)} percent (all heads on: ${Math.round(data.copyBase * 100)} percent).`
    : "Loading TinyGPT.";

  return (
    <Frame
      title={title ?? "Eight heads, eight different jobs"}
      desc={desc}
      controls={
        <>
          <Button onClick={() => setOff([])}>all heads on</Button>
          <ModelStatus state={gpt} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <label className="mb-3 flex flex-col gap-1 text-sm">
        <span className="text-muted">Prompt (make up a word, then say it again)</span>
        <input value={prompt} maxLength={64} spellCheck={false} onChange={(e) => { setPrompt(e.target.value.toLowerCase()); setQ(null); }} className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink" />
      </label>
      {!data ? (
        <div className="grid h-64 place-items-center text-sm text-muted">{gpt.error ?? "warming up TinyGPT…"}</div>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {data.base.layers.map((L, l) =>
              L.heads.map((h, hi) => {
                const id = `${l}.${hi}`, p = data.profiles[l][hi], nick = headNickname(p), isOff = off.includes(id);
                return (
                  <div key={id} className={`rounded-xl border p-1.5 ${sel === id ? "border-accent" : "border-line"}`} style={{ opacity: isOff ? 0.55 : 1 }}>
                    <button type="button" onClick={() => setSel(id)} aria-pressed={sel === id} className="block w-full text-left">
                      <div className="flex flex-wrap items-baseline justify-between gap-x-1 font-mono text-xs">
                        <span>L{l + 1}·H{hi + 1}</span>
                        <span className={nick === "mixed" ? "text-muted" : "text-accent"}>{NICK[nick]}</span>
                      </div>
                      <span {...la.props} className="block">
                        <MiniMap W={h.weights} query={query} off={isOff} />
                      </span>
                      <div className="mt-0.5 grid grid-cols-3 gap-x-1 font-mono text-[10px] leading-tight text-muted tabular-nums">
                        <span title="weight on the previous letter">prev<br />{sh2(p.prev)}</span>
                        <span title="weight on the letter to copy">copy<br />{sh2(p.copy)}</span>
                        <span title="mean distance looked back">back<br />{fmt(p.reach, 1)}</span>
                      </div>
                    </button>
                    <span {...lo.props} className="mt-1 block">
                      <button type="button" onClick={() => toggle(id)} aria-pressed={!isOff} className="min-h-9 w-full rounded-lg border border-line text-xs hover:border-accent aria-pressed:text-ink" style={{ color: isOff ? "var(--link-4)" : undefined }}>
                        {isOff ? "off: switch on" : "on: switch off"}
                      </button>
                    </span>
                  </div>
                );
              }),
            )}
          </div>
          <TextView chars={data.chars} W={data.base.layers[sl].heads[sh].weights} query={query} onPick={(t) => { setQ(t); announce(`Query ${tokName(data.chars[t])} at position ${t}.`); }} label={`L${sl + 1}·H${sh + 1}`} />
          <div className="mt-3 rounded-xl border border-line p-2" {...lc.props}>
            <div className="mb-1 flex flex-wrap items-baseline justify-between gap-2 text-sm">
              <span>
                <span style={{ color: "var(--link-2)" }}>copy meter</span>: how sure TinyGPT is of the next letter where it could copy
              </span>
              <span className="font-mono tabular-nums">
                {Math.round(data.copyNow * 100)}%{off.length > 0 && <span className="text-muted"> (all on: {Math.round(data.copyBase * 100)}%)</span>}
              </span>
            </div>
            <div className="relative h-3 rounded bg-surface-2">
              <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${data.copyNow * 100}%`, background: "var(--link-2)" }} />
              <div className="absolute inset-y-[-3px] w-0.5 bg-ink" style={{ left: `${data.copyBase * 100}%` }} aria-hidden />
            </div>
            <div className="mt-2 flex flex-wrap gap-0.5 font-mono text-xs" aria-label="Model's best guess at each copyable position">
              {data.cp.map((t) => {
                const pr = data.abl.probs[t];
                let am = 0;
                for (let i = 1; i < pr.length; i++) if (pr[i] > pr[am]) am = i;
                const ok = am === data.tokens[t + 1];
                return (
                  <span key={t} className="rounded px-1" style={{ background: ok ? "color-mix(in srgb, var(--ok) 25%, var(--surface))" : "color-mix(in srgb, var(--bad) 25%, var(--surface))" }} title={`after “${data.chars[t]}” the model guesses “${gpt.model!.config.vocab[am]}”`}>
                    {tokLabel(gpt.model!.config.vocab[am])}
                    <span className="sr-only">{ok ? " correct" : " wrong"}</span>
                  </span>
                );
              })}
            </div>
          </div>
        </>
      )}
    </Frame>
  );
}

function MiniMap({ W, query, off }: { W: Float32Array[]; query: number; off: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const th = useThemeRGB();
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const T = W.length, px = 2;
    cv.width = T * px;
    cv.height = T * px;
    const g = cv.getContext("2d")!;
    const a = th["--accent"], s = th["--surface"], m = th["--muted"];
    for (let q = 0; q < T; q++)
      for (let k = 0; k < T; k++) {
        if (k > q) {
          g.fillStyle = `rgba(${m.join(",")},0.07)`;
        } else {
          const w = Math.sqrt(W[q][k]) * (off ? 0.4 : 1);
          g.fillStyle = `rgb(${s.map((v, i) => Math.round(v + (a[i] - v) * w)).join(",")})`;
        }
        g.fillRect(k * px, q * px, px, px);
      }
    g.strokeStyle = `rgb(${th["--link-1"].join(",")})`;
    g.lineWidth = 1;
    g.strokeRect(0.5, query * px + 0.5, T * px - 1, px);
  }, [W, query, off, th]);
  return <canvas ref={ref} aria-hidden className="mt-1 aspect-square w-full rounded" style={{ imageRendering: "pixelated" }} />;
}

function TextView({ chars, W, query, onPick, label }: { chars: string[]; W: Float32Array[]; query: number; onPick: (t: number) => void; label: string }) {
  const row = W[query];
  const max = Math.max(...Array.from(row.slice(0, query + 1)));
  return (
    <div className="mt-3">
      <p className="mb-1 text-sm">
        <span className="font-mono text-accent">{label}</span>: the <span style={{ color: "var(--link-1)" }}>blue-boxed letter</span> asks; brighter letters are what it listens to. Click any letter.
      </p>
      <div className="flex flex-wrap gap-y-1 rounded-xl bg-surface-2 p-2 font-mono text-base leading-none" role="group" aria-label="Prompt letters; choose the query">
        {chars.map((c, t) => (
          <button
            key={t}
            type="button"
            onClick={() => onPick(t)}
            aria-label={`${tokName(c)} at ${t}${t <= query ? `, weight ${Math.round(row[t] * 100)} percent` : ""}`}
            aria-pressed={t === query}
            className="min-h-8 min-w-[1.05rem] rounded px-px"
            style={{ background: t <= query ? heat(row[t] / (max || 1)) : undefined, outline: t === query ? "2px solid var(--link-1)" : undefined, color: t > query ? "var(--muted)" : "var(--ink)" }}
          >
            {c === " " ? " " : c}
          </button>
        ))}
      </div>
    </div>
  );
}

export const demo: HeadsGalleryProps = {};
