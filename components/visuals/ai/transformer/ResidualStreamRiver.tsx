"use client";
// @visual view
// @height 980
// The residual stream of the real TinyGPT as a river: the embedding flows down; each attention and
// MLP sublayer adds its own vector into it; at every stage the "logit lens" (decode the stream right
// there with the final LayerNorm + unembedding; nostalgebraist 2020) shows what the model would
// guess so far. Sublayers can be switched off. Maths: lib/ml/transformer.ts (residualStream,
// logitLens). River picture inspired by Elhage et al. 2021 and bbycroft llm-viz (MIT); code from scratch.
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { encodeChars, rank } from "@/lib/ml/gpt";
import { logitLens, norm, residualStream } from "@/lib/ml/transformer";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { ModelStatus, divFill, maxAbs, tokLabel, tokName, useIdle, useTinyGPT } from "../gptKit";
import { useInView } from "./kit";

export type ResidualStreamRiverProps = {
  /** Prompt (default "zuko the fox went to the park. at the park, zu"). */
  prompt?: string;
  /** Sublayers off at the start, e.g. ["attn1", "mlp0"] (0-based layer). */
  off?: string[];
  /** Position to inspect (default the last). */
  position?: number;
  title?: string;
  /**
   * on: "skipped" (sublayers off), "top" (final probability of the top guess, 2 dp), "decided"
   * (first stage 0–4 whose lens already ranks the final answer first), "position", "length" (prompt length).
   */
  task?: TaskSpec & { on?: "skipped" | "top" | "decided" | "position" | "length" };
};

const SUB = ["attn0", "mlp0", "attn1", "mlp1"] as const;
const SUB_NAME = { attn0: "L1 attention", mlp0: "L1 MLP", attn1: "L2 attention", mlp1: "L2 MLP" };
const STAGE_SHORT = ["right at the embedding", "after L1 attention", "after L1 MLP", "after L2 attention", "only after the last MLP"];
const STAGE_NAME = ["embedding (token + position)", "after L1 attention", "after L1 MLP", "after L2 attention", "after L2 MLP = output"];

/**
 * ResidualStreamRiver — pick a letter of the prompt; its 64-number residual stream flows down the
 * orange river (river width = the stream's length ‖x‖). Four tributaries (L1 attention, L1 MLP,
 * L2 attention, L2 MLP) each add a vector (shown as an 8×8 grid: orange +, blue −). At each of
 * the five stages the logit lens shows the top-3 next letters if the model had to answer from the
 * stream right there. Switch a sublayer off and the stream passes it unchanged (that is the
 * residual connection), but later guesses change. "Write next" appends the model's best letter.
 * Play animates a pulse down the river. Links: "resid" (5 accent: stream), "attn" (1 blue:
 * attention writes), "mlp" (2 green: MLP writes), "lens" (3 yellow: logit-lens guesses).
 */
export function ResidualStreamRiver({ prompt: p0 = "zuko the fox went to the park. at the park, zu", off: off0 = [], position, title, task }: ResidualStreamRiverProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const idle = useIdle();
  const gpt = useTinyGPT(idle);
  const [box, inView] = useInView<HTMLDivElement>();
  const [prompt, setPrompt] = useState(p0);
  const [off, setOff] = useState<string[]>(off0);
  const [posS, setPos] = useState<number | null>(position ?? null);
  const [pulse, setPulse] = useState(1);
  const [playing, setPlaying] = useState(false);
  const lr = useLink("resid"), la = useLink("attn"), lm = useLink("mlp"), ll = useLink("lens");

  useRaf(playing && inView, (dt) => {
    setPulse((p) => {
      const n = p + dt * 0.35;
      if (n >= 1) setPlaying(false);
      return Math.min(1, n);
    });
  });

  const data = useMemo(() => {
    const m = gpt.model;
    if (!m) return null;
    const tokens = encodeChars(m.config.vocab, prompt).slice(-m.config.ctx);
    if (!tokens.length) return null;
    const st = residualStream(m, tokens, { attn: [off.includes("attn0"), off.includes("attn1")], mlp: [off.includes("mlp0"), off.includes("mlp1")] });
    return { m, tokens, st, chars: tokens.map((t) => m.config.vocab[t]) };
  }, [gpt.model, prompt, off]);

  const T = data?.tokens.length ?? 0;
  const pos = Math.min(posS ?? T - 1, Math.max(0, T - 1));
  const view = useMemo(() => {
    if (!data) return null;
    const stream = data.st.stages.map((s) => s[pos]);
    const writes = data.st.writes.map((w) => w[pos]);
    const lens = stream.map((x) => logitLens(data.m, x));
    const scale = Math.max(...stream.map((x) => maxAbs(x)));
    const wscale = Math.max(...writes.map((x) => maxAbs(x)), 1e-6);
    const norms = stream.map((x) => norm(x));
    const final = rank(lens[4])[0];
    const decided = lens.findIndex((p) => rank(p)[0] === final);
    return { stream, writes, lens, scale, wscale, norms, final, decided, top: lens[4][final] };
  }, [data, pos]);

  const vocab = data?.m.config.vocab ?? [];
  const value = { skipped: off.length, top: view ? Math.round(view.top * 100) / 100 : NaN, decided: view?.decided ?? NaN, position: pos, length: T }[task?.on ?? "skipped"];
  const done = useTask(task, value);
  const toggle = (id: string) => {
    const next = off.includes(id) ? off.filter((x) => x !== id) : [...off, id];
    setOff(next);
    announce(`${SUB_NAME[id as keyof typeof SUB_NAME]} ${next.includes(id) ? "off" : "on"}.`);
  };
  const writeNext = () => {
    if (!view || !data) return;
    setPrompt(prompt + vocab[view.final]);
    setPos(null);
    announce(`Wrote ${tokName(vocab[view.final])}.`);
  };
  const maxN = view ? Math.max(...view.norms) : 1;
  const shown = (i: number) => reduced || pulse >= i / 9;

  return (
    <Frame
      title={title ?? "The residual stream: a river every layer adds to"}
      desc={view ? `Position ${pos}, letter ${tokName(data!.chars[pos])}. Final guess ${tokName(vocab[view.final])} at ${Math.round(view.top * 100)} percent, first ranked top at stage ${view.decided}. ${off.length} sublayers off.` : "Loading TinyGPT."}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (!playing) setPulse(0); setPlaying(!playing); }} />
          <Button onClick={writeNext}>write next letter</Button>
          <Button onClick={() => setOff([])}>all on</Button>
          {T > 1 && <Slider label="letter" value={pos} min={0} max={T - 1} onChange={setPos} format={(v) => `${v}: ${tokLabel(data?.chars[v] ?? "")}`} color="var(--accent)" />}
          <ModelStatus state={gpt} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <label className="mb-3 flex flex-col gap-1 text-sm">
        <span className="text-muted">Prompt</span>
        <input value={prompt} maxLength={64} spellCheck={false} onChange={(e) => { setPrompt(e.target.value.toLowerCase()); setPos(null); }} className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink" />
      </label>
      <div ref={box}>
        {!view || !data ? (
          <div className="grid h-64 place-items-center text-sm text-muted">{gpt.error ?? "warming up TinyGPT…"}</div>
        ) : (
          <ol className="relative m-0 p-0" aria-label="Residual stream stages, top to bottom">
            {view.stream.map((x, s) => (
              <li key={`s${s}`} className="m-0 list-none p-0">
                {s > 0 && (
                  <Tributary
                    id={SUB[s - 1]}
                    w={view.writes[s - 1]}
                    scale={view.wscale}
                    isOff={off.includes(SUB[s - 1])}
                    onToggle={() => toggle(SUB[s - 1])}
                    link={SUB[s - 1].startsWith("attn") ? la : lm}
                    show={shown(2 * s - 1)}
                    width={(view.norms[s - 1] / maxN) * 22 + 6}
                  />
                )}
                <div className="flex items-stretch gap-3" style={{ opacity: shown(2 * s) ? 1 : 0.25, transition: "opacity .3s" }}>
                  <River width={(view.norms[s] / maxN) * 22 + 6} glow={lr.on} pulse={!reduced && playing && Math.abs(pulse * 9 - 2 * s) < 1} />
                  <div className="flex min-w-0 flex-1 flex-wrap items-center gap-3 py-1.5">
                    <div {...lr.props} className="flex-none">
                      <Grid8 v={x} scale={view.scale} label={`stream ${STAGE_NAME[s]}`} />
                    </div>
                    <div className="min-w-0 flex-1 basis-40">
                      <p className="font-mono text-xs text-muted">
                        {STAGE_NAME[s]} · ‖x‖ = {fmt(view.norms[s], 1)}
                      </p>
                      <div {...ll.props} className="mt-0.5 flex flex-wrap gap-1.5">
                        {rank(view.lens[s]).slice(0, 3).map((t, r) => (
                          <span key={t} className="rounded px-1.5 py-0.5 font-mono text-xs" style={{ background: `color-mix(in srgb, var(--link-3) ${Math.round(8 + 22 * view.lens[s][t])}%, var(--surface))`, outline: r === 0 && t === view.final ? "1px solid var(--accent)" : undefined, fontWeight: ll.on ? 700 : 400 }}>
                            “{tokLabel(vocab[t])}” {Math.round(view.lens[s][t] * 100)}%
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              </li>
            ))}
          </ol>
        )}
      </div>
      {view && data && (
        <p className="mt-2 text-sm">
          After “{data.chars.slice(Math.max(0, pos - 12), pos + 1).join("")}” TinyGPT writes <b className="font-mono text-accent">“{tokLabel(vocab[view.final])}”</b> ({Math.round(view.top * 100)}%). It first becomes the top guess <b>{STAGE_SHORT[view.decided]}</b>.
        </p>
      )}
    </Frame>
  );
}

function River({ width, glow, pulse }: { width: number; glow: boolean; pulse: boolean }) {
  return (
    <div className="relative flex w-10 flex-none justify-center" aria-hidden>
      <div className="absolute inset-y-0 left-1/2 -translate-x-1/2" style={{ width, background: "var(--accent)", opacity: glow ? 0.95 : 0.6, boxShadow: pulse ? "0 0 14px 4px var(--accent)" : undefined }} />
    </div>
  );
}

function Tributary({ id, w, scale, isOff, onToggle, link, show, width }: { id: string; w: Float32Array; scale: number; isOff: boolean; onToggle: () => void; link: ReturnType<typeof useLink>; show: boolean; width: number }) {
  const attn = id.startsWith("attn");
  const color = attn ? "var(--link-1)" : "var(--link-2)";
  return (
    <div className="flex items-stretch gap-3" style={{ opacity: show ? 1 : 0.25, transition: "opacity .3s" }}>
      <div className="relative flex w-10 flex-none justify-center" aria-hidden>
        <div className="absolute inset-y-0 left-1/2 -translate-x-1/2" style={{ width, background: "var(--accent)", opacity: 0.6 }} />
        <span className="absolute top-1/2 -translate-y-1/2 rounded-full border bg-surface px-1 font-mono text-sm" style={{ borderColor: color, color }}>
          +
        </span>
      </div>
      <div className="my-1 flex min-w-0 flex-1 flex-wrap items-center gap-3 rounded-xl border border-dashed p-1.5" style={{ borderColor: color }} {...link.props}>
        <div className="flex-none" style={{ opacity: isOff ? 0.25 : 1 }}>
          <Grid8 v={w} scale={scale} label={`${SUB_NAME[id as keyof typeof SUB_NAME]} write`} small />
        </div>
        <span className="font-mono text-xs" style={{ color, fontWeight: link.on ? 700 : 400 }}>
          {SUB_NAME[id as keyof typeof SUB_NAME]} adds {isOff ? "nothing (off)" : `‖Δ‖ = ${fmt(norm(w), 1)}`}
        </span>
        <button type="button" onClick={onToggle} aria-pressed={!isOff} className="ml-auto min-h-9 rounded-lg border border-line px-2 text-xs hover:border-accent">
          {isOff ? "switch on" : "switch off"}
        </button>
      </div>
    </div>
  );
}

function Grid8({ v, scale, label, small }: { v: ArrayLike<number>; scale: number; label: string; small?: boolean }) {
  const c = small ? 4 : 6, g = 1;
  return (
    <svg width={8 * (c + g)} height={8 * (c + g)} role="img" aria-label={label} className="block">
      {Array.from(v, (x, i) => (
        <rect key={i} x={(i % 8) * (c + g)} y={Math.floor(i / 8) * (c + g)} width={c} height={c} rx={1} fill={divFill(x, scale)} />
      ))}
    </svg>
  );
}

export const demo: ResidualStreamRiverProps = {};
