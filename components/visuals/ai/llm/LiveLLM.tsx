"use client";
// @visual view
// @height 560
import { useEffect, useMemo, useRef, useState } from "react";
import { usePathname } from "next/navigation";
import { Button, Frame, Slider, fmt } from "../../shared";
import { Pills } from "../aiKit";
import { LlmBadge } from "./LlmBadge";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { t } from "@/lib/i18n";
import { kitCompare, kitGenerate, lessonIdFromPath, llmEnabled, loadFixtures, pickKitFixture, type CompareRow, type Outcome } from "@/lib/llm/client";
import { KIT_PROMPTS, LIMITS, MODELS, MODEL_IDS, entropyBits, reweight, type KitFixtures, type KitPromptId, type LlmResult, type ModelId } from "@/lib/llm/shared";

export type LiveLLMProps = {
  /** canned prompt ids from KIT_PROMPTS in lib/llm/shared.ts (default cat, colour, capital, robot) */
  prompts?: KitPromptId[];
  /** prompt selected at start (default the first of `prompts`) */
  prompt?: KitPromptId;
  /** models offered in the picker (default all: gemma, nemotron, groq-oss) */
  models?: ModelId[];
  model?: ModelId;
  /** starting temperature 0–2 (default 1) */
  temperature?: number;
  /** show the "Compare 3 models" button (default true) */
  compare?: boolean;
  /** let learners type their own prompt (only when live, and only on lessons the server allows: L5+ and not kids-tagged) */
  freeText?: boolean;
  /** lesson id for the server's free-text check (default: read from the URL) */
  lesson?: string;
  /** exercise: on "temperature" (slider value), "entropy" (bits at the selected token), "topProb" (% of the
   *  most likely token at the selected position), "tokens" (generated tokens), "compared" (1 after a comparison) */
  task?: TaskSpec & { on?: "temperature" | "entropy" | "topProb" | "tokens" | "compared" };
};

type View = Outcome<LlmResult> & { recordedAt?: string };

/**
 * LiveLLM: a real language model continues a canned prompt. Every generated token is a button; select one to
 * see the top-5 next-token probabilities the model was choosing between, re-weighted live by the temperature
 * slider (p ∝ exp(log p · T₀ / T)). "Generate" asks the live model at the slider temperature, "Sample again"
 * draws another seed (0–4), "Compare 3 models" runs the same prompt on Google Gemma, NVIDIA Nemotron and
 * OpenAI gpt-oss (Groq) side by side. With the API off or offline it plays recordings and says so (badge).
 * Props: prompts, prompt, models, model, temperature, compare, freeText, lesson, task (see type).
 * Link ids: "prob" bars (5, accent), "temperature" slider (1), "token" selected token (2).
 */
export function LiveLLM(props: LiveLLMProps) {
  const prompts = (props.prompts?.length ? props.prompts : (["cat", "colour", "capital", "robot"] as KitPromptId[])).filter((p) => p in KIT_PROMPTS);
  const models = (props.models?.length ? props.models : MODEL_IDS).filter((m) => m in MODELS);
  const [promptId, setPromptId] = useState<KitPromptId>(props.prompt && prompts.includes(props.prompt) ? props.prompt : prompts[0]);
  const [model, setModel] = useState<ModelId>(props.model && models.includes(props.model) ? props.model : models[0]);
  const [T, setT] = useState(props.temperature ?? 1);
  const [seed, setSeed] = useState(0);
  const [own, setOwn] = useState("");
  const [useOwn, setUseOwn] = useState(false);
  const [view, setView] = useState<View | null>(null);
  const [busy, setBusy] = useState(false);
  const [sel, setSel] = useState(0);
  const [shown, setShown] = useState(0);
  const [rows, setRows] = useState<CompareRow[] | null>(null);
  const challengeRef = useRef<HTMLDivElement>(null);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const pathname = usePathname();
  const lessonId = props.lesson ?? lessonIdFromPath(pathname);
  const live = llmEnabled();
  const linkProb = useLink("prob");
  const linkT = useLink("temperature");
  const linkTok = useLink("token");

  async function run(p: KitPromptId, m: ModelId, temp: number, s: number, text?: string) {
    setBusy(true);
    setRows(null);
    const opts = { challenge: () => challengeRef.current };
    const [out, fx] = await Promise.all([
      kitGenerate({ lessonId, promptId: text ? undefined : p, userText: text, model: m, temperature: temp, seed: s, topK: LIMITS.topK }, opts),
      loadFixtures<KitFixtures>("kit"),
    ]);
    setView({ ...out, recordedAt: fx?.recordedAt });
    setBusy(false);
    const toks = out.source === "none" ? [] : out.data.tokens ?? [];
    const firstChoice = toks.findIndex((x) => x.top.length > 1 && x.top[0][1] - x.top[1][1] < 3);
    setSel(Math.max(0, firstChoice));
    setShown(0);
    if (out.source !== "none") announce(`${out.source === "live" ? "Live" : "Recorded"} answer: ${out.data.text.slice(0, 120)}`);
  }

  // A recording is on screen at once (no waiting, no API call) so the learner can poke it straight away.
  useEffect(() => {
    let off = false;
    loadFixtures<KitFixtures>("kit").then((fx) => {
      const rec = pickKitFixture(fx, promptId, model, T, 0);
      if (off || !rec) return;
      setView({ source: "recorded", data: rec, reason: "initial", recordedAt: fx?.recordedAt });
      const i = (rec.tokens ?? []).findIndex((x) => x.top.length > 1 && x.top[0][1] - x.top[1][1] < 3);
      setSel(Math.max(0, i));
    });
    return () => {
      off = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const result = view && view.source !== "none" ? view.data : null;
  const tokens = useMemo(() => result?.tokens ?? [], [result]);

  // Token-by-token reveal (instant with reduced motion).
  useEffect(() => {
    if (!result || reduced) return;
    const n = tokens.length || 1;
    const id = setInterval(() => setShown((s) => (s >= n ? (clearInterval(id), s) : s + 1)), 45);
    return () => clearInterval(id);
  }, [result, tokens.length, reduced]);

  const visible = reduced ? tokens.length : shown;
  const cur = tokens[sel];
  const probs = useMemo(() => (cur ? reweight(cur.top, T, result?.lpTemp ?? 1) : []), [cur, T, result?.lpTemp]);
  const bits = entropyBits(probs);
  const topP = probs.length ? Math.max(...probs) : 0;

  const taskValue =
    props.task?.on === "entropy" ? bits : props.task?.on === "topProb" ? topP * 100 : props.task?.on === "tokens" ? tokens.length : props.task?.on === "compared" ? (rows ? 1 : 0) : T;
  const done = useTask(props.task, taskValue);

  const choose = (p: KitPromptId) => {
    setPromptId(p);
    setUseOwn(false);
    setSeed(0);
    run(p, model, T, 0);
  };
  const pickModel = (m: ModelId) => {
    setModel(m);
    run(promptId, m, T, seed, useOwn ? own : undefined);
  };
  const again = () => {
    const s = (seed + 1) % 5;
    setSeed(s);
    run(promptId, model, T, s, useOwn ? own : undefined);
  };
  const compare = async () => {
    setBusy(true);
    const r = await kitCompare(
      { lessonId, promptId: useOwn ? undefined : promptId, userText: useOwn ? own : undefined, models, temperature: T, seed, topK: 0 },
      { challenge: () => challengeRef.current },
    );
    setRows(r);
    setBusy(false);
    announce(`Compared ${r.filter((x) => x.source !== "none").length} models`);
  };

  const promptText = useOwn ? own : KIT_PROMPTS[promptId].text;
  const fallbackText = result && !tokens.length ? result.text : null;
  const pct = (p: number) => (p >= 0.995 ? "≈100%" : p < 0.001 ? "<0.1%" : `${fmt(p * 100, p < 0.1 ? 1 : 0)}%`);

  return (
    <Frame
      title={t("livellm.title")}
      desc={`Prompt: ${promptText}. ${result ? `Model output: ${result.text}.` : ""} ${cur ? `Selected token "${cur.t}": top choice ${pct(topP)} at temperature ${fmt(T, 1)}, uncertainty ${fmt(bits, 2)} bits.` : ""}`}
      controls={
        <>
          <Pills label={t("livellm.prompt")} value={useOwn ? ("own" as string) : promptId} options={prompts.map((p) => ({ v: p as string, label: KIT_PROMPTS[p].label }))} onChange={(p) => choose(p as KitPromptId)} />
          <Pills label={t("livellm.model")} value={model} options={models.map((m) => ({ v: m, label: MODELS[m].label }))} onChange={pickModel} />
          <div className="flex w-full flex-wrap items-center gap-3" {...linkT.props}>
            <Slider label={t("livellm.temperature")} value={T} min={0} max={2} step={0.1} onChange={setT} format={(v) => fmt(v, 1)} color="var(--link-1)" />
          </div>
          <Button onClick={() => run(promptId, model, T, seed, useOwn ? own : undefined)}>▶ {t("livellm.generate")}</Button>
          <Button onClick={again}>↻ {t("livellm.again")}</Button>
          {props.compare !== false && models.length > 1 && <Button onClick={compare}>⇶ {t("livellm.compare")}</Button>}
        </>
      }
    >
      <TaskBanner task={props.task} done={done} />
      {props.freeText && live && (
        <form
          className="mb-3 flex flex-wrap gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            if (!own.trim()) return;
            setUseOwn(true);
            run(promptId, model, T, seed, own.trim());
          }}
        >
          <input
            value={own}
            maxLength={LIMITS.userText}
            onChange={(e) => setOwn(e.target.value)}
            aria-label={t("livellm.ownText")}
            placeholder={t("livellm.ownText")}
            className="min-h-11 min-w-0 flex-1 basis-60 rounded-lg border border-line bg-bg px-3 py-2"
          />
          <button type="submit" className="min-h-11 rounded-lg border border-line px-3 py-1.5 text-sm hover:border-accent">
            {t("askdot.send")}
          </button>
        </form>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2">
        {view && <LlmBadge source={view.source} model={result?.model} provider={result?.provider} date={view.recordedAt} />}
        {busy && <span className="text-xs text-muted">{t("llm.thinking")}</span>}
      </div>

      <div className="mt-2 rounded-xl border border-line bg-bg p-3 font-mono text-base leading-relaxed" aria-live="polite">
        <span className="whitespace-pre-wrap text-muted">{promptText}</span>
        {fallbackText && <span className="whitespace-pre-wrap text-ink"> {fallbackText}</span>}
        {tokens.length > 0 && !/\s$/.test(promptText) && !/^\s/.test(tokens[0].t) && " "}
        {tokens.slice(0, visible).map((tk, i) => {
          const p = Math.exp(tk.lp * (result?.lpTemp && result.lpTemp >= 0.05 ? result.lpTemp : 1));
          const on = i === sel;
          return (
            <button
              key={i}
              type="button"
              onClick={() => setSel(i)}
              aria-pressed={on}
              aria-label={`token ${JSON.stringify(tk.t)}, probability ${pct(p)}`}
              {...(on ? linkTok.props : {})}
              className={`whitespace-pre-wrap rounded-sm px-px align-baseline ${on ? "outline outline-2 outline-[var(--link-2)]" : "hover:outline hover:outline-1 hover:outline-line"}`}
              style={{ background: `color-mix(in srgb, var(--accent) ${Math.round((1 - p) * 55)}%, transparent)` }}
            >
              {tk.t}
            </button>
          );
        })}
        {view?.source === "none" && <p className="mt-2 font-sans text-sm text-muted">{t("llm.none")}</p>}
      </div>

      {tokens.length > 0 ? (
        <div className="mt-3" {...linkProb.props}>
          <p className="mb-2 text-xs text-muted">{t("livellm.pick")}</p>
          {cur && (
            <ul className="space-y-1.5" aria-label={`Next-token choices after the prompt and ${sel} generated tokens`}>
              {cur.top.map(([tok], i) => {
                const chosen = tok === cur.t;
                return (
                  <li key={i} className="flex items-center gap-2 text-sm">
                    <span className={`w-24 shrink-0 truncate text-right font-mono ${chosen ? "text-accent" : ""}`} title={tok}>
                      {JSON.stringify(tok)}
                    </span>
                    <span className="relative h-5 min-w-0 flex-1 overflow-hidden rounded bg-line/40">
                      <span
                        className="absolute inset-y-0 left-0 rounded transition-[width] duration-200 motion-reduce:transition-none"
                        style={{ width: `${Math.max(0.5, probs[i] * 100)}%`, background: chosen ? "var(--accent)" : "var(--link-1)", opacity: linkProb.on || chosen ? 1 : 0.75 }}
                      />
                    </span>
                    <span className="w-14 shrink-0 text-right font-mono tabular-nums">{pct(probs[i])}</span>
                  </li>
                );
              })}
            </ul>
          )}
          <p className="mt-2 font-mono text-xs text-muted">{t("livellm.entropy", { bits: fmt(bits, 2) })} · T = {fmt(T, 1)}</p>
        </div>
      ) : (
        result && <p className="mt-3 text-xs text-muted">{t("livellm.noProbs")}</p>
      )}

      {rows && (
        <div className="mt-4 grid gap-3 sm:grid-cols-3" data-testid="llm-compare">
          {rows.map((r) => (
            <div key={r.model} className="rounded-xl border border-line p-3">
              <p className="font-semibold">{MODELS[r.model].label}</p>
              <div className="my-1">
                <LlmBadge source={r.source} provider={"provider" in r ? r.provider : undefined} date={view?.recordedAt} />
              </div>
              <p className="whitespace-pre-wrap font-mono text-sm">
                <span className="text-muted">{promptText}</span> {"text" in r ? r.text : <span className="font-sans text-muted">{t("llm.noColumn")}</span>}
              </p>
            </div>
          ))}
        </div>
      )}
      <div ref={challengeRef} className="mt-2 empty:hidden" />
    </Frame>
  );
}

export const demo: LiveLLMProps = { prompts: ["cat", "colour", "fewshot", "cot"], temperature: 1 };
