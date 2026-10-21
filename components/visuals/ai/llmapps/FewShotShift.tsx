"use client";
// @visual view
// @height 620
// In-context learning on a real big model: add or remove example cards in front of the same
// question and watch the next-token odds move. Data: real top-5 log-probs from Google Gemma 4 and
// NVIDIA Nemotron 3 (Workers AI), recorded by scripts/ml/record-fixtures.mjs; live when the site is
// built with NEXT_PUBLIC_LLM=1. Written from scratch for MathMotion.
import { useEffect, useMemo, useState } from "react";
import { usePathname } from "next/navigation";
import { Button, Frame } from "../../shared";
import { Pills } from "../aiKit";
import { LlmBadge } from "../llm/LlmBadge";
import { ProbRow, pctText, showTok } from "./kit";
import { Mascot } from "@/components/visuals/Mascot";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { kitGenerate, lessonIdFromPath, llmEnabled, loadFixtures, pickKitFixture } from "@/lib/llm/client";
import { KIT_PROMPTS, LIMITS, type KitFixtures, type KitPromptId, type LlmResult, type ModelId } from "@/lib/llm/shared";

type GameId = "capital" | "language" | "food" | "mixed" | "mood" | "flip";
type Family = "japan" | "mood";
const GAMES: Record<GameId, { label: string; ids: KitPromptId[]; target?: string; family: Family }> = {
  capital: { label: "Capitals", ids: ["icl-0", "icl-cap-1", "icl-cap-2", "icl-cap-3"], target: "Tokyo", family: "japan" },
  language: { label: "Languages", ids: ["icl-0", "icl-lang-1", "icl-lang-2", "icl-lang-3"], target: "Japanese", family: "japan" },
  food: { label: "Foods", ids: ["icl-0", "icl-food-1", "icl-food-2", "icl-food-3"], target: "sushi", family: "japan" },
  mixed: { label: "Mixed up", ids: ["icl-0", "icl-cap-1", "icl-mix-2", "icl-mix-3"], family: "japan" },
  mood: { label: "Movie mood", ids: ["mood-0", "mood-1", "fewshot", "mood-3"], target: "happy", family: "mood" },
  flip: { label: "Swapped labels", ids: ["mood-0", "flip-1", "flip-2", "flip-3"], target: "sad", family: "mood" },
};
const FAMILY_TARGETS: Record<Family, { word: string; color: string }[]> = {
  japan: [
    { word: "Tokyo", color: "var(--link-1)" },
    { word: "Japanese", color: "var(--link-2)" },
    { word: "sushi", color: "var(--link-3)" },
  ],
  mood: [
    { word: "happy", color: "var(--link-1)" },
    { word: "sad", color: "var(--link-4)" },
  ],
};

export type FewShotShiftProps = {
  /** which example game is dealt first (default "capital") */
  game?: GameId;
  /** games offered as pills (default all six) */
  games?: GameId[];
  /** example cards in the prompt at the start, 0–3 (default 0) */
  examples?: number;
  /** "gemma" (default) or "nemotron" */
  model?: Extract<ModelId, "gemma" | "nemotron">;
  title?: string;
  /**
   * Visual exercise. `on`: "examples" (cards in the prompt), "target" (% chance the model gives the
   * current game's answer, e.g. Tokyo for Capitals), "top" (% of the most likely next token).
   */
  task?: TaskSpec & { on?: "examples" | "target" | "top" };
};

/**
 * Probability mass of tokens that start the word (" Tok" counts for "Tokyo"; case and spaces
 * ignored). "Japan" itself is left out: there it means the model is repeating the question.
 */
function massFor(top: [string, number][], word: string): number {
  const w = word.toLowerCase();
  return top.reduce((s, [tok, lp]) => {
    const t = tok.trim().toLowerCase();
    return t && t !== "japan" && w.startsWith(t) ? s + Math.exp(lp) : s;
  }, 0);
}

const cardsOf = (id: KitPromptId) => KIT_PROMPTS[id].text.split("\n").slice(0, -1);
const queryOf = (id: KitPromptId) => KIT_PROMPTS[id].text.split("\n").at(-1) ?? "";

/**
 * FewShotShift: a real large model (Google Gemma 4 or NVIDIA Nemotron 3) sees example cards and then
 * the same question ("Japan →" or "I laughed the whole time →"). Tap a ghost card or press "Add
 * example" to put it into the prompt, tap a card to take it out. The bars show the model's actual
 * top-5 next-token probabilities; the small chart tracks how likely each rule's answer is as cards
 * are added (0–3), so you can watch in-context learning switch the model from "keep writing the
 * sentence" to "play this game". Break it: "Swapped labels" teaches the opposite mood, and only with
 * enough examples does the model follow. Recorded by default; "Ask live" re-asks the model when the
 * site is built with NEXT_PUBLIC_LLM=1. Link ids: "cards" (1 blue), "query" (5 accent), "probs" (2 green).
 */
export function FewShotShift({ game: g0 = "capital", games, examples = 0, model: m0 = "gemma", title = "Add examples, watch the odds move", task }: FewShotShiftProps) {
  const offered = (games?.length ? games : (Object.keys(GAMES) as GameId[])).filter((g) => g in GAMES);
  const [game, setGame] = useState<GameId>(offered.includes(g0) ? g0 : offered[0]);
  const [n, setN] = useState(Math.max(0, Math.min(3, Math.round(examples))));
  const [model, setModel] = useState<"gemma" | "nemotron">(m0);
  const [fx, setFx] = useState<KitFixtures | null>(null);
  const [live, setLive] = useState<Record<string, LlmResult>>({});
  const [busy, setBusy] = useState(false);
  const announce = useAnnounce();
  const pathname = usePathname();
  const lessonId = lessonIdFromPath(pathname);
  const cardsL = useLink("cards"), queryL = useLink("query"), probsL = useLink("probs");

  useEffect(() => {
    loadFixtures<KitFixtures>("kit").then(setFx);
  }, []);

  const G = GAMES[game];
  const id = G.ids[n];
  const entry = (pid: KitPromptId): LlmResult | undefined => live[`${pid}|${model}`] ?? pickKitFixture(fx, pid, model, 1, 0);
  const cur = entry(id);
  const source: "live" | "recorded" | "none" = live[`${id}|${model}`] ? "live" : cur ? "recorded" : "none";
  const top = useMemo(() => cur?.tokens?.[0]?.top ?? [], [cur]);
  const probs = top.map(([, lp]) => Math.exp(lp));
  const rest = Math.max(0, 1 - probs.reduce((a, b) => a + b, 0));
  const targets = FAMILY_TARGETS[G.family];
  const curve = targets.map((t) => G.ids.map((pid) => massFor(entry(pid)?.tokens?.[0]?.top ?? [], t.word)));
  const pTarget = G.target ? massFor(top, G.target) : 0;
  const pTop = probs.length ? Math.max(...probs) : 0;
  const allCards = cardsOf(G.ids[3]);
  const query = queryOf(id);

  const value = task?.on === "examples" ? n : task?.on === "top" ? pTop * 100 : pTarget * 100;
  const done = useTask(task, value);

  const setCount = (k: number) => {
    const c = Math.max(0, Math.min(3, k));
    setN(c);
    const e = entry(G.ids[c]);
    const t0 = e?.tokens?.[0]?.top?.[0];
    if (t0) announce(`${c} example${c === 1 ? "" : "s"}: most likely next token ${showTok(t0[0])} at ${pctText(Math.exp(t0[1]))}`);
  };

  async function askLive() {
    setBusy(true);
    const out = await kitGenerate({ lessonId, promptId: id, model, temperature: 1, seed: 0, topK: LIMITS.topK });
    setBusy(false);
    if (out.source === "live") {
      setLive((l) => ({ ...l, [`${id}|${model}`]: out.data }));
      announce(`Live answer: ${out.data.text}`);
    }
  }

  const leader = targets.map((t, i) => ({ t, p: massFor(top, t.word), i })).sort((a, b) => b.p - a.p)[0];
  const say =
    n === 0
      ? "No examples yet, so I just carry on the sentence."
      : leader && leader.p > 0.5
        ? `I think the game is "${leader.t.word}"!`
        : "Hmm, the examples point different ways…";

  // the little "odds vs examples" chart
  const W = 220, H = 110, px = (k: number) => 24 + (k / 3) * (W - 36), py = (p: number) => 10 + (1 - p) * (H - 34);

  return (
    <Frame
      title={title}
      desc={`Prompt with ${n} example cards (${G.label}) followed by "${query}". ${cur ? `The model writes "${cur.text}". Top next token ${top[0] ? showTok(top[0][0]) : "?"} at ${pctText(pTop)}.` : "Loading recording."}`}
      controls={
        <>
          <Pills label="Game" value={game} options={offered.map((g) => ({ v: g, label: GAMES[g].label }))} onChange={(g) => setGame(g)} />
          <Pills label="Model" value={model} options={[{ v: "gemma" as const, label: "Google Gemma 4" }, { v: "nemotron" as const, label: "NVIDIA Nemotron 3" }]} onChange={setModel} />
          <Button onClick={() => setCount(n + 1)}>＋ Add example</Button>
          <Button onClick={() => setCount(n - 1)}>－ Remove</Button>
          {llmEnabled() && <Button onClick={askLive}>{busy ? "Asking…" : "● Ask live"}</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_15rem]">
        <div>
          <p className="mb-1.5 text-xs text-muted">The prompt the model reads (tap a card to add or remove it)</p>
          <ol className="space-y-1.5" {...cardsL.props}>
            {allCards.map((c, i) => {
              const on = i < n;
              const [a, b] = c.split(" → ");
              return (
                <li key={`${game}-${i}`}>
                  <button
                    type="button"
                    onClick={() => setCount(on ? i : i + 1)}
                    aria-pressed={on}
                    className={`flex min-h-11 w-full items-center gap-2 rounded-xl border px-3 py-2 text-left font-mono text-sm transition-all duration-300 motion-reduce:transition-none ${
                      on ? "border-[var(--link-1)] bg-surface-2 shadow-[0_0_0_1px_var(--link-1)]" : "border-dashed border-line text-muted hover:border-accent"
                    } ${cardsL.on && on ? "ring-2 ring-[var(--link-1)]" : ""}`}
                  >
                    <span className="text-xs text-muted">{on ? `#${i + 1}` : "＋"}</span>
                    <span className="sr-only">{on ? "(in the prompt, press to remove)" : "(press to add)"}</span>
                    <span style={{ color: on ? "var(--link-1)" : undefined }}>{a}</span>
                    <span aria-hidden>→</span>
                    <span className={on ? "text-ink" : ""}>{b}</span>
                  </button>
                </li>
              );
            })}
            <li {...queryL.props}>
              <div className={`flex min-h-11 items-center gap-2 rounded-xl border-2 border-accent px-3 py-2 font-mono text-sm ${queryL.on ? "bg-accent/15" : ""}`}>
                <span className="text-xs text-muted">ask</span>
                <span className="text-accent">{query.replace(/ →$/, "")}</span>
                <span aria-hidden>→</span>
                <span className="rounded bg-accent/20 px-1.5 text-ink">{cur ? cur.text.split("\n")[0].slice(0, 28) || "…" : "?"}</span>
              </div>
            </li>
          </ol>
        </div>
        <div className="flex flex-row items-end gap-3 md:flex-col md:items-center">
          <Mascot pose={n === 0 ? "think" : leader && leader.p > 0.5 ? "cheer" : "oops"} say={say} size={72} />
        </div>
      </div>

      <div className="mt-4 grid gap-4 md:grid-cols-[minmax(0,1fr)_15rem]">
        <div {...probsL.props}>
          <div className="mb-1.5 flex flex-wrap items-center gap-2">
            <p className="text-xs text-muted">Next-token odds (the model&apos;s real top 5)</p>
            {cur && <LlmBadge source={source} model={model} provider="workers-ai" date={fx?.recordedAt} />}
          </div>
          <ul className="space-y-1.5" aria-label="Top five next tokens">
            {top.map(([tok], i) => {
              const hit = targets.find((t) => massFor([[tok, 0]], t.word) > 0);
              return <ProbRow key={`${tok}-${i}`} label={JSON.stringify(showTok(tok)).slice(1, -1)} p={probs[i]} color={hit?.color ?? "var(--muted)"} strong={i === 0} />;
            })}
            {top.length > 0 && <ProbRow label="everything else" p={rest} color="var(--line)" />}
          </ul>
          {!cur && <p className="text-sm text-muted">Loading the recording…</p>}
        </div>
        <div>
          <p className="mb-1 text-xs text-muted">Chance of each rule&apos;s answer vs examples</p>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-[15rem]" role="img" aria-label={targets.map((t, j) => `${t.word}: ${curve[j].map((p) => pctText(p)).join(", ")}`).join("; ")}>
            {[0, 0.5, 1].map((p) => (
              <g key={p}>
                <line x1={24} x2={W - 12} y1={py(p)} y2={py(p)} stroke="var(--line)" strokeDasharray={p === 0.5 ? "2 3" : undefined} />
                <text x={20} y={py(p) + 3} fontSize={9} textAnchor="end" fill="var(--muted)">
                  {p * 100}%
                </text>
              </g>
            ))}
            {[0, 1, 2, 3].map((k) => (
              <text key={k} x={px(k)} y={H - 10} fontSize={9} textAnchor="middle" fill={k === n ? "var(--accent)" : "var(--muted)"}>
                {k}
              </text>
            ))}
            <text x={(W + 12) / 2} y={H - 1} fontSize={8} textAnchor="middle" fill="var(--muted)">
              examples in the prompt
            </text>
            <line x1={px(n)} x2={px(n)} y1={py(1)} y2={py(0)} stroke="var(--accent)" strokeOpacity={0.5} />
            {targets.map((t, j) => (
              <g key={t.word}>
                <polyline points={curve[j].map((p, k) => `${px(k)},${py(p)}`).join(" ")} fill="none" stroke={t.color} strokeWidth={2} />
                {curve[j].map((p, k) => (
                  <circle key={k} cx={px(k)} cy={py(p)} r={k === n ? 4 : 2.5} fill={t.color} />
                ))}
              </g>
            ))}
          </svg>
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs">
            {targets.map((t, j) => (
              <span key={t.word} className="inline-flex items-center gap-1">
                <span className="inline-block h-2 w-3 rounded-sm" style={{ background: t.color }} aria-hidden />
                {t.word} {pctText(curve[j][n])}
              </span>
            ))}
          </div>
        </div>
      </div>
    </Frame>
  );
}

export const demo: FewShotShiftProps = { game: "capital", examples: 0 };
