"use client";
// @visual view
// @height 760
// Chain of thought and self-consistency on real models of three sizes (Llama 3.2 1B and 3B, Gemma 4
// 26B on Workers AI): one answer blurted out vs reasoned step by step, k sampled chains voting, and
// accuracy vs test-time compute over 16 original word problems. All recorded by
// scripts/ml/record-fixtures.mjs (public/ml/fixtures/cot.json); the curve is computed live from
// those samples. Written from scratch for MathMotion.
import { useEffect, useMemo, useState } from "react";
import { Frame, Slider, fmt } from "../../shared";
import { Pills } from "../aiKit";
import { Stamp, useAppFixture, type CotSample } from "./kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { COT_MODELS, COT_SAMPLES, PUZZLES, type CotModelId } from "@/lib/ml/cotPuzzles";
import { expectedVoteAccuracy, tally, voteCredit, voteCurvePoint } from "@/lib/ml/llmapps";

const MODEL_COLOR: Record<CotModelId, string> = { "llama-1b": "var(--link-4)", "llama-3b": "var(--link-3)", gemma: "var(--accent)" };
const FEATURED = PUZZLES.filter((p) => p.featured);

export type ThinkStepByStepProps = {
  /** featured puzzle id: ages, apples, cars, clock, pen, snail (default "ages") */
  puzzle?: string;
  /** "llama-1b", "llama-3b" or "gemma" (default "gemma") */
  model?: CotModelId;
  /** how many sampled chains vote, 1–7 (default 1) */
  k?: number;
  /** which panels: "all" (default), "race", "vote", "curve" */
  view?: "all" | "race" | "vote" | "curve";
  title?: string;
  /**
   * Visual exercise. `on`: "k" (chains voting), "accuracy" (% on all 16 puzzles for the chosen
   * model with k voting chains), "correct" (1 when the vote on this puzzle is right), "gain"
   * (accuracy points step-by-step adds over answering at once, chosen model, k = 1).
   */
  task?: TaskSpec & { on?: "k" | "accuracy" | "correct" | "gain" };
};

/** Bold the final "Answer: n" in a chain. */
function Chain({ text, shown }: { text: string; shown: number }) {
  const words = text.split(/(\s+)/);
  const vis = words.slice(0, shown).join("");
  const m = vis.match(/answer\s*:?\s*\**\s*-?\d+(\.\d+)?/i);
  if (!m || m.index === undefined) return <span className="whitespace-pre-wrap">{vis}</span>;
  return (
    <span className="whitespace-pre-wrap">
      {vis.slice(0, m.index)}
      <mark className="rounded bg-accent/25 px-0.5 text-ink">{m[0]}</mark>
      {vis.slice(m.index + m[0].length)}
    </span>
  );
}

/**
 * ThinkStepByStep: the same word problem answered by a real model in two ways. Left, "Blurt it out"
 * ("Answer with just the number"); right, "Think step by step", whose recorded reasoning types out
 * word by word. Below, k chains sampled at temperature 0.7 vote (self-consistency): answer chips,
 * a tally, the winner, and the exact chance a random set of k chains votes right. The chart plots
 * accuracy on all 16 puzzles against test-time compute (tokens generated per question, log scale)
 * for three model sizes: dashed = answer at once, solid = step by step, dots = k = 1…7 votes.
 * Break it: pick the 1B model (reasoning barely helps), or a puzzle where most chains agree on the
 * same wrong answer (voting cannot fix it). Link ids: "direct" (1 blue), "cot" (5 accent),
 * "votes" (2 green), "compute" (3 yellow).
 */
export function ThinkStepByStep({ puzzle: p0 = "ages", model: m0 = "gemma", k: k0 = 1, view = "all", title = "Blurt it out, or think it through?", task }: ThinkStepByStepProps) {
  const fx = useAppFixture("cot");
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [pid, setPid] = useState(FEATURED.some((p) => p.id === p0) ? p0 : FEATURED[0].id);
  const [model, setModel] = useState<CotModelId>(m0);
  const [k, setK] = useState(Math.max(1, Math.min(COT_SAMPLES, Math.round(k0))));
  const [shown, setShown] = useState(0);
  const dL = useLink("direct"), cL = useLink("cot"), vL = useLink("votes"), xL = useLink("compute");
  const P = PUZZLES.find((p) => p.id === pid)!;
  const run = fx?.runs?.[model]?.[pid];
  const chain = run?.c0.t ?? "";
  const nWords = chain.split(/(\s+)/).length;

  // type the reasoning out word by word
  useEffect(() => {
    if (reduced || !chain) return;
    let i = 0;
    const id = setInterval(() => {
      i += 2;
      setShown(i);
      if (i >= nWords) clearInterval(id);
    }, 40);
    return () => clearInterval(id);
  }, [chain, nWords, reduced]);
  const vis = reduced ? nWords : Math.min(shown, nWords);

  const curves = useMemo(() => {
    if (!fx) return null;
    return COT_MODELS.map((m) => {
      const R = fx.runs[m.id];
      const qs = (key: "d" | "c") => PUZZLES.filter((p) => R?.[p.id]).map((p) => ({ truth: p.answer, samples: R[p.id][key].map((s: CotSample) => s.a) }));
      const tok = (key: "d" | "c") => {
        const ps = PUZZLES.filter((p) => R?.[p.id]);
        return ps.reduce((s, p) => s + R[p.id][key].reduce((a: number, x: CotSample) => a + x.n, 0) / R[p.id][key].length, 0) / Math.max(1, ps.length);
      };
      const ks = Array.from({ length: COT_SAMPLES }, (_, i) => i + 1);
      return {
        id: m.id,
        label: m.label,
        direct: ks.map((kk) => ({ k: kk, x: Math.max(1, tok("d")) * kk, y: voteCurvePoint(qs("d"), kk) })),
        cot: ks.map((kk) => ({ k: kk, x: Math.max(1, tok("c")) * kk, y: voteCurvePoint(qs("c"), kk) })),
      };
    });
  }, [fx]);

  const samples = run?.c.slice(0, k) ?? [];
  const answers = samples.map((s) => s.a);
  const t = tally(answers);
  const credit = run ? voteCredit(answers, P.answer) : 0;
  const expAcc = run ? expectedVoteAccuracy(run.c.map((s) => s.a), P.answer, k) : 0;
  const mine = curves?.find((c) => c.id === model);
  const acc = mine ? mine.cot[k - 1].y : 0;
  const gain = mine ? (mine.cot[0].y - mine.direct[0].y) * 100 : 0;

  const value = task?.on === "k" ? k : task?.on === "correct" ? (credit === 1 ? 1 : 0) : task?.on === "gain" ? gain : acc * 100;
  const done = useTask(task, value);

  const pickModel = (m: CotModelId) => {
    setModel(m);
    setShown(0);
    const c = curves?.find((x) => x.id === m);
    if (c) announce(`${COT_MODELS.find((x) => x.id === m)?.label}: answering at once ${fmt(c.direct[0].y * 100, 0)}%, step by step ${fmt(c.cot[0].y * 100, 0)}% of 16 puzzles`);
  };

  // chart geometry: log-x tokens 1…1000, y accuracy 0…1
  const W = 520, H = 250, L = 40, R = 12, T = 12, B = 34;
  const gx = (x: number) => L + (Math.log10(Math.max(1, x)) / 3) * (W - L - R);
  const gy = (y: number) => T + (1 - y) * (H - T - B);
  const show = (v: "race" | "vote" | "curve") => view === "all" || view === v;

  return (
    <Frame
      title={title}
      desc={`${P.q} Correct answer ${P.answer}. ${run ? `${COT_MODELS.find((m) => m.id === model)?.label} answering at once says ${run.d0.a}; step by step says ${run.c0.a}. ${k} sampled chains vote ${t[0]?.answer ?? "nothing"}.` : "Loading recordings."}`}
      controls={
        <>
          {view !== "curve" && (
            <Pills
              label="Puzzle"
              value={pid}
              options={FEATURED.map((p) => ({ v: p.id, label: p.id }))}
              onChange={(v) => {
                setPid(v);
                setShown(0);
              }}
            />
          )}
          <Pills label="Model" value={model} options={COT_MODELS.map((m) => ({ v: m.id, label: m.label }))} onChange={pickModel} />
          {(show("vote") || show("curve")) && (
            <div className="flex w-full flex-wrap" {...vL.props}>
              <Slider label="Chains that vote (k)" value={k} min={1} max={COT_SAMPLES} step={1} onChange={setK} color="var(--link-2)" />
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {fx === undefined && <p className="text-sm text-muted">Loading the recordings…</p>}
      {fx === null && <p className="text-sm text-muted">The recordings could not be loaded.</p>}
      {view !== "curve" && (
        <p className="rounded-xl border border-line bg-surface-2 px-3 py-2 text-sm">
          <span className="mr-1 font-mono text-xs text-muted">puzzle</span>
          {P.q}
        </p>
      )}

      {show("race") && run && (
        <div className="mt-3 grid gap-3 sm:grid-cols-[minmax(0,12rem)_minmax(0,1fr)]">
          <div className={`rounded-xl border p-3 ${dL.on ? "border-[var(--link-1)]" : "border-line"}`} {...dL.props}>
            <p className="font-mono text-xs" style={{ color: "var(--link-1)" }}>
              Blurt it out
            </p>
            <p className="my-2 font-mono text-4xl tabular-nums">{run.d0.a ?? "?"}</p>
            <Stamp ok={run.d0.a === P.answer} label={run.d0.a === P.answer ? "right" : `wrong (it's ${P.answer})`} />
            <p className="mt-2 font-mono text-xs text-muted">{run.d0.n} tokens of thinking</p>
          </div>
          <div className={`min-w-0 rounded-xl border p-3 ${cL.on ? "border-accent" : "border-line"}`} {...cL.props}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="font-mono text-xs text-accent">Think step by step</p>
              <span className="font-mono text-xs text-muted">{run.c0.n} tokens</span>
            </div>
            <div className="mt-1 max-h-48 overflow-y-auto text-sm leading-relaxed" tabIndex={0} aria-label="Step-by-step reasoning" aria-live="off">
              <Chain text={chain} shown={vis} />
              {vis < nWords && <span className="animate-pulse text-accent">▍</span>}
            </div>
            {vis >= nWords && (
              <div className="mt-2">
                <Stamp ok={run.c0.a === P.answer} label={run.c0.a === P.answer ? `right: ${run.c0.a}` : `wrong: ${run.c0.a ?? "no answer"} (it's ${P.answer})`} />
              </div>
            )}
          </div>
        </div>
      )}

      {show("vote") && run && (
        <div className="mt-4">
          <p className="mb-1.5 text-xs text-muted">
            {k} chain{k > 1 ? "s" : ""} sampled at temperature {fx?.temperature ?? 0.7}, then a vote (self-consistency)
          </p>
          <ol className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
            {samples.map((s, i) => (
              <li key={i} className="flex min-w-0 items-start gap-2 rounded-lg border border-line px-2 py-1.5 text-xs">
                <span className={`shrink-0 rounded-full px-2 py-0.5 font-mono ${s.a === P.answer ? "border border-ok text-ink" : "border border-bad text-ink"}`}>{s.a ?? "—"}</span>
                <span className="line-clamp-2 min-w-0 text-muted" title={s.t}>
                  {(s.t ?? "").replace(/\s+/g, " ")}
                </span>
              </li>
            ))}
          </ol>
          <div className="mt-2 flex flex-wrap items-end gap-2" aria-label="Vote tally">
            {t.map((x, i) => (
              <div key={x.answer} className="flex flex-col items-center gap-1">
                <span className="font-mono text-[10px] text-muted">{x.votes}</span>
                <span className="w-9 rounded-t transition-[height] duration-300 motion-reduce:transition-none" style={{ height: `${8 + x.votes * 14}px`, background: x.answer === P.answer ? "var(--ok)" : "var(--bad)", opacity: i === 0 ? 1 : 0.55 }} />
                <span className={`font-mono text-xs ${i === 0 ? "text-ink" : "text-muted"}`}>
                  {i === 0 && t[1]?.votes !== x.votes ? "★ " : ""}
                  {x.answer}
                </span>
              </div>
            ))}
            <div className="ml-auto text-right text-xs">
              <p>
                Vote result: <Stamp ok={credit === 1} label={credit === 1 ? "right" : credit > 0 ? "tie" : "wrong"} />
              </p>
              <p className="mt-1 text-muted">Chance a random {k} chains vote right: {fmt(expAcc * 100, 0)}%</p>
            </div>
          </div>
        </div>
      )}

      {show("curve") && curves && (
        <div className="mt-4" {...xL.props}>
          <p className="mb-1 text-xs text-muted">Accuracy on all 16 puzzles vs tokens generated per question (more thinking = more compute)</p>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={curves.map((c) => `${c.label}: at once ${fmt(c.direct[0].y * 100, 0)}%, step by step ${fmt(c.cot[0].y * 100, 0)}%, with 7 votes ${fmt(c.cot[6].y * 100, 0)}%`).join(". ")}>
            {[0, 0.25, 0.5, 0.75, 1].map((y) => (
              <g key={y}>
                <line x1={L} x2={W - R} y1={gy(y)} y2={gy(y)} stroke="var(--line)" />
                <text x={L - 4} y={gy(y) + 3} fontSize={12} textAnchor="end" fill="var(--muted)">
                  {y * 100}%
                </text>
              </g>
            ))}
            {[1, 10, 100, 1000].map((x) => (
              <text key={x} x={gx(x)} y={H - B + 14} fontSize={12} textAnchor="middle" fill="var(--muted)">
                {x}
              </text>
            ))}
            <text x={(L + W - R) / 2} y={H - 4} fontSize={12} textAnchor="middle" fill="var(--muted)">
              tokens generated per question (log scale)
            </text>
            {curves.map((c) => {
              const on = c.id === model;
              const col = MODEL_COLOR[c.id];
              return (
                <g key={c.id} opacity={on ? 1 : 0.45}>
                  <polyline points={c.direct.map((p) => `${gx(p.x)},${gy(p.y)}`).join(" ")} fill="none" stroke={col} strokeWidth={on ? 2 : 1.5} strokeDasharray="5 4" />
                  <polyline points={c.cot.map((p) => `${gx(p.x)},${gy(p.y)}`).join(" ")} fill="none" stroke={col} strokeWidth={on ? 3 : 1.5} />
                  {c.cot.map((p) => (
                    <circle key={p.k} cx={gx(p.x)} cy={gy(p.y)} r={on && p.k === k ? 6 : 2.5} fill={col} stroke={on && p.k === k ? "var(--ink)" : "none"} />
                  ))}
                  {c.direct.map((p) => (
                    <circle key={p.k} cx={gx(p.x)} cy={gy(p.y)} r={2} fill={col} />
                  ))}
                  <text x={gx(c.cot[6].x) > W - 70 ? gx(c.cot[6].x) : gx(c.cot[6].x) + 6} y={gx(c.cot[6].x) > W - 70 ? gy(c.cot[6].y) - 9 : gy(c.cot[6].y) + 4} fontSize={12} fill={col} textAnchor={gx(c.cot[6].x) > W - 70 ? "end" : "start"}>
                    {c.label.replace("Llama 3.2 ", "")}
                  </text>
                </g>
              );
            })}
          </svg>
          <p className="mt-1 text-xs text-muted">
            Dashed: answer at once · solid: step by step · dots: 1→7 chains voting. {mine && `${COT_MODELS.find((m) => m.id === model)?.label}: ${fmt(mine.direct[0].y * 100, 0)}% → ${fmt(mine.cot[0].y * 100, 0)}% with reasoning, ${fmt(acc * 100, 0)}% with ${k} vote${k > 1 ? "s" : ""}.`}
          </p>
        </div>
      )}
    </Frame>
  );
}

export const demo: ThinkStepByStepProps = { puzzle: "ages", model: "gemma", k: 3 };
