"use client";
// @visual view
// @height 900
// Retrieval-augmented generation over "the Gridville handbook" (37 invented notes, lib/ml/gridville.ts):
// question → bge-m3 embedding → cosine search → numbered notes in the prompt → an answer with
// citations. Embeddings and answers (Gemma 4 and Llama 3.2 1B on Workers AI) are recorded in
// public/ml/fixtures/rag.json; ranking and the grounding check run live in the browser. With
// NEXT_PUBLIC_LLM=1 your own question is embedded live (/api/embed). Written from scratch.
import { useEffect, useMemo, useRef, useState } from "react";
import { usePathname } from "next/navigation";
import { Button, Frame, fmt } from "../../shared";
import { Pills } from "../aiKit";
import { HeatCanvas } from "../llm/llmKit";
import { LlmBadge } from "../llm/LlmBadge";
import { Stamp, useAppFixture } from "./kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { embed, lessonIdFromPath, llmEnabled } from "@/lib/llm/client";
import { CHUNKS, GRIDVILLE_DOCS, RAG_QUESTIONS, ragPrompt, type RagSetting } from "@/lib/ml/gridville";
import { decodeInt8, radarLayout, rankBySimilarity } from "@/lib/ml/llmapps";

type RagModel = "gemma" | "llama-1b";
const MODEL_LABEL: Record<RagModel, string> = { gemma: "Gemma 4 26B", "llama-1b": "Llama 3.2 1B" };
/** radar scale: cosine RHI sits at the centre, RLO on the rim */
const RLO = 0.25, RHI = 0.8;
const STAGES = ["Question", "Embed", "Search", "Prompt", "Answer"] as const;

export type RAGPipelineProps = {
  /** preset question id: saturday, observatory, kites, robot, swim (default "saturday") */
  question?: string;
  /** notes retrieved: 0, 1 or 3 (default 3) */
  k?: 0 | 1 | 3;
  /** start with the answer note deleted from the library (the retriever "misses") */
  miss?: boolean;
  /** "gemma" (default) or "llama-1b" */
  model?: RagModel;
  title?: string;
  /**
   * Visual exercise. `on`: "k", "hit" (1 when a retrieved note holds the answer), "grounded" (1 when
   * the answer cites a note that holds the answer), "fake" (1 when the answer cites a note that does
   * not hold the answer: a made-up citation), "similarity" (best cosine × 100).
   */
  task?: TaskSpec & { on?: "k" | "hit" | "grounded" | "fake" | "similarity" };
};

type Verdict = { kind: "grounded" | "fake" | "admits" | "unsourced"; text: string };
function judge(answer: string, cited: number[], answerIds: number[], k: number): Verdict {
  if (/notes? (don't|do not|does not) (say|mention|contain)|not (in|mentioned in) the notes|don't know/i.test(answer)) return { kind: "admits", text: "Admits the notes don't say" };
  if (cited.some((c) => answerIds.includes(c))) return { kind: "grounded", text: "Cites the note that holds the answer" };
  if (cited.length) return { kind: "fake", text: "Cites a note that does not hold the answer" };
  return { kind: "unsourced", text: k ? "Gives no source" : "No notes: the answer comes from nowhere" };
}

/**
 * RAGPipeline: a question about Dot's invented town goes through the five stages of retrieval-
 * augmented generation. Embed: the question becomes 1,024 numbers (bge-m3, drawn as a barcode).
 * Search: a similarity radar puts the question at the centre and every note at a distance that grows
 * as cosine similarity falls (true 1024-D ranking, grouped by handbook page); the k closest light up.
 * Prompt: those notes are pasted in, numbered. Answer: the model's recorded reply, citations [n]
 * linked back to notes, plus an automatic grounding check. Break it: k = 0 (no notes: the model
 * makes something up), delete the answer note (a retrieval miss), drop the "say you don't know"
 * instruction, or switch to the 1-billion-parameter model, which cites notes that don't say what it
 * claims. Link ids: "query" (5 accent), "notes" (1 blue), "answer" (2 green), "embed" (3 yellow).
 */
export function RAGPipeline({ question: q0 = "saturday", k: k0 = 3, miss: miss0 = false, model: m0 = "gemma", title = "Ask the Gridville handbook", task }: RAGPipelineProps) {
  const fx = useAppFixture("rag");
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lessonId = lessonIdFromPath(usePathname());
  const [qid, setQid] = useState(RAG_QUESTIONS.some((q) => q.id === q0) ? q0 : RAG_QUESTIONS[0].id);
  const [k, setK] = useState<0 | 1 | 3>(miss0 ? 3 : k0);
  const [miss, setMiss] = useState(miss0);
  const [strict, setStrict] = useState(true);
  const [model, setModel] = useState<RagModel>(m0);
  const [anim, setAnim] = useState<{ key: string; stage: number }>({ key: "", stage: STAGES.length });
  const [own, setOwn] = useState("");
  const [ownVec, setOwnVec] = useState<{ text: string; v: number[] } | null>(null);
  const [focus, setFocus] = useState<number | null>(null);
  const qL = useLink("query"), nL = useLink("notes"), aL = useLink("answer"), eL = useLink("embed");

  const Q = RAG_QUESTIONS.find((q) => q.id === qid)!;
  const vecs = useMemo(() => (fx ? CHUNKS.map((c) => decodeInt8(fx.chunks[c.id].v)) : null), [fx]);
  const qText = ownVec ? ownVec.text : Q.text;
  const qv = useMemo(() => (ownVec ? Float32Array.from(ownVec.v) : fx ? decodeInt8(fx.questions[qid].v) : null), [fx, qid, ownVec]);
  const deleted = useMemo(() => (miss && !ownVec ? (RAG_QUESTIONS.find((q) => q.id === qid)?.answer ?? []) : []), [miss, ownVec, qid]);
  const ranking = useMemo(() => (qv && vecs ? rankBySimilarity(qv, vecs, deleted) : []), [qv, vecs, deleted]);
  const sims = useMemo(() => {
    const s = new Array(CHUNKS.length).fill(0);
    for (const h of ranking) s[h.i] = h.s;
    return s;
  }, [ranking]);
  const layout = useMemo(() => radarLayout(sims, CHUNKS.map((c) => c.doc), RLO, RHI), [sims]);
  const retrieved = ranking.slice(0, k).map((h) => h.i);
  const setting: RagSetting = k === 0 ? "k0" : miss ? (strict ? "miss3" : "miss3loose") : k === 1 ? "k1" : "k3";
  const rec = !ownVec && fx ? fx.answers[`${model}|${qid}|${setting}`] : undefined;
  const answer = rec?.text ?? "";
  const cited = [...answer.matchAll(/\[(\d+)\]/g)].map((m) => retrieved[Number(m[1]) - 1]).filter((x) => x !== undefined);
  const verdict = rec ? judge(answer, cited, Q.answer, k) : null;
  const hit = retrieved.some((i) => Q.answer.includes(i)) && !ownVec;
  const prompt = ragPrompt(retrieved.map((i) => CHUNKS[i].text), qText, strict || !miss);

  // replay the pipeline stage by stage whenever the question or settings change
  const animKey = `${qid}|${k}|${miss}|${strict}|${model}|${ownVec?.text ?? ""}`;
  const firstRun = useRef(true);
  useEffect(() => {
    if (firstRun.current) {
      firstRun.current = false; // first paint shows every stage; replay only after a change
      return;
    }
    if (reduced) return;
    let s = 0;
    const id = setInterval(() => {
      s++;
      setAnim({ key: animKey, stage: s });
      if (s >= STAGES.length) clearInterval(id);
    }, 420);
    return () => clearInterval(id);
  }, [animKey, reduced]);
  const st = reduced || anim.key === "" ? STAGES.length : anim.key === animKey ? anim.stage : 0;

  const value =
    task?.on === "k" ? k : task?.on === "hit" ? (hit ? 1 : 0) : task?.on === "grounded" ? (verdict?.kind === "grounded" ? 1 : 0) : task?.on === "fake" ? (verdict?.kind === "fake" ? 1 : 0) : (ranking[0]?.s ?? 0) * 100;
  const done = useTask(task, value);

  useEffect(() => {
    if (verdict && st >= STAGES.length) announce(`${MODEL_LABEL[model]} answers: ${answer}. ${verdict.text}.`);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [st >= STAGES.length, answer]);

  async function askOwn() {
    const text = own.trim();
    if (!text) return;
    const r = await embed(lessonId ?? "rag", [text]);
    if (r.ok && r.data.vectors[0]) setOwnVec({ text, v: r.data.vectors[0] });
    else announce("Live embedding is not available right now.");
  }

  // barcode: the 1024 numbers as 16 rows × 64
  const barcode = useMemo(() => (qv ? Array.from({ length: 16 }, (_, r) => Array.from(qv.slice(r * 64, r * 64 + 64))) : null), [qv]);

  // radar geometry
  const S = 300, C = S / 2, RR = C - 34;
  const docAngles = GRIDVILLE_DOCS.map((d) => {
    const ids = CHUNKS.filter((c) => c.doc === d).map((c) => c.id);
    const a = ids.reduce((s, i) => s + layout[i].angle, 0) / Math.max(1, ids.length);
    return { d, a };
  });

  const stageCls = (i: number) => (st > i ? "border-accent text-ink" : st === i ? "border-accent text-accent animate-pulse" : "border-line text-muted");

  return (
    <Frame
      title={title}
      desc={`Question: ${qText}. ${k} notes retrieved${deleted.length ? " after deleting the answer note" : ""}: ${retrieved.map((i) => CHUNKS[i].text).join(" ")} ${rec ? `${MODEL_LABEL[model]} answers: ${answer}. ${verdict?.text}.` : ""}`}
      controls={
        <>
          <Pills label="Question" value={ownVec ? "own" : qid} options={RAG_QUESTIONS.map((q) => ({ v: q.id, label: q.label }))} onChange={(v) => (setOwnVec(null), setQid(v))} />
          <Pills label="Notes retrieved (k)" value={k} options={[0, 1, 3].map((v) => ({ v: v as 0 | 1 | 3, label: String(v) }))} onChange={(v) => (setK(v), v !== 3 && setMiss(false))} />
          <Pills label="Model" value={model} options={(Object.keys(MODEL_LABEL) as RagModel[]).map((m) => ({ v: m, label: MODEL_LABEL[m] }))} onChange={setModel} />
          <Button pressed={miss} onClick={() => (setMiss(!miss), setK(3))}>
            {miss ? "✗ Answer note deleted" : "Delete the answer note"}
          </Button>
          {miss && (
            <Button pressed={!strict} onClick={() => setStrict(!strict)}>
              {strict ? "Allowed to say “the notes don't say”" : "Not told it may say “I don't know”"}
            </Button>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <ol className="mb-3 grid grid-cols-5 gap-1 text-center font-mono text-[10px] sm:text-xs" aria-label="Pipeline stages">
        {STAGES.map((s, i) => (
          <li key={s} className={`rounded-lg border px-1 py-1.5 transition-colors duration-300 motion-reduce:transition-none ${stageCls(i)}`}>
            <span className="block text-muted">{i + 1}</span>
            {s}
          </li>
        ))}
      </ol>

      <div className={`rounded-xl border-2 px-3 py-2 ${qL.on ? "border-accent bg-accent/10" : "border-accent/60"}`} {...qL.props}>
        <span className="mr-2 font-mono text-xs text-accent">question</span>
        {qText}
      </div>
      {llmEnabled() && (
        <form
          className="mt-2 flex flex-wrap gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            askOwn();
          }}
        >
          <input value={own} onChange={(e) => setOwn(e.target.value)} maxLength={200} aria-label="Ask your own question about Gridville" placeholder="Ask your own question about Gridville" className="min-h-11 min-w-0 flex-1 basis-60 rounded-lg border border-line bg-bg px-3 py-2" />
          <button type="submit" className="min-h-11 rounded-lg border border-line px-3 py-1.5 text-sm hover:border-accent">
            Embed live
          </button>
        </form>
      )}

      <div className="mt-3 grid gap-4 md:grid-cols-[minmax(0,19rem)_minmax(0,1fr)]">
        <div>
          <div className={`transition-opacity duration-300 ${st >= 1 ? "opacity-100" : "opacity-20"}`} {...eL.props}>
            <p className="mb-1 text-xs text-muted">
              Embed: the question as 1,024 numbers (bge-m3){ownVec && <span className="ml-1 text-ok">· live</span>}
            </p>
            {barcode && <HeatCanvas rows={barcode} cell={3} label="The question's embedding vector drawn as a 16 by 64 barcode" className={`w-full rounded border ${eL.on ? "border-[var(--link-3)]" : "border-line"}`} />}
          </div>
          <div className={`mt-3 transition-opacity duration-300 ${st >= 2 ? "opacity-100" : "opacity-20"}`}>
            <p className="mb-1 text-xs text-muted">Search: closer to the centre = more similar</p>
            <svg viewBox={`0 0 ${S} ${S}`} className="w-full" role="img" aria-label={`Similarity radar: the ${k} closest notes are ${retrieved.map((i) => `note ${i}, similarity ${fmt(sims[i], 2)}`).join("; ") || "none"}`}>
              {[0.7, 0.55, 0.4, 0.25].map((s) => (
                <g key={s}>
                  <circle cx={C} cy={C} r={((RHI - s) / (RHI - RLO)) * RR} fill="none" stroke="var(--line)" strokeDasharray="3 4" />
                  <text x={C + 3} y={C - ((RHI - s) / (RHI - RLO)) * RR - 2} fontSize={8} fill="var(--muted)">
                    {s}
                  </text>
                </g>
              ))}
              {docAngles.map(({ d, a }) => (
                <text key={d} x={C + Math.cos(a) * (RR + 18)} y={C + Math.sin(a) * (RR + 18) + 3} fontSize={9} textAnchor="middle" fill="var(--muted)">
                  {d}
                </text>
              ))}
              {retrieved.map((i) => (
                <line key={i} x1={C} y1={C} x2={C + layout[i].x * RR} y2={C + layout[i].y * RR} stroke="var(--accent)" strokeWidth={2} strokeOpacity={0.8} />
              ))}
              {CHUNKS.map((c) => {
                const p = layout[c.id];
                const isRet = retrieved.includes(c.id);
                const isAns = Q.answer.includes(c.id) && !ownVec;
                const gone = deleted.includes(c.id);
                return (
                  <g key={c.id} opacity={gone ? 0.35 : 1}>
                    <circle cx={C + p.x * RR} cy={C + p.y * RR} r={isRet ? 7 : 4} fill={isRet ? "var(--accent)" : focus === c.id ? "var(--link-1)" : "var(--muted)"} fillOpacity={isRet ? 1 : 0.55} />
                    {isAns && <circle cx={C + p.x * RR} cy={C + p.y * RR} r={10} fill="none" stroke="var(--ok)" strokeWidth={2} strokeDasharray={gone ? "2 2" : undefined} />}
                    {gone && (
                      <text x={C + p.x * RR} y={C + p.y * RR + 3} fontSize={10} textAnchor="middle" fill="var(--bad)">
                        ✗
                      </text>
                    )}
                    {isRet && (
                      <text x={C + p.x * RR} y={C + p.y * RR + 3} fontSize={8} textAnchor="middle" fill="var(--bg)" fontWeight={700}>
                        {retrieved.indexOf(c.id) + 1}
                      </text>
                    )}
                  </g>
                );
              })}
              <polygon points={star(C, C, 9, 4)} fill="var(--accent)" stroke="var(--ink)" strokeWidth={1} />
            </svg>
            <p className="text-[11px] text-muted">Green ring = the note that really holds the answer.</p>
          </div>
        </div>

        <div className="min-w-0">
          <div className={`transition-opacity duration-300 ${st >= 2 ? "opacity-100" : "opacity-20"}`} {...nL.props}>
            <p className="mb-1 text-xs text-muted">Most similar notes (cosine similarity)</p>
            <ol className="space-y-1">
              {ranking.slice(0, 6).map((h, r) => {
                const isRet = r < k;
                return (
                  <li key={h.i}>
                    <button
                      type="button"
                      onMouseEnter={() => setFocus(h.i)}
                      onFocus={() => setFocus(h.i)}
                      onMouseLeave={() => setFocus(null)}
                      onBlur={() => setFocus(null)}
                      className={`flex w-full items-start gap-2 rounded-lg border px-2 py-1 text-left text-xs ${isRet ? "border-accent" : "border-line"} ${nL.on && isRet ? "ring-1 ring-[var(--link-1)]" : ""}`}
                    >
                      <span className="w-6 shrink-0 font-mono text-accent">{isRet ? `[${r + 1}]` : ""}</span>
                      <span className="sr-only">{isRet ? "retrieved:" : "not retrieved:"}</span>
                      <span className="min-w-0 flex-1">
                        <span className="mr-1 text-muted">{CHUNKS[h.i].doc} ·</span>
                        {CHUNKS[h.i].text}
                        {Q.answer.includes(h.i) && !ownVec && <span className="ml-1 text-ok">●</span>}
                      </span>
                      <span className="w-20 shrink-0">
                        <span className="block h-1.5 rounded bg-line/40">
                          <span className="block h-1.5 rounded" style={{ width: `${Math.max(0, (h.s - 0.2) / 0.65) * 100}%`, background: isRet ? "var(--accent)" : "var(--link-1)" }} />
                        </span>
                        <span className="font-mono text-[10px] text-muted">{fmt(h.s, 3)}</span>
                      </span>
                    </button>
                  </li>
                );
              })}
            </ol>
          </div>

          <div className={`mt-3 transition-opacity duration-300 ${st >= 3 ? "opacity-100" : "opacity-20"}`}>
            <p className="mb-1 text-xs text-muted">Prompt: what the model actually reads</p>
            <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-lg border border-line bg-bg p-2 font-mono text-[11px] leading-snug" tabIndex={0}>
              {prompt}
            </pre>
          </div>

          <div className={`mt-3 rounded-xl border-2 p-3 transition-opacity duration-300 ${st >= 4 ? "opacity-100" : "opacity-20"} ${aL.on ? "border-[var(--link-2)]" : "border-line"}`} {...aL.props}>
            <div className="mb-1 flex flex-wrap items-center gap-2">
              <span className="font-mono text-xs" style={{ color: "var(--link-2)" }}>
                answer
              </span>
              {rec && <LlmBadge source="recorded" date={fx?.recordedAt} />}
              <span className="font-mono text-[11px] text-muted">{MODEL_LABEL[model]}</span>
            </div>
            {rec ? (
              <>
                <p className="text-base">
                  {answer.split(/(\[\d+\])/).map((part, i) => {
                    const m = part.match(/^\[(\d+)\]$/);
                    if (!m) return <span key={i}>{part}</span>;
                    const id = retrieved[Number(m[1]) - 1];
                    return (
                      <button key={i} type="button" className="mx-0.5 rounded bg-[var(--link-2)]/25 px-1 font-mono text-sm" onClick={() => setFocus(id ?? null)} aria-label={`[${m[1]}] citation: ${id !== undefined ? CHUNKS[id].text : "no such note"}`}>
                        {part}
                      </button>
                    );
                  })}
                </p>
                {verdict && (
                  <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
                    <Stamp ok={verdict.kind === "grounded" || verdict.kind === "admits"} label={verdict.text} />
                    <span className="text-muted">Handbook says: {Q.truth}</span>
                  </div>
                )}
              </>
            ) : (
              <p className="text-sm text-muted">{ownVec ? "Answers were recorded for the preset questions only. The notes above are what would be pasted into the prompt for your question." : "Loading…"}</p>
            )}
          </div>
        </div>
      </div>
    </Frame>
  );
}

function star(cx: number, cy: number, R: number, r: number) {
  return Array.from({ length: 10 }, (_, i) => {
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const d = i % 2 ? r : R;
    return `${cx + d * Math.cos(a)},${cy + d * Math.sin(a)}`;
  }).join(" ");
}

export const demo: RAGPipelineProps = { question: "saturday", k: 3 };
