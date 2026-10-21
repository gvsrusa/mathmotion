"use client";
// @visual view
// @height 620
// Bag of words → count or TF-IDF vectors → cosine similarity between documents, all live.
import { useMemo, useState } from "react";
import { Button, Frame } from "../../shared";
import { Pills } from "../aiKit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { bagOfWords, cosine, idf, mulberry32, tfidf, words } from "@/lib/ml/seq";

const DEFAULT_DOCS = [
  "the dog chased the ball in the park",
  "the puppy ran after the red ball",
  "the cat slept in the warm sun",
  "a cat and a dog played in the park",
];
const NAMES = ["A", "B", "C", "D", "E"];
const DOC_COLOR = ["var(--link-1)", "var(--link-2)", "var(--link-4)", "var(--link-3)", "var(--accent)"];

export type BagOfWordsVectorsProps = {
  /** 2–5 short documents (default: four original one-line stories). */
  docs?: string[];
  /** "count" (raw word counts) or "tfidf" (default "count"). */
  weighting?: "count" | "tfidf";
  /** Let the learner edit the documents (default true). */
  editable?: boolean;
  /** Number of word columns shown (most frequent words first, default 12). */
  columns?: number;
  title?: string;
  /**
   * on: "sim" = cosine similarity of the docs in `pair` (default [0, 1]) under the current weighting (2 dp);
   * "zeros" = number of words whose idf is 0 (they appear in every doc); "vocab" = number of distinct words;
   * "tfidf" = 1 when TF-IDF is on.
   */
  task?: TaskSpec & { on?: "sim" | "zeros" | "vocab" | "tfidf"; pair?: [number, number] };
};

/**
 * BagOfWordsVectors — each document becomes a bag: word order is thrown away and only counts are
 * kept. Each doc row shows its vector as bars over the shared vocabulary; switch to TF-IDF and the
 * bars for words that are everywhere ("the", "in") shrink to nothing while rare, telling words grow.
 * The grid on the right is the cosine similarity between every pair of documents (bigger orange =
 * more alike); click a cell to compare two docs. "Shuffle words" scrambles a document's word order —
 * its vector, and so every similarity, stays exactly the same (the method's blind spot).
 * Links: "tf" (2 green, count bars), "idf" (3 yellow, the idf row), "tfidf" (5 accent, weighted bars),
 * "cos" (1 blue, the similarity grid).
 */
export function BagOfWordsVectors({ docs: d0 = DEFAULT_DOCS, weighting = "count", editable = true, columns = 12, title = "Turn sentences into number lists, then compare them", task }: BagOfWordsVectorsProps) {
  const announce = useAnnounce();
  const [docs, setDocs] = useState(d0.slice(0, 5));
  const [mode, setMode] = useState(weighting);
  const [pair, setPair] = useState<[number, number]>(task?.pair ?? [0, 1]);
  const [shuffles, setShuffles] = useState(0);
  const lTf = useLink("tf"), lIdf = useLink("idf"), lW = useLink("tfidf"), lCos = useLink("cos");

  const bow = useMemo(() => bagOfWords(docs), [docs]);
  const w = useMemo(() => idf(bow.counts), [bow]);
  const vecs = useMemo(() => (mode === "tfidf" ? tfidf(bow.counts) : bow.counts), [bow, mode]);
  const sims = useMemo(() => vecs.map((a) => vecs.map((b) => cosine(a, b))), [vecs]);

  // columns: biggest total weight first (ties: first appearance)
  const cols = useMemo(() => {
    // fixed order (most frequent words first) so switching to TF-IDF shows the same columns shrinking
    const byCount = bow.vocab.map((_, j) => bow.counts.reduce((s, r) => s + r[j], 0));
    return bow.vocab.map((_, j) => j).sort((a, b) => byCount[b] - byCount[a] || a - b).slice(0, columns);
  }, [bow, columns]);
  const maxV = Math.max(1e-9, ...vecs.flatMap((r) => cols.map((j) => r[j])));
  const maxIdf = Math.max(1e-9, ...w);
  const zeros = w.filter((v) => v === 0).length;

  const [pa, pb] = pair;
  const simAB = sims[pa]?.[pb] ?? 0;
  const value = task?.on === "zeros" ? zeros : task?.on === "vocab" ? bow.vocab.length : task?.on === "tfidf" ? (mode === "tfidf" ? 1 : 0) : Math.round(simAB * 100) / 100;
  const done = useTask(task, value);

  // best pair (off-diagonal)
  let best: [number, number] = [0, 1];
  for (let i = 0; i < docs.length; i++) for (let j = i + 1; j < docs.length; j++) if (sims[i][j] > sims[best[0]][best[1]]) best = [i, j];

  const shuffle = (k: number) => {
    const ws = words(docs[k]);
    const r = mulberry32(shuffles * 97 + k + 1);
    for (let i = ws.length - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      [ws[i], ws[j]] = [ws[j], ws[i]];
    }
    setShuffles(shuffles + 1);
    setDocs(docs.map((d, i) => (i === k ? ws.join(" ") : d)));
    announce(`Doc ${NAMES[k]} scrambled: ${ws.join(" ")}. Its numbers did not change.`);
  };

  // geometry of the bar chart
  const LX = 34, CW = 26, RH = 46, TOP = 74;
  const W = LX + cols.length * CW + 4;
  const H = TOP + docs.length * RH + (mode === "tfidf" ? 44 : 6);
  const pctl = (v: number) => (v * 100).toFixed(0);

  return (
    <Frame
      title={title}
      desc={`${docs.length} documents, ${bow.vocab.length} different words, ${mode === "tfidf" ? "TF-IDF" : "count"} weighting. Most alike: ${NAMES[best[0]]} and ${NAMES[best[1]]} (cosine ${simAB.toFixed(2)} for the selected pair ${NAMES[pa]}–${NAMES[pb]}).`}
      controls={
        <>
          <Pills label="bars show" value={mode} options={[{ v: "count", label: "word counts" }, { v: "tfidf", label: "TF-IDF" }]} onChange={(v) => { setMode(v); announce(v === "tfidf" ? `TF-IDF on: ${zeros} words that are in every document drop to zero.` : "Plain counts."); }} />
          <Button onClick={() => { setDocs(d0.slice(0, 5)); setShuffles(0); }}>reset docs</Button>
          <p className="w-full font-mono text-sm tabular-nums text-muted">
            {bow.vocab.length} different words · each doc is a list of {bow.vocab.length} numbers
            {mode === "tfidf" && <span style={{ color: "var(--link-3)" }}> · {zeros} word{zeros === 1 ? "" : "s"} in every doc → weight 0</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <ul className="mb-3 grid gap-2" aria-label="Documents">
        {docs.map((d, k) => (
          <li key={k} className="flex items-center gap-2">
            <span className="w-6 shrink-0 text-center font-mono text-sm font-bold" style={{ color: DOC_COLOR[k] }}>{NAMES[k]}</span>
            {editable ? (
              <input
                aria-label={`Document ${NAMES[k]}`}
                value={d}
                maxLength={90}
                onChange={(e) => setDocs(docs.map((x, i) => (i === k ? e.target.value : x)))}
                className="min-h-11 min-w-0 flex-1 rounded-lg border border-line bg-surface px-2 py-1 font-mono text-sm text-ink"
              />
            ) : (
              <span className="flex-1 font-mono text-sm">{d}</span>
            )}
            <button type="button" onClick={() => shuffle(k)} className="min-h-11 shrink-0 rounded-lg border border-line px-2 text-xs hover:border-accent" aria-label={`Shuffle the words of document ${NAMES[k]}`}>
              🔀
            </button>
          </li>
        ))}
      </ul>
      <div className="grid items-start gap-3 md:grid-cols-[1fr_auto]">
        <div className="overflow-x-auto" tabIndex={0} aria-label="Word bars for each document">
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[300px]" role="img" aria-label={`Bars: one row per document, one column per word (${cols.map((j) => bow.vocab[j]).join(", ")}).`}>
            {cols.map((j, c) => (
              <text key={j} x={LX + c * CW + CW / 2} y={TOP - 8} fontSize={11.5} fill={w[j] === 0 && mode === "tfidf" ? "var(--muted)" : "var(--ink)"} transform={`rotate(-50 ${LX + c * CW + CW / 2} ${TOP - 8})`} textDecoration={w[j] === 0 && mode === "tfidf" ? "line-through" : undefined}>
                {bow.vocab[j]}
              </text>
            ))}
            <g {...(mode === "tfidf" ? lW.props : lTf.props)}>
              {docs.map((_, k) => (
                <g key={k}>
                  <text x={4} y={TOP + k * RH + RH / 2 + 5} fontSize={14} fontWeight={700} fill={DOC_COLOR[k]}>{NAMES[k]}</text>
                  <line x1={LX} x2={W - 4} y1={TOP + (k + 1) * RH - 4} y2={TOP + (k + 1) * RH - 4} stroke="var(--line)" />
                  {cols.map((j, c) => {
                    const v = vecs[k][j];
                    const h = (v / maxV) * (RH - 12);
                    const on = mode === "tfidf" ? lW.on : lTf.on;
                    return (
                      <g key={j}>
                        <rect x={LX + c * CW + 4} y={TOP + (k + 1) * RH - 4 - h} width={CW - 8} height={Math.max(0, h)} rx={2} fill={mode === "tfidf" ? "var(--accent)" : "var(--link-2)"} fillOpacity={on ? 1 : 0.8} style={{ transition: "y 300ms, height 300ms" }} />
                        {mode === "count" && v > 0 && (
                          <text x={LX + c * CW + CW / 2} y={TOP + (k + 1) * RH - 8 - h} fontSize={10} textAnchor="middle" fill="var(--muted)">{v}</text>
                        )}
                      </g>
                    );
                  })}
                </g>
              ))}
            </g>
            {mode === "tfidf" && (
              <g {...lIdf.props}>
                <text x={4} y={TOP + docs.length * RH + 24} fontSize={12} fill="var(--link-3)">idf</text>
                {cols.map((j, c) => (
                  <g key={j}>
                    <rect x={LX + c * CW + 4} y={TOP + docs.length * RH + 30 - (w[j] / maxIdf) * 22} width={CW - 8} height={(w[j] / maxIdf) * 22} fill="var(--link-3)" fillOpacity={lIdf.on ? 1 : 0.7} />
                    <text x={LX + c * CW + CW / 2} y={TOP + docs.length * RH + 42} fontSize={9.5} textAnchor="middle" fill="var(--muted)">{w[j].toFixed(1)}</text>
                  </g>
                ))}
              </g>
            )}
          </svg>
        </div>
        <div {...lCos.props}>
          <p className="mb-1 text-xs text-muted">how alike? (cosine, tap a square)</p>
          <div className="inline-grid gap-1" style={{ gridTemplateColumns: `1.5rem repeat(${docs.length}, 3rem)` }} role="group" aria-label="Cosine similarity between documents">
            <span />
            {docs.map((_, j) => (
              <span key={j} className="text-center font-mono text-sm font-bold" style={{ color: DOC_COLOR[j] }}>{NAMES[j]}</span>
            ))}
            {docs.map((_, i) => (
              <div key={i} className="contents">
                <span className="self-center font-mono text-sm font-bold" style={{ color: DOC_COLOR[i] }}>{NAMES[i]}</span>
                {docs.map((_, j) => {
                  const s = sims[i][j];
                  const sel = (i === pa && j === pb) || (i === pb && j === pa);
                  return (
                    <button
                      key={j}
                      type="button"
                      aria-label={`${s.toFixed(2)}: ${NAMES[i]} and ${NAMES[j]}, ${pctl(s)} percent alike`}
                      aria-pressed={sel}
                      onClick={() => { if (i !== j) { setPair([i, j]); announce(`${NAMES[i]} and ${NAMES[j]}: cosine ${s.toFixed(2)}.`); } }}
                      className="flex h-12 items-center justify-center rounded-md border font-mono text-xs tabular-nums"
                      style={{
                        background: `color-mix(in srgb, var(--accent) ${Math.round(s * (i === j ? 18 : 42))}%, var(--surface))`,
                        borderColor: sel ? "var(--ink)" : lCos.on ? "var(--link-1)" : "var(--line)",
                        borderWidth: sel ? 2 : 1,
                        color: "var(--ink)",
                      }}
                    >
                      {s.toFixed(2)}
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
          <p className="mt-2 max-w-[17rem] text-sm">
            <b style={{ color: DOC_COLOR[pa] }}>{NAMES[pa]}</b> vs <b style={{ color: DOC_COLOR[pb] }}>{NAMES[pb]}</b>: <span className="font-mono text-accent">{simAB.toFixed(2)}</span>
            <span className="text-muted"> · most alike: {NAMES[best[0]]}–{NAMES[best[1]]}</span>
          </p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: BagOfWordsVectorsProps = { weighting: "tfidf" };
