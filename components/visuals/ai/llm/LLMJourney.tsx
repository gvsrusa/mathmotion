"use client";
// @visual view
// @height 860
// LLM Journey: follow one prompt through every stage of the real TinyGPT (lib/ml/gpt.ts), chapter by
// chapter — characters → token ids → embedding lookup → + position → LayerNorm → Q, K, V →
// attention → mix and add back → MLP → layer 2 → logits → softmax → pick → repeat. Every number drawn
// is the model's own. The chaptered "walk the dataflow" idea is inspired by Brendan Bycroft's
// llm-viz (MIT, https://github.com/bbycroft/llm-viz); this is a 2D re-imagining written from scratch.
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../../shared";
import { encodeChars, forward, mulberry32, rank, sampleIndex, samplingDistribution } from "@/lib/ml/gpt";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { Pills } from "../aiKit";
import { ModelStatus, SLOT, VecCells, divFill, headTag, maxAbs, tokLabel, tokName, tokTint, useTinyGPT } from "../gptKit";
import { BigModelNote, HeatCanvas } from "./llmKit";

const CHAPTERS = [
  { id: "text", name: "Text → tokens", params: 0, kid: "The model can't read letters. Each character becomes a number from its list of 33.", shape: "text → ids  [T]" },
  { id: "embed", name: "Look up a vector", params: 2112, kid: "Each id picks one row from a big table: 64 numbers that describe that character.", shape: "W_E[id]  (33 × 64 table)" },
  { id: "pos", name: "Add the position", params: 4096, kid: "A second table says where the character sits. Add them: now the vector knows what and where.", shape: "x = W_E[id] + W_P[pos]  [1 × 64]" },
  { id: "norm", name: "Tidy up (LayerNorm)", params: 128, kid: "Rescale the 64 numbers so they have average 0 and spread 1, so nothing shouts too loud.", shape: "LN(x) = γ ⊙ (x − μ)/σ + β" },
  { id: "qkv", name: "Ask, offer, carry", params: 12480, kid: "Three recipes turn the vector into a question (Q), a label (K) and a message (V), split among 4 heads.", shape: "q, k, v = LN(x) · W_Q, W_K, W_V  [1 × 64] each" },
  { id: "attend", name: "Who to listen to", params: 0, kid: "Each head compares this question with every earlier label. Good matches get big weights; the future is hidden.", shape: "w = softmax(q·kᵀ / √16 + mask)" },
  { id: "mix", name: "Mix and add back", params: 4160, kid: "Blend the messages using those weights, then add the result onto the vector, like a sticky note.", shape: "x ← x + (Σ w·v) · W_O" },
  { id: "mlp", name: "Think it over (MLP)", params: 33216, kid: "256 little detectors each check for a pattern. The ones that fire write more notes onto the vector.", shape: "x ← x + GELU(LN(x)·W₁)·W₂   (64 → 256 → 64)" },
  { id: "layer2", name: "Layer 2: same again", params: 49984, kid: "A second block repeats attention and MLP. One of its heads copies: it looks for what came after this character last time.", shape: "block 2: attention + MLP" },
  { id: "logits", name: "Score every character", params: 128, kid: "Compare the final vector with every character's table row. A big match means a likely next character.", shape: "logits = LN(x) · W_Eᵀ  [1 × 33]" },
  { id: "pick", name: "Pick one, repeat", params: 0, kid: "Turn scores into chances (softmax), roll a weighted die, add the character, and start again.", shape: "p = softmax(logits / T); sample" },
] as const;
type ChapterId = (typeof CHAPTERS)[number]["id"];

export type LLMJourneyProps = {
  /** Prompt to follow (default "once there was a "). */
  prompt?: string;
  /** First chapter shown (by id): text, embed, pos, norm, qkv, attend, mix, mlp, layer2, logits, pick. */
  chapter?: ChapterId;
  /** Sampling temperature in the last chapter (default 0.8). */
  temperature?: number;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "chapter" (index 0–10), "position" (followed token), "generated"
   * (characters added), "visited" (chapters seen).
   */
  task?: TaskSpec & { on?: "chapter" | "position" | "generated" | "visited" };
};

/**
 * LLMJourney — the flagship walkthrough. A rail of 11 chapters and a mini-map of the residual
 * stream (embed → L1 attention → L1 MLP → L2 attention → L2 MLP → unembed) with a pulse at the
 * current stage and a running count of the weights used (adds up to all 106,304). Each chapter shows
 * the real numbers for the followed character: the 33×64 token table with its row lit, + position row,
 * LayerNorm before/after, Q/K/V split into 4 heads, a head's attention over earlier characters and the
 * full causal heatmap, Σ w·v and the residual add, 256 MLP neurons, the stream after every block,
 * 33 logits, top probabilities and a sampled pick ("Add it & go again" loops). Click any character
 * to follow it instead. Play auto-advances (reduced motion: Next only). Links: "resid" (5 accent:
 * residual stream vectors), "q" (1 blue), "k" (2 green), "v" (3 yellow), "pos" (4 pink: position row).
 */
export function LLMJourney({ prompt: p0 = "once there was a ", chapter: c0 = "text", temperature = 0.8, seed = 2, title = "Follow one prompt through the whole model", task }: LLMJourneyProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const gpt = useTinyGPT(true);
  const [prompt, setPrompt] = useState(p0);
  const [ch, setCh] = useState(Math.max(0, CHAPTERS.findIndex((c) => c.id === c0)));
  const [visited, setVisited] = useState(() => new Set([Math.max(0, CHAPTERS.findIndex((c) => c.id === c0))]));
  const [selPos, setSelPos] = useState<number | null>(null);
  const [head, setHead] = useState(3);
  const [layer, setLayer] = useState(0);
  const [added, setAdded] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const rL = useLink("resid"), qL = useLink("q"), kL = useLink("k"), vL = useLink("v"), pL = useLink("pos");

  const model = gpt.model;
  const vocab = useMemo(() => model?.config.vocab ?? [], [model]);
  const ids = useMemo(() => (model ? encodeChars(vocab, prompt).slice(-64) : []), [model, vocab, prompt]);
  const trace = useMemo(() => (model && ids.length ? forward(model, ids) : null), [model, ids]);
  const tables = useMemo(() => {
    if (!model) return { wte: [], wpe: [] };
    const d = model.config.dModel, w = model.weights;
    const rows = (a: Float32Array, n: number) => Array.from({ length: n }, (_, i) => a.subarray(i * d, (i + 1) * d));
    return { wte: rows(w.wte, model.config.vocab.length), wpe: rows(w.wpe, w.wpe.length / d) };
  }, [model]);
  const T = ids.length;
  const pos = selPos === null || selPos >= T ? T - 1 : selPos;
  const dist = useMemo(() => (trace ? samplingDistribution(trace.logits[pos], { temperature }) : null), [trace, pos, temperature]);
  const pick = useMemo(() => (dist ? sampleIndex(dist.probs, mulberry32(seed * 7919 + added * 104729 + T)()) : -1), [dist, seed, added, T]);

  const go = (i: number) => {
    const j = Math.max(0, Math.min(CHAPTERS.length - 1, i));
    setCh(j);
    setVisited((v) => new Set(v).add(j));
    announce(`Chapter ${j + 1}: ${CHAPTERS[j].name}.`);
  };
  const addPick = () => {
    if (pick < 0) return;
    setPrompt((p) => p + vocab[pick]);
    setAdded((a) => a + 1);
    setSelPos(null);
    announce(`Added ${tokName(vocab[pick])}.`);
  };
  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a < 2.6) return setAcc(a);
    setAcc(0);
    if (ch === CHAPTERS.length - 1) {
      addPick();
      go(0);
    } else go(ch + 1);
  });

  const used = CHAPTERS.slice(0, ch + 1).reduce((s, c) => s + c.params, 0);
  const value = { chapter: ch, position: pos, generated: added, visited: visited.size }[task?.on ?? "visited"];
  const done = useTask(task, model ? value : NaN);
  const C = CHAPTERS[ch];
  const desc = trace ? `Chapter ${ch + 1} of 11, ${C.name}. Following character ${pos + 1}, "${tokName(vocab[ids[pos]])}". ${C.kid} Weights used so far: ${used.toLocaleString("en")}.` : "Loading the model.";

  const controls = (
    <>
      <Button onClick={() => go(ch - 1)}>◀ Back</Button>
      <Button onClick={() => go(ch + 1)}>Next ▶</Button>
      <PlayButton playing={playing} onToggle={() => (reduced ? go(ch + 1) : setPlaying((p) => !p))} />
      <Button onClick={() => { setPrompt(p0); setAdded(0); setSelPos(null); go(0); setPlaying(false); }}>Reset</Button>
      <ModelStatus state={gpt} />
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      {/* chapter rail */}
      <div
        className="mb-2 flex gap-1 overflow-x-auto pb-1"
        role="group"
        aria-label="Chapters (left and right arrow keys move)"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight") { e.preventDefault(); go(ch + 1); }
          if (e.key === "ArrowLeft") { e.preventDefault(); go(ch - 1); }
        }}
      >
        {CHAPTERS.map((c, i) => (
          <button
            key={c.id}
            type="button"
            aria-pressed={i === ch}
            aria-label={`Chapter ${i + 1}: ${c.name}`}
            onClick={() => go(i)}
            className="min-h-9 shrink-0 rounded-md border border-line px-2 text-xs aria-pressed:border-accent aria-pressed:bg-accent aria-pressed:text-accent-ink"
            style={visited.has(i) && i !== ch ? { borderColor: "var(--accent)" } : undefined}
          >
            {i + 1}
          </button>
        ))}
        <span className="ml-1 self-center whitespace-nowrap font-mono text-xs text-muted">{C.name}</span>
      </div>
      <MiniMap ch={ch} used={used} />
      <p className="mt-2 text-sm">{C.kid}</p>
      <p className="mb-2 font-mono text-xs text-muted">{C.shape}</p>

      {!trace || !model || !dist ? (
        <div className="grid h-72 place-items-center text-sm text-muted">{gpt.error ?? "loading TinyGPT…"}</div>
      ) : (
        <>
          {/* the prompt, always visible: click a character to follow it */}
          <div className="mb-2 flex flex-wrap gap-0.5 font-mono text-sm" role="group" aria-label="Prompt characters: choose which one to follow">
            {ids.map((t, i) => (
              <button
                key={i}
                type="button"
                onClick={() => setSelPos(i)}
                aria-pressed={i === pos}
                className="flex min-h-9 min-w-[1.6rem] flex-col items-center rounded border px-0.5 leading-tight"
                style={{ background: tokTint(t, i === pos ? 55 : 18), borderColor: i === pos ? "var(--accent)" : "var(--line)" }}
              >
                <span>{tokLabel(vocab[t])}</span>
                {ch === 0 && <span className="text-[9px] text-muted">{t}</span>}
                <span className="sr-only">, character {i + 1}</span>
              </button>
            ))}
          </div>
          <Stage ch={C.id} trace={trace} pos={pos} head={head} layer={layer} setHead={setHead} setLayer={setLayer} vocab={vocab} ids={ids} dist={dist} pick={pick} labels={gpt.meta?.heads ?? []} tables={tables} links={{ rL, qL, kL, vL, pL }} />
          {C.id === "pick" && (
            <div className="mt-2 flex flex-wrap items-center gap-3">
              <Button onClick={addPick}>Add “{tokLabel(vocab[pick])}” &amp; go again</Button>
              <Button onClick={() => { let p = prompt; for (let i = 0; i < 20; i++) { const ids2 = encodeChars(vocab, p).slice(-64); const tr = forward(model, ids2); const d = samplingDistribution(tr.logits[ids2.length - 1], { temperature }); p += vocab[sampleIndex(d.probs, mulberry32(seed + i * 31 + added * 977)())]; } setPrompt(p); setAdded((a) => a + 20); setSelPos(null); }}>Write 20 more</Button>
              <span className="font-mono text-xs text-muted">{added} added</span>
            </div>
          )}
          <BigModelNote>a live big model will take the same journey here: 96 layers instead of 2, 12,288 numbers per vector instead of 64, the same steps.</BigModelNote>
        </>
      )}
    </Frame>
  );
}

const MAP = ["embed", "L1 attn", "L1 MLP", "L2 attn", "L2 MLP", "unembed"];
const chToMap = [0, 0, 0, 1, 1, 1, 1, 2, 3.5, 5, 5];

/** The residual stream as a river with the six stages; a pulse marks the current chapter. */
function MiniMap({ ch, used }: { ch: number; used: number }) {
  const at = chToMap[ch];
  return (
    <div aria-hidden>
      <div className="grid grid-cols-6 gap-1">
        {MAP.map((m, i) => {
          const lit = Math.floor(at) === i || (at === 3.5 && (i === 3 || i === 4));
          return (
            <span key={m} className="truncate rounded border px-0.5 py-0.5 text-center text-[11px]" style={{ background: lit ? "var(--accent)" : "var(--surface)", color: lit ? "var(--surface)" : "var(--ink)", borderColor: lit ? "var(--accent)" : "var(--line)" }}>
              {m}
            </span>
          );
        })}
      </div>
      <div className="relative mx-[8%] mt-1.5 h-2.5 rounded-full" style={{ background: "color-mix(in srgb, var(--accent) 28%, transparent)" }}>
        <span className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-ink bg-accent transition-[left] duration-500 motion-reduce:transition-none" style={{ left: `${(at / 5) * 100}%` }} />
      </div>
      <div className="mt-1 flex justify-between gap-2 text-[11px]">
        <span className="text-accent">residual stream →</span>
        <span className="text-muted">weights used: {used.toLocaleString("en")} / 106,304</span>
      </div>
    </div>
  );
}

type L = ReturnType<typeof useLink>;
type StageProps = {
  ch: ChapterId;
  trace: NonNullable<ReturnType<typeof forward>>;
  pos: number;
  head: number;
  layer: number;
  setHead: (h: number) => void;
  setLayer: (l: number) => void;
  vocab: string[];
  ids: number[];
  dist: ReturnType<typeof samplingDistribution>;
  pick: number;
  labels: { layer: number; head: number; label: "induction" | "previous-token" | "mixed" }[];
  links: { rL: L; qL: L; kL: L; vL: L; pL: L };
  tables: { wte: Float32Array[]; wpe: Float32Array[] };
};

const W = 640;
function Strip({ label, v, y, color, link, scale }: { label: string; v: ArrayLike<number>; y: number; color?: string; link?: L; scale?: number }) {
  return (
    <g {...(link?.props ?? {})}>
      <text x={0} y={y + 9} fontSize={10.5} fill={color ?? "var(--ink)"} fontWeight={link?.on ? 700 : 400}>{label}</text>
      <VecCells v={v} x={96} y={y} cell={7.4} gap={0.8} scale={scale} />
    </g>
  );
}
const norm = (v: ArrayLike<number>) => Math.sqrt(Array.from(v).reduce((s, x) => s + x * x, 0));
const meanStd = (v: ArrayLike<number>) => {
  const a = Array.from(v), m = a.reduce((s, x) => s + x, 0) / a.length;
  return [m, Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length)];
};

function Stage({ ch, trace, pos, head, layer, setHead, setLayer, vocab, ids, dist, pick, labels, links, tables }: StageProps) {
  const { rL, qL, kL, vL, pL } = links;
  const L0 = trace.layers[0], LL = trace.layers[layer];
  const tok = ids[pos];
  if (ch === "text")
    return (
      <p className="rounded-lg border border-line p-3 text-sm">
        The prompt has <b>{ids.length}</b> characters, so the model will push <b>{ids.length}</b> vectors through every stage at once. We follow character {pos + 1}, “<b>{tokLabel(vocab[tok])}</b>”, which is id <b>{tok}</b>. Its vocabulary: <span className="font-mono">{vocab.map(tokLabel).join(" ")}</span>
      </p>
    );
  if (ch === "embed")
    return (
      <div className="grid gap-3 sm:grid-cols-[200px_1fr] sm:items-center">
        <div className="mx-auto w-full max-w-[200px]">
          <HeatCanvas rows={tables.wte} cell={3} highlightRow={tok} label={`Token embedding table, 33 rows by 64 numbers; row ${tok} is lit`} />
          <p className="mt-1 font-mono text-[10px] text-muted">33 rows (one per character) × 64</p>
        </div>
        <svg viewBox={`0 0 ${W} 30`} className="w-full" role="img" aria-label="The looked-up token vector">
          <Strip label={`row ${tok} “${tokLabel(vocab[tok])}”`} v={trace.tokEmb[pos]} y={6} link={rL} />
        </svg>
      </div>
    );
  if (ch === "pos")
    return (
      <div className="grid gap-3 sm:grid-cols-[200px_1fr] sm:items-center">
        <div className="mx-auto w-full max-w-[200px]" {...pL.props}>
          <HeatCanvas rows={tables.wpe} cell={3} highlightRow={pos} label={`Position table, 64 rows; row ${pos} is lit`} />
          <p className="mt-1 font-mono text-[10px] text-muted">64 positions × 64</p>
        </div>
        <svg viewBox={`0 0 ${W} 82`} className="w-full" role="img" aria-label="Token vector plus position vector equals the starting residual vector">
          <Strip label="token" v={trace.tokEmb[pos]} y={2} />
          <Strip label={`+ position ${pos}`} v={trace.posEmb[pos]} y={28} color={SLOT.pos} link={pL} />
          <Strip label="= x (start)" v={trace.embed[pos]} y={54} color="var(--accent)" link={rL} />
        </svg>
      </div>
    );
  if (ch === "norm") {
    const [m0, s0] = meanStd(L0.residIn[pos]);
    const [m1, s1] = meanStd(L0.ln1[pos]);
    return (
      <svg viewBox={`0 0 ${W} 74`} className="w-full" role="img" aria-label={`Before LayerNorm mean ${fmt(m0, 2)}, spread ${fmt(s0, 2)}; after, mean ${fmt(m1, 2)}, spread ${fmt(s1, 2)}`}>
        <Strip label="x" v={L0.residIn[pos]} y={4} color="var(--accent)" link={rL} scale={2.5} />
        <Strip label="LN(x)" v={L0.ln1[pos]} y={34} scale={2.5} />
        <text x={96} y={70} fontSize={10} fill="var(--muted)">before: mean {fmt(m0, 2)}, spread {fmt(s0, 2)} → after: mean {fmt(m1, 2)}, spread {fmt(s1, 2)} (then a learned scale γ and shift β)</text>
      </svg>
    );
  }
  if (ch === "qkv") {
    const h = L0.heads;
    const cat = (k: "q" | "k" | "v") => Float32Array.from({ length: 64 }, (_, i) => h[Math.floor(i / 16)][k][pos][i % 16]);
    return (
      <svg viewBox={`0 0 ${W} 98`} className="w-full" role="img" aria-label="Query, key and value vectors, split into 4 heads of 16">
        <Strip label="Q  question" v={cat("q")} y={4} color={SLOT.q} link={qL} />
        <Strip label="K  label" v={cat("k")} y={30} color={SLOT.k} link={kL} />
        <Strip label="V  message" v={cat("v")} y={56} color={SLOT.v} link={vL} />
        {[0, 1, 2, 3].map((i) => (
          <text key={i} x={96 + i * 16 * 8.2 + 64} y={94} fontSize={10} textAnchor="middle" fill="var(--muted)">head {i + 1}</text>
        ))}
        {[1, 2, 3].map((i) => (
          <line key={i} x1={96 + i * 16 * 8.2 - 1} x2={96 + i * 16 * 8.2 - 1} y1={0} y2={84} stroke="var(--ink)" strokeWidth={1} />
        ))}
      </svg>
    );
  }
  if (ch === "attend") {
    const H = LL.heads[head];
    const row = H.weights[pos];
    const tag = (l: number, hh: number) => headTag(labels.find((x) => x.layer === l && x.head === hh)?.label);
    const order = rank(Array.from(row).slice(0, pos + 1)).slice(0, 3);
    return (
      <div>
        <div className="mb-2 flex flex-wrap gap-3">
          <Pills label="layer" value={layer} options={[0, 1].map((v) => ({ v, label: String(v + 1) }))} onChange={setLayer} />
          <Pills label="head" value={head} options={[0, 1, 2, 3].map((v) => ({ v, label: `${v + 1}${tag(layer, v) ? " " + tag(layer, v) : ""}` }))} onChange={setHead} />
        </div>
        <div className="grid gap-3 sm:grid-cols-[1fr_180px]">
          <div {...rL.props}>
            <div className="flex flex-wrap items-end gap-0.5 font-mono text-xs" role="img" aria-label={`Attention of character ${pos + 1}: most weight on ${order.map((k) => `${tokName(vocab[ids[k]])} at ${k + 1} (${fmt(row[k] * 100, 0)}%)`).join(", ")}`}>
              {ids.map((t, k) => (
                <div key={k} className="flex w-[1.35rem] flex-col items-center">
                  <div className="flex h-14 items-end">
                  <div className="w-3 rounded-t" style={{ height: k <= pos ? 2 + row[k] * 54 : 1, background: k <= pos ? "var(--accent)" : "var(--line)", opacity: k <= pos ? 0.35 + 0.65 * row[k] : 0.4 }} />
                  </div>
                  <span className={k > pos ? "text-muted line-through" : ""} style={k === pos ? { color: SLOT.q, fontWeight: 700 } : undefined}>{tokLabel(vocab[t])}</span>
                </div>
              ))}
            </div>
            <p className="mt-1 text-xs text-muted">Bar = attention weight from “{tokLabel(vocab[tok])}” (blue, the query) to each earlier key. Crossed-out characters are in the future: masked.</p>
          </div>
          <div className="mx-auto w-full max-w-[220px]">
            <HeatCanvas rows={H.weights} positive cell={4} highlightRow={pos} label={`Layer ${layer + 1} head ${head + 1} attention heatmap; each row is a query`} />
            <p className="mt-1 font-mono text-[10px] text-muted">all queries × keys (upper triangle masked)</p>
          </div>
        </div>
      </div>
    );
  }
  if (ch === "mix") {
    const concat = Float32Array.from({ length: 64 }, (_, i) => L0.heads[Math.floor(i / 16)].out[pos][i % 16]);
    const delta = norm(L0.attnOut[pos]) / norm(L0.residIn[pos]);
    return (
      <svg viewBox={`0 0 ${W} 126`} className="w-full" role="img" aria-label={`Attention output added to the stream changes it by ${fmt(delta * 100, 0)} percent`}>
        <Strip label="Σ w·v (4 heads)" v={concat} y={2} color={SLOT.v} link={vL} />
        <Strip label="· W_O" v={L0.attnOut[pos]} y={28} />
        <Strip label="x" v={L0.residIn[pos]} y={54} color="var(--accent)" />
        <Strip label="x + attn" v={L0.residMid[pos]} y={80} color="var(--accent)" link={rL} />
        <text x={96} y={120} fontSize={10} fill="var(--muted)">the note is {fmt(delta * 100, 0)}% as long as the vector it is added to: the stream keeps its old information</text>
      </svg>
    );
  }
  if (ch === "mlp") {
    const act = L0.mlpAct[pos];
    const fired = Array.from(act).filter((a) => a > 0.1).length;
    const s = maxAbs(act);
    return (
      <div className="grid gap-3 sm:grid-cols-[170px_1fr] sm:items-center">
        <svg viewBox="0 0 170 170" className="w-full max-w-[200px]" role="img" aria-label={`256 MLP neurons; ${fired} fire strongly`}>
          {Array.from(act, (a, i) => (
            <rect key={i} x={(i % 16) * 10.5 + 1} y={Math.floor(i / 16) * 10.5 + 1} width={9.5} height={9.5} rx={1.5} fill={divFill(a, s)} />
          ))}
        </svg>
        <div>
          <p className="mb-1 text-xs text-muted">{fired} of 256 detectors fire (orange); GELU lets small negatives through (blue).</p>
          <svg viewBox={`0 0 ${W} 56`} className="w-full" role="img" aria-label="MLP output added to the stream">
            <Strip label="MLP note" v={L0.mlpOut[pos]} y={2} />
            <Strip label="x after layer 1" v={L0.residOut[pos]} y={28} color="var(--accent)" link={rL} />
          </svg>
        </div>
      </div>
    );
  }
  if (ch === "layer2") {
    const L1 = trace.layers[1];
    const snaps: [string, Float32Array][] = [["start", trace.embed[pos]], ["+ L1 attn", L0.residMid[pos]], ["+ L1 MLP", L0.residOut[pos]], ["+ L2 attn", L1.residMid[pos]], ["+ L2 MLP", L1.residOut[pos]]];
    const sc = Math.max(...snaps.map(([, v]) => maxAbs(v)));
    const copy = L1.heads[2].weights[pos];
    const top = rank(Array.from(copy).slice(0, pos + 1))[0];
    return (
      <div>
        <svg viewBox={`0 0 ${W} 136`} className="w-full" role="img" aria-label="The residual stream of the followed character after each block">
          {snaps.map(([nm, v], i) => (
            <Strip key={nm} label={nm} v={v} y={2 + i * 26} color="var(--accent)" link={i === 4 ? rL : undefined} scale={sc} />
          ))}
        </svg>
        <p className="mt-1 text-xs text-muted">
          Copy head (layer 2, head 3) looks hardest at character {top + 1} “{tokLabel(vocab[ids[top]])}” ({fmt(copy[top] * 100, 0)}%). On repeated words it points to what followed the first copy.
        </p>
      </div>
    );
  }
  if (ch === "logits") {
    const lg = trace.logits[pos];
    const lo = Math.min(...lg), hi = Math.max(...lg);
    const bw = (W - 20) / lg.length;
    return (
      <svg viewBox={`0 0 ${W} 150`} className="w-full" role="img" aria-label={`33 scores; highest for ${rank(lg).slice(0, 3).map((i) => tokName(vocab[i])).join(", ")}`}>
        <line x1={10} x2={W - 10} y1={110 - ((0 - lo) / (hi - lo)) * 100} y2={110 - ((0 - lo) / (hi - lo)) * 100} stroke="var(--muted)" strokeWidth={0.6} />
        {Array.from(lg, (v, i) => {
          const y0 = 110 - ((0 - lo) / (hi - lo)) * 100, y = 110 - ((v - lo) / (hi - lo)) * 100;
          return (
            <g key={i}>
              <rect x={10 + i * bw + 1} y={Math.min(y, y0)} width={bw - 2} height={Math.max(1, Math.abs(y - y0))} fill={v >= 0 ? "var(--accent)" : SLOT.q} opacity={0.85} />
              <text x={10 + i * bw + bw / 2} y={128} fontSize={10} textAnchor="middle" fill="var(--ink)" fontFamily="ui-monospace, monospace">{tokLabel(vocab[i])}</text>
            </g>
          );
        })}
        <text x={10} y={146} fontSize={10} fill="var(--muted)">score (logit) for every character after “{tokLabel(vocab[tok])}” · highest: {rank(lg).slice(0, 3).map((i) => `“${tokLabel(vocab[i])}”`).join(" ")}</text>
      </svg>
    );
  }
  // pick
  const order = rank(dist.tempered).slice(0, 8);
  return (
    <ol className="flex flex-col gap-1" aria-label="Top next-character probabilities">
      {order.map((i) => (
        <li key={i} className="flex items-center gap-2">
          <span className="w-8 shrink-0 rounded bg-surface-2 text-center font-mono text-sm" style={i === pick ? { outline: "2px solid var(--accent)" } : undefined}>{tokLabel(vocab[i])}</span>
          <div className="relative h-5 min-w-0 flex-1 rounded bg-surface-2">
            <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${dist.probs[i] * 100}%`, background: "var(--accent)", opacity: i === pick ? 1 : 0.6 }} />
          </div>
          <span className="w-24 shrink-0 text-right font-mono text-xs tabular-nums">{fmt(dist.probs[i] * 100, 1)}%{i === pick ? " ← rolled" : ""}</span>
        </li>
      ))}
    </ol>
  );
}

export const demo: LLMJourneyProps = { chapter: "attend" };
