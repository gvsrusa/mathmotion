"use client";
// @visual view
// @height 860
// The copy circuit inside the real TinyGPT (lib/ml/gpt.ts): layer-1 heads that look one step
// back, composing with the layer-2 induction head (L2·H3) that finds "what came after me last
// time". Knock heads out and the copying breaks, live. Path test = Elhage et al. 2021 K- vs
// Q-composition, measured by path ablation. Written from scratch.
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { forward } from "@/lib/ml/gpt";
import { makeRng } from "@/lib/ml/nn";
import { codeGame, copyReport, headWeightsMixed, inductionAttention, inductionTargets, inventWord, offsetProfile } from "@/lib/ml/interp";
import { ModelStatus, TINY_VOCAB, tokLabel, useIdle, useTinyGPT } from "../gptKit";

export type InductionCircuitProps = {
  /** The invented secret code (letters and spaces, ≤ 14 characters). Default "bilo zemu". */
  code?: string;
  /** Heads knocked out at the start, as "layer.head" 0-based (e.g. ["1.2"] = L2·H3). */
  ablate?: string[];
  /** Story stage shown: 1 look left, 2 find the match, 3 copy (default 3 = all). */
  stage?: 1 | 2 | 3;
  /** Query column in the second copy (0 = first letter of the code). Default 2. */
  query?: number;
  /** Show the expert path test (default true). */
  pathTest?: boolean;
  title?: string;
  /**
   * on: "accuracy" (share of the second copy guessed right, 0–1), "ablated" (heads knocked out),
   * "copyHead" (1 when L2·H3 is knocked out), "lookback" (induction head's mean attention to
   * the right spot), "query" (query column).
   */
  task?: TaskSpec & { on?: "accuracy" | "ablated" | "copyHead" | "lookback" | "query" };
};

const COPY = "1.2";
const PREV = ["0.1", "0.3"];
const headName = (id: string) => {
  const [l, h] = id.split(".").map(Number);
  return `L${l + 1}·H${h + 1}`;
};
const HEADS = [0, 1].flatMap((l) => [0, 1, 2, 3].map((h) => `${l}.${h}`));

/**
 * InductionCircuit — watch a real transformer copy a word it has never seen. TinyGPT reads
 * `… secret code: "bilo zemu." … said it back: "bilo zemu."`; the two copies are stacked. Pink
 * hops: layer-1 heads move "who was just before me" into every letter. Orange: from the chosen
 * letter in the second copy, the layer-2 induction head (L2·H3) looks for the letter that came
 * right after the same letter last time (line width = its real attention). Green row: the
 * model's guess for each letter of the second copy. Head board: click a head to knock it out
 * (its output is zeroed) and the guesses update live. Play sweeps the query along the code.
 * Links: "prev" (4 pink: previous-letter heads), "copy" (5 accent: induction head), "guess"
 * (2 green: predictions), "query" (1 blue: the chosen letter).
 */
export function InductionCircuit({ code: code0 = "bilo zemu", ablate: ab0 = [], stage: st0 = 3, query: q0 = 2, pathTest = true, title = "The copying trick inside a tiny GPT", task }: InductionCircuitProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const idle = useIdle();
  const gpt = useTinyGPT(idle);
  const [code, setCode] = useState(code0);
  const [draft, setDraft] = useState(code0);
  const [off, setOff] = useState<string[]>(ab0);
  const [stage, setStage] = useState<1 | 2 | 3>(st0);
  const [qk, setQk] = useState(q0);
  const [sweep, setSweep] = useState(false);
  const sweepT = useRef(0);
  const lPrev = useLink("prev"), lCopy = useLink("copy"), lGuess = useLink("guess"), lQuery = useLink("query");
  const [rng] = useState(() => makeRng(17));

  const vocab = gpt.model?.config.vocab ?? TINY_VOCAB;
  const game = useMemo(() => codeGame(vocab, code), [vocab, code]);
  const len = game.len;
  const q = Math.max(-1, Math.min(len - 2, qk));

  const data = useMemo(() => {
    if (!gpt.model) return null;
    const m = gpt.model;
    const clean = forward(m, game.ids);
    const tr = off.length ? forward(m, game.ids, { ablate: off }) : clean;
    const rep = copyReport(m, game.ids, game.second - 1, len + 1, off, tr);
    const cleanRep = off.length ? copyReport(m, game.ids, game.second - 1, len + 1, [], clean) : rep;
    const targets = inductionTargets(game.ids);
    const profiles = HEADS.map((id) => {
      const [l, h] = id.split(".").map(Number);
      return offsetProfile(clean.layers[l].heads[h].weights, 4, 5);
    });
    const lookback = inductionAttention(tr.layers[1].heads[2].weights, targets, game.second - 1);
    let path = null;
    if (pathTest) {
      const cut = forward(m, game.ids, { ablate: PREV });
      path = {
        clean: inductionAttention(clean.layers[1].heads[2].weights, targets, game.second - 1),
        keys: inductionAttention(headWeightsMixed(m, clean, cut, 1, 2), targets, game.second - 1),
        queries: inductionAttention(headWeightsMixed(m, cut, clean, 1, 2), targets, game.second - 1),
      };
    }
    return { tr, rep, cleanRep, targets, profiles, lookback, path };
  }, [gpt.model, game, off, len, pathTest]);

  const accNow = data?.rep.acc ?? 0;

  useRaf(sweep && !!data, (dt) => {
    sweepT.current += dt;
    if (sweepT.current > 0.9) {
      sweepT.current = 0;
      setQk((k) => (k >= len - 2 ? -1 : k + 1));
    }
  });

  const value = (() => {
    switch (task?.on) {
      case "ablated": return off.length;
      case "copyHead": return off.includes(COPY) ? 1 : 0;
      case "lookback": return data?.lookback ?? 0;
      case "query": return q;
      default: return accNow;
    }
  })();
  const done = useTask(task, value);

  const toggle = (id: string) => {
    const next = off.includes(id) ? off.filter((x) => x !== id) : [...off, id];
    setOff(next);
    if (gpt.model) {
      const r = copyReport(gpt.model, game.ids, game.second - 1, len + 1, next);
      announce(`${headName(id)} ${next.includes(id) ? "knocked out" : "back on"}: ${Math.round(r.acc * 100)}% of the code copied correctly.`);
    }
  };
  const newCode = () => {
    const c = `${inventWord(rng)} ${inventWord(rng)}`.slice(0, 14);
    setCode(c);
    setDraft(c);
  };
  const submit = () => {
    const c = draft.toLowerCase().replace(/[^a-z ]/g, "").replace(/q/g, "k").replace(/\s+/g, " ").trim().slice(0, 14);
    if (c.length >= 2) setCode(c);
    setDraft(c);
  };

  // ---------------- geometry: two stacked copies, columns k = −1 (quote) … len (full stop)
  const cols = len + 2;
  const colW = 40, padX = 20, W = padX * 2 + cols * colW;
  const y1 = 62, y2 = 180, yG = 230, H = 262;
  const x = (k: number) => padX + (k + 1) * colW + colW / 2;
  const row1 = Array.from({ length: cols }, (_, i) => game.first - 1 + i);
  const row2 = Array.from({ length: cols }, (_, i) => game.second - 1 + i);
  const ch = (t: number) => vocab[game.ids[t]] ?? "";
  const tq = game.second + q;
  const target = data?.targets[tq] ?? -1;
  const targetK = target >= 0 ? target - game.first : null; // column of the induction target in row 1
  const prevW = data ? data.tr.layers[0].heads[3].weights : null;
  const copyW = data ? data.tr.layers[1].heads[2].weights[tq] : null;
  const guessAt = (k: number) => data?.rep.rows.find((r) => r.t + 1 === game.second + k);

  const desc = data
    ? `Secret code "${code}". ${off.length ? `Knocked out: ${off.map(headName).join(", ")}.` : "All heads on."} The model guesses ${Math.round(accNow * 100)}% of the second copy correctly (${Math.round(data.cleanRep.acc * 100)}% with every head on). From letter ${tokLabel(ch(tq))} the induction head puts ${fmt(copyW && target >= 0 ? copyW[target] : 0, 2)} of its attention on the letter that followed it before.`
    : "Loading the tiny GPT.";

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Choice label="show" value={String(stage)} options={[{ id: "1", label: "1 look left" }, { id: "2", label: "2 find the match" }, { id: "3", label: "3 copy" }]} onChange={(v) => setStage(+v as 1 | 2 | 3)} />
          {!reduced && <PlayButton playing={sweep} onToggle={() => setSweep((s) => !s)} />}
          <Button onClick={() => setQk((k) => (k >= len - 2 ? -1 : k + 1))}>Next letter</Button>
          <Button onClick={newCode}>New code</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <label className="flex min-w-0 flex-1 basis-56 items-center gap-2 text-sm">
          <span className="shrink-0">Secret code:</span>
          <input value={draft} maxLength={14} onChange={(e) => setDraft(e.target.value)} onKeyDown={(e) => e.key === "Enter" && submit()} onBlur={submit}
            className="min-h-11 min-w-0 flex-1 rounded-lg border border-line bg-surface px-2 font-mono" aria-label="secret code (made-up words)" />
        </label>
        <ModelStatus state={gpt} />
      </div>
      <p className="mb-1 break-all font-mono text-[11px] leading-snug text-muted">
        {game.cut > 0 && "…"}
        {game.text.slice(0, game.first)}
        <span style={{ color: "var(--link-1)" }}>{game.text.slice(game.first, game.first + len)}</span>
        {game.text.slice(game.first + len, game.second)}
        <span style={{ color: "var(--accent)" }}>{game.text.slice(game.second, game.second + len)}</span>
        {game.text.slice(game.second + len)}
      </p>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ maxWidth: W * 1.25 }} role="group" aria-label="the two copies of the code, stacked">
        <text x={4} y={12} fontSize={11} fill="var(--muted)">1st time (pim makes it up)</text>
        <text x={4} y={y2 - 24} fontSize={11} fill="var(--muted)">2nd time (the model must copy)</text>
        {/* step 1: previous-letter heads write "who was before me" into each letter of the first copy */}
        {stage >= 1 && prevW && row1.slice(1).map((t, i) => {
          const k = i; // column of t is i (row1[0] is column −1)
          const w = prevW[t][t - 1];
          const hot = targetK !== null && k === targetK;
          return (
            <path key={`p${t}`} {...lPrev.props} d={`M ${x(k)} ${y1 - 16} Q ${(x(k) + x(k - 1)) / 2} ${y1 - 34} ${x(k - 1)} ${y1 - 16}`} fill="none"
              stroke="var(--link-4)" strokeWidth={(hot || lPrev.on ? 2.6 : 1.2) * (0.6 + 2 * w)} strokeOpacity={hot ? 1 : 0.55} markerEnd="url(#ic-arrow)" />
          );
        })}
        <defs>
          <marker id="ic-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--link-4)" />
          </marker>
          <marker id="ic-arrow2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--accent)" />
          </marker>
        </defs>
        {/* step 2: the induction head's attention from the query to the first copy */}
        {stage >= 2 && copyW && row1.map((t, i) => {
          const w = copyW[t] ?? 0;
          if (w < 0.03) return null;
          const best = t === target;
          return (
            <line key={`c${t}`} {...lCopy.props} x1={x(q)} y1={y2 - 16} x2={x(i - 1)} y2={y1 + 18} stroke="var(--accent)" strokeWidth={(lCopy.on ? 1.5 : 1) * (1 + 10 * w)} strokeOpacity={best ? 0.95 : 0.45} strokeLinecap="round" markerEnd={best ? "url(#ic-arrow2)" : undefined} />
          );
        })}
        {[row1, row2].map((row, r) =>
          row.map((t, i) => {
            const k = i - 1;
            const isQ = r === 1 && k === q;
            const isT = r === 0 && targetK !== null && k === targetK && stage >= 2;
            const yy = r ? y2 : y1;
            return (
              <g key={`${r}-${t}`} {...(isQ ? lQuery.props : {})} onClick={r === 1 && k <= len - 2 ? () => setQk(k) : undefined} style={{ cursor: r === 1 && k <= len - 2 ? "pointer" : undefined }}>
                <rect x={x(k) - 15} y={yy - 15} width={30} height={30} rx={6} fill={isT ? "color-mix(in srgb, var(--accent) 30%, var(--surface))" : "var(--surface)"}
                  stroke={isQ ? "var(--link-1)" : isT ? "var(--accent)" : "var(--line)"} strokeWidth={isQ || isT ? 2.5 : 1} />
                <text x={x(k)} y={yy + 6} textAnchor="middle" fontSize={17} fontFamily="var(--font-mono, monospace)" fill="var(--ink)">{tokLabel(ch(t))}</text>
              </g>
            );
          }),
        )}
        {/* step 3: the model's guess for every letter of the second copy */}
        {stage >= 3 && data && (
          <g {...lGuess.props}>
            <text x={4} y={yG + 22} fontSize={11} fill="var(--muted)">model&apos;s guess</text>
            {Array.from({ length: len }, (_, k) => {
              const g = guessAt(k);
              if (!g) return null;
              const hot = k === q + 1;
              return (
                <g key={`g${k}`}>
                  <text x={x(k)} y={yG} textAnchor="middle" fontSize={hot ? 18 : 15} fontWeight={hot ? 700 : 400} fontFamily="var(--font-mono, monospace)" fill={g.ok ? "var(--link-2)" : "var(--bad)"}>{tokLabel(vocab[g.guess])}</text>
                  <rect x={x(k) - 12} y={yG + 6} width={24} height={4} rx={2} fill="var(--line)" />
                  <rect x={x(k) - 12} y={yG + 6} width={24 * g.p} height={4} rx={2} fill={g.ok ? "var(--link-2)" : "var(--bad)"} />
                </g>
              );
            })}
          </g>
        )}
      </svg>
      {stage >= 1 && (
        <p className="mt-1 text-xs text-muted">
          {stage === 1 && <><b style={{ color: "var(--link-4)" }}>Step 1.</b> Layer-1 heads copy &ldquo;who came just before me&rdquo; into every letter (pink hops, width = real attention of L1·H4).</>}
          {stage === 2 && <><b style={{ color: "var(--accent)" }}>Step 2.</b> At the blue letter, L2·H3 searches for a letter whose left neighbour was the blue letter, and looks there (orange, width = its real attention).</>}
          {stage === 3 && <><b style={{ color: "var(--link-2)" }}>Step 3.</b> What it found is copied out as the next guess (green = right, red = wrong; bar = confidence). Tap a letter in the 2nd row.</>}
        </p>
      )}

      <div className="mt-3 rounded-lg border border-line p-2">
        <p className="mb-2 text-xs text-muted">The 8 heads. Tap one to knock it out:</p>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="attention heads">
          {HEADS.map((id, i) => {
            const isOff = off.includes(id);
            const tag = id === COPY ? "copy" : PREV.includes(id) ? "looks left" : "";
            const prof = data?.profiles[i];
            return (
              <button key={id} type="button" aria-pressed={isOff} onClick={() => toggle(id)}
                className="flex min-h-11 items-center justify-between gap-2 rounded-lg border px-2 py-1 text-left text-xs"
                style={{ borderColor: isOff ? "var(--bad)" : id === COPY ? "var(--accent)" : PREV.includes(id) ? "var(--link-4)" : "var(--line)", opacity: isOff ? 0.6 : 1 }}>
                <span className="flex flex-col">
                  <span className="font-mono" style={{ textDecoration: isOff ? "line-through" : undefined }}>{headName(id)}</span>
                  <span style={{ color: id === COPY ? "var(--accent)" : "var(--link-4)" }}>{isOff ? "off" : tag}</span>
                  {isOff && <span className="sr-only"> knocked out</span>}
                </span>
                {prof && (
                  <svg width={46} height={22} aria-hidden>
                    {prof.map((v, o) => (
                      <rect key={o} x={o * 9 + 1} y={21 - Math.min(20, v * 40)} width={7} height={Math.min(20, v * 40)} fill={o === 1 ? "var(--link-4)" : "var(--muted)"} />
                    ))}
                  </svg>
                )}
              </button>
            );
          })}
        </div>
        <p className="mt-1 text-[11px] text-muted">Bars: how much each head looks 0, 1, 2, 3, 4 letters back (pink = the letter just before).</p>
        <div className="mt-2 flex flex-wrap gap-2">
          <Button onClick={() => setOff([COPY])} pressed={off.length === 1 && off[0] === COPY}>Knock out the copy head</Button>
          <Button onClick={() => setOff(PREV)} pressed={off.length === 2 && PREV.every((p) => off.includes(p))}>Knock out the look-left heads</Button>
          <Button onClick={() => setOff([])}>All heads on</Button>
        </div>
        {data && (
          <div className="mt-2 flex flex-wrap gap-2 text-xs">
            <span className="rounded-lg border border-line px-2 py-1">
              copied right: <b className="font-mono" style={{ color: accNow > 0.6 ? "var(--ok)" : "var(--bad)" }}>{data.rep.rows.filter((r) => r.ok).length} / {data.rep.rows.length}</b>
              {off.length > 0 && <span className="text-muted"> (all heads on: {data.cleanRep.rows.filter((r) => r.ok).length})</span>}
            </span>
            <span className="rounded-lg border border-line px-2 py-1">
              surprise per letter: <b className="font-mono">{fmt(data.rep.loss, 2)}</b> nats
            </span>
            <span className="rounded-lg border border-line px-2 py-1">
              L2·H3 looks back (pattern): <b className="font-mono" style={{ color: "var(--accent)" }}>{fmt(data.lookback, 2)}</b>
            </span>
          </div>
        )}
      </div>

      {pathTest && data?.path && (
        <details className="mt-2 rounded-lg border border-line p-2 text-xs">
          <summary className="cursor-pointer">Path test: is the induction head reading the look-left heads through its keys?</summary>
          <p className="mt-1 text-muted">
            Mean attention of L2·H3 to the induction target over the second copy, recomputing only that head with L1·H2 + L1·H4 removed from one side:
          </p>
          <div className="mt-1 flex flex-wrap gap-2">
            <span className="rounded border border-line px-2 py-0.5">clean <b className="font-mono">{fmt(data.path.clean, 2)}</b></span>
            <span className="rounded border border-line px-2 py-0.5">removed from its keys <b className="font-mono" style={{ color: "var(--bad)" }}>{fmt(data.path.keys, 2)}</b></span>
            <span className="rounded border border-line px-2 py-0.5">removed from its queries <b className="font-mono">{fmt(data.path.queries, 2)}</b></span>
          </div>
        </details>
      )}
    </Frame>
  );
}


export const demo: InductionCircuitProps = { code: "bilo zemu" };
