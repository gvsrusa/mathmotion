"use client";
// @visual view
// @height 760
// Attention, opened up: Q/K/V ribbons with fixed colour slots and a query × key heatmap from the
// real TinyGPT (lib/ml/gpt.ts), or from precomputed data until the model has loaded.
// Layout ideas (ribbons from a query to every key, the Q·K → softmax → Σ V walk) are adapted from
// Poloclub's Transformer Explainer (MIT, https://github.com/poloclub/transformer-explainer) and the
// head view of bertviz; all code is written from scratch.
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { forward, encodeChars, rank, type Trace } from "@/lib/ml/gpt";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useThemeRGB, type RGB } from "../chaos/fractalCanvas";
import { ModelStatus, SLOT, TINY_VOCAB, headTag, tokLabel, tokName, tokTint, useGptExamples, useIdle, useTinyGPT, useTokenHover, useWidth } from "./gptKit";

export type AttentionMatrixProps = {
  /** Prompt (lower-case letters, space and . , ! ? ' " :). Default: the first canned example. */
  prompt?: string;
  /** Starting layer / head (0-based). Default: the head the trainer labelled "induction". */
  layer?: number;
  head?: number;
  /** Starting query position (0-based; default the last token). */
  query?: number;
  /** Start with the causal mask on (default true). */
  causal?: boolean;
  /** Show the causal-mask toggle (default true). */
  maskToggle?: boolean;
  /** Load the live model (default true). false = precomputed examples only (no typing, no mask toggle). */
  live?: boolean;
  /** Show the prompt box (default true). */
  editable?: boolean;
  /** Which panels: "all" (default), "heatmap", "ribbons". */
  view?: "all" | "heatmap" | "ribbons";
  title?: string;
  /**
   * Visual exercise. `on`: "query" (selected query position), "argmax" (position of the key the
   * query attends to most), "weight" (that largest weight), "layer", "head", "causal" (1 on, 0 off).
   */
  task?: TaskSpec & { on?: "query" | "argmax" | "weight" | "layer" | "head" | "causal" };
};

type Source = { T: number; tokens: number[]; w: (l: number, h: number, q: number, k: number) => number; trace: Trace | null };

/**
 * AttentionMatrix — pick a layer and head, click (or arrow-key) a query token, and see whom it
 * listens to. Top: ribbons from the query (blue, slot 1) to every key (green, slot 2), thickness =
 * attention weight. Heatmap: row = query, column = key, brightness = weight; hatched cells are
 * the future, hidden by the causal mask (toggle it to see a BERT-style bidirectional head).
 * Q·K panel (live model): the query vector, each top key's vector, the scaled score q·k/√d, the
 * softmax weight bar, and the values (yellow, slot 3) they mix into the output (accent).
 * Links: "q" (1 blue), "k" (2 green), "v" (3 yellow), "attn" (5 accent: weights / output);
 * "tok:<i>" hover is shared with TokenStrip and TinyGPTPlayground.
 */
export function AttentionMatrix({ prompt: p0, layer: l0, head: h0, query: q0, causal: c0 = true, maskToggle = true, live = true, editable = true, view = "all", title = "Attention: who is each token listening to?", task }: AttentionMatrixProps) {
  const announce = useAnnounce();
  const examples = useGptExamples();
  const [edited, setEdited] = useState(false);
  const idle = useIdle();
  const gpt = useTinyGPT(live && (idle || edited));
  const heads = useMemo(() => gpt.meta?.heads ?? examples?.heads ?? [], [gpt.meta, examples]);
  const best = useMemo(() => [...heads].sort((a, b) => b.induction - a.induction)[0], [heads]);
  const [promptState, setPrompt] = useState<string | null>(null);
  const prompt = promptState ?? p0 ?? examples?.examples[0]?.prompt ?? "";
  const [layerS, setLayer] = useState<number | null>(null);
  const [headS, setHead] = useState<number | null>(null);
  const layer = layerS ?? l0 ?? best?.layer ?? 1;
  const head = headS ?? h0 ?? best?.head ?? 0;
  const [causal, setCausal] = useState(c0);
  const [queryS, setQuery] = useState<number | null>(q0 ?? null);
  const nL = gpt.meta?.config.nLayer ?? 2, nH = gpt.meta?.config.nHead ?? 4;

  const src: Source | null = useMemo(() => {
    if (gpt.model) {
      const tokens = encodeChars(gpt.model.config.vocab, prompt).slice(0, gpt.model.config.ctx);
      if (!tokens.length) return null;
      const tr = forward(gpt.model, tokens, { causal });
      return { T: tokens.length, tokens, trace: tr, w: (l, h, q, k) => tr.layers[l].heads[h].weights[q][k] };
    }
    const ex = examples?.examples.find((e) => e.prompt === prompt);
    if (!ex) return null;
    return { T: ex.tokens.length, tokens: ex.tokens, trace: null, w: (l, h, q, k) => ex.attention[l][h][q][k] ?? 0 };
  }, [gpt.model, examples, prompt, causal]);

  const T = src?.T ?? 0;
  const query = Math.min(queryS ?? T - 1, Math.max(0, T - 1));
  const row = src ? Array.from({ length: T }, (_, k) => src.w(layer, head, query, k)) : [];
  const am = row.length ? row.indexOf(Math.max(...row)) : -1;
  const vocab = gpt.model?.config.vocab ?? examples?.vocab ?? TINY_VOCAB;
  const chars = src ? src.tokens.map((t) => vocab[t]) : [];
  const value = { query, argmax: am, weight: Math.round((row[am] ?? 0) * 100) / 100, layer, head, causal: causal ? 1 : 0 }[task?.on ?? "query"];
  const done = useTask(task, src ? value : NaN);

  const pickQuery = (q: number) => {
    const qq = Math.max(0, Math.min(T - 1, q));
    setQuery(qq);
    if (!src) return;
    const r = Array.from({ length: T }, (_, k) => src.w(layer, head, qq, k));
    const a = r.indexOf(Math.max(...r));
    announce(`Query ${tokName(chars[qq])} at position ${qq} listens most to ${tokName(chars[a])} at position ${a}, weight ${fmt(r[a], 2)}.`);
  };

  const info = heads.find((x) => x.layer === layer && x.head === head);
  const desc = src
    ? `Layer ${layer + 1}, head ${head + 1}${info ? ` (${info.label})` : ""}. Query ${tokName(chars[query])} at position ${query} attends most to ${tokName(chars[am])} at position ${am} with weight ${fmt(row[am], 2)}. Causal mask ${causal ? "on" : "off"}.`
    : "Loading attention data.";

  const controls = (
    <>
      <div className="flex flex-wrap gap-1.5" role="group" aria-label="Layer and head">
        {Array.from({ length: nL }, (_, l) =>
          Array.from({ length: nH }, (_, h) => {
            const tag = headTag(heads.find((x) => x.layer === l && x.head === h)?.label);
            return (
              <Button key={`${l}.${h}`} pressed={l === layer && h === head} onClick={() => { setLayer(l); setHead(h); }}>
                L{l + 1}·H{h + 1}
                {tag && <span className="ml-1 text-xs text-muted">{tag}</span>}
              </Button>
            );
          }),
        )}
      </div>
      {maskToggle && live && (
        <Button pressed={causal} onClick={() => { setEdited(true); setCausal(!causal); announce(`Causal mask ${!causal ? "on" : "off"}.`); }}>
          causal mask {causal ? "on" : "off"}
        </Button>
      )}
      {T > 0 && <Slider label="query" value={query} min={0} max={T - 1} onChange={pickQuery} format={(v) => `${v}: ${tokLabel(chars[v] ?? "")}`} color={SLOT.q} />}
      <ModelStatus state={gpt} canned={!!examples} />
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      {editable && live && (
        <label className="mb-3 flex flex-col gap-1 text-sm">
          <span className="text-muted">Prompt (try a name that repeats)</span>
          <input
            value={prompt}
            maxLength={64}
            spellCheck={false}
            onChange={(e) => { setEdited(true); setPrompt(e.target.value.toLowerCase()); setQuery(null); }}
            className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink"
          />
        </label>
      )}
      {!src ? (
        <div className="grid h-64 place-items-center text-sm text-muted">{gpt.error ?? (edited || !examples ? "warming up TinyGPT…" : "type a prompt")}</div>
      ) : (
        <>
          {view !== "heatmap" && <Ribbons chars={chars} tokens={src.tokens} row={row} query={query} causal={causal} onPick={pickQuery} />}
          <div className="mt-3 flex flex-wrap items-start gap-4">
            {view !== "ribbons" && <Heatmap src={src} layer={layer} head={head} query={query} chars={chars} causal={causal} onPick={pickQuery} />}
            {view !== "heatmap" && <QKPanel src={src} layer={layer} head={head} query={query} chars={chars} />}
          </div>
        </>
      )}
    </Frame>
  );
}

function Ribbons({ chars, tokens, row, query, causal, onPick }: { chars: string[]; tokens: number[]; row: number[]; query: number; causal: boolean; onPick: (q: number) => void }) {
  const { hovered, set } = useTokenHover();
  const kL = useLink("k"), qL = useLink("q"), aL = useLink("attn");
  const T = chars.length, CW = 18, W = Math.max(320, T * CW + 16), H = 132, x = (i: number) => 8 + i * CW + CW / 2;
  const yK = 22, yQ = 104;
  return (
    <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Attention ribbons from the query to each key">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ minWidth: Math.min(W, T * 13) }} aria-hidden>
        <text x={4} y={10} fontSize={9} fill={SLOT.k} className="font-mono">keys K</text>
        <text x={4} y={H - 2} fontSize={9} fill={SLOT.q} className="font-mono">query Q</text>
        <g {...aL.props}>
          {row.map((w, k) => {
            if (w < 0.01) return null;
            const x0 = x(query), x1 = x(k), my = (yK + yQ) / 2;
            return <path key={k} d={`M${x0},${yQ - 11} C${x0},${my} ${x1},${my} ${x1},${yK + 11}`} fill="none" stroke={SLOT.attn} strokeWidth={0.6 + 10 * w} strokeOpacity={0.25 + 0.7 * w} strokeLinecap="round" />;
          })}
        </g>
        {chars.map((c, i) => {
          const masked = causal && i > query;
          const w = row[i] ?? 0;
          return (
            <g key={i} onClick={() => onPick(i)} onPointerEnter={() => set(i)} onPointerLeave={() => set(null)} style={{ cursor: "pointer" }}>
              <rect x={x(i) - 8} y={yK - 11} width={16} height={22} rx={3} fill={tokTint(tokens[i])} stroke={hovered === i ? "var(--accent)" : SLOT.k} strokeOpacity={masked ? 0.15 : 0.25 + 0.75 * Math.sqrt(w)} strokeWidth={kL.on ? 2 : 1.2} opacity={masked ? 0.35 : 1} {...kL.props} />
              <text x={x(i)} y={yK + 4} textAnchor="middle" fontSize={11} fill="var(--ink)" className="font-mono" opacity={masked ? 0.4 : 1}>{tokLabel(c)}</text>
              <rect x={x(i) - 8} y={yQ - 11} width={16} height={22} rx={3} fill={tokTint(tokens[i])} stroke={i === query ? SLOT.q : hovered === i ? "var(--accent)" : "var(--line)"} strokeWidth={i === query ? (qL.on ? 3 : 2.2) : 1} {...(i === query ? qL.props : {})} />
              <text x={x(i)} y={yQ + 4} textAnchor="middle" fontSize={11} fill="var(--ink)" className="font-mono">{tokLabel(c)}</text>
              {w >= 0.1 && <text x={x(i)} y={yK + 22} textAnchor="middle" fontSize={7.5} fill={SLOT.attn} className="font-mono">{Math.round(w * 100)}</text>}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

const rgb = (c: RGB, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

function Heatmap({ src, layer, head, query, chars, causal, onPick }: { src: Source; layer: number; head: number; query: number; chars: string[]; causal: boolean; onPick: (q: number) => void }) {
  const theme = useThemeRGB();
  const [box, width] = useWidth<HTMLDivElement>();
  const ref = useRef<HTMLCanvasElement>(null);
  const aL = useLink("attn");
  const { hovered } = useTokenHover();
  const T = src.T;
  const side = Math.max(200, Math.min(340, width || 300));
  const lab = 14, cell = (side - lab) / T;
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = side * dpr;
    cv.height = side * dpr;
    const g = cv.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, side, side);
    const acc = theme["--accent"], sur = theme["--surface"], mut = theme["--muted"];
    for (let q = 0; q < T; q++)
      for (let k = 0; k < T; k++) {
        const x = lab + k * cell, y = lab + q * cell;
        if (causal && k > q) {
          g.fillStyle = rgb(mut, 0.08);
          g.fillRect(x, y, cell, cell);
          continue;
        }
        const w = Math.sqrt(src.w(layer, head, q, k));
        g.fillStyle = `rgb(${sur.map((s, i) => Math.round(s + (acc[i] - s) * w)).join(",")})`;
        g.fillRect(x, y, cell + 0.3, cell + 0.3);
      }
    // query row + hovered column
    g.strokeStyle = rgb(theme["--link-1"]);
    g.lineWidth = aL.on ? 2.5 : 1.5;
    g.strokeRect(lab, lab + query * cell, T * cell, cell);
    if (hovered !== null && hovered < T) {
      g.strokeStyle = rgb(theme["--link-2"], 0.8);
      g.strokeRect(lab + hovered * cell, lab, cell, T * cell);
    }
    g.fillStyle = rgb(theme["--ink"]);
    const fs = Math.min(10, cell * 0.95);
    g.font = `${fs}px ui-monospace, monospace`;
    g.textAlign = "center";
    g.textBaseline = "middle";
    if (fs >= 5)
      chars.forEach((c, i) => {
        g.fillText(tokLabel(c), lab + (i + 0.5) * cell, lab / 2);
        g.fillText(tokLabel(c), lab / 2, lab + (i + 0.5) * cell);
      });
  }, [src, layer, head, query, chars, causal, side, cell, T, theme, aL.on, hovered]);

  return (
    <div ref={box} className="w-full max-w-[340px] flex-none">
      <p className="mb-1 font-mono text-xs text-muted">
        rows = <span style={{ color: SLOT.q }}>query</span>, columns = <span style={{ color: SLOT.k }}>key</span>
      </p>
      <canvas
        ref={ref}
        role="slider"
        tabIndex={0}
        aria-label="Attention heatmap; up and down arrows choose the query row"
        aria-valuemin={0}
        aria-valuemax={T - 1}
        aria-valuenow={query}
        aria-valuetext={`query ${query}: ${tokName(chars[query] ?? "")}`}
        style={{ width: side, height: side, touchAction: "manipulation" }}
        className="cursor-pointer rounded-md"
        onPointerDown={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          const q = Math.floor((e.clientY - r.top - lab) / cell);
          if (q >= 0 && q < T) onPick(q);
        }}
        onKeyDown={(e) => {
          const d = { ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1, Home: -T, End: T }[e.key];
          if (d === undefined) return;
          e.preventDefault();
          onPick(query + d);
        }}
        {...aL.props}
      />
    </div>
  );
}

function SlotCells({ v, color, cell = 9, label }: { v: ArrayLike<number>; color: string; cell?: number; label: string }) {
  let m = 0;
  for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i]));
  return (
    <svg width={v.length * (cell + 1)} height={cell} aria-label={label} role="img" className="block flex-none">
      {Array.from(v, (x, i) => (
        <rect key={i} x={i * (cell + 1)} width={cell} height={cell} rx={1.5} fill={`color-mix(in srgb, ${color} ${Math.round(10 + 85 * (Math.abs(x) / (m || 1)))}%, var(--surface))`} stroke={x < 0 ? "var(--muted)" : "none"} strokeWidth={0.6} strokeDasharray={x < 0 ? "1.5 1" : undefined} />
      ))}
    </svg>
  );
}

function QKPanel({ src, layer, head, query, chars }: { src: Source; layer: number; head: number; query: number; chars: string[] }) {
  const qL = useLink("q"), kL = useLink("k"), vL = useLink("v"), aL = useLink("attn");
  const tr = src.trace;
  const row = Array.from({ length: src.T }, (_, k) => src.w(layer, head, query, k));
  const top = rank(row).slice(0, 5).filter((k) => row[k] > 0.005);
  if (!tr)
    return (
      <div className="min-w-0 flex-1 basis-64 text-sm">
        <p className="mb-2 text-muted">Top keys for this query (precomputed):</p>
        {top.map((k) => (
          <Bar key={k} label={`${k}: ${tokLabel(chars[k])}`} w={row[k]} />
        ))}
      </div>
    );
  const H = tr.layers[layer].heads[head];
  const dh = H.q[0].length;
  return (
    <div className="min-w-0 flex-1 basis-64 text-sm">
      <div className="mb-2 flex flex-wrap items-center gap-2" {...qL.props}>
        <span className="font-mono" style={{ color: SLOT.q, fontWeight: qL.on ? 700 : 400 }}>
          q<sub>{query}</sub> “{tokLabel(chars[query])}”
        </span>
        <SlotCells v={H.q[query]} color={SLOT.q} label={`query vector, ${dh} numbers`} />
      </div>
      <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Scores, softmax weights and values for the top keys">
        <table className="w-full min-w-[21rem] border-separate border-spacing-y-1 font-mono text-xs">
          <thead className="text-muted">
            <tr>
              <th className="text-left font-normal">key</th>
              <th className="text-left font-normal" style={{ color: SLOT.k }}>k</th>
              <th className="text-right font-normal">q·k/√{dh}</th>
              <th className="pl-2 text-left font-normal" style={{ color: SLOT.attn }}>softmax</th>
              <th className="text-left font-normal" style={{ color: SLOT.v }}>v</th>
            </tr>
          </thead>
          <tbody>
            {top.map((k) => (
              <tr key={k}>
                <td className="pr-1 whitespace-nowrap">{k}:{tokLabel(chars[k])}</td>
                <td {...kL.props}><SlotCells v={H.k[k]} color={SLOT.k} cell={5} label={`key vector ${k}`} /></td>
                <td className="px-1 text-right tabular-nums">{fmt(H.scores[query][k], 2)}</td>
                <td className="pl-2" {...aL.props}><Bar w={row[k]} compact /></td>
                <td {...vL.props}><SlotCells v={H.v[k]} color={SLOT.v} cell={5} label={`value vector ${k}`} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-2" {...aL.props}>
        <span className="font-mono" style={{ color: SLOT.attn }}>out = Σ w·v</span>
        <SlotCells v={H.out[query]} color={SLOT.attn} label="attention output vector" />
      </div>
    </div>
  );
}

function Bar({ w, label, compact }: { w: number; label?: string; compact?: boolean }) {
  return (
    <div className="flex items-center gap-2">
      {label && <span className="w-14 shrink-0 font-mono text-xs">{label}</span>}
      <div className={`relative h-3 rounded bg-surface-2 ${compact ? "w-20" : "flex-1"}`}>
        <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${Math.round(w * 100)}%`, background: SLOT.attn }} />
      </div>
      <span className="w-9 shrink-0 text-right font-mono text-xs tabular-nums">{Math.round(w * 100)}%</span>
    </div>
  );
}

export const demo: AttentionMatrixProps = { query: 31 };
