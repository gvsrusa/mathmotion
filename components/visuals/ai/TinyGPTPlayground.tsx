"use client";
// @visual view
// @height 900
// TinyGPT Playground: type a prompt and watch the real 2-layer transformer (lib/ml/gpt.ts, weights
// in public/ml/) think. A pulse carries each new token through embeddings → attention → MLP →
// attention → MLP → logits along the residual stream (orange band); the KV cache fills one column
// per token. The residual-stream-as-a-river picture is inspired by Brendan Bycroft's llm-viz (MIT,
// https://github.com/bbycroft/llm-viz) and Poloclub's Transformer Explainer (MIT); 2D canvas,
// written from scratch.
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { encodeChars, forward, mulberry32, prefill, rank, sampleIndex, samplingDistribution, step, type GPT, type KVCache, type Trace } from "@/lib/ml/gpt";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { useThemeRGB, type RGB, type ThemeRGB } from "../chaos/fractalCanvas";
import { ModelStatus, SLOT, VecCells, headTag, maxAbs, tokLabel, tokName, tokTint, useTinyGPT, useTokenHover, useWidth } from "./gptKit";

type Focus = "embed" | "attention" | "mlp" | "logits" | "kvcache";
export type TinyGPTPlaygroundProps = {
  /** Which detail panel opens first; "full" = whole pipeline with the logits panel (default). */
  mode?: Focus | "full";
  /** Starting prompt (default "once there was a "). */
  prompt?: string;
  temperature?: number;
  seed?: number;
  /** Tokens per second while playing (default 2.5; the pulse speeds up with it). */
  speed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "generated" (tokens produced), "cache" (KV-cache length),
   * "stage" (focused panel index: 0 embed, 1 attention, 2 mlp, 3 logits, 4 kvcache), "position" (inspected token).
   */
  task?: TaskSpec & { on?: "generated" | "cache" | "stage" | "position" };
};

const FOCI: Focus[] = ["embed", "attention", "mlp", "logits", "kvcache"];
const FOCUS_NAME: Record<Focus, string> = { embed: "Embed", attention: "Attention", mlp: "MLP", logits: "Logits", kvcache: "KV cache" };
const STAGES = ["embed", "L1 attention", "L1 MLP", "L2 attention", "L2 MLP", "logits"] as const;
const stageFocus = (s: number): Focus => (s === 0 ? "embed" : s === 5 ? "logits" : s % 2 ? "attention" : "mlp");
const WINDOW = 48; // tokens kept when the context (64) fills up

type Rect = { x: number; y: number; w: number; h: number };
type Layout = { W: number; H: number; vertical: boolean; blocks: Rect[]; band: [number, number][]; snaps: Rect[]; kv: Rect };

function layoutFor(width: number): Layout {
  if (width >= 600) {
    const W = 760, bw = 108, gap = (W - 20 - 6 * bw) / 5;
    const blocks = STAGES.map((_, i) => ({ x: 10 + i * (bw + gap), y: 26, w: bw, h: 128 }));
    const by = 196;
    const band = blocks.map((b) => [b.x + b.w / 2, by] as [number, number]);
    const snaps = blocks.slice(0, 5).map((b) => ({ x: b.x + b.w / 2 + 6 + (gap + bw) / 2 - 24 - 6, y: by + 18, w: 48, h: 48 }));
    return { W, H: 380, vertical: false, blocks, band, snaps, kv: { x: 10, y: 288, w: W - 20, h: 84 } };
  }
  const W = 360, bh = 104, gap = 26;
  const blocks = STAGES.map((_, i) => ({ x: 62, y: 10 + i * (bh + gap), w: 200, h: bh }));
  const bx = 30;
  const band = blocks.map((b) => [bx, b.y + b.h / 2] as [number, number]);
  const snaps = blocks.slice(0, 5).map((b) => ({ x: 290, y: b.y + b.h / 2 + (bh + gap) / 2 - 24, w: 48, h: 48 }));
  const kvY = 10 + 6 * (bh + gap);
  return { W, H: kvY + 100, vertical: true, blocks, band, snaps, kv: { x: 10, y: kvY, w: W - 20, h: 92 } };
}

type View = {
  T: number;
  chars: string[];
  tokens: number[];
  sel: number;
  trace: Trace;
  /** Residual stream of the inspected token after embed, L1 attn, L1 MLP, L2 attn, L2 MLP. */
  stream: Float32Array[];
  kv: number[][]; // 4 rows (L1 K, L1 V, L2 K, L2 V) × cached positions, normalised 0…1
  cacheLen: number;
};

const css = (c: RGB, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const mixc = (a: RGB, b: RGB, t: number) => `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * Math.max(0, Math.min(1, t)))).join(",")})`;

function draw(g: CanvasRenderingContext2D, L: Layout, v: View | null, th: ThemeRGB, phase: number, focus: Focus, vocab: string[]) {
  const ink = th["--ink"], mut = th["--muted"], acc = th["--accent"], sur = th["--surface"];
  g.clearRect(0, 0, L.W, L.H);
  g.font = "11px ui-monospace, monospace";
  g.textBaseline = "middle";
  // residual band
  g.lineCap = "round";
  g.strokeStyle = css(acc, 0.28);
  g.lineWidth = 14;
  g.beginPath();
  L.band.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
  g.stroke();
  g.fillStyle = css(acc);
  g.textAlign = "left";
  if (L.vertical) {
    g.save();
    g.translate(L.band[0][0] - 12, L.band[2][1]);
    g.rotate(-Math.PI / 2);
    g.fillText("residual stream", 0, 0);
    g.restore();
  } else g.fillText("residual stream →", L.band[0][0] + 8, L.band[0][1] - 14);

  STAGES.forEach((name, i) => {
    const b = L.blocks[i];
    const lit = phase >= i && phase < i + 1;
    const focused = stageFocus(i) === focus;
    // connectors between the block and the band
    const [bx, by] = L.band[i];
    g.strokeStyle = css(lit ? acc : mut, lit ? 1 : 0.6);
    g.lineWidth = 1.5;
    g.beginPath();
    if (L.vertical) {
      g.moveTo(bx, by);
      g.lineTo(b.x, by);
    } else {
      g.moveTo(bx - (i && i < 5 ? 22 : 0), by);
      g.lineTo(bx - (i && i < 5 ? 22 : 0), b.y + b.h);
      if (i && i < 5) {
        g.moveTo(bx + 22, b.y + b.h);
        g.lineTo(bx + 22, by);
      }
    }
    g.stroke();
    if (i && i < 5) {
      // ⊕ where the block writes back into the stream
      const [px, py] = L.vertical ? [bx, by + 16] : [bx + 22, by];
      g.fillStyle = css(sur);
      g.strokeStyle = css(acc);
      g.beginPath();
      g.arc(px, py, 7, 0, 2 * Math.PI);
      g.fill();
      g.stroke();
      g.beginPath();
      g.moveTo(px - 4, py);
      g.lineTo(px + 4, py);
      g.moveTo(px, py - 4);
      g.lineTo(px, py + 4);
      g.stroke();
    }
    // block
    g.fillStyle = css(sur);
    g.strokeStyle = css(lit ? acc : focused ? ink : mut, lit || focused ? 1 : 0.5);
    g.lineWidth = lit ? 2.5 : focused ? 1.8 : 1;
    g.beginPath();
    g.roundRect(b.x, b.y, b.w, b.h, 8);
    g.fill();
    g.stroke();
    if (lit) {
      g.shadowColor = css(acc, 0.8);
      g.shadowBlur = 16;
      g.stroke();
      g.shadowBlur = 0;
    }
    g.fillStyle = css(ink);
    g.textAlign = "left";
    g.fillText(name, b.x + 8, b.y + 12);
    if (!v) return;
    const inner = { x: b.x + 8, y: b.y + 22, w: b.w - 16, h: b.h - 28 };
    if (i === 0) drawEmbed(g, inner, v, th);
    else if (i === 5) drawLogits(g, inner, v, th, vocab);
    else if (i % 2) drawHeads(g, inner, v, (i - 1) / 2, th);
    else drawNeurons(g, inner, v.trace.layers[(i - 2) / 2].mlpAct[v.sel], th);
  });

  // residual snapshots of the inspected token
  if (v)
    L.snaps.forEach((r, i) => {
      const s = v.stream[i];
      const m = maxAbs(s), cell = r.w / 8;
      for (let k = 0; k < 64; k++) {
        const val = s[k] / m;
        g.fillStyle = mixc(sur, val >= 0 ? acc : th["--link-1"], Math.sqrt(Math.abs(val)));
        g.fillRect(r.x + (k % 8) * cell, r.y + Math.floor(k / 8) * cell, cell - 0.6, cell - 0.6);
      }
    });

  // pulse travelling along the band
  if (phase >= 0 && phase < 6) {
    // stages 0…5 sit on the band; the pulse moves from one to the next, resting on logits at the end
    const s = Math.min(4, Math.floor(phase)), f = Math.min(1, phase - s);
    const [x0, y0] = L.band[s], [x1, y1] = L.band[Math.min(5, s + 1)];
    const x = x0 + (x1 - x0) * f, y = y0 + (y1 - y0) * f;
    const grd = g.createRadialGradient(x, y, 0, x, y, 16);
    grd.addColorStop(0, css(acc, 1));
    grd.addColorStop(1, css(acc, 0));
    g.fillStyle = grd;
    g.beginPath();
    g.arc(x, y, 16, 0, 2 * Math.PI);
    g.fill();
  }

  // KV cache
  const r = L.kv;
  g.fillStyle = css(ink);
  g.textAlign = "left";
  g.fillText(`KV cache · ${v?.cacheLen ?? 0} / 64 positions`, r.x, r.y + 6);
  const labels = ["L1 K", "L1 V", "L2 K", "L2 V"];
  const lx = r.x + 34, cw = (r.w - 36) / 64, ch = (r.h - 18) / 4;
  labels.forEach((lab, row) => {
    g.fillStyle = css(row % 2 ? th["--link-3"] : th["--link-2"]);
    g.fillText(lab, r.x, r.y + 18 + row * ch + ch / 2);
    for (let p = 0; p < 64; p++) {
      const x = lx + p * cw, y = r.y + 14 + row * ch;
      const val = v?.kv[row][p];
      if (val === undefined) {
        g.strokeStyle = css(mut, 0.25);
        g.lineWidth = 0.6;
        g.strokeRect(x + 0.5, y + 0.5, cw - 1.5, ch - 2);
      } else {
        const newest = p === (v?.cacheLen ?? 0) - 1 && phase < 6 && phase >= 0;
        g.fillStyle = newest ? css(acc) : mixc(sur, row % 2 ? th["--link-3"] : th["--link-2"], 0.25 + 0.75 * val);
        g.fillRect(x, y, cw - 1, ch - 1.5);
      }
    }
  });
}

function drawEmbed(g: CanvasRenderingContext2D, r: Rect, v: View, th: ThemeRGB) {
  const ch = v.chars[v.sel];
  g.fillStyle = tintRGB(th, v.tokens[v.sel]);
  g.beginPath();
  g.roundRect(r.x, r.y, 26, 26, 4);
  g.fill();
  g.fillStyle = css(th["--ink"]);
  g.textAlign = "center";
  g.font = "14px ui-monospace, monospace";
  g.fillText(tokLabel(ch), r.x + 13, r.y + 13);
  g.font = "11px ui-monospace, monospace";
  g.textAlign = "left";
  g.fillStyle = css(th["--muted"]);
  g.font = "10px ui-monospace, monospace";
  g.fillText(`id ${v.tokens[v.sel]}`, r.x + 32, r.y + 7);
  g.fillText(`pos ${v.sel}`, r.x + 32, r.y + 20);
  const cell = Math.min(5, (r.w - 32) / 16);
  const strip = (a: Float32Array, y: number, label: string, col: RGB) => {
    g.fillStyle = css(col);
    g.fillText(label, r.x, y + cell * 2);
    const m = maxAbs(a);
    for (let k = 0; k < 64; k++) {
      const val = a[k] / m;
      g.fillStyle = mixc(th["--surface"], val >= 0 ? th["--accent"] : th["--link-1"], Math.sqrt(Math.abs(val)));
      g.fillRect(r.x + 28 + (k % 16) * cell, y + Math.floor(k / 16) * cell, cell - 0.5, cell - 0.5);
    }
  };
  const y0 = r.y + 32, step = Math.max(cell * 4 + 4, (r.h - 32) / 2);
  strip(v.trace.tokEmb[v.sel], y0, "tok", th["--ink"]);
  strip(v.trace.posEmb[v.sel], y0 + step, "+pos", th["--link-4"]);
}

function tintRGB(th: ThemeRGB, id: number) {
  const slots: RGB[] = [th["--link-1"], th["--link-2"], th["--link-3"], th["--link-4"], th["--accent"]];
  return mixc(th["--surface"], slots[((id % 5) + 5) % 5], 0.22);
}

function drawHeads(g: CanvasRenderingContext2D, r: Rect, v: View, layer: number, th: ThemeRGB) {
  const n = Math.min(v.T, 16), off = Math.max(0, v.sel - n + 1);
  const size = Math.min((r.w - 6) / 2, (r.h - 6) / 2), cell = size / n;
  const ox = r.x + (r.w - 2 * size - 6) / 2;
  v.trace.layers[layer].heads.forEach((h, hi) => {
    const x0 = ox + (hi % 2) * (size + 6), y0 = r.y + Math.floor(hi / 2) * (size + 6);
    g.fillStyle = css(th["--muted"], 0.08);
    g.fillRect(x0, y0, size, size);
    for (let q = 0; q < n; q++)
      for (let k = 0; k <= q; k++) {
        const w = h.weights[off + q][off + k];
        g.fillStyle = mixc(th["--surface"], th["--accent"], Math.sqrt(w));
        g.fillRect(x0 + k * cell, y0 + q * cell, cell + 0.2, cell + 0.2);
      }
    g.strokeStyle = css(th["--link-1"], 0.9);
    g.lineWidth = 1;
    g.strokeRect(x0, y0 + (v.sel - off) * cell, size, cell);
  });
}

function drawNeurons(g: CanvasRenderingContext2D, r: Rect, act: Float32Array, th: ThemeRGB) {
  const size = Math.min(r.w, r.h), cell = size / 16, ox = r.x + (r.w - size) / 2;
  const m = maxAbs(act);
  for (let i = 0; i < 256; i++) {
    const a = act[i] / m;
    g.fillStyle = mixc(th["--surface"], a >= 0 ? th["--accent"] : th["--link-1"], Math.sqrt(Math.abs(a)));
    g.fillRect(ox + (i % 16) * cell, r.y + Math.floor(i / 16) * cell, cell - 0.5, cell - 0.5);
  }
}

function drawLogits(g: CanvasRenderingContext2D, r: Rect, v: View, th: ThemeRGB, vocab: string[]) {
  const p = v.trace.probs[v.sel];
  const top = rank(p).slice(0, 5);
  const rowH = r.h / 5;
  top.forEach((id, i) => {
    const y = r.y + i * rowH;
    g.fillStyle = css(th["--ink"]);
    g.textAlign = "center";
    g.fillText(tokLabel(vocab[id]), r.x + 6, y + rowH / 2);
    g.fillStyle = css(th["--muted"], 0.15);
    g.fillRect(r.x + 16, y + 3, r.w - 48, rowH - 6);
    g.fillStyle = css(th["--accent"]);
    g.fillRect(r.x + 16, y + 3, (r.w - 48) * p[id], rowH - 6);
    g.fillStyle = css(th["--muted"]);
    g.textAlign = "right";
    g.fillText(`${Math.round(p[id] * 100)}%`, r.x + r.w, y + rowH / 2);
  });
}

/**
 * TinyGPTPlayground — the flagship transformer visual. The learner types a prompt; the real
 * TinyGPT (2 layers × 4 heads, d = 64, 106k weights) runs on it in the browser. "Next token" samples
 * one character and a pulse carries it along the residual stream through every block; Play keeps
 * generating, filling the KV cache (one column of K and V per layer per token; the context window
 * slides when the 64 slots fill). Click a block (or a stage button) to open its panel: Embed (token
 * + position vectors), Attention (all heads of a layer, labelled prev / copy), MLP (256 neurons),
 * Logits (top-10 next tokens), KV cache (what is stored and the work it saves). Click a character in
 * the text to inspect that position. Links: "resid" (5 accent: residual stream), "q"/"k"/"v"
 * (1/2/3), "attn" (accent heatmaps), "kv" (2 green: cache), "tok:<i>" shared hover.
 */
export function TinyGPTPlayground({ mode = "full", prompt: p0 = "once there was a ", temperature: t0 = 0.8, seed = 3, speed = 2.5, title = "Inside TinyGPT: watch a transformer think", task }: TinyGPTPlaygroundProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const gpt = useTinyGPT(true);
  const model = gpt.model;
  const vocab = useMemo(() => model?.config.vocab ?? [], [model]);
  const [prompt, setPrompt] = useState(p0);
  const [gen, setGen] = useState<number[]>([]);
  /** The context window the model sees (null = just the prompt); slides when 64 slots fill. */
  const [ctxIds, setCtxIds] = useState<number[] | null>(null);
  const [slid, setSlid] = useState(0);
  const [focus, setFocus] = useState<Focus>(mode === "full" ? "logits" : mode);
  const [temp, setTemp] = useState(t0);
  const [playing, setPlaying] = useState(false);
  const [phase, setPhase] = useState(-1);
  const [pinned, setPinned] = useState<number | null>(null);
  const [layer, setLayer] = useState(0);
  // The real KV cache used for decoding (step() appends one K/V row per layer and head). The
  // picture reads the same K/V numbers from the trace, which tests show are identical.
  const cacheRef = useRef<KVCache | null>(null);
  const { hovered, set: setHover } = useTokenHover();
  const resL = useLink("resid"), kvL = useLink("kv");

  const win = useMemo(() => ctxIds ?? (model ? encodeChars(vocab, prompt).slice(-model.config.ctx) : []), [ctxIds, model, vocab, prompt]);
  const view: View | null = useMemo(() => {
    if (!model || !win.length) return null;
    const trace = forward(model, win);
    const T = win.length;
    const sel = Math.min(pinned ?? T - 1, T - 1);
    const stream = [trace.embed[sel], ...trace.layers.flatMap((L) => [L.residMid[sel], L.residOut[sel]])];
    const kv: number[][] = [];
    for (const L of trace.layers)
      for (const part of ["k", "v"] as const) {
        const norms = Array.from({ length: T }, (_, p) => Math.hypot(...L.heads.flatMap((h) => Array.from(h[part][p]))));
        const m = Math.max(...norms, 1e-6);
        kv.push(norms.map((x) => x / m));
      }
    return { T, chars: win.map((t) => vocab[t]), tokens: win, sel, trace, stream, kv, cacheLen: T };
  }, [model, win, pinned, vocab]);

  const restart = (p: string) => {
    setPrompt(p);
    setGen([]);
    setCtxIds(null);
    setSlid(0);
    setPinned(null);
    setPhase(-1);
    setPlaying(false);
    cacheRef.current = null;
  };

  /** Sample n tokens with the KV cache (one step() per token; prefill again when the window slides). */
  const advance = (n: number) => {
    if (!model || !view) return;
    let cache = cacheRef.current;
    if (!cache || cache.length !== win.length) cache = prefill(model, win).cache;
    let logits = view.trace.logits[view.T - 1];
    let next = win;
    const out: number[] = [];
    let slides = 0, p = 0;
    for (let i = 0; i < n; i++) {
      const dist = samplingDistribution(logits, { temperature: temp }).probs;
      const t = sampleIndex(dist, mulberry32(seed * 977 + (gen.length + i) * 7907)());
      p = dist[t];
      out.push(t);
      if (cache.length >= model.config.ctx) {
        next = [...next.slice(-WINDOW + 1), t];
        const pf = prefill(model, next);
        cache = pf.cache;
        logits = pf.steps[pf.steps.length - 1].logits;
        slides++;
      } else {
        logits = step(model, t, cache).logits;
        next = [...next, t];
      }
    }
    cacheRef.current = cache;
    setCtxIds(next);
    setGen((g) => [...g, ...out]);
    if (slides) setSlid((s) => s + slides);
    setPinned(null);
    setPhase(reduced ? -1 : 0);
    if (gen.length + n >= 200) setPlaying(false);
    if (slides) announce(`Context full: kept the last ${WINDOW} tokens.`);
    else if (!playing) announce(n === 1 ? `Next token: ${tokName(vocab[out[0]])}, probability ${fmt(p * 100, 0)} percent.` : `Added ${n} tokens.`);
  };
  const nextToken = () => advance(1);

  useRaf(phase >= 0 || playing, (dt) => {
    if (phase >= 0) {
      const np = phase + dt * 6 * speed * 1.15;
      if (np >= 6) {
        setPhase(-1);
        if (playing) nextToken();
      } else setPhase(np);
    } else if (playing) nextToken();
  });
  // canvas
  const theme = useThemeRGB();
  const [box, width] = useWidth<HTMLDivElement>();
  const L = useMemo(() => layoutFor(width || 760), [width]);
  const cv = useRef<HTMLCanvasElement>(null);
  const scale = (width || L.W) / L.W;
  useEffect(() => {
    const c = cv.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(L.W * scale * dpr);
    c.height = Math.round(L.H * scale * dpr);
    const g = c.getContext("2d")!;
    g.setTransform(dpr * scale, 0, 0, dpr * scale, 0, 0);
    draw(g, L, view, theme, phase, focus, vocab);
  }, [L, scale, view, theme, phase, focus, vocab]);

  const generated = gen.length;
  const value = { generated, cache: view?.cacheLen ?? 0, stage: FOCI.indexOf(focus), position: view?.sel ?? -1 }[task?.on ?? "generated"];
  const done = useTask(task, model ? value : NaN);
  const promptLen = win.length - Math.min(win.length, generated);

  const desc = view
    ? `Prompt plus ${generated} generated characters. Inspecting ${tokName(view.chars[view.sel])} at position ${view.sel}. Most likely next: ${rank(view.trace.probs[view.sel]).slice(0, 3).map((i) => `${tokName(vocab[i])} ${Math.round(view.trace.probs[view.sel][i] * 100)}%`).join(", ")}. KV cache holds ${view.cacheLen} positions. Showing the ${FOCUS_NAME[focus]} panel.`
    : "Loading TinyGPT.";

  const controls = (
    <>
      <Button onClick={nextToken}>Next token</Button>
      {reduced ? <Button onClick={() => advance(10)}>+10 tokens</Button> : <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />}
      <Button onClick={() => restart(prompt)}>Reset</Button>
      <Slider label="temperature" value={temp} min={0} max={1.5} step={0.05} onChange={setTemp} format={(v) => (v === 0 ? "greedy" : fmt(v, 2))} color="var(--link-3)" />
      <ModelStatus state={gpt} />
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <label className="mb-2 flex flex-col gap-1 text-sm">
        <span className="text-muted">Your prompt (lower-case story words work best)</span>
        <input value={prompt} maxLength={60} spellCheck={false} onChange={(e) => restart(e.target.value.toLowerCase())} className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink" />
      </label>
      <div className="mb-2 flex flex-wrap rounded-lg border border-line bg-surface-2 p-2 font-mono text-sm" role="group" aria-label="Context: click a character to inspect it">
        {view?.chars.map((c, i) => (
          <button
            key={i}
            type="button"
            onClick={() => setPinned(i)}
            onPointerEnter={() => setHover(i)}
            onPointerLeave={() => setHover(null)}
            aria-label={`inspect position ${i}: ${tokName(c)}`}
            aria-pressed={i === view.sel}
            className={`min-h-6 rounded-sm px-px leading-6 whitespace-pre ${i >= promptLen ? "text-accent" : "text-ink"}`}
            style={{ background: i === view.sel ? tokTint(view.tokens[i], 55) : hovered === i ? tokTint(view.tokens[i], 35) : undefined, outline: i === view.sel ? "1px solid var(--link-1)" : undefined }}
          >
            {c === " " ? " " : c === "\n" ? "↵" : c}
          </button>
        ))}
        {!view && <span className="text-muted">{gpt.error ?? "loading TinyGPT (≈ 210 KB)…"}</span>}
      </div>
      <div ref={box} className="w-full" {...resL.props}>
        <canvas
          ref={cv}
          aria-hidden
          className="block w-full cursor-pointer"
          style={{ height: L.H * scale }}
          onPointerDown={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const x = (e.clientX - r.left) / scale, y = (e.clientY - r.top) / scale;
            const i = L.blocks.findIndex((b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
            if (i >= 0) {
              setFocus(stageFocus(i));
              if (i > 0 && i < 5) setLayer(Math.floor((i - 1) / 2));
            } else if (y >= L.kv.y) setFocus("kvcache");
          }}
        />
      </div>
      <div className="mt-2 flex flex-wrap gap-1.5" role="group" aria-label="Detail panel">
        {FOCI.map((f) => (
          <Button key={f} pressed={focus === f} onClick={() => setFocus(f)}>
            {FOCUS_NAME[f]}
          </Button>
        ))}
        {(focus === "attention" || focus === "mlp") &&
          [0, 1].map((l) => (
            <Button key={`l${l}`} pressed={layer === l} onClick={() => setLayer(l)}>
              layer {l + 1}
            </Button>
          ))}
      </div>
      {view && model && (
        <div className="mt-3 min-h-[12rem] rounded-xl border border-line p-3" {...(focus === "kvcache" ? kvL.props : {})}>
          {focus === "embed" && <EmbedPanel view={view} />}
          {focus === "attention" && <HeadsPanel view={view} layer={layer} labels={gpt.meta?.heads ?? []} />}
          {focus === "mlp" && <MlpPanel view={view} layer={layer} />}
          {focus === "logits" && <LogitsPanel view={view} vocab={vocab} />}
          {focus === "kvcache" && <KVPanel view={view} model={model} generated={generated} slid={slid} />}
        </div>
      )}
    </Frame>
  );
}

function EmbedPanel({ view }: { view: View }) {
  const s = view.sel, tr = view.trace;
  const sc = Math.max(maxAbs(tr.tokEmb[s]), maxAbs(tr.posEmb[s]), maxAbs(tr.embed[s]));
  const cell = 9;
  const block = (v: Float32Array, label: string, color: string, x: number) => (
    <g>
      <text x={x} y={10} fontSize={10} fill={color} className="font-mono">{label}</text>
      <VecCells v={v} x={x} y={16} cell={cell} cols={8} scale={sc} />
    </g>
  );
  const bw = 8 * (cell + 1);
  return (
    <div className="text-sm">
      <p className="mb-2">
        Character <b className="font-mono">“{tokLabel(view.chars[s])}”</b> (id {view.tokens[s]}) becomes a list of 64 numbers: its own row of the
        embedding table plus a row for its position {s}. Orange = positive, blue = negative.
      </p>
      <svg viewBox={`0 0 ${3 * bw + 60} ${16 + bw}`} className="w-full max-w-md" role="img" aria-label="token embedding plus position embedding equals the start of the residual stream">
        {block(tr.tokEmb[s], "token", "var(--ink)", 0)}
        <text x={bw + 10} y={16 + bw / 2} fontSize={16} fill="var(--muted)">+</text>
        {block(tr.posEmb[s], `position ${s}`, SLOT.pos, bw + 30)}
        <text x={2 * bw + 40} y={16 + bw / 2} fontSize={16} fill="var(--muted)">=</text>
        {block(tr.embed[s], "stream", "var(--accent)", 2 * bw + 60 - 0)}
      </svg>
    </div>
  );
}

function HeadsPanel({ view, layer, labels }: { view: View; layer: number; labels: { layer: number; head: number; label: string; prevToken: number; induction: number }[] }) {
  const theme = useThemeRGB();
  const aL = useLink("attn");
  return (
    <div className="text-sm" {...aL.props}>
      <p className="mb-2">
        Layer {layer + 1}: four heads look back at earlier characters at the same time. Row = the character asking, column = the one it listens to.
      </p>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {view.trace.layers[layer].heads.map((h, hi) => {
          const info = labels.find((x) => x.layer === layer && x.head === hi);
          return (
            <figure key={hi} className="flex flex-col items-center gap-1">
              <MiniHeat weights={h.weights} sel={view.sel} theme={theme} />
              <figcaption className="text-center font-mono text-xs text-muted">
                H{hi + 1} {headTag(info?.label) && <span className="text-accent">{headTag(info?.label)}</span>}
                {info && <span className="block">prev {fmt(info.prevToken, 2)} · copy {fmt(info.induction, 2)}</span>}
              </figcaption>
            </figure>
          );
        })}
      </div>
    </div>
  );
}

function MiniHeat({ weights, sel, theme }: { weights: Float32Array[]; sel: number; theme: ThemeRGB }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const T = weights.length, S = 132;
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = S * dpr;
    c.height = S * dpr;
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, S, S);
    const cell = S / T;
    g.fillStyle = css(theme["--muted"], 0.08);
    g.fillRect(0, 0, S, S);
    for (let q = 0; q < T; q++)
      for (let k = 0; k <= q; k++) {
        g.fillStyle = mixc(theme["--surface"], theme["--accent"], Math.sqrt(weights[q][k]));
        g.fillRect(k * cell, q * cell, cell + 0.2, cell + 0.2);
      }
    g.strokeStyle = css(theme["--link-1"]);
    g.strokeRect(0, sel * cell, S, cell);
  }, [weights, sel, theme, T]);
  return <canvas ref={ref} style={{ width: S, height: S }} className="max-w-full rounded" aria-hidden />;
}

function MlpPanel({ view, layer }: { view: View; layer: number }) {
  const act = view.trace.layers[layer].mlpAct[view.sel];
  const top = rank(act).slice(0, 5);
  const cell = 11;
  return (
    <div className="flex flex-wrap items-start gap-4 text-sm">
      <svg viewBox={`0 0 ${16 * (cell + 1)} ${16 * (cell + 1)}`} className="w-48 flex-none" role="img" aria-label={`256 MLP neurons of layer ${layer + 1}; strongest ${top.join(", ")}`}>
        <VecCells v={act} x={0} y={0} cell={cell} cols={16} />
      </svg>
      <div className="min-w-0 flex-1 basis-48">
        <p className="mb-2">
          Layer {layer + 1} MLP: 256 little detectors (GELU neurons) look at <b className="font-mono">“{tokLabel(view.chars[view.sel])}”</b> and
          its context. Bright orange = firing.
        </p>
        <ul className="font-mono text-xs">
          {top.map((n) => (
            <li key={n}>
              neuron {n}: {fmt(act[n], 2)}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function LogitsPanel({ view, vocab }: { view: View; vocab: string[] }) {
  const p = view.trace.probs[view.sel];
  const top = rank(p).slice(0, 10);
  const pL = useLink("probs");
  return (
    <div className="text-sm" {...pL.props}>
      <p className="mb-2">
        After <b className="font-mono">“{view.chars.slice(Math.max(0, view.sel - 11), view.sel + 1).join("")}”</b> the model guesses the next character:
      </p>
      <ol className="flex flex-col gap-1">
        {top.map((id) => (
          <li key={id} className="flex items-center gap-2">
            <span className="w-7 rounded bg-surface-2 text-center font-mono" aria-label={tokName(vocab[id])}>{tokLabel(vocab[id])}</span>
            <div className="relative h-4 min-w-0 flex-1 rounded bg-surface-2">
              <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${p[id] * 100}%`, background: "var(--accent)" }} />
            </div>
            <span className="w-12 text-right font-mono text-xs tabular-nums">{fmt(p[id] * 100, 1)}%</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

function KVPanel({ view, model, generated, slid }: { view: View; model: GPT; generated: number; slid: number }) {
  const c = model.config, n = view.cacheLen;
  const floats = 2 * c.nLayer * n * c.dModel;
  // attention dot products for the newest token: with cache n; recomputing everything n(n+1)/2
  return (
    <div className="text-sm">
      <p className="mb-2">
        Every token leaves behind its <span style={{ color: SLOT.k }}>keys</span> and <span style={{ color: SLOT.v }}>values</span> (one column per
        token above). A new token only computes its own query and reads the stored columns, instead of redoing the whole prompt.
      </p>
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 font-mono text-xs">
        <dt className="text-muted">cached positions</dt>
        <dd>{n} / {c.ctx}{slid > 0 ? ` (window slid ${slid}×)` : ""}</dd>
        <dt className="text-muted">numbers stored</dt>
        <dd>2 × {c.nLayer} layers × {n} × {c.dModel} = {floats.toLocaleString("en")}</dd>
        <dt className="text-muted">rows computed for the next token</dt>
        <dd>with cache: 1 · without: {n + 1}</dd>
        <dt className="text-muted">generated so far</dt>
        <dd>{generated}</dd>
      </dl>
    </div>
  );
}

export const demo: TinyGPTPlaygroundProps = {};
