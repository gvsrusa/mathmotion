"use client";
// @visual view
// @height 900
// Vision transformer, opened up: a picture is chopped into patches, each patch becomes a token
// (linear projection + position), a [CLS] token joins, one real attention block reads them and a
// tiny ViT (lib/ml/interp.ts TinyTx) learns live to name the shape. Written from scratch; the
// patch → token layout follows Dosovitskiy et al. 2021, Fig. 1.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, fmt } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import {
  COLOURS, COLOUR_RGB, PIX_MEAN, SHAPES, SIZE, createTrainer, evalAccuracy, patchify, randomScene, renderScene, tokenCost,
  trainStep, txForward, unpatchify, vitConfig, vitExample, type Scene, type Shape, type Trainer,
} from "@/lib/ml/interp";
import { PatchThumb, PixelCanvas, ProbBars, Stat, VecStrip, useBudgetLoop, useInView } from "./kit";
import { useWidth } from "../gptKit";

export type PatchTokenizerProps = {
  /** Patch side in pixels (3, 4, 6, 8, 12 or 24; the picture is 24×24). Default 8 → 9 tokens. */
  patch?: number;
  /** Shape in the first picture (sun, fish, tree, house, boat, heart). Default "fish". */
  shape?: Shape;
  /** Start with learned position embeddings on (default true). */
  positions?: boolean;
  /** Show the training controls and prediction (default true). false = the tokenizer only. */
  train?: boolean;
  /** Start training on first view (default false). */
  autoplay?: boolean;
  title?: string;
  /**
   * on: "patch" (patch side), "tokens" (tokens incl. [CLS]), "pairs" (attention pairs = tokens²),
   * "accuracy" (held-out shape accuracy, 0–1), "steps" (training steps), "shuffle" (1 = patches
   * shuffled), "positions" (1 on / 0 off).
   */
  task?: TaskSpec & { on?: "patch" | "tokens" | "pairs" | "accuracy" | "steps" | "shuffle" | "positions" };
};

const PATCHES = [3, 4, 6, 8, 12, 24];
const MAX_STEPS = 2500;
const SHAPE_WORD: Record<Shape, string> = { sun: "sun", fish: "fish", tree: "tree", house: "house", boat: "boat", heart: "heart" };

/** Seeded permutation (Fisher–Yates). */
function perm(n: number, seed: number) {
  const r = makeRng(seed), a = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/**
 * PatchTokenizer — how a vision transformer reads a picture. A 24×24 pixel picture (paint on
 * it!) is cut into P×P patches; the patches line up as tokens in reading order, each tagged with
 * its position (pink). Click a token: its P·P·3 pixel numbers (blue) are multiplied by the patch
 * matrix E into 24 numbers (green), and the position vector (pink) is added. A [CLS] token
 * (accent) joins. Press Train: a real one-block, two-head ViT learns on random pictures to name
 * the shape; the glow shows where [CLS] looks, the bars show its answer and held-out accuracy
 * climbs. Break it: patch 1-token (24) or 3 px (65 tokens, 4,225 attention pairs); turn position
 * tags off and shuffle the patches — the answer cannot change, because without positions a
 * transformer sees a bag of pieces.
 * Links: "patch" (1 blue: pixels of a patch), "embed" (2 green: E·x), "pos" (4 pink: position),
 * "cls" (5 accent: [CLS] token, attention glow and answer), "tokens" (3 yellow: token count N).
 */
export function PatchTokenizer({ patch = 8, shape = "fish", positions = true, train = true, autoplay = false, title = "A picture becomes a sentence of patches", task }: PatchTokenizerProps) {
  const reduced = useReducedMotion();
  const [vref, inView] = useInView<HTMLDivElement>();
  const announce = useAnnounce();
  const [wrap, width] = useWidth<HTMLDivElement>();
  const [p, setP] = useState(PATCHES.includes(patch) ? patch : 8);
  const [usePos, setUsePos] = useState(positions);
  const [shuffle, setShuffle] = useState(false);
  const [scene, setScene] = useState<Scene>({ shape, colour: "orange", big: true, x: 0.34, y: 0.5, bg: 0, seed: 4 });
  const [img, setImg] = useState(() => renderScene({ shape, colour: "orange", big: true, x: 0.34, y: 0.5, bg: 0, seed: 4 }));
  const [brush, setBrush] = useState<number | null>(null);
  const [selTok, setSelTok] = useState(0);
  const [playing, setPlaying] = useState(autoplay && train);
  const [view, setView] = useState<{ tr: Trainer | null; steps: number }>({ tr: null, steps: 0 });
  const [acc, setAcc] = useState(0);
  const lPatch = useLink("patch"), lEmbed = useLink("embed"), lPos = useLink("pos"), lCls = useLink("cls"), lTok = useLink("tokens");

  const trRef = useRef<Trainer | null>(null);
  const rngRef = useRef(makeRng(2));
  const frame = useRef(0);
  const testSet = useMemo(() => {
    const r = makeRng(31);
    return Array.from({ length: 120 }, () => vitExample(r, p));
  }, [p]);
  const resetModel = useCallback(() => {
    trRef.current = createTrainer(vitConfig(p, usePos), 1);
    rngRef.current = makeRng(2);
    setAcc(evalAccuracy(trRef.current.model, testSet));
    setView({ tr: trRef.current, steps: 0 });
  }, [p, usePos, testSet]);
  useEffect(() => resetModel(), [resetModel]);

  const n = SIZE / p, N = n * n;
  const order = useMemo(() => (shuffle ? perm(N, 7) : Array.from({ length: N }, (_, i) => i)), [shuffle, N]);
  const rawPatches = useMemo(() => patchify(img, SIZE, p), [img, p]);
  const patches = useMemo(() => order.map((i) => rawPatches[i]), [order, rawPatches]);
  const shownImg = useMemo(() => (shuffle ? unpatchify(patches, SIZE, p) : img), [shuffle, patches, img, p]);
  const cost = tokenCost(SIZE, p);

  // re-animate the chips flying into line when the cut changes
  const flyKey = `${p}-${shuffle}`;

  const step = useCallback(() => {
    const tr = trRef.current;
    if (!tr || tr.steps >= MAX_STEPS) return false;
    trainStep(tr, Array.from({ length: 8 }, () => vitExample(rngRef.current, p)));
  }, [p]);
  const paint = useCallback(() => {
    frame.current++;
    const tr = trRef.current;
    if (tr && frame.current % 10 === 0) setAcc(evalAccuracy(tr.model, testSet));
    if (tr && tr.steps >= MAX_STEPS) {
      setPlaying(false);
      setAcc(evalAccuracy(tr.model, testSet));
      announce(`Training finished: ${Math.round(evalAccuracy(tr.model, testSet) * 100)}% of new pictures named correctly.`);
    }
    setView({ tr, steps: tr?.steps ?? 0 });
  }, [testSet, announce]);
  useBudgetLoop(inView && (playing && train), step, paint, 7);

  const trainBurst = () => {
    for (let i = 0; i < 300; i++) if (step() === false) break;
    paint();
    if (trRef.current) setAcc(evalAccuracy(trRef.current.model, testSet));
  };

  const tr = view.tr;
  const cache = useMemo(() => (view.tr ? txForward(view.tr.model, { patches, text: [0] }) : null), [view, patches]);
  const probs = useMemo(() => {
    if (!cache) return null;
    const mx = Math.max(...cache.out), e = Array.from(cache.out, (v) => Math.exp(v - mx)), z = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / z);
  }, [cache]);
  // [CLS] attention over patches, averaged over heads, mapped back to picture positions
  const glow = useMemo(() => {
    if (!cache) return null;
    const g = new Float32Array(N);
    for (const a of cache.attn) for (let t = 0; t < N; t++) g[shuffle ? t : order[t]] += a[t] / cache.attn.length;
    return g;
  }, [cache, N, order, shuffle]);
  const best = probs ? probs.indexOf(Math.max(...probs)) : -1;
  const steps = view.steps;

  // the selected token's journey: pixels → E·x → + position
  const sel = Math.min(selTok, N);
  const tokVec = useMemo(() => {
    if (!view.tr) return null;
    const { We, be, pos, tok } = view.tr.model.p;
    const d = view.tr.model.cfg.d;
    const emb = new Float32Array(d);
    if (sel < N) {
      const x = patches[sel];
      for (let i = 0; i < x.length; i++) for (let j = 0; j < d; j++) emb[j] += (x[i] - PIX_MEAN) * We[i * d + j];
      for (let j = 0; j < d; j++) emb[j] += be[j];
    } else emb.set(tok.subarray(0, d));
    const pe = usePos ? pos.subarray(sel * d, (sel + 1) * d) : new Float32Array(d);
    return { emb, pe, sum: emb.map((v, j) => v + pe[j]) };
  }, [view, sel, N, patches, usePos]);

  const value = (() => {
    switch (task?.on) {
      case "patch": return p;
      case "pairs": return cost.pairs;
      case "accuracy": return acc;
      case "steps": return steps;
      case "shuffle": return shuffle ? 1 : 0;
      case "positions": return usePos ? 1 : 0;
      default: return cost.tokens;
    }
  })();
  const done = useTask(task, value);

  const newPicture = () => {
    const s = randomScene(rngRef.current);
    setScene(s);
    setImg(renderScene(s));
  };
  const onPaint = (x: number, y: number) => {
    if (brush === null) return;
    setImg((old) => {
      const out = old.slice();
      const c = brush < 0 ? [0.07, 0.09, 0.15] : COLOUR_RGB[COLOURS[brush]];
      for (let dy = 0; dy < 2; dy++)
        for (let dx = 0; dx < 2; dx++) {
          const X = Math.min(SIZE - 1, x + dx), Y = Math.min(SIZE - 1, y + dy), o = (Y * SIZE + X) * 3;
          out[o] = c[0]; out[o + 1] = c[1]; out[o + 2] = c[2];
        }
      return out;
    });
  };
  const clear = () => setImg(renderScene({ ...scene, shape: scene.shape, big: false, x: -5, y: -5 }));

  const picW = Math.min(240, Math.max(150, Math.round((width || 600) * (width < 560 ? 0.62 : 0.32))));
  const chipPx = N > 36 ? 14 : N > 16 ? 20 : 30;
  const desc = `${N} patches of ${p} by ${p} pixels plus one CLS token: ${cost.tokens} tokens, ${cost.pairs} attention pairs. ${tr ? `After ${steps} training steps the model names ${Math.round(acc * 100)}% of new pictures correctly; for this picture it says ${best >= 0 ? SHAPES[best] : "nothing yet"}.` : ""} Position tags ${usePos ? "on" : "off"}${shuffle ? ", patches shuffled" : ""}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Choice label="patch size" value={String(p)} options={PATCHES.map((q) => ({ id: String(q), label: `${q}px` }))} onChange={(v) => { setP(+v); announce(`Patch ${v} pixels: ${(SIZE / +v) ** 2} patches.`); }} />
          <Button onClick={() => { setShuffle((s) => !s); announce(shuffle ? "Patches back in order." : "Patches shuffled."); }} pressed={shuffle}>shuffle patches</Button>
          {train && (
            <>
              <Button onClick={() => setUsePos((u) => !u)} pressed={usePos}>position tags {usePos ? "on" : "off"}</Button>
              {reduced ? <Button onClick={trainBurst}>Train 300 steps</Button> : <PlayButton playing={playing} onToggle={() => setPlaying((v) => !v)} />}
              <Button onClick={() => { setPlaying(false); resetModel(); }}>Reset model</Button>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={vref}>
      <div ref={wrap} className="flex flex-wrap items-start gap-4">
        <div className="flex flex-col items-center gap-2" style={{ width: picW }}>
          <PixelCanvas
            img={shownImg}
            width={picW}
            grid={p}
            glow={train && steps > 0 ? glow : null}
            sel={sel < N ? (shuffle ? sel : order[sel]) : null}
            onPaint={brush !== null ? onPaint : undefined}
            onPick={brush === null ? (k) => setSelTok(shuffle ? k : order.indexOf(k)) : undefined}
            label={`Picture, ${SIZE} by ${SIZE} pixels, cut into ${N} patches${shuffle ? " (shuffled)" : ""}`}
          />
          <div className="flex flex-wrap items-center justify-center gap-1" role="group" aria-label="paint brush">
            {COLOURS.map((c, i) => (
              <button key={c} type="button" aria-pressed={brush === i} aria-label={`paint ${c}`} onClick={() => setBrush(brush === i ? null : i)} className="h-7 w-7 rounded-full border-2 border-line aria-pressed:border-ink" style={{ background: `rgb(${COLOUR_RGB[c].map((v) => Math.round(v * 255)).join(",")})` }} />
            ))}
            <button type="button" aria-pressed={brush === -1} onClick={() => setBrush(brush === -1 ? null : -1)} className="min-h-7 rounded-full border-2 border-line px-2 text-xs aria-pressed:border-ink">eraser</button>
          </div>
          <div className="flex flex-wrap justify-center gap-1">
            <Button onClick={newPicture}>New picture</Button>
            <Button onClick={clear}>Blank</Button>
          </div>
          <p className="text-center text-xs text-muted">{brush !== null ? "Drag on the picture to paint." : "Pick a colour to paint, or tap a patch."}</p>
        </div>

        <div className="min-w-0 flex-1 basis-64">
          <p className="mb-1 text-xs text-muted">
            <span {...lTok.props} style={{ color: "var(--link-3)", fontWeight: lTok.on ? 700 : 400 }}>{cost.tokens} tokens</span> in reading order ·{" "}
            {fmt(cost.pairs, 0)} attention pairs
          </p>
          <div key={flyKey} className="flex flex-wrap gap-1" role="group" aria-label="tokens">
            <button type="button" onClick={() => setSelTok(N)} aria-pressed={sel === N} {...lCls.props}
              className="flex flex-col items-center rounded-md border px-1 py-0.5 font-mono text-[10px] aria-pressed:outline aria-pressed:outline-2 aria-pressed:outline-[var(--link-1)]"
              style={{ borderColor: "var(--accent)", color: "var(--accent)", minHeight: chipPx + 14, minWidth: chipPx + 6, justifyContent: "center", fontWeight: lCls.on ? 700 : 400 }}>
              CLS
            </button>
            {patches.map((v, t) => (
              <button key={`${t}-${order[t]}`} type="button" onClick={() => setSelTok(t)} aria-pressed={sel === t} aria-label={`token ${t + 1}: patch from row ${Math.floor(order[t] / n) + 1}, column ${(order[t] % n) + 1}`}
                className="vit-chip flex flex-col items-center rounded-md border border-line p-0.5 aria-pressed:outline aria-pressed:outline-2 aria-pressed:outline-[var(--link-1)]"
                style={{ animationDelay: reduced ? undefined : `${Math.min(t, 60) * 25}ms` }}>
                <PatchThumb v={v} p={p} px={chipPx} />
                {N <= 36 && <span className="font-mono text-[9px] leading-none" style={{ color: usePos ? "var(--link-4)" : "var(--muted)" }}>{usePos ? t + 1 : "?"}</span>}
              </button>
            ))}
          </div>
          <style>{`@keyframes vitfly{from{opacity:0;transform:translateY(-10px) scale(.6)}to{opacity:1;transform:none}}.vit-chip{animation:vitfly .35s ease-out both}@media (prefers-reduced-motion: reduce){.vit-chip{animation:none}}`}</style>

          {tokVec && (
            <div className="mt-3 rounded-lg border border-line p-2 text-xs">
              <p className="mb-1 text-muted">
                Token {sel === N ? "CLS" : sel + 1}: {sel === N ? "a learned starter token (it collects the answer)" : `${p}×${p}×3 = ${p * p * 3} numbers`}
              </p>
              <div className="flex flex-wrap items-center gap-2">
                {sel < N && (
                  <span {...lPatch.props} className="inline-flex items-center gap-1" style={{ outline: lPatch.on ? "2px solid var(--link-1)" : undefined }}>
                    <PatchThumb v={patches[sel]} p={p} px={28} />
                    <VecStrip v={Array.from(patches[sel].subarray(0, Math.min(48, p * p * 3)), (x) => x - PIX_MEAN)} cell={4} max={0.7} label="pixel numbers" tint="var(--link-1)" />
                    {p * p * 3 > 48 && <span className="text-muted">…</span>}
                  </span>
                )}
                <span aria-hidden className="text-muted">{sel < N ? "× E →" : ""}</span>
                <span {...lEmbed.props} style={{ outline: lEmbed.on ? "2px solid var(--link-2)" : undefined }}><VecStrip v={tokVec.emb} cell={7} label="patch embedding, 24 numbers" /></span>
                <span aria-hidden style={{ color: "var(--link-4)" }}>+</span>
                <span {...lPos.props} style={{ outline: lPos.on ? "2px solid var(--link-4)" : undefined }}><VecStrip v={tokVec.pe} cell={7} label="position embedding" tint="var(--link-4)" /></span>
                <span aria-hidden className="text-muted">=</span>
                <VecStrip v={tokVec.sum} cell={7} label="token vector" />
              </div>
            </div>
          )}

          {train && (
            <div className="mt-3 flex flex-wrap items-start gap-3">
              <div className="flex min-w-0 flex-1 basis-52 flex-col gap-1 rounded-lg border p-2" style={{ borderColor: lCls.on ? "var(--accent)" : "var(--line)" }}>
                <p className="text-xs text-muted">
                  tokens → <b className="text-ink">1 attention block, 2 heads</b> → [CLS] says:
                </p>
                {probs && <ProbBars items={SHAPES.map((s, i) => ({ label: SHAPE_WORD[s], p: probs[i] }))} highlight={best} />}
              </div>
              <div className="flex flex-wrap gap-2">
                <Stat label="training steps" value={String(steps)} />
                <Stat label="new pictures right" value={`${Math.round(acc * 100)}%`} color="var(--accent)" />
                <Stat label="chance" value={`${Math.round(100 / SHAPES.length)}%`} />
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
    </Frame>
  );
}

export const demo: PatchTokenizerProps = { patch: 8 };
