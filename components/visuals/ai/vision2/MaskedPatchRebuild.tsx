"use client";
// @visual view
// @height 900
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Pills, Spark } from "../aiKit";
import {
  GRID, IMG, MAE_LAYOUT, N_PATCH, PATCH, augmentView, collapseScore, embedPool, encode, knnAngleAccuracy, maeForward, makeSample, makeSet, makeSimclr,
  maskedMSE, patchOf, randomMask, rng32, simclrStep, type Params, type SimclrState,
} from "@/lib/ml/vision2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { Loading, PixelImage, SHAPE_ICON, className, shapeColor, useModel } from "./parts";

type Mode = "mae" | "contrastive";
export type MaskedPatchRebuildProps = {
  /** "mae" (hide patches, the model fills them in) or "contrastive" (SimCLR trained live). Default "mae". */
  mode?: Mode;
  /** modes offered in the picker (default both) */
  modes?: Mode[];
  /** MAE: starting fraction of hidden patches (default 0.6) */
  ratio?: number;
  /** MAE: starting picture 0 ring, 1 square, 2 triangle, 3 plus (default 0) */
  shape?: number;
  /** MAE: picture seed (default 3) and mask seed (default 7) */
  seed?: number;
  maskSeed?: number;
  /** contrastive: start training immediately (default false) */
  autoplay?: boolean;
  /** contrastive: use negatives (default true; false shows collapse) */
  negatives?: boolean;
  /** contrastive: augmentation strength 0–1 (default 1) */
  strength?: number;
  title?: string;
  /** on: "masked" (hidden patches), "maeError" (error on hidden pixels), "beatsAverage" (1 when the model beats guessing the average),
   * "knn" (k-NN accuracy of the hidden labels on the learned circle), "steps" (training steps), "collapse" (0 spread … 1 all in one point) */
  task?: TaskSpec & { on?: "masked" | "maeError" | "beatsAverage" | "knn" | "steps" | "collapse" };
};

/**
 * MaskedPatchRebuild — self-supervised learning in two games. MAE (He et al. 2022): a 20×20 picture is cut into 5×5
 * patches; tap patches to hide them (or use the ratio slider); a network trained offline only to fill in hidden patches
 * (MLP body, loss on masked pixels only) paints its guess, tinted orange, beside the truth. Readout: its error on hidden
 * pixels vs. guessing the average picture. Contrastive (SimCLR, Chen et al. 2020): 160 unlabelled shapes; each step
 * draws two random "views" (shift, scale, rotate, thicken, noise) of 24 shapes and trains an encoder with the NT-Xent
 * loss so views of the same shape land together on a circle and different shapes push apart. Labels are never used —
 * "reveal" colours points by shape to show the clusters it found anyway; k-NN accuracy measures it. Negatives off →
 * collapse. Links: "mask" (5 accent, hidden patches), "recon" (2 green, the guess), "pos" (2 green, positive pair),
 * "neg" (4 pink, negatives), "tau" (3 yellow, temperature), "z" (1 blue, embeddings).
 */
export function MaskedPatchRebuild({ mode: m0 = "mae", modes = ["mae", "contrastive"], title = "Learning without labels", ...rest }: MaskedPatchRebuildProps) {
  const [mode, setMode] = useState<Mode>(m0);
  const mae = useModel("vision2-mae", MAE_LAYOUT);
  return (
    <Frame title={title} desc={mode === "mae" ? "Masked patches: the model fills in hidden parts of a picture." : "Contrastive learning: two views of the same shape pulled together on a circle."}>
      {modes.length > 1 && (
        <div className="mb-3">
          <Pills label="Game" value={mode} onChange={setMode} options={modes.map((v) => ({ v, label: v === "mae" ? "Fill the gaps (MAE)" : "Find the twin (SimCLR)" }))} />
        </div>
      )}
      {mode === "mae" ? (mae ? <Mae model={mae} {...rest} /> : <Loading />) : <Contrast {...rest} />}
    </Frame>
  );
}

// ------------------------------------------------------------- MAE

function Mae({ model, ratio = 0.6, shape: s0 = 0, seed: seed0 = 3, maskSeed = 7, task }: MaskedPatchRebuildProps & { model: Params }) {
  const announce = useAnnounce();
  const [shape, setShape] = useState(s0);
  const [seed, setSeed] = useState(seed0);
  const [mask, setMask] = useState<Uint8Array>(() => randomMask(rng32(maskSeed), ratio));
  const [reveal, setReveal] = useState(false);
  const x = useMemo(() => makeSample(rng32(seed * 13 + shape), shape, 0.03), [seed, shape]);
  const out = useMemo(() => maeForward(model, x, mask).out, [model, x, mask]);
  const mean = useMemo(() => {
    const xs = makeSet(200, 9, true).X;
    const m = new Float32Array(IMG * IMG);
    xs.forEach((v) => v.forEach((p, i) => (m[i] += p / xs.length)));
    return m;
  }, []);
  const tint = useMemo(() => Float32Array.from({ length: IMG * IMG }, (_, i) => (mask[patchOf(i)] ? 1 : 0)), [mask]);
  const halfTint = useMemo(() => tint.map((v) => v * 0.5), [tint]);
  const visible = useMemo(() => Float32Array.from(x, (v, i) => (mask[patchOf(i)] ? NaN : v)), [x, mask]);
  const seen = useMemo(() => Float32Array.from(visible, (v) => (Number.isNaN(v) ? 0 : v)), [visible]);
  const combined = useMemo(() => Float32Array.from(x, (v, i) => (mask[patchOf(i)] ? out[i] : v)), [x, out, mask]);
  const hidden = mask.reduce((s, v) => s + v, 0);
  const err = maskedMSE(out, x, mask), base = maskedMSE(mean, x, mask);
  const lM = useLink("mask"), lR = useLink("recon");
  const value = (() => {
    switch (task?.on) {
      case "maeError": return hidden ? err : Infinity;
      case "beatsAverage": return hidden && err < base ? 1 : 0;
      default: return hidden;
    }
  })();
  const done = useTask(task, value);
  const toggle = (k: number) => {
    const m = Uint8Array.from(mask);
    m[k] = m[k] ? 0 : 1;
    setMask(m);
    announce(`${m[k] ? "Hid" : "Showed"} patch ${k + 1}. ${m.reduce((s, v) => s + v, 0)} of ${N_PATCH} hidden.`);
  };
  return (
    <div>
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-3 gap-2 sm:gap-4">
        <figure className="m-0" {...lM.props}>
          <div className="relative">
            <PixelImage img={seen} W={IMG} H={IMG} tint={tint} label={`What the model sees: ${hidden} of ${N_PATCH} patches hidden`} />
            <div className="absolute inset-0 grid" style={{ gridTemplateColumns: `repeat(${GRID}, 1fr)` }} role="group" aria-label="Patches: tap to hide or show">
              {Array.from({ length: N_PATCH }, (_, k) => (
                <button
                  key={k}
                  type="button"
                  aria-pressed={!!mask[k]}
                  aria-label={`Patch ${k + 1}, ${mask[k] ? "hidden" : "visible"}`}
                  onClick={() => toggle(k)}
                  className="border border-line/60 text-[10px] text-accent hover:bg-accent/20 focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent"
                  style={{ background: mask[k] ? `repeating-linear-gradient(45deg, color-mix(in srgb, var(--accent) ${lM.on ? 45 : 25}%, transparent) 0 3px, transparent 3px 7px)` : undefined }}
                >
                  {mask[k] ? "?" : ""}
                </button>
              ))}
            </div>
          </div>
          <figcaption className="mt-1 text-center text-xs text-muted">what it sees (tap patches)</figcaption>
        </figure>
        <figure className="m-0" {...lR.props}>
          <PixelImage img={combined} W={IMG} H={IMG} tint={halfTint} label="The model's guess, with its filled-in patches tinted orange" style={{ outline: lR.on ? "3px solid var(--link-2)" : undefined }} />
          <figcaption className="mt-1 text-center text-xs text-muted">its guess (orange = filled in)</figcaption>
        </figure>
        <figure className="m-0">
          {reveal ? <PixelImage img={x} W={IMG} H={IMG} label={`The real picture: a ${className(shape)}`} /> : (
            <button type="button" onClick={() => setReveal(true)} className="flex aspect-square w-full items-center justify-center rounded-md border border-dashed border-line text-sm text-muted hover:border-accent">Peek at the real picture</button>
          )}
          <figcaption className="mt-1 text-center text-xs text-muted">the real picture</figcaption>
        </figure>
      </div>
      <p className="mt-3 font-mono text-sm tabular-nums" aria-live="polite">
        {hidden === 0 ? <span className="text-muted">Nothing hidden: nothing to guess.</span> : <>error on hidden pixels: <strong style={{ color: "var(--link-2)" }}>{fmt(err, 3)}</strong> · guessing the average picture: {fmt(base, 3)} {err < base ? <span className="text-ok">(model wins ×{fmt(base / Math.max(err, 1e-6), 1)})</span> : <span className="text-bad">(average wins)</span>}</>}
      </p>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Slider label="Hide" value={hidden} min={0} max={N_PATCH} step={1} onChange={(v) => setMask(randomMask(rng32(seed * 7 + v), v / N_PATCH))} format={(v) => `${fmt((v / N_PATCH) * 100, 0)}%`} color="var(--accent)" />
        <div className="flex flex-wrap gap-2">
          <Button onClick={() => setMask(randomMask(rng32(Date.now() % 100000), 0.76))}>Hide 75%</Button>
          <Button onClick={() => setMask(randomMask(rng32((Date.now() % 9999) + 1), hidden / N_PATCH))}>Shuffle mask</Button>
          <Button onClick={() => { setSeed((s) => s + 1); setReveal(false); }}>↻ New picture</Button>
        </div>
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Shape">
          {[0, 1, 2, 3].map((k) => (
            <button key={k} type="button" aria-pressed={shape === k} onClick={() => { setShape(k); setReveal(false); }} className="min-h-11 min-w-11 rounded-lg border border-line px-2.5 text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent">
              <span style={{ color: shapeColor(k) }}>{SHAPE_ICON[k]}</span> {className(k)}
            </button>
          ))}
        </div>
      </div>
      <p className="mt-2 text-xs text-muted">Each patch is {PATCH}×{PATCH} pixels. The model was only ever trained to fill gaps. Nobody told it what the shapes are called.</p>
    </div>
  );
}

// ------------------------------------------------------------- SimCLR

const R = 120, CX = 150, CY = 150;
function Contrast({ autoplay = false, negatives: n0 = true, strength: g0 = 1, task }: MaskedPatchRebuildProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const st = useRef<SimclrState | null>(null);
  const get = () => (st.current ??= makeSimclr(160, 3));
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [neg, setNeg] = useState(n0);
  const [tau, setTau] = useState(0.3);
  const [strength, setStrength] = useState(g0);
  const [reveal, setReveal] = useState(false);
  const [snap, setSnap] = useState(() => { const s = get(); return { angles: embedPool(s), steps: 0, losses: [] as number[] }; });
  const pairRng = useRef(rng32(11));
  const [pairIdx, setPairIdx] = useState(0);
  const train = (n: number) => {
    const s = get();
    for (let i = 0; i < n; i++) simclrStep(s, 24, tau, neg, strength);
    setSnap({ angles: embedPool(s), steps: s.steps, losses: s.losses.filter((_, i) => i % 5 === 0) });
    if (s.steps % 20 < n) setPairIdx(Math.floor(pairRng.current() * s.pool.length));
  };
  useRaf(playing, () => {
    train(2);
    if (get().steps >= 600) { setPlaying(false); announce("Training paused after 600 steps."); }
  });
  const reset = () => {
    st.current = makeSimclr(160, 3 + Math.floor(Math.random() * 1000));
    const s = st.current;
    setSnap({ angles: embedPool(s), steps: 0, losses: [] });
    setPlaying(false);
  };
  const s = get();
  const knn = knnAngleAccuracy(snap.angles, s.labels);
  const coll = collapseScore(snap.angles);
  // the current positive pair, re-rendered for display
  const pair = useMemo(() => {
    const r = rng32(pairIdx * 17 + snap.steps);
    const a = augmentView(s.pool[pairIdx], r, strength), b = augmentView(s.pool[pairIdx], r, strength);
    const za = encode(s.enc, a).z, zb = encode(s.enc, b).z;
    return { a, b, ta: Math.atan2(za[1], za[0]), tb: Math.atan2(zb[1], zb[0]) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pairIdx, snap.steps, strength]);
  const lP = useLink("pos"), lN = useLink("neg"), lT = useLink("tau"), lZ = useLink("z");
  const value = (() => {
    switch (task?.on) {
      case "steps": return snap.steps;
      case "collapse": return coll;
      default: return snap.steps > 0 ? knn : 0;
    }
  })();
  const done = useTask(task, value);
  const P = (t: number, r = R) => [CX + r * Math.cos(t), CY - r * Math.sin(t)] as const;
  const [ax, ay] = P(pair.ta), [bx, by] = P(pair.tb);
  return (
    <div>
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <svg viewBox="0 0 300 300" className="mx-auto w-full max-w-sm" role="img" aria-label={`Embedding circle after ${snap.steps} steps. k-NN accuracy ${fmt(knn * 100, 0)} percent.`}>
          <circle cx={CX} cy={CY} r={R} fill="none" stroke="var(--line)" strokeWidth={2} />
          <g {...lZ.props}>
            {snap.angles.map((t, i) => {
              const [x, y] = P(t, R + ((i * 37) % 7) * 2.2 - 6);
              return <circle key={i} cx={x} cy={y} r={lZ.on ? 5 : 4} fill={reveal ? shapeColor(s.labels[i]) : "var(--ink)"} fillOpacity={0.75} />;
            })}
          </g>
          <g {...lN.props}>
            {neg && snap.angles.filter((_, i) => i % 23 === 5).map((t, k) => { const [x, y] = P(t); return <line key={k} x1={ax} y1={ay} x2={x} y2={y} stroke="var(--link-4)" strokeWidth={lN.on ? 2.5 : 1.2} strokeDasharray="3 4" opacity={0.7} />; })}
          </g>
          <g {...lP.props}>
            <line x1={ax} y1={ay} x2={bx} y2={by} stroke="var(--link-2)" strokeWidth={lP.on ? 5 : 3} />
            <circle cx={ax} cy={ay} r={8} fill="none" stroke="var(--link-2)" strokeWidth={3} />
            <circle cx={bx} cy={by} r={8} fill="none" stroke="var(--link-2)" strokeWidth={3} />
          </g>
          <text x={CX} y={CY - 6} textAnchor="middle" fontSize={13} fill="var(--muted)">step {snap.steps}</text>
          <text x={CX} y={CY + 14} textAnchor="middle" fontSize={13} fill="var(--muted)">{reveal ? `k-NN ${fmt(knn * 100, 0)}%` : "labels hidden"}</text>
        </svg>
        <div className="min-w-0">
          <p className="m-0 text-xs text-muted">Two views of one shape (a twin pair). Training pulls them together:</p>
          <div className="mt-1 grid max-w-[14rem] grid-cols-2 gap-2">
            <PixelImage img={pair.a} W={IMG} H={IMG} label="View 1" style={{ outline: "3px solid var(--link-2)" }} />
            <PixelImage img={pair.b} W={IMG} H={IMG} label="View 2" style={{ outline: "3px solid var(--link-2)" }} />
          </div>
          <div className="mt-3 font-mono text-xs tabular-nums">
            <p className="m-0">loss (NT-Xent){snap.losses.length ? `: ${fmt(snap.losses[snap.losses.length - 1], 2)}` : ""}</p>
            <Spark a={snap.losses.length ? snap.losses : [0]} w={220} h={36} label="Loss going down as training runs" />
            <p className="m-0 mt-1">spread: {coll > 0.9 ? <span className="text-bad">collapsed! everything in one spot</span> : fmt(1 - coll, 2)}</p>
            {reveal && <p className="m-0">k-NN accuracy on hidden labels: <strong>{fmt(knn * 100, 0)}%</strong> (chance 25%)</p>}
          </div>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
        <Button onClick={() => train(reduced ? 300 : 50)}>+{reduced ? 300 : 50} steps</Button>
        <Button onClick={reset}>↺ Reset</Button>
        <Button pressed={reveal} onClick={() => setReveal((r) => !r)}>{reveal ? "Hide labels" : "Reveal labels"}</Button>
        <Button pressed={!neg} onClick={() => setNeg((v) => !v)}>{neg ? "Turn negatives off" : "Negatives are off"}</Button>
        <span className="contents" {...lT.props}><Slider label="τ temperature" value={tau} min={0.1} max={1} step={0.05} onChange={setTau} format={(v) => fmt(v, 2)} color="var(--link-3)" /></span>
        <Slider label="View changes" value={strength} min={0} max={1} step={0.1} onChange={setStrength} format={(v) => fmt(v, 1)} />
      </div>
      <p className="mt-2 flex flex-wrap gap-x-3 text-xs" aria-hidden>
        {reveal ? [0, 1, 2, 3].map((k) => <span key={k} style={{ color: shapeColor(k) }}>{SHAPE_ICON[k]} {className(k)}</span>) : <span className="text-muted">The model never sees a label. Press “Reveal labels” after training.</span>}
      </p>
    </div>
  );
}

export const demo: MaskedPatchRebuildProps = { mode: "mae" };
