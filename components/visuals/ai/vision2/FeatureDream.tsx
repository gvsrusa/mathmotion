"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../../shared";
import { Pills, Spark } from "../aiKit";
import {
  C1, C2, CLS_LAYOUT, IMG, N_CLASSES, UNIT_RF, clsForward, cropRF, dreamStep, makeSet, rng32, topActivating, unitActivation, type Params, type UnitRef,
} from "@/lib/ml/vision2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { Loading, PixelImage, ProbBars, SHAPE_ICON, className, shapeColor, useModel } from "./parts";

type Layer = UnitRef["layer"];
export type FeatureDreamProps = {
  /** starting layer: "conv1" (8 edge-ish filters), "conv2" (12 part detectors) or "class" (5 output units). Default "class". */
  layer?: Layer;
  /** starting unit index within the layer (default 0) */
  index?: number;
  /** start dreaming immediately (default true; reduced motion shows the finished dream) */
  autoplay?: boolean;
  /** regularisers on (blur + jitter + decay) — false shows the noisy "fooling" pattern (default true) */
  tricks?: boolean;
  /** show the "real images that excite it most" strip (default true) */
  examples?: boolean;
  /** show the "dream every unit" gallery button (default true) */
  gallery?: boolean;
  /** restrict the layer picker, e.g. ["class"] */
  layers?: Layer[];
  title?: string;
  /** on: "activation" (selected unit's activation on the dream), "confidence" (model's probability that the dream is
   * the selected class; class layer only, else 0), "steps" (ascent steps taken), "unitsSeen" (units dreamed ≥ 60 steps) */
  task?: TaskSpec & { on?: "activation" | "confidence" | "steps" | "unitsSeen" };
};

const MAX_STEPS = 160;
const LAYER_SIZE: Record<Layer, number> = { conv1: C1, conv2: C2, class: N_CLASSES };
const LAYER_NAME: Record<Layer, string> = { conv1: "Layer 1 (edges)", conv2: "Layer 2 (parts)", class: "Output (shapes)" };
// class units: jitter + blur + L2 decay (dark background); conv units are single neurons: a contrast budget around
// grey, no jitter (it would move the window)
const opts = (tricks: boolean, layer: Layer) =>
  !tricks ? { lr: 0.08, decay: 0 } : layer === "class" ? { lr: 0.08, decay: 0.012, blurEvery: 4, jitter: 1 } : { lr: 0.08, blurEvery: layer === "conv1" ? 0 : 4, contrast: 0.3, grey: 0.3 };
const unitName = (u: UnitRef) => (u.layer === "class" ? `“${className(u.index)}” output` : `${u.layer === "conv1" ? "layer-1" : "layer-2"} unit ${u.index + 1}`);
const noise = (seed: number) => { const r = rng32(seed); return Float32Array.from({ length: IMG * IMG }, () => 0.15 + 0.1 * r()); };

/**
 * FeatureDream — feature visualization by gradient ascent on the input, live on a tiny trained CNN ("ShapeNet":
 * conv 8 → conv 12 → 5 classes, trained offline on procedurally drawn rings, squares, triangles, pluses and clutter).
 * Pick a unit (the centre neuron of a layer-1 or layer-2 channel, shown zoomed to its 3×3 or 8×8 receptive field, or a class output); starting from grey noise, each frame takes ascent
 * steps x ← clip(x + η ∇ₓa/rms) with regularisers (class units: jitter, blur, L2 decay; conv units: a contrast budget around grey) so the
 * picture shows what the unit "wants to see". Readouts: the unit's activation (sparkline), the model's own guess for
 * the dream, and the four real images (from 200 fresh samples) that excite the unit most. "Tricks off" removes the
 * regularisers: activation climbs higher but the picture turns to high-frequency noise. The gallery dreams all 25
 * units. Links: "act" (5 accent, activation readout), "x" (1 blue, the dream image), "grad" (2 green, the step button).
 */
export function FeatureDream({ layer: l0 = "class", index: i0 = 0, autoplay = true, tricks: t0 = true, examples = true, gallery = true, layers, title = "What does each unit want to see?", task }: FeatureDreamProps) {
  const model = useModel("vision2-cls", CLS_LAYOUT);
  return (
    <Frame title={title} desc="Feature visualization: the network paints the picture that makes the chosen unit fire most." controls={null}>
      {model ? <Dream model={model} l0={l0} i0={i0} autoplay={autoplay} t0={t0} examples={examples} gallery={gallery} layers={layers} task={task} /> : <Loading />}
    </Frame>
  );
}

function Dream({ model, l0, i0, autoplay, t0, examples, gallery, layers, task }: { model: Params; l0: Layer; i0: number; autoplay: boolean; t0: boolean; examples: boolean; gallery: boolean; layers?: Layer[]; task?: FeatureDreamProps["task"] }) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [unit, setUnit] = useState<UnitRef>({ layer: l0, index: Math.min(i0, LAYER_SIZE[l0] - 1) });
  const [tricks, setTricks] = useState(t0);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const st = useRef({ x: noise(1), step: 0, seed: 1, hist: [] as number[], rng: rng32(5) });
  const [view, setView] = useState(() => ({ x: noise(1), step: 0, hist: [] as number[] }));
  const publish = () => { const c = st.current; setView({ x: Float32Array.from(c.x), step: c.step, hist: c.hist.slice() }); };
  const [seen, setSeen] = useState<Set<string>>(() => new Set());
  const [grid, setGrid] = useState<{ imgs: (Float32Array | null)[]; tricks: boolean } | null>(null);
  const lAct = useLink("act"), lX = useLink("x"), lG = useLink("grad");

  const run = (n: number) => {
    const s = st.current;
    for (let k = 0; k < n && s.step < MAX_STEPS; k++) {
      s.step++;
      s.hist.push(dreamStep(model, s.x, unit, s.step, opts(tricks, unit.layer), s.rng));
    }
    if (s.step >= 60) {
      const key = `${unit.layer}${unit.index}`;
      setSeen((o) => (o.has(key) ? o : new Set(o).add(key)));
    }
    publish();
    return s.step >= MAX_STEPS;
  };
  const restart = (u = unit, keepPlaying = true) => {
    const s = st.current;
    s.seed++;
    s.x = noise(s.seed);
    s.step = 0;
    s.hist = [];
    s.rng = rng32(s.seed * 7);
    if (reduced) {
      for (let k = 0; k < MAX_STEPS; k++) { s.step++; s.hist.push(dreamStep(model, s.x, u, s.step, opts(tricks, u.layer), s.rng)); }
    }
    publish();
    if (keepPlaying && !reduced) setPlaying(true);
  };
  // reduced motion: show the finished dream on first render
  useEffect(() => {
    if (reduced && st.current.step === 0) restart(unit, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reduced]);
  useRaf(playing, () => {
    if (run(2)) {
      setPlaying(false);
      announce(`Dream finished for the ${unitName(unit)}.`);
    }
  });

  const pick = (u: UnitRef) => {
    setUnit(u);
    restart(u);
  };
  const toggleTricks = () => {
    setTricks((t) => !t);
    st.current.step = 0;
    st.current.hist = [];
    st.current.x = noise(++st.current.seed);
    if (!reduced) setPlaying(true);
    publish();
  };

  // gallery: dream every unit progressively (a few per frame)
  const [galRun, setGalRun] = useState(false);
  const galQueue = useRef<{ u: UnitRef; k: number }[]>([]);
  const allUnits = useMemo(() => (["conv1", "conv2", "class"] as Layer[]).flatMap((L) => Array.from({ length: LAYER_SIZE[L] }, (_, i) => ({ layer: L, index: i }) as UnitRef)), []);
  const startGallery = () => {
    galQueue.current = allUnits.map((u, k) => ({ u, k }));
    setGrid({ imgs: allUnits.map(() => null), tricks });
    if (reduced) {
      const imgs = allUnits.map((u, k) => dreamFor(model, u, tricks, k));
      setGrid({ imgs, tricks });
    } else setGalRun(true);
  };
  useRaf(galRun, () => {
    const q = galQueue.current;
    const batch = q.splice(0, 2);
    if (!batch.length) { setGalRun(false); announce("Gallery finished: every unit has dreamed."); return; }
    setGrid((g) => {
      if (!g) return g;
      const imgs = g.imgs.slice();
      for (const { u, k } of batch) imgs[k] = dreamFor(model, u, g.tricks, k);
      return { ...g, imgs };
    });
  });

  const s = view;
  const cache = clsForward(model, s.x);
  const act = unitActivation(cache, unit);
  const probs = cache.probs;
  const pool = useMemo(() => makeSet(200, 4321), []);
  const top = useMemo(() => (examples ? topActivating(model, pool.X, unit, 4) : []), [model, pool, unit, examples]);
  const crop = unit.layer === "class" ? { img: s.x, size: IMG } : cropRF(s.x, unit.layer, 1);
  const rf = unit.layer === "class" ? IMG : UNIT_RF[unit.layer][1] - UNIT_RF[unit.layer][0];
  const filt = unit.layer === "conv1" ? model.v.c1w.subarray(unit.index * 9, unit.index * 9 + 9) : null;

  const value = (() => {
    switch (task?.on) {
      case "confidence": return unit.layer === "class" ? probs[unit.index] : 0;
      case "steps": return s.step;
      case "unitsSeen": return seen.size;
      default: return s.step > 0 ? act : -Infinity;
    }
  })();
  const done = useTask(task, value);
  const layerOpts = (layers ?? (["conv1", "conv2", "class"] as Layer[])).map((v) => ({ v, label: LAYER_NAME[v] }));

  return (
    <div>
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
        <div>
          <div className="relative mx-auto max-w-[19rem]" {...lX.props}>
            {unit.layer === "class" ? (
              <PixelImage img={s.x} W={IMG} H={IMG} label={`Dream for the ${unitName(unit)} after ${s.step} steps`} style={{ outline: lX.on ? "3px solid var(--link-1)" : undefined }} />
            ) : (
              <PixelImage img={crop.img} W={crop.size} H={crop.size} label={`Dream for the ${unitName(unit)}: the ${rf} by ${rf} pixel window it sees, after ${s.step} steps`} style={{ outline: lX.on ? "3px solid var(--link-1)" : undefined }} />
            )}
            <span className="absolute left-2 top-2 rounded bg-surface/80 px-1.5 font-mono text-xs text-muted">step {s.step}/{MAX_STEPS}</span>
            {unit.layer !== "class" && (
              <div className="absolute bottom-2 right-2 w-16 rounded border border-line bg-surface p-0.5" aria-hidden>
                <div className="relative">
                  <PixelImage img={s.x} W={IMG} H={IMG} label="" />
                  <span className="absolute border-2 border-accent" style={{ left: `${(UNIT_RF[unit.layer][0] / IMG) * 100}%`, top: `${(UNIT_RF[unit.layer][0] / IMG) * 100}%`, width: `${(rf / IMG) * 100}%`, height: `${(rf / IMG) * 100}%` }} />
                </div>
              </div>
            )}
          </div>
          {unit.layer !== "class" && <p className="mt-1 text-center text-xs text-muted">Zoomed in: this unit only ever sees a {rf}×{rf} window (orange box) of the picture.</p>}
          <div className="mt-2 font-mono text-sm tabular-nums" {...lAct.props}>
            <p className="m-0 flex justify-between">
              <span style={{ color: "var(--accent)", fontWeight: lAct.on ? 700 : 400 }}>activation of {unitName(unit)}</span>
              <span style={{ color: "var(--accent)" }}>{fmt(act, 2)}</span>
            </p>
            <Spark a={s.hist.length ? s.hist : [0]} w={300} h={40} label={`Activation rising over ${s.step} steps`} />
          </div>
          <div className="mt-2 flex flex-wrap gap-2" {...lG.props}>
            <PlayButton playing={playing} onToggle={() => { if (s.step >= MAX_STEPS) restart(); else setPlaying((p) => !p); }} />
            <Button onClick={() => { run(reduced ? MAX_STEPS : 10); }}>+10 steps</Button>
            <Button onClick={() => restart()}>↺ New noise</Button>
            <Button pressed={!tricks} onClick={toggleTricks}>{tricks ? "Turn tricks off" : "Tricks are off"}</Button>
          </div>
        </div>
        <div className="min-w-0">
          <Pills label="Layer" value={unit.layer} options={layerOpts} onChange={(L) => pick({ layer: L, index: 0 })} />
          <div className="mt-2 flex flex-wrap gap-1.5" role="group" aria-label="Unit">
            {Array.from({ length: LAYER_SIZE[unit.layer] }, (_, i) => (
              <button
                key={i}
                type="button"
                aria-pressed={unit.index === i}
                onClick={() => pick({ layer: unit.layer, index: i })}
                className="min-h-11 min-w-11 rounded-md border border-line px-2 text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent"
                aria-label={unitName({ layer: unit.layer, index: i })}
              >
                {unit.layer === "class" ? <span style={{ color: shapeColor(i) }}>{SHAPE_ICON[i]} {className(i)}</span> : i + 1}
              </button>
            ))}
          </div>
          {filt && (
            <div className="mt-3 flex items-center gap-3 text-xs text-muted">
              <div className="w-14 shrink-0"><PixelImage img={filt} W={3} H={3} mode="diverge" scale={Math.max(...Array.from(filt, Math.abs)) || 1} label="This unit's 3 by 3 filter weights" /></div>
              <span>Its 3×3 filter: orange pixels push the unit up, blue pull it down. A layer-1 unit is this simple: its dream is just this pattern, bright where the filter is orange.</span>
            </div>
          )}
          <p className="mb-1 mt-3 text-xs text-muted">The model looks at its own dream and guesses:</p>
          <ProbBars probs={probs} highlight={unit.layer === "class" ? unit.index : -1} compact />
          {examples && (
            <>
              <p className="mb-1 mt-3 text-xs text-muted">Real pictures (out of 200) that excite this unit most{unit.layer === "class" ? "" : " (its window)"}:</p>
              <div className="grid max-w-xs grid-cols-4 gap-1.5">
                {top.map((i) => {
                  const c = unit.layer === "class" ? { img: pool.X[i], size: IMG } : cropRF(pool.X[i], unit.layer, 1);
                  return <PixelImage key={i} img={c.img} W={c.size} H={c.size} label={`Example: part of a ${className(pool.Y[i])}`} />;
                })}
              </div>
            </>
          )}
        </div>
      </div>
      {gallery && (
        <div className="mt-4 border-t border-line pt-3">
          <Button onClick={startGallery}>{galRun ? "Dreaming every unit…" : grid ? "↺ Dream every unit again" : "✦ Dream every unit"}</Button>
          {grid && (
            <div className="mt-3 grid gap-3">
              {(["conv1", "conv2", "class"] as Layer[]).map((L) => (
                <div key={L}>
                  <p className="mb-1 text-xs text-muted">{LAYER_NAME[L]}</p>
                  <div className="grid gap-1.5" style={{ gridTemplateColumns: `repeat(${L === "class" ? 5 : L === "conv1" ? 8 : 6}, minmax(0, 1fr))`, maxWidth: L === "class" ? "20rem" : L === "conv1" ? "28rem" : "21rem" }}>
                    {allUnits.map((u, k) => (u.layer !== L ? null : (
                      <button key={k} type="button" onClick={() => pick(u)} className="rounded-md p-0" aria-label={`Open the ${unitName(u)}`}>
                        {grid.imgs[k] ? <PixelImage img={grid.imgs[k]} W={gsize(u.layer)} H={gsize(u.layer)} label={`Dream of ${unitName(u)}`} /> : <span className="block aspect-square w-full animate-pulse rounded-md border border-line" />}
                      </button>
                    )))}
                  </div>
                </div>
              ))}
              <p className="text-xs text-muted">Layer 1 units each see 3×3 pixels and want a tiny edge. Layer 2 units see 8×8 and want strokes and corners. The outputs see everything and want whole shapes.</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

const gsize = (L: Layer) => (L === "class" ? IMG : cropRF(new Float32Array(IMG * IMG), L, 1).size);
function dreamFor(model: Params, u: UnitRef, tricks: boolean, k: number): Float32Array {
  const x = noise(100 + k);
  const r = rng32(k + 3);
  for (let s = 1; s <= 90; s++) dreamStep(model, x, u, s, opts(tricks, u.layer), r);
  return u.layer === "class" ? x : cropRF(x, u.layer, 1).img;
}

export const demo: FeatureDreamProps = { layer: "class", index: 0 };
