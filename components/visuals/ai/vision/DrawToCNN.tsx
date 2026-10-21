"use client";
// @visual view
// @height 900
// Layer-by-layer activation view inspired by CNN Explainer (Z. J. Wang et al., IEEE VIS 2020,
// https://github.com/poloclub/cnn-explainer, MIT licence). Written from scratch; the model, data and drawing are ours.
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { argmax, forward, loadModel, softmax, type Model } from "@/lib/ml/cnn";
import { SKETCH_CLASSES, SKETCH_LABELS, rasterize, sketchStrokes, transformImage, type SketchClass, type Stroke } from "@/lib/ml/sketches";
import { DrawPad, MapCanvas, fitStrokes } from "./visionKit";

const URL_MODEL = "/ml/sketch-cnn.bin";
/** Columns: index into forward().acts, display name, the layer whose output can be switched off. */
const COLS = [
  { a: 0, name: "input", label: "Input 28×28" },
  { a: 2, name: "conv_1_1", label: "Conv 1 + ReLU" },
  { a: 4, name: "conv_1_2", label: "Conv 2 + ReLU" },
  { a: 5, name: "max_pool_1", label: "Max pool" },
  { a: 7, name: "conv_2_1", label: "Conv 3 + ReLU" },
  { a: 9, name: "conv_2_2", label: "Conv 4 + ReLU" },
  { a: 10, name: "max_pool_2", label: "Max pool" },
] as const;
const ICON: Record<SketchClass, Stroke[]> = Object.fromEntries(SKETCH_CLASSES.map((c) => [c, fitStrokes(sketchStrokes(c, 0, true), 0.1)])) as Record<SketchClass, Stroke[]>;

export type DrawToCNNProps = {
  /** Start with this drawing (a code-made doodle). Omit for the house. Use "blank" to start empty. */
  start?: SketchClass | "blank";
  /** Which columns to show: "all" (default), "first" (input + first conv layer), "pools" (input, conv, pool, conv, pool). */
  show?: "all" | "first" | "pools";
  /** Show the rotate / shift sliders (the "break it" controls). */
  transforms?: boolean;
  title?: string;
  /**
   * on: "top" (confidence of the top guess, 0–1), "pred" (index of the top class, see SKETCH_CLASSES order: circle 0,
   * square 1, triangle 2, star 3, heart 4, house 5, arrow 6, lightning 7, cross 8, moon 9), "prob" (probability of
   * `cls`), "fooled" (1 when rotating/shifting changed the guess, else 0), "off" (number of switched-off filters).
   */
  task?: TaskSpec & { on?: "top" | "pred" | "prob" | "fooled" | "off"; cls?: SketchClass };
};

/**
 * DrawToCNN — draw a doodle with finger or mouse (or pick one with the keyboard) and watch a real TinyVGG network
 * (4,440 weights, float16, trained offline on procedurally drawn doodles by scripts/ml/train-cnn.mjs) recognise it. Every
 * layer's activation maps update live as you draw: input → conv/ReLU → conv/ReLU → max-pool → conv/ReLU → conv/ReLU →
 * max-pool → 10 class scores (softmax). Orange = positive activation, blue = negative (shown with "before ReLU").
 * Select a map (click, or arrow keys) to see the 3×3 kernels that make it and switch that filter off. Optional rotate
 * and shift sliders show what the network does not handle. Links: "input" (1 blue), "kernel" (3 yellow), "maps"
 * (5 accent, activation maps), "probs" (2 green, output probabilities).
 */
export function DrawToCNN({ start = "house", show = "all", transforms = false, title = "Draw, and watch the network think", task }: DrawToCNNProps) {
  const announce = useAnnounce();
  const [model, setModel] = useState<Model | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [strokes, setStrokes] = useState<Stroke[]>(() => (start === "blank" ? [] : fitStrokes(sketchStrokes(start, 3))));
  const [seed, setSeed] = useState(4);
  const [rot, setRot] = useState(0);
  const [shift, setShift] = useState(0);
  const [off, setOff] = useState<Record<number, number[]>>({});
  const [sel, setSel] = useState<{ c: number; ch: number }>({ c: 1, ch: 0 });
  const [pre, setPre] = useState(false);
  const gridRef = useRef<HTMLDivElement>(null);
  const lIn = useLink("input");
  const lK = useLink("kernel");
  const lM = useLink("maps");
  const lP = useLink("probs");

  useEffect(() => {
    let live = true;
    loadModel(URL_MODEL).then(
      (r) => live && setModel(r.model),
      (e: Error) => live && setErr(e.message),
    );
    return () => {
      live = false;
    };
  }, []);

  const base = useMemo(() => rasterize(strokes.map((s) => s.map(([x, y]) => [x * 280, y * 280] as [number, number])), { width: 2.4 }), [strokes]);
  const x = useMemo(() => (base && (rot || shift) ? transformImage(base, 28, rot, shift, 0) : base), [base, rot, shift]);
  const run = useMemo(() => (model && x ? forward(model, x, off) : null), [model, x, off]);
  const probs = useMemo(() => (run ? softmax(run.acts[run.acts.length - 1]) : null), [run]);
  const plain = useMemo(() => (model && base && (rot || shift) ? argmax(forward(model, base, off).acts[model.layers.length]) : null), [model, base, rot, shift, off]);
  const pred = probs ? argmax(probs) : -1;
  const nOff = Object.values(off).reduce((s, v) => s + v.length, 0);

  const cols = show === "first" ? COLS.slice(0, 2) : show === "pools" ? [COLS[0], COLS[1], COLS[3], COLS[4], COLS[6]] : COLS;
  const lastSay = useRef("");
  useEffect(() => {
    if (!probs) return;
    const s = `${SKETCH_LABELS[SKETCH_CLASSES[pred]]}, ${Math.round(probs[pred] * 100)}%`;
    if (s.split(",")[0] !== lastSay.current.split(",")[0]) announce(`The network guesses ${s}`);
    lastSay.current = s;
  }, [probs, pred, announce]);

  const tv = { top: probs ? probs[pred] : 0, pred, prob: probs && task?.cls ? probs[SKETCH_CLASSES.indexOf(task.cls)] : 0, fooled: plain !== null && plain !== pred ? 1 : 0, off: nOff };
  const done = useTask(task, probs ? tv[task?.on ?? "top"] : NaN);

  const preset = (c: SketchClass) => {
    setStrokes(fitStrokes(sketchStrokes(c, seed)));
    setSeed((s) => s + 1);
  };
  const scribble = () => {
    let s = seed * 9301 + 49297;
    const r = () => ((s = (s * 9301 + 49297) % 233280) / 233280);
    setStrokes([Array.from({ length: 9 }, () => [0.15 + 0.7 * r(), 0.15 + 0.7 * r()] as [number, number])]);
    setSeed((v) => v + 1);
  };
  const colAct = (ci: number) => {
    const c = cols[ci];
    if (!run) return null;
    if (pre && c.a > 0 && model?.layers[c.a - 1].spec.type === "relu") return { v: run.acts[c.a - 1], shape: model.layers[c.a - 1].outShape };
    const shape = c.a === 0 ? ([1, 28, 28] as const) : model!.layers[c.a - 1].outShape;
    return { v: run.acts[c.a], shape };
  };
  const toggleOff = (ci: number, ch: number) => {
    const L = cols[ci].a - 1;
    if (L < 0) return;
    setOff((o) => {
      const cur = o[L] ?? [];
      const next = cur.includes(ch) ? cur.filter((q) => q !== ch) : [...cur, ch];
      announce(`${cols[ci].label} filter ${ch + 1} switched ${cur.includes(ch) ? "on" : "off"}`);
      return { ...o, [L]: next };
    });
  };
  const nCh = (ci: number) => (cols[ci].a === 0 ? 1 : (model?.layers[cols[ci].a - 1].outShape[0] ?? 10));
  const onKey = (e: React.KeyboardEvent) => {
    const d: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (e.key === "Delete" || e.key === "x") {
      e.preventDefault();
      return toggleOff(sel.c, sel.ch);
    }
    if (!d[e.key]) return;
    e.preventDefault();
    // on phones the layout is transposed (layers are rows); arrows still move "along layer" / "between layers" visually
    const narrow = typeof window !== "undefined" && window.matchMedia("(max-width: 639px)").matches;
    const [dl, dc] = narrow ? [d[e.key][1], d[e.key][0]] : d[e.key];
    const c = Math.max(0, Math.min(cols.length - 1, sel.c + dl));
    const ch = Math.max(0, Math.min(nCh(c) - 1, (dl ? Math.min(sel.ch, nCh(c) - 1) : sel.ch + dc)));
    setSel({ c, ch });
    requestAnimationFrame(() => gridRef.current?.querySelector<HTMLButtonElement>(`[data-k="${c}-${ch}"]`)?.focus());
  };

  const selCol = cols[Math.min(sel.c, cols.length - 1)];
  const selLayer = selCol.a > 0 && model ? model.layers[selCol.a - 1] : null;
  // the conv layer that produced the selected map (for relu columns: the conv just before)
  const convIdx = selCol.a >= 2 && model && model.layers[selCol.a - 2]?.spec.type === "conv" ? selCol.a - 2 : -1;
  const convL = convIdx >= 0 && model ? model.layers[convIdx] : null;
  const selAct = colAct(Math.min(sel.c, cols.length - 1));
  const selHW = selAct ? selAct.shape[1] * selAct.shape[2] : 0;
  const selMax = selAct ? Math.max(...Array.from(selAct.v.subarray(sel.ch * selHW, (sel.ch + 1) * selHW))) : 0;

  const desc = !model
    ? "Loading the network."
    : !probs
      ? "The drawing pad is empty. Draw something or pick a preset."
      : `The network's top guess is ${SKETCH_LABELS[SKETCH_CLASSES[pred]]} with ${Math.round(probs[pred] * 100)}% confidence. Next: ${SKETCH_CLASSES.map((c, i) => [c, probs[i]] as const).sort((a, b) => b[1] - a[1]).slice(1, 3).map(([c, p]) => `${SKETCH_LABELS[c]} ${Math.round(p * 100)}%`).join(", ")}.${nOff ? ` ${nOff} filters switched off.` : ""}${rot || shift ? ` Drawing rotated ${rot}° and shifted ${shift} pixels.` : ""}`;

  return (
    <Frame title={title} desc={desc}>
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 sm:grid-cols-[minmax(0,15rem)_1fr]">
        <div>
          <DrawPad strokes={strokes} onChange={(s) => setStrokes(s)} label="Drawing pad. Draw with a finger or mouse; keyboard users can pick a preset drawing below." />
          <div className="mt-2 flex flex-wrap gap-2">
            <Button onClick={() => setStrokes([])}>Clear</Button>
            <Button onClick={() => setStrokes((s) => s.slice(0, -1))}>Undo</Button>
            <Button onClick={scribble}>Scribble</Button>
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5" role="group" aria-label="Preset drawings">
            {SKETCH_CLASSES.map((c) => (
              <button key={c} type="button" onClick={() => preset(c)} className="flex min-h-11 items-center gap-1 rounded-lg border border-line px-2 text-xs hover:border-accent" aria-label={`Draw a ${SKETCH_LABELS[c]}`}>
                <IconSvg strokes={ICON[c]} />
                <span className="hidden sm:inline">{SKETCH_LABELS[c]}</span>
              </button>
            ))}
          </div>
        </div>
        <div className="min-w-0" aria-live="off">
          {probs ? (
            <div className="mb-2 flex items-center gap-3">
              <span aria-hidden className="inline-block h-4 w-4 rounded-full bg-accent" />
              <p className="text-lg">
                {probs[pred] > 0.8 ? "I'm sure it's a " : probs[pred] > 0.5 ? "I think it's a " : "Hmm… maybe a "}
                <strong className="text-accent">{SKETCH_LABELS[SKETCH_CLASSES[pred]].toLowerCase()}</strong>
                <span className="font-mono text-sm text-muted"> {Math.round(probs[pred] * 100)}%</span>
              </p>
            </div>
          ) : (
            <p className="mb-2 text-muted">{err ? `Could not load the network: ${err}` : model ? "Draw something!" : "Loading the network (10 KB)…"}</p>
          )}
          <div className="space-y-1" {...lP.props}>
            {SKETCH_CLASSES.map((c, i) => (
              <div key={c} className="flex items-center gap-2 text-xs">
                <IconSvg strokes={ICON[c]} small />
                <span className="w-16 shrink-0">{SKETCH_LABELS[c]}</span>
                <span className="relative h-3 min-w-0 flex-1 overflow-hidden rounded bg-surface-2">
                  <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${(probs?.[i] ?? 0) * 100}%`, background: i === pred ? "var(--accent)" : "var(--link-2)", opacity: lP.on || i === pred ? 1 : 0.7 }} />
                </span>
                <span className="w-9 shrink-0 text-right font-mono tabular-nums">{probs ? Math.round(probs[i] * 100) : 0}%</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {transforms && (
        <div className="mt-3 flex flex-wrap gap-x-5 gap-y-2">
          <Slider label="Rotate" value={rot} min={-180} max={180} step={5} onChange={setRot} format={(v) => `${v}°`} />
          <Slider label="Shift →" value={shift} min={-10} max={10} onChange={setShift} format={(v) => `${v} px`} />
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted">
        <span>Layer by layer (orange = this filter fired here):</span>
        <Button pressed={pre} onClick={() => setPre((p) => !p)}>
          Before ReLU
        </Button>
        {nOff > 0 && <Button onClick={() => setOff({})}>Switch all filters back on ({nOff})</Button>}
      </div>
      <div className="mt-2 overflow-x-auto" tabIndex={-1}>
        <div ref={gridRef} role="group" aria-label="Activation maps. Arrow keys move between maps; X or Delete switches the selected filter off or on." onKeyDown={onKey} className="flex flex-col gap-2 sm:flex-row sm:gap-1.5" {...lM.props}>
          {cols.map((c, ci) => {
            const act = colAct(ci);
            const nc = act ? act.shape[0] : c.a === 0 ? 1 : 10;
            const hw = act ? act.shape[1] * act.shape[2] : 0;
            let scale = 1;
            if (act && c.a > 0) {
              scale = 1e-6;
              for (let q = 0; q < act.v.length; q++) scale = Math.max(scale, Math.abs(act.v[q]));
            }
            const L = c.a - 1;
            return (
              <div key={c.name} className="min-w-0 sm:flex-1">
                <p className="mb-1 truncate text-[11px] text-muted" title={c.label}>
                  {c.label}
                  {act && c.a > 0 ? <span className="font-mono"> {act.shape[1]}×{act.shape[2]}</span> : null}
                </p>
                <div className="flex flex-row flex-wrap gap-0.5 sm:flex-col sm:flex-nowrap">
                  {Array.from({ length: nc }, (_, ch) => {
                    const isSel = sel.c === ci && sel.ch === ch;
                    const isOff = (off[L] ?? []).includes(ch);
                    return (
                      <button
                        key={ch}
                        type="button"
                        data-k={`${ci}-${ch}`}
                        tabIndex={isSel ? 0 : -1}
                        aria-label={`${c.label}, ${c.a === 0 ? "the image" : `filter ${ch + 1}`}${isOff ? ", switched off" : ""}`}
                        aria-pressed={isSel}
                        onClick={() => setSel({ c: ci, ch })}
                        className="relative block w-[calc((100%-1.25rem)/10)] max-w-10 rounded-sm outline-offset-1 sm:w-full sm:max-w-16"
                        style={{ boxShadow: isSel ? "0 0 0 2px var(--link-3)" : "0 0 0 1px var(--line)" }}
                      >
                        <MapCanvas v={act ? act.v.subarray(ch * hw, (ch + 1) * hw) : null} n={act ? act.shape[1] : 28} mode={c.a === 0 ? "ink" : "signed"} scale={scale} className="block aspect-square w-full rounded-sm" style={c.a === 0 ? lIn.on ? { outline: "2px solid var(--link-1)" } : undefined : undefined} />
                        {isOff && <span className="absolute inset-0 flex items-center justify-center rounded-sm bg-surface/80 text-[10px] text-bad">off</span>}
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {model && selAct && (
        <div className="mt-3 rounded-xl border border-line p-3 text-sm">
          <div className="flex flex-wrap items-start gap-4">
            <div className="w-24 shrink-0">
              <MapCanvas v={selAct.v.subarray(sel.ch * selHW, (sel.ch + 1) * selHW)} n={selAct.shape[1]} mode={selCol.a === 0 ? "ink" : "signed"} scale={selCol.a === 0 ? 1 : Math.max(1e-6, ...Array.from(selAct.v).map(Math.abs))} className="aspect-square w-full rounded border border-line" />
            </div>
            <div className="min-w-0 flex-1 basis-60">
              <p className="font-medium">
                {selCol.label}
                {selCol.a > 0 && ` · filter ${sel.ch + 1}`} <span className="font-mono text-xs text-muted">{selAct.shape.join("×")}</span>
              </p>
              {selCol.a === 0 && <p className="text-muted">Your drawing, squeezed into 28×28 = 784 numbers between 0 (paper) and 1 (ink).</p>}
              {selLayer?.spec.type === "maxpool" && <p className="text-muted">Each pixel is the biggest value in a 2×2 window of the layer to its left: the same picture at half the size, keeping the strongest signals.</p>}
              {convL && (
                <>
                  <p className="text-muted">
                    Made by sliding {convL.inShape[0] === 1 ? "this 3×3 kernel" : `these ${convL.inShape[0]} kernels (one per map on the left), 3×3 each,`} over the previous layer, adding the products and the bias, then ReLU.
                    Strongest value here: <span className="font-mono">{fmt(selMax, 2)}</span>.
                  </p>
                  <div className="mt-2 flex flex-wrap gap-1" {...lK.props} aria-label={`Kernel weights of filter ${sel.ch + 1}`}>
                    {Array.from({ length: convL.inShape[0] }, (_, ci) => {
                      const k9 = convL.W!.subarray((sel.ch * convL.inShape[0] + ci) * 9, (sel.ch * convL.inShape[0] + ci + 1) * 9);
                      const sc = Math.max(1e-6, ...Array.from(convL.W!.subarray(sel.ch * convL.inShape[0] * 9, (sel.ch + 1) * convL.inShape[0] * 9)).map(Math.abs));
                      return <MapCanvas key={ci} v={k9} n={3} scale={sc} className="h-7 w-7 rounded-sm" style={{ boxShadow: lK.on ? "0 0 0 2px var(--link-3)" : "0 0 0 1px var(--link-3)" }} />;
                    })}
                    <span className="self-center font-mono text-xs text-muted">bias {fmt(convL.b![sel.ch], 2)}</span>
                  </div>
                </>
              )}
              {selCol.a > 0 && (
                <div className="mt-2">
                  <Button onClick={() => toggleOff(sel.c, sel.ch)}>{(off[selCol.a - 1] ?? []).includes(sel.ch) ? "Switch this filter back on" : "Switch this filter off"}</Button>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
      <p className="mt-2 text-xs text-muted">Layout idea from CNN Explainer (Wang et al. 2020, MIT). Network trained by MathMotion on doodles drawn by code.</p>
    </Frame>
  );
}

function IconSvg({ strokes, small }: { strokes: Stroke[]; small?: boolean }) {
  const s = small ? 14 : 18;
  return (
    <svg viewBox="0 0 1 1" width={s} height={s} aria-hidden className="shrink-0">
      {strokes.map((st, i) => (
        <polyline key={i} points={st.map((p) => p.join(",")).join(" ")} fill="none" stroke="currentColor" strokeWidth={0.08} strokeLinecap="round" strokeLinejoin="round" />
      ))}
    </svg>
  );
}

export const demo: DrawToCNNProps = { start: "star", transforms: true };
