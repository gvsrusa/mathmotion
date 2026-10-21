"use client";
// @visual view
// @height 860
// Playground-style network view. Ideas from TensorFlow Playground (Apache-2.0, https://github.com/tensorflow/playground):
// neurons drawn as thumbnails of their own output over the plane, edge width = |weight|, edge colour = sign.
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { FEATURES, makeDataset, splitData, type ActName, type DatasetName, type Feature, type OptName, type Pt } from "@/lib/ml/nn";
import type { Snapshot } from "@/lib/ml/trainer";
import { useTrainer } from "./useTrainer";
import { CLASS_NAMES, Heatmap, PlaneGrid, PlanePoints, Pills, Spark, contourPath, paintGrid, useThemeRGB, type EditMode, type ThemeRGB } from "./aiKit";
import { DATASET_LABELS } from "./Dataset2D";

export type NetworkDiagramProps = {
  /** hidden layer widths (default [4, 2]); learners can add/remove layers (≤ 6) and neurons (≤ 8) unless `locked` */
  hidden?: number[];
  /** active input features (default ["x", "y"]); click an input to toggle it */
  features?: Feature[];
  /** input features offered (default all seven: x, y, x2, y2, xy, sinx, siny) */
  featureOptions?: Feature[];
  /** hidden activation (default "tanh") */
  activation?: ActName;
  lr?: number;
  optimizer?: OptName;
  /** regularization: "none" | "l1" | "l2" (default "none") and its rate λ (default 0.003) */
  regularization?: "none" | "l1" | "l2";
  rate?: number;
  dropout?: number;
  batch?: number;
  /** dataset preset (default "circle"), noise, size, seed, test fraction (default 0.3) */
  preset?: DatasetName;
  presets?: DatasetName[];
  points?: Pt[];
  noise?: number;
  n?: number;
  seed?: number;
  testFraction?: number;
  /** start training on mount (default false: the learner presses Play) */
  autoplay?: boolean;
  /** hide the architecture editors (layer/neuron/feature buttons) */
  locked?: boolean;
  /** neuron thumbnail resolution (default 20) */
  thumb?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "epoch", "loss" | "testLoss", "accuracy" | "testAccuracy" (0–1), "layers" (hidden layers),
   * "neurons" (total hidden neurons), "params" (weights + biases), "features" (active inputs).
   */
  task?: TaskSpec & { on?: "epoch" | "loss" | "testLoss" | "accuracy" | "testAccuracy" | "layers" | "neurons" | "params" | "features" };
};

const ALL_FEATURES: Feature[] = ["x", "y", "x2", "y2", "xy", "sinx", "siny"];
const LRS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3];
const ACTS: ActName[] = ["relu", "tanh", "sigmoid", "leaky", "gelu", "linear"];
const MAX_LAYERS = 6;
const MAX_NEURONS = 8;

type Focus = { l: number; i: number } | null; // l = column (0 = inputs), i = neuron index

/** Column geometry in canvas CSS pixels. */
function layout(cols: number[], W: number, H: number, node: number, labelW: number) {
  const n = cols.length;
  const padX = node / 2 + 6;
  const left = padX + labelW;
  const xs = cols.map((_, c) => left + ((W - left - padX) * c) / Math.max(1, n - 1));
  const gap = Math.min(node * 0.45, 14);
  const ys = cols.map((k) => {
    const total = k * node + (k - 1) * gap;
    const top = (H - total) / 2;
    return Array.from({ length: k }, (_, i) => top + i * (node + gap) + node / 2);
  });
  return { xs, ys };
}

/**
 * NetworkDiagram — the flagship "watch a network think" view (TensorFlow-Playground style, MathMotion look).
 * Columns of neurons: the inputs (x₁, x₂, x₁², …; click to switch a feature on/off), the hidden layers, and the
 * output. Every neuron is a live thumbnail of its own output over the plane, so you can see each layer build
 * curvier pieces out of straighter ones. Edges: width = |weight|, orange = positive, blue = negative; they
 * flow while training. Hover or Tab to a neuron to enlarge its picture in the big panel (Esc returns to the
 * output). ＋/− buttons add or remove layers and neurons. Training runs in a Web Worker at ~30 snapshots/s;
 * Step trains one epoch; reduced motion: no flow, Play jumps 100 epochs. The big panel shows the decision
 * heatmap, the p = ½ line and the data (filled = train, hollow = test; click to add points).
 * Links: "weights" (edges; thicker when linked), "neurons" (2 green, hidden-neuron rings), "output" (5 accent,
 * the output neuron + big panel), "inputs" (1 blue, the input column), "loss" (3 yellow, loss readout).
 */
export function NetworkDiagram(props: NetworkDiagramProps) {
  const {
    hidden: hidden0 = [4, 2], features: feat0 = ["x", "y"], featureOptions = ALL_FEATURES, activation: act0 = "tanh", lr: lr0 = 0.03, optimizer = "sgd",
    regularization: reg0 = "none", rate: rate0 = 0.003, dropout = 0, batch = 10, preset: preset0 = "circle", presets, points: given, noise: noise0 = 0.1, n = 200,
    seed = 1, testFraction = 0.3, autoplay = false, locked = false, thumb = 20, title = "A neural network, thinking out loud", task,
  } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [hidden, setHidden] = useState<number[]>(hidden0);
  const [features, setFeatures] = useState<Feature[]>(feat0);
  const [act, setAct] = useState<ActName>(act0);
  const [lr, setLr] = useState(lr0);
  const [reg, setReg] = useState(reg0);
  const [rate, setRate] = useState(rate0);
  const [preset, setPreset] = useState<DatasetName | null>(given ? null : preset0);
  const [noise, setNoise] = useState(noise0);
  const make = (p: DatasetName, nz: number) => splitData(makeDataset(p, n, nz, seed), testFraction, seed);
  const [data, setData] = useState(() => (given ? splitData(given, testFraction, seed) : make(preset0, noise0)));
  const [focus, setFocus] = useState<Focus>(null);
  const [mode, setMode] = useState<EditMode>("add");
  const [cls, setCls] = useState(1);
  const [showTest, setShowTest] = useState(true);
  const wL = useLink("weights");
  const nL = useLink("neurons");
  const oL = useLink("output");
  const iL = useLink("inputs");
  const lL = useLink("loss");

  const cfg = useMemo(
    () => ({ hidden, activation: act, lr, optimizer, features, l1: reg === "l1" ? rate : 0, l2: reg === "l2" ? rate : 0, dropout, batch, seed, classes: 2, grid: 50, neuronGrid: thumb, problem: "classification" as const }),
    [hidden, act, lr, optimizer, features, reg, rate, dropout, batch, seed, thumb],
  );
  const tr = useTrainer(cfg, data, { autoplay });
  const snap = tr.snap;
  // a snapshot belongs to the current architecture only if its sizes match
  const sizes = [features.length, ...hidden, 1];
  const fresh = snap && snap.sizes.join() === sizes.join() ? snap : null;

  // ---------- canvas
  const wrap = useRef<HTMLDivElement>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  const [W, setW] = useState(640);
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const node = W < 420 ? 28 : W < 600 ? 34 : 44;
  // input column shows every offered feature; edges only from active ones
  const cols = [featureOptions.length, ...hidden, 1];
  const maxK = Math.max(...cols);
  const H = Math.max(200, maxK * node + (maxK - 1) * Math.min(node * 0.45, 14) + 24);
  const labelW = W < 420 ? 0 : 44;
  const geo = layout(cols, W, H, node, labelW);
  const rgb = useThemeRGB();
  const flow = tr.playing && !reduced;

  useEffect(() => {
    const c = cv.current;
    const ctx = c?.getContext("2d");
    if (!c || !ctx) return;
    let raf = 0;
    const draw = (t: number) => {
      drawNet(ctx, c, { W, H, node, geo, cols, featureOptions, features, snap: fresh, rgb, focus, t: flow ? t : 0, flow, boostW: wL.on, ringN: nL.on, ringO: oL.on, ringI: iL.on });
      if (flow) raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }); // redraw after every render (snapshots arrive ~30 Hz); cheap: ≤ 60 small images + a few hundred curves

  // ---------- architecture editing
  const setLayers = (h: number[]) => {
    setHidden(h);
    setFocus(null);
    announce(`Hidden layers: ${h.length ? h.join(", ") : "none"}. Weights re-initialised.`);
  };
  const toggleFeature = (f: Feature) => {
    const on = features.includes(f);
    if (on && features.length === 1) return announce("At least one input is needed.");
    const next = on ? features.filter((q) => q !== f) : featureOptions.filter((q) => q === f || features.includes(q));
    setFeatures(next);
    announce(`${FEATURES[f].label} ${on ? "off" : "on"}.`);
  };

  // ---------- readouts
  const params = fresh?.params ?? 0;
  const tv: Record<string, number> = {
    epoch: fresh?.epoch ?? 0, loss: fresh?.trainLoss ?? NaN, testLoss: fresh?.testLoss ?? NaN, accuracy: fresh?.trainAcc ?? NaN, testAccuracy: fresh?.testAcc ?? NaN,
    layers: hidden.length, neurons: hidden.reduce((s, v) => s + v, 0), params, features: features.length,
  };
  const done = useTask(task, tv[task?.on ?? "testLoss"] ?? NaN);
  const big = focusMap(fresh, focus, featureOptions, features);
  const boundary = useMemo(() => (fresh?.grid.length === 2500 && !big ? contourPath(fresh.grid, 50, 0.5) : ""), [fresh, big]);
  const pct = (v: number) => (Number.isFinite(v) ? `${Math.round(v * 100)}%` : "–");
  const focusLabel = focus ? neuronName(focus, cols, featureOptions) : null;

  const desc =
    `Network ${sizes.join("–")} with ${act} activations, ${params} parameters. Epoch ${fresh?.epoch ?? 0}: training loss ${fmt(tv.loss, 3)}, test loss ${fmt(tv.testLoss, 3)}, ` +
    `test accuracy ${pct(tv.testAccuracy)}. Inputs: ${features.map((f) => FEATURES[f].label).join(", ")}.` +
    (focusLabel ? ` Showing ${focusLabel}.` : "") +
    (fresh?.diverged ? " The loss exploded: lower the learning rate." : "");

  const colX = (c: number) => `${(geo.xs[c] / W) * 100}%`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Pills label="Data" value={preset ?? ("" as DatasetName)} options={(presets ?? ["circle", "xor", "gauss", "spiral", "moons"]).map((v) => ({ v, label: DATASET_LABELS[v] }))} onChange={(p) => { setPreset(p); setData(make(p, noise)); }} />
          <Slider label="Noise" value={noise} min={0} max={0.5} step={0.05} onChange={(v) => { setNoise(v); if (preset) setData(make(preset, v)); }} />
          <Pills label="Learning rate" value={lr} options={LRS.map((v) => ({ v, label: String(v) }))} onChange={(v) => { setLr(v); announce(`Learning rate ${v}`); }} />
          <Pills label="Activation" value={act} options={ACTS.map((v) => ({ v, label: v }))} onChange={setAct} />
          <Pills label="Regularization" value={reg} options={[{ v: "none", label: "none" }, { v: "l1", label: "L1" }, { v: "l2", label: "L2" }]} onChange={setReg} />
          {reg !== "none" && <Pills label="λ" value={rate} options={[0.001, 0.003, 0.01, 0.03, 0.1].map((v) => ({ v, label: String(v) }))} onChange={setRate} />}
          <Pills label="Tool" value={mode} options={[{ v: "add", label: "＋ Add" }, { v: "erase", label: "✕ Erase" }]} onChange={setMode} />
          <Pills label="Class" value={cls} options={[0, 1].map((c) => ({ v: c, label: CLASS_NAMES[c] }))} onChange={setCls} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={tr.playing} onToggle={tr.toggle} />
        <Button onClick={() => tr.step(1)}>Step</Button>
        <Button onClick={() => { tr.reset(); announce("Weights re-initialised."); }}>↺ Reset</Button>
        <span className="font-mono text-sm tabular-nums text-muted">
          epoch <span className="text-ink">{String(fresh?.epoch ?? 0).padStart(4, "0")}</span>
        </span>
      </div>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        {/* ---- the network */}
        <div className="min-w-0">
          {!locked && (
            <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
              <span className="font-mono text-muted">{hidden.length} hidden layer{hidden.length === 1 ? "" : "s"}</span>
              <button type="button" disabled={hidden.length >= MAX_LAYERS} onClick={() => setLayers([...hidden, Math.min(MAX_NEURONS, hidden.at(-1) ?? 4)])} className="min-h-9 rounded-md border border-line px-2 hover:border-accent disabled:opacity-40">＋ layer</button>
              <button type="button" disabled={!hidden.length} onClick={() => setLayers(hidden.slice(0, -1))} className="min-h-9 rounded-md border border-line px-2 hover:border-accent disabled:opacity-40">− layer</button>
            </div>
          )}
          <div ref={wrap} className="relative w-full">
            {/* per-layer neuron buttons, aligned over each hidden column */}
            {!locked && (
              <div className="relative h-9 w-full" aria-label="Neurons per layer" role="group">
                {hidden.map((k, li) => (
                  <div key={li} className="absolute top-0 flex -translate-x-1/2 gap-0.5" style={{ left: colX(li + 1) }}>
                    <button type="button" aria-label={`Add a neuron to layer ${li + 1} (now ${k})`} disabled={k >= MAX_NEURONS} onClick={() => setLayers(hidden.map((v, j) => (j === li ? v + 1 : v)))} className="h-8 w-6 rounded border border-line text-sm leading-none hover:border-accent disabled:opacity-40 sm:w-7">＋</button>
                    <button type="button" aria-label={`Remove a neuron from layer ${li + 1} (now ${k})`} disabled={k <= 1} onClick={() => setLayers(hidden.map((v, j) => (j === li ? v - 1 : v)))} className="h-8 w-6 rounded border border-line text-sm leading-none hover:border-accent disabled:opacity-40 sm:w-7">−</button>
                  </div>
                ))}
              </div>
            )}
            <div className="relative w-full" style={{ height: H }} onMouseLeave={() => setFocus(null)}>
              <canvas ref={cv} aria-hidden className="absolute inset-0 h-full w-full font-mono" />
              {/* focusable / hoverable neuron hit areas */}
              {cols.map((k, c) =>
                Array.from({ length: k }, (_, i) => {
                  const isIn = c === 0;
                  const f = isIn ? featureOptions[i] : null;
                  const name = neuronName({ l: c, i }, cols, featureOptions);
                  const active = !isIn || features.includes(f!);
                  return (
                    <button
                      key={`${c}-${i}`}
                      type="button"
                      aria-label={isIn ? `${name}: ${active ? "on" : "off"}. Press to toggle; focus to enlarge.` : `${name}. Focus to enlarge its picture.`}
                      aria-pressed={isIn ? active : undefined}
                      onMouseEnter={() => setFocus({ l: c, i })}
                      onFocus={() => setFocus({ l: c, i })}
                      onBlur={() => setFocus(null)}
                      onKeyDown={(e) => e.key === "Escape" && setFocus(null)}
                      onClick={() => (isIn && !locked ? toggleFeature(f!) : setFocus({ l: c, i }))}
                      className="absolute rounded-md outline-offset-2 focus-visible:outline-2 focus-visible:outline-accent"
                      style={{ left: geo.xs[c] - node / 2, top: geo.ys[c][i] - node / 2, width: node, height: node }}
                    />
                  );
                }),
              )}
            </div>
            <div className="relative mt-1 h-5 w-full font-mono text-[10px] text-muted sm:text-xs" aria-hidden>
              {cols.map((_, c) => (
                <span key={c} className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: colX(c) }}>
                  {c === 0 ? "in" : c === cols.length - 1 ? "out" : `L${c}`}
                </span>
              ))}
            </div>
          </div>
          <p className="mt-2 text-xs text-muted">
            Edge width = |weight|; <span style={{ color: "var(--accent)" }}>orange +</span>, <span style={{ color: "var(--link-1)" }}>blue −</span>. Each square is that neuron&apos;s output over the plane.
          </p>
        </div>

        {/* ---- output panel */}
        <div className="min-w-0">
          <p className="mb-1 flex items-baseline justify-between font-mono text-xs">
            <span style={{ color: big ? "var(--link-2)" : "var(--accent)" }}>{focusLabel ?? "output: the decision"}</span>
            <span className="text-muted">{fresh?.params ?? 0} params</span>
          </p>
          <div {...oL.props} className="relative mx-auto aspect-square w-full max-w-md overflow-hidden rounded-xl border bg-surface-2" style={{ borderColor: oL.on || !big ? "var(--accent)" : "var(--link-2)" }}>
            {big ? (
              <Heatmap grid={big.grid} n={big.n} mode={big.mode} className="absolute inset-0 h-full w-full" strength={0.85} />
            ) : (
              <Heatmap grid={fresh?.grid ?? null} n={50} mode="binary" className="absolute inset-0 h-full w-full" />
            )}
            <PlanePoints
              points={data.train}
              test={showTest ? data.test : []}
              editable
              mode={mode}
              activeClass={cls}
              classes={2}
              onChange={(p) => { setData((d) => ({ ...d, train: p })); setPreset(null); }}
              onClass={setCls}
              label="Training points"
              r={5}
            >
              <PlaneGrid ticks={false} />
              {boundary && <path d={boundary} fill="none" stroke="var(--ink)" strokeWidth={2} strokeOpacity={0.85} strokeLinecap="round" />}
            </PlanePoints>
            {fresh?.diverged && <p className="absolute inset-x-3 top-3 rounded-lg border border-bad bg-surface px-3 py-2 text-sm text-bad">Loss exploded. Lower the learning rate, then Reset.</p>}
          </div>
          <dl className="mt-3 grid grid-cols-4 gap-x-2 gap-y-1 font-mono text-xs">
            <dt className="text-muted" {...lL.props}>train loss</dt>
            <dd className="text-right tabular-nums" style={{ color: "var(--link-3)" }}>{fmt(tv.loss, 3)}</dd>
            <dt className="text-muted">test loss</dt>
            <dd className="text-right tabular-nums" style={{ color: "var(--link-3)" }}>{fmt(tv.testLoss, 3)}</dd>
            <dt className="text-muted">train acc</dt>
            <dd className="text-right tabular-nums">{pct(tv.accuracy)}</dd>
            <dt className="text-muted">test acc</dt>
            <dd className="text-right tabular-nums">{pct(tv.testAccuracy)}</dd>
          </dl>
          {fresh && fresh.history.length > 1 && (
            <div className="mt-2">
              <Spark a={fresh.history.map((h) => h.train)} b={fresh.history.map((h) => h.test)} w={240} h={48} label={`Loss over ${fresh.epoch} epochs: train ${fmt(tv.loss, 3)}, test ${fmt(tv.testLoss, 3)}`} />
            </div>
          )}
          <div className="mt-2">
            <Button pressed={showTest} onClick={() => setShowTest((s) => !s)}>Show test data</Button>
          </div>
        </div>
      </div>
    </Frame>
  );
}

function neuronName(f: NonNullable<Focus>, cols: number[], featureOptions: Feature[]) {
  if (f.l === 0) return `input ${FEATURES[featureOptions[f.i]].label}`;
  if (f.l === cols.length - 1) return "output neuron";
  return `layer ${f.l}, neuron ${f.i + 1}`;
}

/** The map to show enlarged for a focused neuron (null = show the decision). */
function focusMap(s: Snapshot | null, f: Focus, opts: Feature[], features: Feature[]) {
  if (!f) return null;
  if (f.l === 0) return { grid: inputMap(opts[f.i], 40), n: 40, mode: "activation" as const }; // exact, so inactive inputs preview too
  if (!s || !s.mapN) return null;
  const idx = features.length + s.sizes.slice(1, f.l).reduce((a, v) => a + v, 0) + f.i;
  const m = s.maps[idx];
  if (!m) return null;
  return { grid: m, n: s.mapN, mode: f.l === s.sizes.length - 1 ? ("binary" as const) : ("activation" as const) };
}

type DrawOpts = {
  W: number; H: number; node: number; geo: { xs: number[]; ys: number[][] }; cols: number[]; featureOptions: Feature[]; features: Feature[];
  snap: Snapshot | null; rgb: ThemeRGB; focus: Focus; t: number; flow: boolean; boostW: boolean; ringN: boolean; ringO: boolean; ringI: boolean;
};

/** An input feature's map over the plane (exact; cached). */
const inputCache = new Map<string, Float32Array>();
function inputMap(f: Feature, n: number) {
  const key = `${f}:${n}`;
  let g = inputCache.get(key);
  if (!g) {
    g = new Float32Array(n * n);
    const fn = FEATURES[f].f;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) g[j * n + i] = fn(-1 + (2 * (i + 0.5)) / n, 1 - (2 * (j + 0.5)) / n);
    inputCache.set(key, g);
  }
  return g;
}

const css = (c: [number, number, number], a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const thumbCache = new Map<number, { c: HTMLCanvasElement; img: ImageData }>();
function thumbCanvas(n: number) {
  let e = thumbCache.get(n);
  if (!e) {
    const c = document.createElement("canvas");
    c.width = n;
    c.height = n;
    e = { c, img: c.getContext("2d")!.createImageData(n, n) };
    thumbCache.set(n, e);
  }
  return e;
}

function drawNet(ctx: CanvasRenderingContext2D, c: HTMLCanvasElement, o: DrawOpts) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (c.width !== Math.round(o.W * dpr) || c.height !== Math.round(o.H * dpr)) {
    c.width = Math.round(o.W * dpr);
    c.height = Math.round(o.H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const mono = getComputedStyle(c).fontFamily || "monospace";
  ctx.clearRect(0, 0, o.W, o.H);
  const { xs, ys } = o.geo;
  const half = o.node / 2;
  const s = o.snap;
  const pos = o.rgb["--accent"];
  const neg = o.rgb["--link-1"];
  const ink = o.rgb["--ink"];
  const activeIdx = o.featureOptions.map((f) => o.features.indexOf(f)); // column-0 row → input index (−1 = off)

  // edges
  if (s) {
    for (let l = 0; l < s.W.length; l++) {
      const nin = s.sizes[l];
      const nout = s.sizes[l + 1];
      const srcRows = l === 0 ? activeIdx.map((a, row) => [a, row] as const).filter(([a]) => a >= 0) : Array.from({ length: nin }, (_, i) => [i, i] as const);
      for (let oI = 0; oI < nout; oI++)
        for (const [i, row] of srcRows) {
          const w = s.W[l][oI * nin + i];
          const x0 = xs[l] + half;
          const y0 = ys[l][row];
          const x1 = xs[l + 1] - half;
          const y1 = ys[l + 1][oI];
          const hot = o.focus && ((o.focus.l === l + 1 && o.focus.i === oI) || (o.focus.l === l && o.focus.i === row));
          const aw = Math.abs(w);
          ctx.lineWidth = Math.max(0.4, Math.min(o.boostW ? 9 : 7, aw * (o.boostW ? 3 : 2.2)));
          ctx.strokeStyle = css(w >= 0 ? pos : neg, o.focus && !hot ? 0.12 : Math.min(0.95, 0.25 + aw * 0.45));
          if (o.flow) {
            ctx.setLineDash([3, 5]);
            ctx.lineDashOffset = -(o.t / 40) * Math.sign(w || 1);
          } else ctx.setLineDash([]);
          const mx = (x0 + x1) / 2;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.bezierCurveTo(mx, y0, mx, y1, x1, y1);
          ctx.stroke();
        }
    }
    ctx.setLineDash([]);
  }

  // neurons
  const n = s?.mapN ?? 0;
  let u = 0; // index into s.maps (inputs first: active features in order)
  for (let col = 0; col < o.cols.length; col++) {
    for (let i = 0; i < o.cols[col]; i++) {
      const x = xs[col] - half;
      const y = ys[col][i] - half;
      const isIn = col === 0;
      const isOut = col === o.cols.length - 1;
      const active = !isIn || activeIdx[i] >= 0;
      let map: Float32Array | null = null;
      if (isIn) map = inputMap(o.featureOptions[i], 24);
      else if (s && n) map = s.maps[o.features.length + u++] ?? null;
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(x, y, o.node, o.node, 5);
      ctx.clip();
      if (map) {
        const t = thumbCanvas(isIn ? 24 : n);
        paintGrid(t.img.data, map, isOut ? "binary" : "activation", o.rgb, 0.9);
        t.c.getContext("2d")!.putImageData(t.img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.globalAlpha = active ? 1 : 0.25;
        ctx.drawImage(t.c, x, y, o.node, o.node);
        ctx.globalAlpha = 1;
      } else {
        ctx.fillStyle = css(o.rgb["--surface"]);
        ctx.fillRect(x, y, o.node, o.node);
      }
      ctx.restore();
      const focused = o.focus && o.focus.l === col && o.focus.i === i;
      const ring = (isIn && o.ringI) || (!isIn && !isOut && o.ringN) || (isOut && o.ringO);
      ctx.lineWidth = focused ? 3 : ring ? 2.5 : 1;
      ctx.strokeStyle = focused ? css(pos) : ring ? css(isIn ? neg : isOut ? pos : o.rgb["--link-2"]) : css(ink, active ? 0.45 : 0.18);
      ctx.beginPath();
      ctx.roundRect(x, y, o.node, o.node, 5);
      ctx.stroke();
      // bias tick (small square, sign colour), Playground-style
      if (s && !isIn) {
        const bv = s.b[col - 1][i];
        ctx.fillStyle = css(bv >= 0 ? pos : neg, Math.min(1, 0.3 + Math.abs(bv)));
        ctx.fillRect(x - 5, y + o.node - 5, 5, 5);
      }
      if (isIn) {
        ctx.fillStyle = css(ink, active ? 0.9 : 0.4);
        ctx.font = `${Math.max(10, Math.round(o.node * 0.28))}px ${mono}`;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const lab = FEATURES[o.featureOptions[i]].label;
        if (xs[0] - half > 30) ctx.fillText(lab, x - 6, y + half);
        else {
          // narrow screens: label inside the thumbnail, on a dark band
          ctx.fillStyle = css(o.rgb["--surface"], 0.75);
          ctx.fillRect(x + 1, y + o.node - 11, o.node - 2, 10);
          ctx.fillStyle = css(ink, active ? 0.95 : 0.5);
          ctx.font = `8px ${mono}`;
          ctx.textAlign = "center";
          ctx.fillText(lab, x + half, y + o.node - 6);
        }
      }
    }
  }
}

export const demo: NetworkDiagramProps = { preset: "circle", hidden: [4, 2], features: ["x", "y"], activation: "tanh", lr: 0.03 };
