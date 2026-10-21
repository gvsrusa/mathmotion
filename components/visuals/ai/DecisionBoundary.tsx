"use client";
// @visual view
// @height 720
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { gridPoint, knnGrid, knnVotes, makeDataset, splitData, type ActName, type DatasetName, type Feature, type OptName, type Pt } from "@/lib/ml/nn";
import type { Snapshot } from "@/lib/ml/trainer";
import { useTrainer } from "./useTrainer";
import { CLASS_NAMES, Heatmap, PlaneGrid, PlanePoints, Pills, Spark, contourPath, type EditMode, type HeatMode } from "./aiKit";
import { DATASET_LABELS } from "./Dataset2D";

type Control = "preset" | "noise" | "lr" | "activation" | "k" | "weights" | "regularization" | "tool" | "test";

export type DecisionBoundaryProps = {
  /** "mlp" = a network trained live in a Web Worker (hidden: [] makes it logistic regression);
   *  "knn" = k-nearest neighbours; "linear" = a fixed linear classifier σ(w₁x₁ + w₂x₂ + b) with sliders. Default "mlp". */
  model?: "mlp" | "knn" | "linear";
  /** mlp: hidden layer widths (default [6, 4]); [] = logistic regression */
  hidden?: number[];
  /** mlp: hidden activation relu | leaky | tanh | sigmoid | gelu | linear (default "tanh") */
  activation?: ActName;
  /** mlp: learning rate (default 0.03) and optimizer sgd | momentum | adam (default "adam") */
  lr?: number;
  optimizer?: OptName;
  /** mlp: input features x, y, x2, y2, xy, sinx, siny (default ["x","y"]) */
  features?: Feature[];
  l1?: number;
  l2?: number;
  dropout?: number;
  /** start training immediately (default true; never under reduced motion) */
  autoplay?: boolean;
  /** knn: neighbours (default 5) */
  k?: number;
  /** linear: starting weights and bias */
  w?: [number, number];
  b?: number;
  /** data: preset, explicit points, size, noise, seed, classes (2–5), test fraction (default 0.3; hollow circles) */
  preset?: DatasetName;
  presets?: DatasetName[];
  points?: Pt[];
  n?: number;
  noise?: number;
  seed?: number;
  classes?: number;
  testFraction?: number;
  /** let the learner add/drag/erase training points (default true) */
  editable?: boolean;
  /** which control groups to show (default depends on model) */
  controls?: Control[];
  title?: string;
  /**
   * Visual exercise. `on`: "accuracy" | "testAccuracy" (0–1), "loss" | "testLoss", "epoch", "k", "w1" | "w2" | "b",
   * "points" (training points).
   */
  task?: TaskSpec & { on?: "accuracy" | "testAccuracy" | "loss" | "testLoss" | "epoch" | "k" | "w1" | "w2" | "b" | "points" };
};

const LRS = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3];
const ACTS: ActName[] = ["relu", "tanh", "sigmoid", "leaky", "gelu", "linear"];
const sig = (z: number) => 1 / (1 + Math.exp(-z));

/**
 * DecisionBoundary — what a classifier "thinks" about every spot on the plane. A 50×50 prediction grid is
 * painted as a heatmap (blue = class 0, orange = class 1, stronger = more confident; several classes use
 * their own colours) with the crisp p = ½ boundary line, and the data on top (filled = training, hollow =
 * test). Model "mlp" trains live in a Web Worker (Play / Step / Reset; reduced motion jumps 100 epochs);
 * "knn" re-votes instantly as you drag points or change k; "linear" is σ(w₁x₁ + w₂x₂ + b) with sliders.
 * Points: drag / click to add (Tool: Add or Erase); keyboard as in Dataset2D.
 * Links: "boundary" (5 accent, the p = ½ line), "class-a" (1 blue), "class-b" (5 accent), "loss" (3 yellow, loss readout),
 * "weights" (2 green, the w/b sliders or k).
 */
export function DecisionBoundary(props: DecisionBoundaryProps) {
  const {
    model = "mlp", hidden = [6, 4], activation: act0 = "tanh", lr: lr0 = 0.03, optimizer = "adam", features = ["x", "y"], l1 = 0, l2: l20 = 0, dropout = 0,
    autoplay = true, k: k0 = 5, w: w0 = [3, -3], b: b0 = 0, preset: preset0 = "circle", presets, points: given, n = 160, noise: noise0 = 0.1, seed = 1, classes = 2,
    testFraction = model === "mlp" ? 0.3 : 0, editable = true, title, task,
  } = props;
  const controls = props.controls ?? (model === "mlp" ? ["preset", "lr", "activation", "tool"] : model === "knn" ? ["preset", "k", "tool"] : ["weights", "tool"]);
  const announce = useAnnounce();
  const [preset, setPreset] = useState<DatasetName | null>(given ? null : preset0);
  const [noise, setNoise] = useState(noise0);
  const [lr, setLr] = useState(lr0);
  const [act, setAct] = useState<ActName>(act0);
  const [l2, setL2] = useState(l20);
  const [k, setK] = useState(k0);
  const [w, setW] = useState<[number, number]>(w0);
  const [b, setB] = useState(b0);
  const [mode, setMode] = useState<EditMode>("add");
  const [cls, setCls] = useState(1);
  const [showTest, setShowTest] = useState(true);
  const nCls = preset === "blobs" ? Math.max(3, classes) : classes;
  const make = (p: DatasetName, nz: number) => splitData(makeDataset(p, n, nz, seed, nCls), testFraction, seed);
  const [data, setData] = useState(() => (given ? splitData(given, testFraction, seed) : make(preset0, noise0)));
  const bL = useLink("boundary");
  const lL = useLink("loss");
  const wL = useLink("weights");

  const cfg = useMemo(
    () => ({ hidden, activation: act, lr, optimizer, features, l1, l2, dropout, seed, classes: nCls, grid: 50, problem: "classification" as const }),
    [hidden, act, lr, optimizer, features, l1, l2, dropout, seed, nCls],
  );
  const tr = useTrainer(model === "mlp" ? cfg : { ...cfg, grid: 0, hidden: [] }, model === "mlp" ? data : { train: [], test: [] }, { autoplay: model === "mlp" && autoplay });

  // instant models (main thread)
  const local = useMemo(() => {
    if (model === "knn") return knnGrid(data.train, 50, k, nCls);
    if (model === "linear") {
      const g = new Float32Array(2500);
      for (let j = 0; j < 50; j++) for (let i = 0; i < 50; i++) {
        const [x, y] = gridPoint(i, j, 50);
        g[j * 50 + i] = sig(w[0] * x + w[1] * y + b);
      }
      return g;
    }
    return null;
  }, [model, data.train, k, nCls, w, b]);

  const snap: Snapshot | null = model === "mlp" ? tr.snap : null;
  const grid = model === "mlp" ? (snap?.gridN === 50 ? snap.grid : null) : local;
  const heat: HeatMode = nCls > 2 ? "multiclass" : "binary";
  const boundary = useMemo(() => (grid && heat === "binary" ? contourPath(grid, 50, 0.5) : ""), [grid, heat]);

  // accuracy for the instant models
  const predictLocal = (p: Pt) => {
    if (model === "knn") {
      const v = knnVotes(data.train.filter((q) => q !== p), p.x, p.y, k, nCls);
      return v.indexOf(Math.max(...v));
    }
    return sig(w[0] * p.x + w[1] * p.y + b) > 0.5 ? 1 : 0;
  };
  const accLocal = (ps: Pt[]) => (ps.length ? ps.filter((p) => predictLocal(p) === p.label).length / ps.length : NaN);
  const acc = model === "mlp" ? (snap?.trainAcc ?? NaN) : accLocal(data.train);
  const testAcc = model === "mlp" ? (snap?.testAcc ?? NaN) : accLocal(data.test);
  const loss = snap?.trainLoss ?? NaN;
  const testLoss = snap?.testLoss ?? NaN;
  const tv: Record<string, number> = { accuracy: acc, testAccuracy: testAcc, loss, testLoss, epoch: snap?.epoch ?? 0, k, w1: w[0], w2: w[1], b, points: data.train.length };
  const done = useTask(task, tv[task?.on ?? "accuracy"] ?? NaN);

  const setPreset2 = (p: DatasetName) => {
    setPreset(p);
    setData(make(p, noise));
    announce(`${DATASET_LABELS[p]} dataset`);
  };
  const pct = (v: number) => (Number.isFinite(v) ? `${Math.round(v * 100)}%` : "–");

  const desc =
    `${model === "mlp" ? `Network ${[features.length, ...hidden, nCls > 2 ? nCls : 1].join("-")} (${act}), epoch ${snap?.epoch ?? 0}, training loss ${fmt(loss, 3)}` : model === "knn" ? `k-nearest neighbours with k = ${k}` : `Linear classifier w = (${fmt(w[0])}, ${fmt(w[1])}), b = ${fmt(b)}`}. ` +
    `Training accuracy ${pct(acc)}${data.test.length ? `, test accuracy ${pct(testAcc)}` : ""}. ${data.train.length} training points.` +
    (snap?.diverged ? " The loss exploded: the learning rate is too high." : "");

  const has = (c: Control) => controls.includes(c);
  return (
    <Frame
      title={title ?? (model === "knn" ? "k-nearest neighbours: the plane votes" : model === "linear" ? "A linear classifier draws one straight line" : "Decision boundary, learned live")}
      desc={desc}
      controls={
        <>
          {has("preset") && <Pills label="Data" value={preset ?? ("" as DatasetName)} options={(presets ?? ["circle", "xor", "gauss", "moons", "spiral", "blobs"]).map((v) => ({ v, label: DATASET_LABELS[v] }))} onChange={setPreset2} />}
          {has("noise") && <Slider label="Noise" value={noise} min={0} max={0.5} step={0.05} onChange={(v) => { setNoise(v); if (preset) setData(make(preset, v)); }} />}
          {has("lr") && model === "mlp" && <Pills label="Learning rate" value={lr} options={LRS.map((v) => ({ v, label: String(v) }))} onChange={(v) => { setLr(v); announce(`Learning rate ${v}`); }} />}
          {has("activation") && model === "mlp" && <Pills label="Activation" value={act} options={ACTS.map((v) => ({ v, label: v }))} onChange={setAct} />}
          {has("regularization") && model === "mlp" && <Slider label="L2 λ" value={l2} min={0} max={0.1} step={0.005} onChange={setL2} format={(v) => fmt(v, 3)} />}
          {has("k") && model === "knn" && <Slider label="k" value={k} min={1} max={Math.max(1, Math.min(51, data.train.length))} onChange={setK} color="var(--link-2)" />}
          {has("weights") && model === "linear" && (
            <>
              <Slider label="w₁" value={w[0]} min={-6} max={6} step={0.1} onChange={(v) => setW([v, w[1]])} format={(v) => fmt(v)} color="var(--link-2)" />
              <Slider label="w₂" value={w[1]} min={-6} max={6} step={0.1} onChange={(v) => setW([w[0], v])} format={(v) => fmt(v)} color="var(--link-2)" />
              <Slider label="b" value={b} min={-4} max={4} step={0.1} onChange={setB} format={(v) => fmt(v)} color="var(--link-2)" />
            </>
          )}
          {has("tool") && editable && (
            <>
              <Pills label="Tool" value={mode} options={[{ v: "add", label: "＋ Add" }, { v: "erase", label: "✕ Erase" }]} onChange={setMode} />
              <Pills label="Class" value={cls} options={Array.from({ length: nCls }, (_, c) => ({ v: c, label: CLASS_NAMES[c] }))} onChange={setCls} />
            </>
          )}
          {data.test.length > 0 && <Button pressed={showTest} onClick={() => setShowTest((s) => !s)}>Test points</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {model === "mlp" && (
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <PlayButton playing={tr.playing} onToggle={tr.toggle} />
          <Button onClick={() => tr.step(1)}>Step</Button>
          <Button onClick={() => tr.reset()}>↺ Reset</Button>
          <span className="font-mono text-sm tabular-nums text-muted">epoch <span className="text-ink">{snap?.epoch ?? 0}</span></span>
        </div>
      )}
      <div className="grid gap-4 sm:grid-cols-[minmax(0,1fr)_12rem]">
        <div className="relative mx-auto aspect-square w-full max-w-lg overflow-hidden rounded-xl border border-line bg-surface-2">
          <Heatmap grid={grid} n={50} mode={heat} className="absolute inset-0 h-full w-full" />
          <PlanePoints
            points={data.train}
            test={showTest ? data.test : []}
            editable={editable}
            mode={mode}
            activeClass={cls}
            classes={nCls}
            onChange={(p) => { setData((d) => ({ ...d, train: p })); setPreset(null); }}
            onClass={setCls}
            label="Training points"
            r={5.5}
          >
            <PlaneGrid ticks={false} />
            {boundary && <path d={boundary} {...bL.props} fill="none" stroke="var(--ink)" strokeWidth={bL.on ? 4 : 2} strokeOpacity={0.85} strokeLinecap="round" />}
          </PlanePoints>
          {snap?.diverged && (
            <p className="absolute inset-x-3 top-3 rounded-lg border border-bad bg-surface px-3 py-2 text-sm text-bad">Loss exploded to ∞. Lower the learning rate and press Reset.</p>
          )}
        </div>
        <div className="space-y-3 text-sm">
          {model === "mlp" && (
            <dl className="grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-xs">
              <dt className="text-muted">epoch</dt>
              <dd className="text-right tabular-nums">{snap?.epoch ?? 0}</dd>
              <dt className="text-muted" {...lL.props} style={{ color: lL.on ? "var(--link-3)" : undefined }}>train loss</dt>
              <dd className="text-right tabular-nums" style={{ color: "var(--link-3)" }}>{fmt(loss, 3)}</dd>
              <dt className="text-muted">test loss</dt>
              <dd className="text-right tabular-nums">{fmt(testLoss, 3)}</dd>
              <dt className="text-muted">train acc</dt>
              <dd className="text-right tabular-nums">{pct(acc)}</dd>
              <dt className="text-muted">test acc</dt>
              <dd className="text-right tabular-nums">{pct(testAcc)}</dd>
            </dl>
          )}
          {model === "mlp" && snap && snap.history.length > 1 && (
            <div>
              <p className="mb-1 text-xs text-muted">loss (<span style={{ color: "var(--accent)" }}>train</span>, <span style={{ color: "var(--link-1)" }}>test</span>)</p>
              <Spark a={snap.history.map((h) => h.train)} b={snap.history.map((h) => h.test)} label={`Loss curve over ${snap.epoch} epochs`} />
            </div>
          )}
          {model !== "mlp" && (
            <dl className="grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-xs" {...wL.props}>
              {model === "knn" ? (
                <>
                  <dt className="text-muted">k</dt>
                  <dd className="text-right" style={{ color: "var(--link-2)" }}>{k}</dd>
                </>
              ) : (
                <>
                  <dt className="text-muted">rule</dt>
                  <dd className="text-right" style={{ color: "var(--link-2)" }}>{fmt(w[0])}x₁ {w[1] < 0 ? "−" : "+"} {fmt(Math.abs(w[1]))}x₂ {b < 0 ? "−" : "+"} {fmt(Math.abs(b))}</dd>
                </>
              )}
              <dt className="text-muted">train acc</dt>
              <dd className="text-right">{pct(acc)}</dd>
              {data.test.length > 0 && (
                <>
                  <dt className="text-muted">test acc</dt>
                  <dd className="text-right">{pct(testAcc)}</dd>
                </>
              )}
            </dl>
          )}
          <p className="text-xs text-muted">
            Filled dots train the model{data.test.length ? "; hollow ones are held-out test data it never sees" : ""}. The line is where the model is 50/50.
          </p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: DecisionBoundaryProps = { model: "mlp", preset: "circle", hidden: [4, 2], activation: "tanh", lr: 0.03 };
