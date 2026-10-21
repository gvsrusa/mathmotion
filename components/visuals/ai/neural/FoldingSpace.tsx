"use client";
// @visual view
// @height 820
// Idea after Chris Olah, "Neural Networks, Manifolds, and Topology" (2014, colah.github.io): watch each layer of a
// narrow network bend the plane. Rebuilt from scratch on lib/ml/nn.ts + the shared trainer worker.
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeDataset, predict, splitData, type ActName, type DatasetName, type Net } from "@/lib/ml/nn";
import { foldPoint, halfPlanePoly, lineInRect, outputLine, type Layers } from "@/lib/ml/neural";
import { useTrainer } from "../useTrainer";
import { Pills, classColor } from "../aiKit";
import { DATASET_LABELS } from "../Dataset2D";

export type FoldingSpaceProps = {
  /** dataset (default "moons"); offered presets (default moons, xor, gauss, circle, spiral) */
  preset?: DatasetName;
  presets?: DatasetName[];
  /** hidden layers, each exactly 2 neurons wide so every layer is a picture of the plane (default 2; 1–4) */
  layers?: number;
  /** hidden activation: tanh (smooth bending, default), relu (folds half the plane flat), leaky */
  activation?: "tanh" | "relu" | "leaky";
  lr?: number;
  /** L2 weight decay (default 0.003: keeps weights moderate so the folds stay visible instead of saturating) */
  l2?: number;
  noise?: number;
  seed?: number;
  /** start training on mount (default true; never under reduced motion) */
  autoplay?: boolean;
  /** starting stage t (0 = input plane … layers = last hidden layer; default = layers) */
  stage?: number;
  /** show the architecture pickers (default true) */
  pickers?: boolean;
  title?: string;
  /** Visual exercise. `on`: "accuracy" (training accuracy 0–1), "stage" (the t slider), "layers", "epoch". */
  task?: TaskSpec & { on?: "accuracy" | "stage" | "layers" | "epoch" };
};

const GL = 15; // grid lines per direction
const GS = 28; // samples per grid line
const CELLS = 14;
const ACT_LABEL: Record<string, string> = { tanh: "tanh", relu: "ReLU", leaky: "leaky ReLU" };

/**
 * FoldingSpace — how a network untangles data, one layer at a time. A network whose hidden layers are all 2 neurons
 * wide trains live (Web Worker); its input plane is drawn as a chequered sheet, each square coloured by the class the
 * network gives it, with the data on top. Drag the stage slider (or press Fold) to push the whole sheet through the
 * network: every layer first stretches, turns and shifts it (W h + b, a straight-line map) and then squashes it with
 * the activation (tanh bends it into a square; ReLU folds everything negative flat onto an edge). At the last stage
 * the output neuron is a straight line (accent): if the layers did their job, it splits the classes cleanly. "Break it":
 * the circle data can never be untangled by width-2 layers (a tanh layer cannot tear the sheet, and the blue disc stays
 * surrounded). Links: "sheet" (1 blue, the grid), "layer" (2 green, the stage slider), "line" (5 accent, the output
 * line), "squash" (4 pink, the activation stage label).
 */
export function FoldingSpace(props: FoldingSpaceProps) {
  const {
    preset: p0 = "moons", presets = ["moons", "xor", "gauss", "circle", "spiral"], layers: L0 = 2, activation: a0 = "tanh", lr = 0.03, l2 = 0.003, noise = 0.05, seed = 1,
    autoplay = true, stage, pickers = true, title = "Watch a network fold space", task,
  } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [preset, setPreset] = useState<DatasetName>(p0);
  const [depth, setDepth] = useState(Math.max(1, Math.min(4, L0)));
  const [act, setAct] = useState<"tanh" | "relu" | "leaky">(a0);
  const [t, setT] = useState(stage ?? Math.max(1, Math.min(4, L0)));
  const [folding, setFolding] = useState(false);
  const sheetL = useLink("sheet");
  const layerL = useLink("layer");
  const lineL = useLink("line");
  const sqL = useLink("squash");

  const data = useMemo(() => splitData(makeDataset(preset, 200, noise, seed), 0, seed), [preset, noise, seed]);
  const cfg = useMemo(
    () => ({ hidden: Array(depth).fill(2), activation: act as ActName, features: ["x" as const, "y" as const], lr, l2, optimizer: "adam" as const, batch: 10, seed, grid: 0, neuronGrid: 0, speed: 1, maxEpochs: 3000 }),
    [depth, act, lr, l2, seed],
  );
  const tr = useTrainer(cfg, data, { autoplay });
  const s = tr.snap && tr.snap.sizes.join() === [2, ...Array(depth).fill(2), 1].join() ? tr.snap : null;
  const net: Layers | null = useMemo(() => (s ? { W: s.W, b: s.b, sizes: s.sizes, acts: s.acts } : null), [s]);
  const tt = Math.min(t, depth);

  useRaf(folding, (dt) => {
    const nt = tt + dt / 1.6;
    if (nt >= depth) {
      setT(depth);
      setFolding(false);
    } else setT(nt);
  });
  const fold = () => {
    if (reduced) {
      setT(depth);
      return announce("Showing the last layer.");
    }
    setT(0);
    setFolding(true);
  };

  // ---- geometry at stage tt
  const geo = useMemo(() => {
    if (!net) return null;
    const P = (x: number, y: number) => foldPoint(net, [x, y], tt);
    const lines: [number, number][][] = [];
    for (let k = 0; k < GL; k++) {
      const c = -1 + (2 * k) / (GL - 1);
      lines.push(Array.from({ length: GS }, (_, i) => P(-1 + (2 * i) / (GS - 1), c)));
      lines.push(Array.from({ length: GS }, (_, i) => P(c, -1 + (2 * i) / (GS - 1))));
    }
    const corner: [number, number][][] = Array.from({ length: CELLS + 1 }, (_, j) => Array.from({ length: CELLS + 1 }, (_, i) => P(-1 + (2 * i) / CELLS, -1 + (2 * j) / CELLS)));
    const cells: { pts: [number, number][]; p: number }[] = [];
    for (let j = 0; j < CELLS; j++)
      for (let i = 0; i < CELLS; i++) {
        const cx = -1 + (2 * (i + 0.5)) / CELLS;
        const cy = -1 + (2 * (j + 0.5)) / CELLS;
        cells.push({ pts: [corner[j][i], corner[j][i + 1], corner[j + 1][i + 1], corner[j + 1][i]], p: predict(net as unknown as Net, [cx, cy])[0] });
      }
    const dots = data.train.map((q) => ({ at: P(q.x, q.y), label: q.label }));
    // fit a square view around everything
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const ln of lines) for (const [x, y] of ln) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const span = Math.max(x1 - x0, y1 - y0, 0.2) * 1.12;
    const cx = (x0 + x1) / 2;
    const cy = (y0 + y1) / 2;
    const box = { x0: cx - span / 2, x1: cx + span / 2, y0: cy - span / 2, y1: cy + span / 2 };
    return { lines, cells, dots, box };
  }, [net, tt, data]);

  const acc = s?.trainAcc ?? NaN;
  const tv: Record<string, number> = { accuracy: acc, stage: tt, layers: depth, epoch: s?.epoch ?? 0 };
  const done = useTask(task, tv[task?.on ?? "accuracy"]);

  const V = 400;
  const X = (x: number) => (geo ? ((x - geo.box.x0) / (geo.box.x1 - geo.box.x0)) * V : 0);
  const Y = (y: number) => (geo ? V - ((y - geo.box.y0) / (geo.box.y1 - geo.box.y0)) * V : 0);
  const atEnd = tt >= depth - 1e-6;
  const out = net && atEnd ? outputLine(net) : null;
  const seg = out && geo ? lineInRect(out, geo.box.x0, geo.box.x1, geo.box.y0, geo.box.y1) : null;
  const side = out && geo ? halfPlaneInRect(out, geo.box) : [];

  const layer = Math.min(depth, Math.floor(tt + 1e-9));
  const frac = tt - layer;
  const phase =
    tt <= 1e-6 ? "the input plane" :
    atEnd ? `after layer ${depth}: one straight line decides` :
    frac < 1e-6 ? `after layer ${layer}` :
    frac < 0.5 ? `layer ${layer + 1}: stretch, turn, shift (W·h + b)` : `layer ${layer + 1}: squash (${ACT_LABEL[act]})`;
  const squashing = !atEnd && frac >= 0.5;
  const untangled = Number.isFinite(acc) && acc >= 0.98;

  return (
    <Frame
      title={title}
      desc={`A ${depth}-layer, width-2 ${ACT_LABEL[act]} network on ${DATASET_LABELS[preset]} data, epoch ${s?.epoch ?? 0}, training accuracy ${Number.isFinite(acc) ? Math.round(acc * 100) : 0}%. Showing ${phase}.${untangled ? " The classes are untangled." : ""}`}
      controls={
        <>
          {pickers && <Pills label="Data" value={preset} options={presets.map((v) => ({ v, label: DATASET_LABELS[v] }))} onChange={(v) => { setPreset(v); announce(`${DATASET_LABELS[v]} data`); }} />}
          {pickers && <Pills label="Layers" value={depth} options={[1, 2, 3, 4].map((v) => ({ v, label: String(v) }))} onChange={(v) => { setDepth(v); setT(v); announce(`${v} hidden layers of 2 neurons`); }} />}
          {pickers && <Pills label="Activation" value={act} options={(["tanh", "relu", "leaky"] as const).map((v) => ({ v, label: ACT_LABEL[v] }))} onChange={(v) => { setAct(v); announce(ACT_LABEL[v]); }} />}
          <span {...layerL.props} className="flex min-w-0 flex-1 basis-56">
            <Slider label="stage" value={tt} min={0} max={depth} step={0.05} onChange={(v) => { setFolding(false); setT(v); }} format={(v) => (v === 0 ? "input" : `${fmt(v, 2)}`)} color="var(--link-2)" />
          </span>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Button onClick={fold} pressed={folding}>▶ Fold</Button>
        <PlayButton playing={tr.playing} onToggle={tr.toggle} />
        <Button onClick={() => { tr.reset(); announce("New random weights."); }}>↺ Reset</Button>
        <span className="font-mono text-sm tabular-nums text-muted">
          epoch <span className="text-ink">{s?.epoch ?? 0}</span> · accuracy{" "}
          <span style={{ color: untangled ? "var(--ok)" : "var(--ink)" }}>{Number.isFinite(acc) ? `${Math.round(acc * 100)}%` : "–"}</span>
        </span>
      </div>
      <p className="mb-1 font-mono text-xs" {...(squashing ? sqL.props : {})} style={{ color: squashing ? "var(--link-4)" : atEnd ? "var(--accent)" : "var(--link-2)" }} aria-live="polite">
        {phase}
      </p>
      <div className="relative mx-auto aspect-square w-full max-w-md overflow-hidden rounded-xl border border-line bg-surface-2">
        <svg viewBox={`0 0 ${V} ${V}`} className="absolute inset-0 h-full w-full" role="img" aria-label={`The data plane at stage: ${phase}`}>
          {geo && (
            <>
              {geo.cells.map((c, k) => (
                <polygon key={k} points={c.pts.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(" ")} fill={classColor(c.p >= 0.5 ? 1 : 0)} fillOpacity={0.06 + 0.3 * Math.min(1, Math.abs(c.p - 0.5) * 2)} />
              ))}
              {side.length > 2 && atEnd && <polygon points={side.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(" ")} fill="var(--accent)" fillOpacity={0.06} />}
              <g {...sheetL.props}>
                {geo.lines.map((ln, k) => (
                  <path key={k} d={ln.map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join("")} fill="none" stroke="var(--ink)" strokeOpacity={sheetL.on ? 0.6 : 0.28} strokeWidth={sheetL.on ? 1.6 : 1} />
                ))}
              </g>
              {geo.dots.map((d, k) => (
                <circle key={k} cx={X(d.at[0])} cy={Y(d.at[1])} r={3.6} fill={classColor(d.label)} stroke="var(--surface)" strokeWidth={0.8} />
              ))}
              {seg && <line x1={X(seg[0][0])} y1={Y(seg[0][1])} x2={X(seg[1][0])} y2={Y(seg[1][1])} stroke="var(--accent)" strokeWidth={lineL.on ? 6 : 4} strokeLinecap="round" {...lineL.props} />}
            </>
          )}
        </svg>
        {untangled && atEnd && <p className="absolute inset-x-3 bottom-3 rounded-lg border border-ok bg-surface px-3 py-1.5 text-center text-sm text-ok">Untangled! One straight line splits them.</p>}
        {!untangled && preset === "circle" && (s?.epoch ?? 0) > 400 && atEnd && (
          <p className="absolute inset-x-3 bottom-3 rounded-lg border border-bad bg-surface px-3 py-1.5 text-center text-sm text-bad">Stuck: two neurons per layer cannot pull the blue disc out of the orange ring.</p>
        )}
      </div>
    </Frame>
  );
}

/** The orange side of the output line inside the view box (polygon in data coordinates). */
function halfPlaneInRect(m: ReturnType<typeof outputLine>, b: { x0: number; x1: number; y0: number; y1: number }) {
  // shift/scale the rectangle to [−1, 1]², reuse halfPlanePoly, map back
  const cx = (b.x0 + b.x1) / 2;
  const cy = (b.y0 + b.y1) / 2;
  const r = (b.x1 - b.x0) / 2;
  const mm = { w: [m.w[0] * r, m.w[1] * r] as [number, number], b: m.b + m.w[0] * cx + m.w[1] * cy };
  return halfPlanePoly(mm, 1).map(([x, y]) => [cx + x * r, cy + y * r] as [number, number]);
}

export const demo: FoldingSpaceProps = { preset: "moons", layers: 2 };
