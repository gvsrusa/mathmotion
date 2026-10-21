"use client";
// @visual view
// @height 860
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeDataset, makeRng, randn, type Pt, type Rng } from "@/lib/ml/nn";
import { createDeepNet, deepLoss, deepTrainEpoch, makeDeepOpt, meanStd, normalize, type DeepNet, type DeepOptState, type NormKind } from "@/lib/ml/deepnets";
import { Pills } from "../aiKit";
import { LineChart } from "../training/parts";
import { useWidth, useWorkLoop } from "./parts";

export type NormRecenterProps = {
  /** Start training on load (not under reduced motion; default false). */
  autoplay?: boolean;
  /** Starting view: "raw", "batch" (BatchNorm) or "layer" (LayerNorm). Default "raw". */
  mode?: "raw" | "batch" | "layer";
  /** Starting batch size (1, 2, 4, 8, 16 or 32; default 8). */
  batch?: number;
  /** Show the γ and β sliders (default false). */
  affine?: boolean;
  /** Show the live training race (no norm vs BatchNorm vs LayerNorm) below (default true). */
  race?: boolean;
  title?: string;
  /**
   * on: "batch" (batch size); "mode" (0 raw, 1 BatchNorm, 2 LayerNorm); "laneMean" / "laneStd" (mean / std of
   * neuron 1 across the batch as drawn); "bnLaneStd" (the same std, counted only in the BatchNorm view); "bnLoss" / "lnLoss" / "plainLoss" (latest loss of each racing network, counted from epoch 20 on).
   */
  task?: TaskSpec & { on?: "batch" | "mode" | "laneMean" | "laneStd" | "bnLaneStd" | "bnLoss" | "lnLoss" | "plainLoss" };
};

const SIZES = [1, 2, 4, 8, 16, 32];
const C = 4;
const MU = [4, -2, 1, 7];
const SD = [2.5, 0.6, 1.2, 1.5];
const MODE_LABEL = { raw: "raw", batch: "BatchNorm", layer: "LayerNorm" } as const;
const SAMPLE_COLORS = ["var(--accent)", "var(--link-1)", "var(--link-2)", "var(--link-4)", "var(--link-3)"];

/** Draw 32 samples × 4 neurons; each sample also has its own overall offset (some inputs are just "louder"). */
function drawSamples(seed: number, keep?: number[]): number[] {
  const r = makeRng(seed);
  const out: number[] = [];
  for (let i = 0; i < 32; i++) {
    const off = randn(r) * 1.5;
    for (let j = 0; j < C; j++) out.push(MU[j] + SD[j] * randn(r) + off);
  }
  if (keep) for (let j = 0; j < C; j++) out[j] = keep[j];
  return out;
}

type RaceRow = { norm: NormKind; net: DeepNet; opt: DeepOptState; rng: Rng; loss: number[]; epoch: number };
const NORMS: NormKind[] = ["none", "batch", "layer"];
const RACE_LABEL: Record<NormKind, string> = { none: "no norm", batch: "BatchNorm", layer: "LayerNorm" };
const RACE_COLOR: Record<NormKind, string> = { none: "var(--muted)", batch: "var(--link-1)", layer: "var(--accent)" };

/** Three identical 10-layer ReLU nets with too-big initial weights (gain 2.5), differing only in normalisation. */
class RaceEngine {
  rows: RaceRow[] = [];
  data: Pt[] = makeDataset("circle", 200, 0.05, 1);
  batch = 8;
  reset(batch: number) {
    this.batch = batch;
    this.rows = NORMS.map((norm) => {
      const net = createDeepNet({ inputs: 2, width: 16, depth: 10, act: "relu", init: "custom", gain: 2.5, norm, seed: 2 });
      return { norm, net, opt: makeDeepOpt("momentum", 0.01), rng: makeRng(3), loss: [deepLoss(net, this.data)], epoch: 0 };
    });
  }
  train(): boolean {
    let alive = false;
    for (const r of this.rows) {
      if (r.epoch >= 120) continue;
      alive = true;
      deepTrainEpoch(r.net, r.opt, this.data, this.batch, r.rng);
      r.epoch++;
      const l = deepLoss(r.net, this.data);
      r.loss.push(Number.isFinite(l) ? Math.min(l, 10) : 10);
    }
    return alive;
  }
  view() {
    return this.rows.map((r) => ({ norm: r.norm, loss: r.loss.slice(), epoch: r.epoch }));
  }
}

/**
 * NormRecenter — BatchNorm vs LayerNorm as "grading on a curve". Top: a batch of inputs (one dot per input per neuron,
 * one lane per neuron) with wildly different centres and spreads. BatchNorm re-centres every lane over the batch
 * (each neuron's values get mean 0, spread 1); LayerNorm re-centres every input across its own neurons (the
 * highlighted input's four dots get mean 0, spread 1). The dots glide to their new places. Batch size 1 breaks
 * BatchNorm: every value becomes exactly 0. "New batch-mates" redraws everyone except the highlighted input: its
 * BatchNorm output changes, its LayerNorm output does not. Bottom (race): three real 10-layer ReLU networks with
 * badly scaled initial weights train on the circle data with the chosen batch size; loss is measured in inference
 * mode (BatchNorm uses its running averages). Links: "mu" (1 blue, mean markers), "sigma" (4 pink, spread bars),
 * "xhat" (5 accent, the normalised dots), "gamma" (2 green, γ/β readout), "batch" (3 yellow, batch size).
 */
export function NormRecenter({ autoplay = false, mode: m0 = "raw", batch: b0 = 8, affine = false, race = true, title = "Grading on a curve", task }: NormRecenterProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [mode, setMode] = useState<"raw" | "batch" | "layer">(m0);
  const [B, setB] = useState(SIZES.includes(b0) ? b0 : 8);
  const [seed, setSeed] = useState(4);
  const [mates, setMates] = useState(0);
  const [gamma, setGamma] = useState(1);
  const [beta, setBeta] = useState(0);
  const [sel, setSel] = useState(0);
  const base = useMemo(() => drawSamples(seed), [seed]);
  const vals = useMemo(() => (mates ? drawSamples(seed * 97 + mates, base.slice(0, C)) : base), [base, seed, mates]);

  // target positions of the B×C dots
  const target = useMemo(() => {
    const x = Float32Array.from(vals.slice(0, B * C));
    if (mode === "raw") return Array.from(x);
    const { xhat } = normalize(x, B, C, mode);
    return Array.from(xhat, (v) => gamma * v + beta);
  }, [vals, B, mode, gamma, beta]);
  const [anim, setAnim] = useState<{ from: number[]; to: number[]; t: number }>({ from: target, to: target, t: 1 });
  if (anim.to !== target) {
    // a new target: start gliding from wherever the dots are now (new dots appear in place)
    const ease = (t: number) => t * t * (3 - 2 * t);
    const cur = anim.to.map((v, i) => anim.from[i] + (v - anim.from[i]) * ease(anim.t));
    setAnim({ from: target.map((v, i) => (i < cur.length ? cur[i] : v)), to: target, t: reduced ? 1 : 0 });
  }
  useRaf(anim.t < 1, (dt) => setAnim((a) => ({ ...a, t: Math.min(1, a.t + dt / 0.7) })));
  const e = anim.t * anim.t * (3 - 2 * anim.t);
  const pos = anim.to.map((v, i) => (anim.from[i] ?? v) + (v - (anim.from[i] ?? v)) * e);

  // race
  const [eng] = useState(() => {
    const r = new RaceEngine();
    r.reset(SIZES.includes(b0) ? b0 : 8);
    return r;
  });
  const [rv, setRv] = useState(() => eng.view());
  const [playing, setPlaying] = useState(autoplay && !reduced);
  useWorkLoop(race && playing, () => {
    const more = eng.train();
    if (!more) setPlaying(false);
    return more;
  }, () => setRv(eng.view()), 1, 9);

  const lMu = useLink("mu");
  const lSg = useLink("sigma");
  const lX = useLink("xhat");
  const lGa = useLink("gamma");
  const lB = useLink("batch");

  const setBatch = (b: number) => {
    setB(b);
    setSel((s) => Math.min(s, b - 1));
    setPlaying(false);
    eng.reset(b);
    setRv(eng.view());
    announce(b === 1 && mode === "batch" ? "Batch of one: BatchNorm turns every value into exactly 0." : `Batch size ${b}.`);
  };

  const lane = (j: number) => Array.from({ length: B }, (_, i) => pos[i * C + j]);
  const lane0 = meanStd(lane(0));
  const selRow = Array.from({ length: C }, (_, j) => pos[sel * C + j]);
  const selStats = meanStd(selRow);
  // race losses only count once a run has trained 20 epochs (the badly scaled start is high for everyone)
  const last = (k: NormKind) => {
    const r = rv.find((x) => x.norm === k);
    return r && r.epoch >= 20 ? r.loss.at(-1)! : NaN;
  };
  const value =
    task?.on === "batch" ? B : task?.on === "mode" ? ["raw", "batch", "layer"].indexOf(mode) : task?.on === "laneMean" ? lane0.mean : task?.on === "laneStd" ? lane0.std : task?.on === "bnLaneStd" ? (mode === "batch" && anim.t >= 1 ? lane0.std : NaN) : task?.on === "bnLoss" ? last("batch") : task?.on === "lnLoss" ? last("layer") : task?.on === "plainLoss" ? last("none") : B;
  const done = useTask(task, value);

  const [boxRef, W] = useWidth<HTMLDivElement>();
  const laneH = 46;
  const top = 20;
  const H = top + C * laneH + 24;
  const X0 = -8;
  const X1 = 12;
  const sx = (v: number) => 30 + ((Math.max(X0, Math.min(X1, v)) - X0) / (X1 - X0)) * (W - 40);
  const ly = (j: number) => top + j * laneH + laneH / 2;
  const bOut = (() => {
    const x = Float32Array.from(vals.slice(0, B * C));
    return normalize(x, B, C, "batch").xhat[0];
  })();
  const lOut = normalize(Float32Array.from(vals.slice(0, C)), 1, C, "layer").xhat[0];

  return (
    <Frame
      title={title}
      desc={`${MODE_LABEL[mode]} view, batch of ${B}. Neuron 1 across the batch: mean ${fmt(lane0.mean, 2)}, spread ${fmt(lane0.std, 2)}. Highlighted input: mean ${fmt(selStats.mean, 2)}, spread ${fmt(selStats.std, 2)} across its neurons.`}
      controls={
        <>
          <Pills
            label="view"
            value={mode}
            options={(["raw", "batch", "layer"] as const).map((k) => ({ v: k, label: MODE_LABEL[k] }))}
            onChange={(k) => {
              setMode(k);
              announce(k === "batch" ? "BatchNorm: every neuron's lane re-centred over the batch." : k === "layer" ? "LayerNorm: every input re-centred across its own neurons." : "Raw values.");
            }}
          />
          <span {...lB.props} className="contents">
            <Pills label="batch size" value={B} options={SIZES.map((s) => ({ v: s, label: String(s) }))} onChange={setBatch} />
          </span>
          <Button onClick={() => setMates((m) => m + 1)}>New batch-mates</Button>
          <Button onClick={() => { setSeed((s) => s + 1); setMates(0); }}>New batch</Button>
          {affine && mode !== "raw" && (
            <>
              <Slider label="γ (stretch)" value={gamma} min={0.2} max={3} step={0.05} onChange={setGamma} format={(v) => fmt(v, 2)} color="var(--link-2)" />
              <Slider label="β (shift)" value={beta} min={-4} max={4} step={0.1} onChange={setBeta} format={(v) => fmt(v, 1)} color="var(--link-2)" />
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={boxRef}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="group" aria-label={`Strip plot of ${B} inputs across ${C} neurons, ${MODE_LABEL[mode]} view`}>
          {[-6, -3, 0, 3, 6, 9].map((t) => (
            <g key={t}>
              <line x1={sx(t)} x2={sx(t)} y1={top - 4} y2={H - 22} stroke="var(--line)" strokeWidth={t === 0 ? 1.4 : 0.6} />
              <text x={sx(t)} y={H - 6} fontSize={12} textAnchor="middle" fill="var(--muted)" className="font-mono">
                {t}
              </text>
            </g>
          ))}
          {Array.from({ length: C }, (_, j) => {
            const v = lane(j);
            const ms = meanStd(v);
            return (
              <g key={j}>
                <text x={4} y={ly(j) + 4} fontSize={12} fill="var(--muted)">n{j + 1}</text>
                <line x1={30} x2={W - 10} y1={ly(j)} y2={ly(j)} stroke="var(--line)" strokeWidth={0.5} />
                {mode !== "layer" && (
                  <>
                    <g {...lSg.props}>
                      <rect x={sx(ms.mean - ms.std)} y={ly(j) - 15} width={Math.max(1, sx(ms.mean + ms.std) - sx(ms.mean - ms.std))} height={30} rx={6} fill="var(--link-4)" fillOpacity={lSg.on ? 0.3 : 0.14} />
                    </g>
                    <g {...lMu.props}>
                      <line x1={sx(ms.mean)} x2={sx(ms.mean)} y1={ly(j) - 18} y2={ly(j) + 18} stroke="var(--link-1)" strokeWidth={lMu.on ? 4 : 2.5} />
                    </g>
                  </>
                )}
              </g>
            );
          })}
          {mode === "layer" && (
            <>
              <g {...lSg.props}>
                <rect x={sx(selStats.mean - selStats.std)} y={top} width={Math.max(1, sx(selStats.mean + selStats.std) - sx(selStats.mean - selStats.std))} height={C * laneH} rx={8} fill="var(--link-4)" fillOpacity={lSg.on ? 0.25 : 0.1} />
              </g>
              <g {...lMu.props}>
                <line x1={sx(selStats.mean)} x2={sx(selStats.mean)} y1={top} y2={top + C * laneH} stroke="var(--link-1)" strokeWidth={lMu.on ? 4 : 2.5} strokeDasharray="6 4" />
              </g>
            </>
          )}
          <polyline points={selRow.map((v, j) => `${sx(v)},${ly(j)}`).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={2} strokeOpacity={0.7} />
          <g {...lX.props}>
            {Array.from({ length: B }, (_, i) =>
              Array.from({ length: C }, (_, j) => {
                const isSel = i === sel;
                const jitter = (((i * 37) % 11) - 5) * 1.6;
                return (
                  <circle
                    key={`${i}-${j}`}
                    cx={sx(pos[i * C + j])}
                    cy={ly(j) + (isSel ? 0 : jitter)}
                    r={isSel ? 7 : 5}
                    fill={isSel ? "var(--accent)" : SAMPLE_COLORS[1 + (i % 4)]}
                    fillOpacity={isSel ? 1 : lX.on ? 0.95 : 0.7}
                    stroke="var(--surface)"
                    strokeWidth={isSel ? 2 : 1}
                    onClick={() => setSel(i)}
                    className="cursor-pointer"
                  />
                );
              }),
            )}
          </g>
        </svg>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
        <label className="flex items-center gap-2">
          highlighted input
          <select value={sel} onChange={(ev) => setSel(Number(ev.target.value))} className="min-h-9 rounded-md border border-line bg-surface px-2">
            {Array.from({ length: B }, (_, i) => (
              <option key={i} value={i}>
                #{i + 1}
              </option>
            ))}
          </select>
        </label>
        <span className="font-mono tabular-nums">
          input #1, neuron 1 →{" "}
          <span style={{ color: "var(--link-1)" }}>BatchNorm {fmt(bOut, 2)}</span> ·{" "}
          <span style={{ color: "var(--accent)" }}>LayerNorm {fmt(lOut, 2)}</span>
        </span>
        {affine && mode !== "raw" && (
          <span {...lGa.props} className="font-mono" style={{ color: "var(--link-2)", fontWeight: lGa.on ? 700 : undefined }}>
            y = {fmt(gamma, 2)}·x̂ + {fmt(beta, 1)}
          </span>
        )}
      </div>
      {B === 1 && mode === "batch" && <p className="mt-1 text-sm text-bad">A batch of one: every value equals its own average, so BatchNorm outputs 0 for everything. The input is erased.</p>}
      {race && (
        <div className="mt-4 border-t border-line pt-3">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
            <p className="text-sm font-semibold">Race: 10-layer ReLU nets, weights 2.5× too big, batch size {B}</p>
            <div className="flex gap-2">
              <PlayButton playing={playing && !reduced} onToggle={() => {
                if (reduced) {
                  for (let k = 0; k < 40; k++) eng.train();
                  setRv(eng.view());
                } else setPlaying(!playing);
              }} />
              <Button onClick={() => { setPlaying(false); eng.reset(B); setRv(eng.view()); }}>Reset</Button>
            </div>
          </div>
          <div className="mx-auto max-w-xl">
          <LineChart
            label={`Loss per epoch: ${rv.map((r) => `${RACE_LABEL[r.norm]} ${fmt(r.loss.at(-1)!, 3)}`).join(", ")}`}
            series={rv.map((r) => ({ label: `${RACE_LABEL[r.norm]} ${fmt(r.loss.at(-1)!, 3)}`, pts: r.loss, color: RACE_COLOR[r.norm], dash: r.norm === "none" ? "4 3" : undefined }))}
            xMax={Math.max(10, ...rv.map((r) => r.loss.length - 1))}
            yMin={0}
            yMax={Math.min(10, Math.max(1, ...rv.flatMap((r) => r.loss)))}
            xLabel="epoch"
            yLabel="loss"
            height={150}
          />
          </div>
        </div>
      )}
    </Frame>
  );
}

export const demo: NormRecenterProps = { mode: "batch", batch: 8 };
