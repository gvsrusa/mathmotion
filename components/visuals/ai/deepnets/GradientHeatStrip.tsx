"use client";
// @visual view
// @height 620
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeDataset, makeRng, type ActName, type Pt, type Rng } from "@/lib/ml/nn";
import { createDeepNet, deepAccuracy, deepBackward, deepForward, deepTrainEpoch, makeDeepOpt, toBatch, type DeepNet, type DeepOptState } from "@/lib/ml/deepnets";
import { Pills, Spark } from "../aiKit";
import { fmtPow, heatColor, useWidth, useWorkLoop } from "./parts";

export type GradientHeatStripProps = {
  /** Start training on load (not under reduced motion; default false). */
  autoplay?: boolean;
  /** One strip per activation, trained side by side on the same data (default ["sigmoid"]). With one strip an activation picker is shown. */
  acts?: ActName[];
  /** Hidden layers D (2–30, default 12). */
  depth?: number;
  /** Weight-size multiplier on the standard init (Xavier for sigmoid/tanh, He for ReLU); 1 = standard (default). */
  gain?: number;
  /** Show the weight-size slider (default false). */
  gainSlider?: boolean;
  seed?: number;
  title?: string;
  /**
   * on: "ratio" = log₁₀(first-layer gradient / last-layer gradient) of the first strip; "first" = log₁₀ of the
   * first layer's gradient; "loss" = training loss of the first strip; "depth"; "accuracy" = training accuracy of the
   * first strip (0–1).
   */
  task?: TaskSpec & { on?: "ratio" | "first" | "loss" | "depth" | "accuracy" };
};

const WIDTH = 12;
const ACT_LABEL: Record<string, string> = { sigmoid: "sigmoid", tanh: "tanh", relu: "ReLU", leaky: "leaky ReLU", gelu: "GELU", linear: "linear" };
const BASE_GAIN = (a: ActName) => (a === "relu" || a === "leaky" || a === "gelu" ? Math.SQRT2 : 1);

type Row = { act: ActName; net: DeepNet; opt: DeepOptState; rng: Rng; grad: number[]; loss: number[]; epoch: number; acc: number };
type RowView = { act: ActName; grad: number[]; loss: number[]; epoch: number; acc: number };

/** Mutable training state for the strips (kept outside React state; the component renders `view()` snapshots). */
class StripEngine {
  rows: Row[] = [];
  data: Pt[];
  full: ReturnType<typeof toBatch>;
  constructor(private seed: number, acts: ActName[], depth: number, gain: number) {
    this.data = makeDataset("circle", 200, 0.1, seed);
    this.full = toBatch(this.data);
    this.build(acts, depth, gain);
  }
  probe(net: DeepNet) {
    return deepBackward(net, deepForward(net, this.full.X, this.full.B, "train"), this.full.y);
  }
  build(acts: ActName[], D: number, g: number) {
    this.rows = acts.map((act) => {
      const net = createDeepNet({ inputs: 2, width: WIDTH, depth: D, act, init: "custom", gain: BASE_GAIN(act) * g, seed: this.seed });
      const p = this.probe(net);
      return { act, net, opt: makeDeepOpt("sgd", 0.1), rng: makeRng(this.seed * 31 + 7), grad: p.gradNorm, loss: [p.loss], epoch: 0, acc: deepAccuracy(net, this.data) };
    });
  }
  /** one epoch for every strip; false once all are done (400 epochs) */
  train(): boolean {
    let alive = false;
    for (const r of this.rows) {
      if (r.epoch >= 400) continue;
      alive = true;
      deepTrainEpoch(r.net, r.opt, this.data, 20, r.rng);
      r.epoch++;
    }
    return alive;
  }
  publish(): RowView[] {
    for (const r of this.rows) {
      const p = this.probe(r.net);
      r.grad = p.gradNorm;
      r.loss = [...r.loss, p.loss].slice(-400);
      r.acc = deepAccuracy(r.net, this.data);
    }
    return this.view();
  }
  view(): RowView[] {
    return this.rows.map(({ act, grad, loss, epoch, acc }) => ({ act, grad, loss, epoch, acc }));
  }
}

/**
 * GradientHeatStrip — how much "blame" (gradient) reaches each layer of a deep network. Every square is one layer
 * (input side on the left, output on the right) of a real 2→12→…→12→1 network learning the circle data set; its
 * glow is the size of the gradient ‖∂L/∂W‖ for that layer on a log scale, and an orange pulse runs backwards from the
 * output like a whisper passed down a line. With sigmoid the pulse fades to almost nothing (each layer multiplies the
 * message by σ′ ≤ ¼); with ReLU it arrives intact. Train (SGD, η = 0.1) and watch which strips actually learn; turn
 * the weight size up to make gradients explode (red). Links: "grad" (5 accent, the strip), "deriv" (2 green, the
 * per-layer factor readout), "depth" (3 yellow, depth slider), "loss" (1 blue, the loss sparkline).
 */
export function GradientHeatStrip({ autoplay = false, acts: acts0 = ["sigmoid"], depth: d0 = 12, gain: g0 = 1, gainSlider = false, seed = 1, title = "Who hears the message?", task }: GradientHeatStripProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [acts, setActs] = useState<ActName[]>(acts0);
  const [depth, setDepth] = useState(Math.max(2, Math.min(30, d0)));
  const [gain, setGain] = useState(g0);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [phase, setPhase] = useState(0);
  const [eng] = useState(() => new StripEngine(seed, acts, depth, gain));
  const [R, setR] = useState<RowView[]>(() => eng.view());
  const lG = useLink("grad");
  const lD = useLink("deriv");
  const lN = useLink("depth");
  const lL = useLink("loss");
  const rebuild = (as = acts, D = depth, g = gain) => {
    eng.build(as, D, g);
    setR(eng.view());
  };
  const publish = () => setR(eng.publish());
  useWorkLoop(playing, () => {
    const more = eng.train();
    if (!more) setPlaying(false);
    return more;
  }, publish, 1);
  // backward pulse: right (output) → left (input), one sweep every 1.8 s
  useRaf(!reduced, (dt) => setPhase((p) => (p + dt / 1.8) % 1));

  const jump = (n: number) => {
    for (let k = 0; k < n; k++) eng.train();
    publish();
  };

  const first = R[0];
  const L = first.grad.length; // D + 2
  const ratio = Math.log10(Math.max(1e-30, first.grad[0]) / Math.max(1e-30, first.grad[L - 2]));
  const value =
    task?.on === "first" ? Math.log10(Math.max(1e-30, first.grad[0])) : task?.on === "loss" ? first.loss.at(-1)! : task?.on === "depth" ? depth : task?.on === "accuracy" ? first.acc : ratio;
  const done = useTask(task, value);
  const perLayer = 10 ** (ratio / Math.max(1, L - 2));

  const [boxRef, W] = useWidth<HTMLDivElement>();
  const H = 92;
  const pad = 6;
  const cw = (W - 2 * pad) / L;
  const labelStep = Math.max(1, Math.ceil((L * 36) / W));
  const pulseX = W - pad - phase * (W - 2 * pad);
  const pulseCell = Math.max(0, Math.min(L - 1, Math.floor((pulseX - pad) / cw)));

  return (
    <Frame
      title={title}
      desc={R.map((r) => `${ACT_LABEL[r.act]}: epoch ${r.epoch}, loss ${fmt(r.loss.at(-1)!, 3)}, first-layer gradient ${fmtPow(r.grad[0])}, last hidden layer ${fmtPow(r.grad[L - 2])}.`).join(" ")}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing && !reduced} onToggle={() => (reduced ? jump(50) : setPlaying(!playing))} />
            <Button onClick={() => jump(10)}>+10 epochs</Button>
            <Button onClick={() => { setPlaying(false); rebuild(); }}>Reset</Button>
          </div>
          {acts0.length === 1 && (
            <Pills
              label="activation"
              value={acts[0]}
              options={(["sigmoid", "tanh", "relu"] as ActName[]).map((a) => ({ v: a, label: ACT_LABEL[a] }))}
              onChange={(a) => {
                setActs([a]);
                setPlaying(false);
                rebuild([a]);
                announce(`${ACT_LABEL[a]} network rebuilt.`);
              }}
            />
          )}
          <span {...lN.props} className="contents">
            <Slider
              label="layers"
              value={depth}
              min={2}
              max={30}
              onChange={(v) => {
                setDepth(v);
                setPlaying(false);
                rebuild(acts, v);
              }}
              color="var(--link-3)"
            />
          </span>
          {gainSlider && (
            <Slider
              label="weight size ×"
              value={gain}
              min={0.25}
              max={3}
              step={0.05}
              onChange={(v) => {
                setGain(v);
                setPlaying(false);
                rebuild(acts, depth, v);
              }}
              format={(v) => fmt(v, 2)}
            />
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="space-y-4" ref={boxRef}>
        {R.map((r, ri) => {
          const rr = Math.log10(Math.max(1e-30, r.grad[0]) / Math.max(1e-30, r.grad[L - 2]));
          return (
            <div key={`${r.act}${ri}`}>
              <div className="mb-1 flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
                <span className="font-semibold">
                  {ACT_LABEL[r.act]} · {depth} layers
                </span>
                <span className="font-mono text-xs tabular-nums text-muted">
                  epoch {r.epoch} · accuracy {Math.round(r.acc * 100)}%
                </span>
              </div>
              <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${ACT_LABEL[r.act]} gradient strip: first layer ${fmtPow(r.grad[0])}, last hidden layer ${fmtPow(r.grad[L - 2])}.`} {...lG.props}>
                {r.grad.map((g, l) => (
                  <rect key={l} x={pad + l * cw + 1} y={14} width={Math.max(1, cw - 2)} height={44} rx={Math.min(6, cw / 4)} fill={heatColor(g, -10, 0)} stroke={lG.on ? "var(--accent)" : "var(--line)"} strokeWidth={lG.on ? 1.5 : 0.8} />
                ))}
                {!reduced && (
                  <circle
                    cx={pulseX}
                    cy={36}
                    r={3 + 9 * Math.max(0, Math.min(1, (Math.log10(Math.max(1e-30, r.grad[pulseCell])) + 10) / 10))}
                    fill="var(--accent)"
                    opacity={0.25 + 0.75 * Math.max(0, Math.min(1, (Math.log10(Math.max(1e-30, r.grad[pulseCell])) + 10) / 10))}
                    style={{ filter: "blur(1px)" }}
                  />
                )}
                <text x={pad} y={10} fontSize={11} fill="var(--muted)">← input side</text>
                <text x={W - pad} y={10} fontSize={11} textAnchor="end" fill="var(--muted)">output side →</text>
                {r.grad.map((g, l) =>
                  (l % labelStep === 0 && L - 1 - l >= labelStep) || l === L - 1 ? (
                    <text key={l} x={pad + (l + 0.5) * cw} y={76} fontSize={12} textAnchor="middle" fill={g > 10 ** 1.5 ? "var(--bad)" : "var(--ink)"} className="font-mono">
                      {fmtPow(g)}
                    </text>
                  ) : null,
                )}
              </svg>
              <div className="mt-1 grid gap-3 sm:grid-cols-[1fr_12rem]">
                <p className="text-sm">
                  The first layer gets <b className="font-mono">{fmtPow(10 ** rr)}</b> of the push the last one gets
                  <span {...lD.props} style={{ color: "var(--link-2)", fontWeight: lD.on ? 700 : undefined }}>
                    {" "}
                    (×{fmt(10 ** (rr / Math.max(1, L - 2)), 2)} per layer)
                  </span>
                  .
                </p>
                <div {...lL.props} className="ml-auto w-full max-w-[12rem]" style={{ color: "var(--link-1)" }}>
                  <Spark a={r.loss} w={180} h={40} label={`Training loss, now ${fmt(r.loss.at(-1)!, 3)}`} />
                  <p className="text-right font-mono text-xs tabular-nums text-muted">loss {fmt(r.loss.at(-1)!, 3)}</p>
                </div>
              </div>
            </div>
          );
        })}
      </div>
      <p className="mt-2 text-xs text-muted">
        Colour = size of ∂L/∂W for that layer: pale = tiny, orange = healthy, red = exploding. Per-layer factor now {fmt(perLayer, 2)}.
      </p>
    </Frame>
  );
}

export const demo: GradientHeatStripProps = { acts: ["sigmoid", "relu"], depth: 12 };
