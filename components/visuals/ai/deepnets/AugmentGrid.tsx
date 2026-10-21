"use client";
// @visual view
// @height 900
import { useState } from "react";
import { Button, Frame, PlayButton, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { createNet, forward, makeOptimizer, makeRng, type Net, type OptState, type Rng } from "@/lib/ml/nn";
import { IMG, SHAPE_SETS, imageAccuracy, imageEpoch, makeShapes, type AugOps, type ShapeSample } from "@/lib/ml/deepnets";
import { Pills } from "../aiKit";
import { LineChart } from "../training/parts";
import { PixelTile, useWorkLoop } from "./parts";

type OpKey = "shift" | "rotate" | "ink" | "flip" | "noise";

export type AugmentGridProps = {
  /** Start training on load (not under reduced motion; default false). */
  autoplay?: boolean;
  /** "shapes" (ring / square / triangle, default) or "arrows" (← / →). */
  set?: "shapes" | "arrows";
  /** Augmentations switched on at the start (default ["shift"]). */
  ops?: OpKey[];
  /** Show the data-set picker (default true). */
  picker?: boolean;
  title?: string;
  /**
   * on: "delta" (augmented − plain test accuracy, in percentage points), "augAcc" / "plainAcc" (test accuracy 0–1),
   * "epoch", "flip" (1 when flipping is on).
   */
  task?: TaskSpec & { on?: "delta" | "augAcc" | "plainAcc" | "epoch" | "flip" };
};

const OP_LABEL: Record<OpKey, string> = { shift: "shift", rotate: "rotate", ink: "brightness", flip: "mirror flip", noise: "noise" };
const KIND_LABEL: Record<string, string> = { ring: "ring", square: "square", triangle: "triangle", left: "←", right: "→" };
const MAX_EPOCHS = 300;
const toOps = (ks: OpKey[]): AugOps => ({ shift: ks.includes("shift") ? 3 : 0, rotate: ks.includes("rotate") ? 20 : 0, ink: ks.includes("ink"), flip: ks.includes("flip"), noise: ks.includes("noise") ? 0.12 : 0 });

type Side = { net: Net; opt: OptState; rng: Rng; acc: number[] };
type View = { epoch: number; seen: Float32Array[]; plain: number[]; aug: number[]; predP: number[]; predA: number[] };

/** Two identical classifiers on the same few pictures: one sees them as they are, one sees fresh random edits every epoch. */
class AugEngine {
  set: "shapes" | "arrows" = "shapes";
  train: ShapeSample[] = [];
  test: ShapeSample[] = [];
  preview: ShapeSample[] = [];
  ops: AugOps = {};
  p!: Side;
  a!: Side;
  epoch = 0;
  seen: Float32Array[] = [];
  lastSeen = 0;
  reset(set: "shapes" | "arrows", ops: AugOps) {
    this.set = set;
    this.ops = ops;
    this.train = makeShapes(set, 6, "narrow", 1);
    this.test = makeShapes(set, set === "shapes" ? 50 : 75, "wide", 99);
    this.preview = this.test.slice(0, 12);
    const K = SHAPE_SETS[set].length;
    const mk = (): Side => {
      const net = createNet({ inputs: IMG * IMG, hidden: [32], outputs: K, activation: "relu", seed: 3 });
      return { net, opt: makeOptimizer({ kind: "adam", lr: 0.005 }), rng: makeRng(4), acc: [imageAccuracy(net, this.test)] };
    };
    this.p = mk();
    this.a = mk();
    this.epoch = 0;
    this.seen = this.train.map((s) => s.img);
  }
  step(): boolean {
    if (this.epoch >= MAX_EPOCHS) return false;
    imageEpoch(this.p.net, this.train, null, this.p.opt, this.p.rng);
    const r = imageEpoch(this.a.net, this.train, this.ops, this.a.opt, this.a.rng);
    if (performance.now() - this.lastSeen > 260) {
      this.seen = r.seen;
      this.lastSeen = performance.now();
    }
    this.epoch++;
    if (this.epoch % 5 === 0) {
      this.p.acc.push(imageAccuracy(this.p.net, this.test));
      this.a.acc.push(imageAccuracy(this.a.net, this.test));
    }
    return true;
  }
  pred(net: Net) {
    return this.preview.map((s) => {
      const z = forward(net, s.img).z[net.W.length];
      let b = 0;
      for (let k = 1; k < z.length; k++) if (z[k] > z[b]) b = k;
      return b;
    });
  }
  view(): View {
    return { epoch: this.epoch, seen: this.seen.slice(), plain: this.p.acc.slice(), aug: this.a.acc.slice(), predP: this.pred(this.p.net), predA: this.pred(this.a.net) };
  }
}

/**
 * AugmentGrid — data augmentation, trained live. Six procedurally drawn pictures per class (12×12 pixels, always
 * centred and upright) are all two small networks (144 → 32 → classes) get to learn from. The test world is
 * messier: shapes wander ±3 px, tilt ±25°, change size and brightness. The plain network sees the six pictures as
 * they are; the augmented one sees a fresh random edit of each every epoch (the grid flickers to show exactly what
 * it saw). The chart races their test accuracy. Turn on "mirror flip" with the arrows set to break it: flipping ←
 * gives →, but the label stays "←". Links: "aug" (5 accent, augmented net and tiles), "plain" (1 blue, plain net),
 * "T" (2 green, the transformation toggles), "delta" (3 yellow, the accuracy difference).
 */
export function AugmentGrid({ autoplay = false, set: s0 = "shapes", ops: o0 = ["shift"], picker = true, title = "Same pictures, new angles", task }: AugmentGridProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [set, setSet] = useState<"shapes" | "arrows">(s0);
  const [ops, setOps] = useState<OpKey[]>(o0);
  const [eng] = useState(() => {
    const e = new AugEngine();
    e.reset(s0, toOps(o0));
    return e;
  });
  const [v, setV] = useState<View>(() => eng.view());
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [showAug, setShowAug] = useState(true);
  useWorkLoop(playing, () => {
    const more = eng.step();
    if (!more) setPlaying(false);
    return more;
  }, () => setV(eng.view()), 2);
  const restart = (st: "shapes" | "arrows", ks: OpKey[]) => {
    setPlaying(false);
    eng.reset(st, toOps(ks));
    setV(eng.view());
  };
  const jump = (n: number) => {
    for (let k = 0; k < n; k++) eng.step();
    setV(eng.view());
  };
  const toggle = (k: OpKey) => {
    const next = ops.includes(k) ? ops.filter((x) => x !== k) : [...ops, k];
    setOps(next);
    restart(set, next);
    announce(`${OP_LABEL[k]} ${next.includes(k) ? "on" : "off"}. Both networks restart.`);
  };

  const lA = useLink("aug");
  const lP = useLink("plain");
  const lT = useLink("T");
  const lD = useLink("delta");

  const plainAcc = v.plain.at(-1)!;
  const augAcc = v.aug.at(-1)!;
  const delta = Math.round((augAcc - plainAcc) * 100);
  const value = task?.on === "augAcc" ? augAcc : task?.on === "plainAcc" ? plainAcc : task?.on === "epoch" ? v.epoch : task?.on === "flip" ? (ops.includes("flip") ? 1 : 0) : delta;
  const done = useTask(task, value);
  const kinds = SHAPE_SETS[set];

  return (
    <Frame
      title={title}
      desc={`${set === "shapes" ? "Ring, square, triangle" : "Left and right arrows"}; augmentations: ${ops.length ? ops.map((k) => OP_LABEL[k]).join(", ") : "none"}. Epoch ${v.epoch}. Test accuracy: plain ${Math.round(plainAcc * 100)}%, augmented ${Math.round(augAcc * 100)}%.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing && !reduced} onToggle={() => (reduced ? jump(150) : setPlaying(!playing))} />
            <Button onClick={() => jump(25)}>+25 epochs</Button>
            <Button onClick={() => restart(set, ops)}>Reset</Button>
            <Button pressed={showAug} onClick={() => setShowAug(!showAug)}>Show what it sees</Button>
          </div>
          {picker && (
            <Pills label="pictures" value={set} options={[{ v: "shapes" as const, label: "ring · square · triangle" }, { v: "arrows" as const, label: "← · →" }]} onChange={(st) => { setSet(st); restart(st, ops); }} />
          )}
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="augmentations" {...lT.props}>
            <span className="mr-1 text-xs" style={{ color: "var(--link-2)" }}>augment with</span>
            {(Object.keys(OP_LABEL) as OpKey[]).map((k) => (
              <Button key={k} pressed={ops.includes(k)} onClick={() => toggle(k)}>
                {OP_LABEL[k]}
              </Button>
            ))}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 md:grid-cols-[1fr_1fr]">
        <div>
          <p className="mb-1 text-sm">
            The {eng.train.length} training pictures{showAug && ops.length ? <span style={{ color: "var(--accent)" }}>, as the augmented net saw them this epoch</span> : ""}:
          </p>
          <div className="space-y-1" {...lA.props}>
            {kinds.map((kind, c) => (
              <div key={kind} className="flex items-center gap-1">
                <span className="w-16 shrink-0 text-xs text-muted">{KIND_LABEL[kind]}</span>
                {eng.train.map((s, i) =>
                  s.label === c ? <PixelTile key={i} img={showAug && ops.length ? v.seen[i] ?? s.img : s.img} size={IMG} tint={showAug && ops.length > 0} className={`aspect-square w-[calc((100%-5rem)/6)] max-w-12 rounded-sm border ${lA.on ? "border-accent" : "border-line"}`} /> : null,
                )}
              </div>
            ))}
          </div>
          <p className="mb-1 mt-3 text-sm">Test pictures from the messy world, and each net&apos;s answer:</p>
          <div className="grid grid-cols-6 gap-1">
            {eng.preview.map((s, i) => (
              <div key={i} className="text-center">
                <PixelTile img={s.img} size={IMG} className="aspect-square w-full rounded-sm border border-line" label={`test ${KIND_LABEL[s.kind]}`} />
                <div className="mt-0.5 flex justify-center gap-1.5 font-mono text-sm leading-none">
                  <span style={{ color: "var(--link-1)" }} aria-label={v.predP[i] === s.label ? "plain right" : "plain wrong"}>{v.predP[i] === s.label ? "✓" : "✗"}</span>
                  <span style={{ color: "var(--accent)" }} aria-label={v.predA[i] === s.label ? "augmented right" : "augmented wrong"}>{v.predA[i] === s.label ? "✓" : "✗"}</span>
                </div>
              </div>
            ))}
          </div>
          <p className="mt-1 text-xs text-muted">
            <span style={{ color: "var(--link-1)" }}>left mark: plain</span> · <span style={{ color: "var(--accent)" }}>right mark: augmented</span>
          </p>
        </div>
        <div>
          <LineChart
            label={`Test accuracy: plain ${Math.round(plainAcc * 100)}%, augmented ${Math.round(augAcc * 100)}%`}
            series={[
              { label: `plain ${Math.round(plainAcc * 100)}%`, pts: v.plain, color: "var(--link-1)", dash: "5 3", width: lP.on ? 3.5 : 2 },
              { label: `augmented ${Math.round(augAcc * 100)}%`, pts: v.aug, color: "var(--accent)", width: lA.on ? 3.5 : 2 },
            ]}
            xMax={MAX_EPOCHS / 5}
            yMin={0}
            yMax={1}
            xLabel="epochs ÷ 5"
            yLabel="test accuracy"
            height={170}
          />
          <p className="mt-2 font-mono text-sm tabular-nums">
            epoch {v.epoch} · chance {Math.round(100 / kinds.length)}% ·{" "}
            <span {...lD.props} style={{ color: "var(--link-3)", fontWeight: lD.on ? 700 : undefined }}>
              augmentation {delta >= 0 ? "+" : "−"}
              {Math.abs(delta)} points
            </span>
          </p>
          {ops.includes("flip") && set === "arrows" && v.epoch > 50 && <p className="mt-1 text-sm text-bad">A flipped ← is a →, but it is still labelled ←. The net is being taught nonsense.</p>}
          <p className="mt-1 text-xs text-muted">Both nets end up near 100% on their own training pictures: memorising a handful is easy. Only the test score shows who learned the shape. ({fmt(eng.test.length, 0)} test pictures.)</p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: AugmentGridProps = { set: "shapes", ops: ["shift"] };
