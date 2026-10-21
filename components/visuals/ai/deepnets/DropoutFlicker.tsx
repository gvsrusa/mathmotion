"use client";
// @visual view
// @height 880
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { accuracy, createNet, makeDataset, makeOptimizer, makeRng, meanLoss, shuffled, splitData, type Net, type OptState, type Pt, type Rng } from "@/lib/ml/nn";
import { dropoutStep, maskedGrid, meanGrid, sampleMasks, subnetworkCount } from "@/lib/ml/deepnets";
import { Heatmap, PlanePoints, contourPath } from "../aiKit";
import { sup, useWorkLoop } from "./parts";

export type DropoutFlickerProps = {
  /** Start training on load (not under reduced motion; default false). */
  autoplay?: boolean;
  /** Starting drop probability p (0–0.7, default 0.5). */
  p?: number;
  /** Show the ensemble view (sub-network thumbnails and their average) from the start (default false). */
  ensemble?: boolean;
  /** Show the twin network trained without dropout (default true). */
  twin?: boolean;
  seed?: number;
  title?: string;
  /**
   * on: "p"; "gap" = train accuracy − test accuracy of the dropout net (0–1); "testAcc" = its test accuracy; "plainGap" =
   * the twin's gap; "testLoss" = dropout net's test loss; "lateTestLoss" = the same, but only counted from epoch 300 on
   * (before that it is undefined, so a task cannot be solved by stopping early); "epoch".
   */
  task?: TaskSpec & { on?: "p" | "gap" | "testAcc" | "plainGap" | "testLoss" | "lateTestLoss" | "epoch" };
};

const HIDDEN = [16, 16, 16];
const GRID = 36;
const MAX_EPOCHS = 600;

type Side = { net: Net; opt: OptState; rng: Rng };
type Stats = { trainAcc: number; testAcc: number; testLoss: number };
type Subs = { thumbs: Float32Array[]; avg: Float32Array; full: Float32Array };
type View = { epoch: number; masks: (Float32Array | null)[]; drop: Net; gD: Float32Array; gP: Float32Array; sD: Stats; sP: Stats };

/** Two identical nets on the same small noisy data: one trained with dropout p, one without. */
class DropEngine {
  train: Pt[];
  test: Pt[];
  X: number[][];
  Y: number[];
  d!: Side;
  q!: Side;
  epoch = 0;
  masks: (Float32Array | null)[] = [];
  lastMask = 0;
  constructor(public seed: number) {
    const all = makeDataset("moons", 120, 0.5, seed);
    const s = splitData(all, 0.6, seed);
    this.train = s.train;
    this.test = s.test;
    this.X = this.train.map((p) => [p.x, p.y]);
    this.Y = this.train.map((p) => p.label);
    this.reset();
  }
  reset() {
    const mk = (): Side => ({ net: createNet({ inputs: 2, hidden: HIDDEN, outputs: 1, activation: "relu", seed: 4 }), opt: makeOptimizer({ kind: "adam", lr: 0.01 }), rng: makeRng(5) });
    this.d = mk();
    this.q = mk();
    this.epoch = 0;
    this.masks = this.d.net.sizes.slice(1).map(() => null);
  }
  step(p: number): boolean {
    if (this.epoch >= MAX_EPOCHS) return false;
    for (const [side, pp] of [[this.d, p], [this.q, 0]] as const) {
      const ids = shuffled(this.X.map((_, i) => i), side.rng);
      for (let i = 0; i < ids.length; i += 8) {
        const b = ids.slice(i, i + 8);
        const r = dropoutStep(side.net, b.map((k) => this.X[k]), b.map((k) => this.Y[k]), side.opt, pp, side.rng);
        if (side === this.d && performance.now() - this.lastMask > 160) {
          this.masks = r.masks;
          this.lastMask = performance.now();
        }
      }
    }
    this.epoch++;
    return true;
  }
  stats(net: Net): Stats {
    const xt = this.test.map((p) => [p.x, p.y]);
    const yt = this.test.map((p) => p.label);
    return { trainAcc: accuracy(net, this.X, this.Y), testAcc: accuracy(net, xt, yt), testLoss: meanLoss(net, xt, yt, "bce") };
  }
  /** six random thinned sub-networks, the average of 32 of them, and the full net (all neurons on) */
  subs(p: number, seed: number): Subs {
    const net = this.d.net;
    const r = makeRng(seed * 7 + this.epoch);
    const q = Math.max(p, 0.05);
    const thumbs = Array.from({ length: 6 }, () => maskedGrid(net, sampleMasks(net, q, r), 24));
    const many = Array.from({ length: 32 }, () => maskedGrid(net, sampleMasks(net, q, r), 24));
    return { thumbs, avg: meanGrid(many), full: maskedGrid(net, net.sizes.slice(1).map(() => null), 24) };
  }
  view(): View {
    const none = this.d.net.sizes.slice(1).map(() => null);
    return {
      epoch: this.epoch,
      masks: this.masks.map((m) => (m ? m.slice() : null)),
      drop: { ...this.d.net, W: this.d.net.W.map((w) => w.slice()), b: this.d.net.b.map((b) => b.slice()) },
      gD: maskedGrid(this.d.net, none, GRID),
      gP: maskedGrid(this.q.net, none, GRID),
      sD: this.stats(this.d.net),
      sP: this.stats(this.q.net),
    };
  }
}

/**
 * DropoutFlicker — dropout as a team that never knows who will show up. Left: a real 2→16→16→16→1 ReLU network
 * learning a small, noisy two-moons data set (48 training points, filled; 72 test points, hollow). On every training
 * step each hidden neuron is switched off with probability p (grey ✕), and the survivors are scaled by 1/(1 − p), so
 * the diagram flickers. Right: its decision boundary next to a twin trained without dropout, with train/test accuracy:
 * the twin memorises the noise (wiggly boundary, big train–test gap), the dropout net stays smooth. The ensemble view
 * draws 6 random "thinned" sub-networks and the average of 32 of them, which is close to the full net with all
 * neurons on (the weight-scaling rule). Links: "mask" (4 pink, dropped neurons), "keep" (2 green, the 1/(1 − p)
 * scale), "p" (5 accent, the drop slider), "ens" (1 blue, ensemble average), "gap" (3 yellow, train–test gap).
 */
export function DropoutFlicker({ autoplay = false, p: p0 = 0.5, ensemble: e0 = false, twin = true, seed = 1, title = "The team that never knows who shows up", task }: DropoutFlickerProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [p, setP] = useState(p0);
  const [ens, setEns] = useState(e0);
  const [ensSeed, setEnsSeed] = useState(1);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [eng] = useState(() => new DropEngine(seed));
  const [v, setV] = useState<View>(() => eng.view());
  const [subs, setSubs] = useState<Subs | null>(() => (e0 ? eng.subs(p0, 1) : null));
  const publish = (force = false, es = ensSeed, on = ens) => {
    const nv = eng.view();
    if (on && (force || Math.floor(nv.epoch / 25) !== Math.floor(v.epoch / 25))) setSubs(eng.subs(p, es));
    setV(nv);
  };
  useWorkLoop(playing, () => {
    const more = eng.step(p);
    if (!more) setPlaying(false);
    return more;
  }, () => publish(), 2);
  const jump = (n: number) => {
    for (let k = 0; k < n; k++) eng.step(p);
    publish(true);
  };

  const lM = useLink("mask");
  const lK = useLink("keep");
  const lP = useLink("p");
  const lE = useLink("ens");
  const lGap = useLink("gap");

  const gap = v.sD.trainAcc - v.sD.testAcc;
  const gapP = v.sP.trainAcc - v.sP.testAcc;
  const value = task?.on === "p" ? p : task?.on === "testAcc" ? v.sD.testAcc : task?.on === "plainGap" ? gapP : task?.on === "testLoss" ? v.sD.testLoss : task?.on === "lateTestLoss" ? (v.epoch >= 300 ? v.sD.testLoss : NaN) : task?.on === "epoch" ? v.epoch : gap;
  const done = useTask(task, value);

  // diagram geometry
  const sizes = v.drop.sizes;
  const DW = 300;
  const DH = 270;
  const colX = (l: number) => 22 + (l * (DW - 44)) / (sizes.length - 1);
  const rowY = (l: number, i: number) => DH / 2 + (i - (sizes[l] - 1) / 2) * Math.min(15.5, (DH - 20) / sizes[l]);
  const alive = (l: number, i: number) => (l === 0 || l === sizes.length - 1 ? true : !v.masks[l - 1] || v.masks[l - 1]![i] > 0);
  let wmax = 1e-6;
  v.drop.W.forEach((w) => w.forEach((x) => (wmax = Math.max(wmax, Math.abs(x)))));
  const dropped = v.masks.reduce((s, m) => s + (m ? m.filter((x) => x === 0).length : 0), 0);
  const units = HIDDEN.reduce((s, n) => s + n, 0);

  const board = (g: Float32Array, n: number, label: string, s: Stats, gp: number, accent: boolean) => (
    <div className="min-w-0 max-w-[20rem] flex-1 basis-40">
      <p className="mb-1 text-sm font-semibold" style={{ color: accent ? "var(--accent)" : "var(--link-1)" }}>{label}</p>
      <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-line">
        <Heatmap grid={g} n={n} mode="binary" className="absolute inset-0 h-full w-full" />
        <PlanePoints points={eng.train} test={eng.test} r={5}>
          <path d={contourPath(g, n)} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
        </PlanePoints>
      </div>
      <p className="mt-1 font-mono text-xs tabular-nums">
        train {Math.round(s.trainAcc * 100)}% · test {Math.round(s.testAcc * 100)}%
        <span {...lGap.props} style={{ color: "var(--link-3)", fontWeight: lGap.on ? 700 : undefined }}> · gap {Math.round(gp * 100)}</span>
        <br />
        test loss {fmt(s.testLoss, 2)}
      </p>
    </div>
  );

  return (
    <Frame
      title={title}
      desc={`Drop probability ${fmt(p, 2)}. Epoch ${v.epoch}. With dropout: train ${Math.round(v.sD.trainAcc * 100)}%, test ${Math.round(v.sD.testAcc * 100)}%. Without: train ${Math.round(v.sP.trainAcc * 100)}%, test ${Math.round(v.sP.testAcc * 100)}%. ${dropped} of ${units} hidden neurons are off in the step shown.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing && !reduced} onToggle={() => (reduced ? jump(150) : setPlaying(!playing))} />
            <Button onClick={() => jump(25)}>+25 epochs</Button>
            <Button onClick={() => { setPlaying(false); eng.reset(); publish(true); }}>Reset</Button>
            <Button pressed={ens} onClick={() => { setEns(!ens); if (!ens) setSubs(eng.subs(p, ensSeed)); announce(!ens ? "Ensemble view: six random sub-networks and their average." : "Ensemble view off."); }}>
              Ensemble view
            </Button>
          </div>
          <span {...lP.props} className="contents">
            <Slider label="drop probability p" value={p} min={0} max={0.7} step={0.05} onChange={(x) => { setP(x); if (ens) setSubs(eng.subs(x, ensSeed)); }} format={(x) => fmt(x, 2)} color="var(--accent)" />
          </span>
          <p className="w-full font-mono text-sm tabular-nums">
            epoch {v.epoch} · {dropped}/{units} neurons off ·{" "}
            <span {...lK.props} style={{ color: "var(--link-2)", fontWeight: lK.on ? 700 : undefined }}>
              survivors × {p < 1 ? fmt(1 / (1 - p), 2) : "∞"}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-wrap items-start gap-4">
        <svg viewBox={`0 0 ${DW} ${DH}`} className="w-full max-w-[22rem] flex-1 basis-64" role="img" aria-label={`Network diagram: ${dropped} of ${units} hidden neurons dropped in this step.`}>
          {v.drop.W.map((w, l) => {
            const nin = sizes[l];
            const nout = sizes[l + 1];
            const lines = [];
            for (let o = 0; o < nout; o++)
              for (let i = 0; i < nin; i++) {
                if (!alive(l, i) || !alive(l + 1, o)) continue;
                const x = w[o * nin + i];
                const a = Math.abs(x) / wmax;
                if (a < 0.08) continue;
                lines.push(<line key={`${l}-${o}-${i}`} x1={colX(l)} y1={rowY(l, i)} x2={colX(l + 1)} y2={rowY(l + 1, o)} stroke={x > 0 ? "var(--accent)" : "var(--link-1)"} strokeOpacity={0.12 + 0.6 * a} strokeWidth={0.4 + 1.6 * a} />);
              }
            return <g key={l}>{lines}</g>;
          })}
          {sizes.map((n, l) =>
            Array.from({ length: n }, (_, i) => {
              const on = alive(l, i);
              const cx = colX(l);
              const cy = rowY(l, i);
              return on ? (
                <circle key={`${l}-${i}`} cx={cx} cy={cy} r={5.5} fill={l === 0 ? "var(--link-1)" : l === sizes.length - 1 ? "var(--accent)" : "var(--ink)"} stroke="var(--surface)" strokeWidth={1.5} />
              ) : (
                <g key={`${l}-${i}`} {...lM.props}>
                  <circle cx={cx} cy={cy} r={5.5} fill="var(--surface)" stroke="var(--link-4)" strokeWidth={lM.on ? 2.5 : 1.5} strokeDasharray="2 1.5" />
                  <path d={`M${cx - 3},${cy - 3}l6,6m0,-6l-6,6`} stroke="var(--link-4)" strokeWidth={1.5} />
                </g>
              );
            }),
          )}
          <text x={colX(0)} y={DH - 2} fontSize={11} textAnchor="middle" fill="var(--muted)">in</text>
          <text x={colX(sizes.length - 1)} y={DH - 2} fontSize={11} textAnchor="middle" fill="var(--muted)">out</text>
        </svg>
        <div className="flex min-w-0 flex-[2] basis-72 flex-wrap gap-3">
          {board(v.gD, GRID, `with dropout p = ${fmt(p, 2)}`, v.sD, gap, true)}
          {twin && board(v.gP, GRID, "without dropout", v.sP, gapP, false)}
        </div>
      </div>
      {ens && subs && (
        <div className="mt-4 border-t border-line pt-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <p className="text-sm">
              Each training step trains one of <b>{subnetworkCount(units) > 1e9 ? `2${sup(units)}` : subnetworkCount(units).toLocaleString()}</b> possible thinned networks. Six of them:
            </p>
            <Button onClick={() => { setEnsSeed(ensSeed + 1); setSubs(eng.subs(p, ensSeed + 1)); }}>New sub-networks</Button>
          </div>
          <div className="grid grid-cols-4 gap-2 sm:grid-cols-8">
            {subs.thumbs.map((g, k) => (
              <div key={k} className="relative aspect-square overflow-hidden rounded border border-line">
                <Heatmap grid={g} n={24} mode="binary" className="absolute inset-0 h-full w-full" />
                <svg viewBox="0 0 400 400" className="absolute inset-0 h-full w-full" aria-hidden>
                  <path d={contourPath(g, 24)} fill="none" stroke="var(--ink)" strokeWidth={6} />
                </svg>
              </div>
            ))}
            <div {...lE.props} className="relative aspect-square overflow-hidden rounded border-2" style={{ borderColor: "var(--link-1)", borderWidth: lE.on ? 4 : 2 }}>
              <Heatmap grid={subs.avg} n={24} mode="binary" className="absolute inset-0 h-full w-full" />
              <svg viewBox="0 0 400 400" className="absolute inset-0 h-full w-full" aria-hidden>
                <path d={contourPath(subs.avg, 24)} fill="none" stroke="var(--ink)" strokeWidth={6} />
              </svg>
            </div>
            <div className="relative aspect-square overflow-hidden rounded border-2" style={{ borderColor: "var(--accent)" }}>
              <Heatmap grid={subs.full} n={24} mode="binary" className="absolute inset-0 h-full w-full" />
              <svg viewBox="0 0 400 400" className="absolute inset-0 h-full w-full" aria-hidden>
                <path d={contourPath(subs.full, 24)} fill="none" stroke="var(--ink)" strokeWidth={6} />
              </svg>
            </div>
          </div>
          <p className="mt-1 text-xs text-muted">
            Last two: <span style={{ color: "var(--link-1)" }}>average of 32 sub-networks</span> and <span style={{ color: "var(--accent)" }}>the full net with every neuron on</span>, which is what you use at test time. They nearly agree.
          </p>
        </div>
      )}
    </Frame>
  );
}

export const demo: DropoutFlickerProps = { p: 0.5 };
