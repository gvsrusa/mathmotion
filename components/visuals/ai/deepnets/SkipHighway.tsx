"use client";
// @visual view
// @height 900
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeDataset, makeRng, type Pt, type Rng } from "@/lib/ml/nn";
import { createDeepNet, deepAccuracy, deepBackward, deepForward, toBatch, deepGrid, deepLoss, deepTrainEpoch, filterDirection, makeDeepOpt, type DeepNet, type DeepOptState } from "@/lib/ml/deepnets";
import { Heatmap, PlanePoints, contourPath } from "../aiKit";
import { LineChart } from "../training/parts";
import { ValueMap, fmtPow, useWorkLoop } from "./parts";

export type SkipHighwayProps = {
  /** Start training on load (not under reduced motion; default false). */
  autoplay?: boolean;
  /** Hidden blocks per network (4–40, default 30). */
  depth?: number;
  /** Show the "map the landscape" panel (default true). */
  landscape?: boolean;
  title?: string;
  /** on: "plainAcc" / "resAcc" (training accuracy 0–1), "depth", "epoch", "mapped" (1 once both landscape maps are drawn). */
  task?: TaskSpec & { on?: "plainAcc" | "resAcc" | "depth" | "epoch" | "mapped" };
};

const WIDTH = 12;
const MAP = 17;
const MAX_EPOCHS = 200;

type Side = { res: boolean; net: DeepNet; opt: DeepOptState; rng: Rng; loss: number[]; signal: number[]; acc: number; grid: Float32Array; map: number[] };
type SideView = Omit<Side, "net" | "opt" | "rng">;

const initSignal = (net: DeepNet, pts: Pt[]) => {
  const { X, y, B } = toBatch(pts);
  return deepBackward(net, deepForward(net, X, B, "train"), y).signal;
};

/** A plain stack and a residual stack with the same layers, trained side by side on the circle data. */
class HighwayEngine {
  data: Pt[] = makeDataset("circle", 200, 0.05, 1);
  probe: Pt[] = this.data.filter((_, i) => i % 3 === 0);
  sides: Side[] = [];
  epoch = 0;
  depth = 30;
  // landscape mapping state
  dirs: Float32Array[][][] = [];
  cursor = -1;
  reset(depth: number) {
    this.depth = depth;
    this.epoch = 0;
    this.cursor = -1;
    this.sides = [false, true].map((res) => {
      const net = createDeepNet({ inputs: 2, width: WIDTH, depth, act: "relu", residual: res, seed: 1 });
      return { res, net, opt: makeDeepOpt("momentum", 0.01), rng: makeRng(3), loss: [deepLoss(net, this.data)], signal: initSignal(net, this.data), acc: deepAccuracy(net, this.data), grid: deepGrid(net, 28), map: [] };
    });
  }
  train(): boolean {
    if (this.epoch >= MAX_EPOCHS) return false;
    for (const s of this.sides) {
      const st = deepTrainEpoch(s.net, s.opt, this.data, 20, s.rng);
      s.loss.push(Math.min(3, st.loss));
      s.signal = st.signal;
      s.map = [];
    }
    this.cursor = -1;
    this.epoch++;
    if (this.epoch % 10 === 0) this.refresh();
    return true;
  }
  refresh() {
    for (const s of this.sides) {
      s.acc = deepAccuracy(s.net, this.data);
      s.grid = deepGrid(s.net, 28);
    }
  }
  startMap() {
    const r = makeRng(9);
    this.dirs = this.sides.map((s) => [filterDirection(s.net, r), filterDirection(s.net, r)]);
    for (const s of this.sides) s.map = [];
    this.cursor = 0;
  }
  /** one landscape cell for each net; false when done */
  mapStep(): boolean {
    if (this.cursor < 0 || this.cursor >= MAP * MAP) return false;
    const k = this.cursor;
    const a = -1 + (2 * (k % MAP)) / (MAP - 1);
    const b = 1 - (2 * Math.floor(k / MAP)) / (MAP - 1);
    this.sides.forEach((s, si) => {
      const [d1, d2] = this.dirs[si];
      const base = s.net.W.map((w) => w.slice());
      s.net.W.forEach((W, l) => {
        for (let i = 0; i < W.length; i++) W[i] = base[l][i] + a * d1[l][i] + b * d2[l][i];
      });
      s.map.push(deepLoss(s.net, this.probe));
      s.net.W.forEach((W, l) => W.set(base[l]));
    });
    this.cursor++;
    return this.cursor < MAP * MAP;
  }
  view(): SideView[] {
    return this.sides.map(({ res, loss, signal, acc, grid, map }) => ({ res, loss: loss.slice(), signal, acc, grid, map: map.slice() }));
  }
}

/**
 * SkipHighway — a deep plain network next to the same network with skip connections (h ← h + F(h)), both 30
 * ReLU blocks of 12 neurons, learning the circle data with SGD + momentum. Each green square is a block; the
 * orange arcs are the skips, an express highway that carries the signal (and, on the way back, the gradient)
 * past every block untouched. A pink pulse runs backward from the output with brightness = the real gradient size
 * at each block. The plain net's pulse dies and its loss sits on a plateau at ln 2; the residual one learns. "Map the
 * landscape" then evaluates the loss on a 17×17 grid of filter-normalised weight directions around each trained
 * net (Li et al. 2018): orange = low loss, pale = high. Links: "skip" (5 accent, the arcs and residual curve),
 * "block" (2 green, the blocks F), "grad" (4 pink, gradient pulse and readout), "plain" (1 blue, plain-net curve).
 */
export function SkipHighway({ autoplay = false, depth: d0 = 30, landscape = true, title = "Take the highway", task }: SkipHighwayProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [depth, setDepth] = useState(Math.max(4, Math.min(40, d0)));
  const [eng] = useState(() => {
    const e = new HighwayEngine();
    e.reset(Math.max(4, Math.min(40, d0)));
    return e;
  });
  const [sv, setSv] = useState<SideView[]>(() => eng.view());
  const [epoch, setEpoch] = useState(0);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [mapping, setMapping] = useState(false);
  const [phase, setPhase] = useState(0);
  const publish = () => {
    setSv(eng.view());
    setEpoch(eng.epoch);
  };
  useWorkLoop(playing, () => {
    const more = eng.train();
    if (!more) {
      setPlaying(false);
      eng.refresh();
    }
    return more;
  }, publish, 1);
  useWorkLoop(mapping, () => {
    const more = eng.mapStep();
    if (!more) setMapping(false);
    return more;
  }, publish, 40, 10);
  useRaf(!reduced, (dt) => setPhase((p) => (p + dt / 2) % 1));

  const lS = useLink("skip");
  const lB = useLink("block");
  const lG = useLink("grad");
  const lP = useLink("plain");

  const jump = (n: number) => {
    for (let k = 0; k < n; k++) eng.train();
    eng.refresh();
    publish();
  };
  const map = () => {
    setPlaying(false);
    eng.refresh();
    eng.startMap();
    if (reduced) while (eng.mapStep());
    else setMapping(true);
    publish();
    announce("Mapping the loss landscape around both networks.");
  };

  const [plain, res] = sv;
  const mapped = plain.map.length === MAP * MAP && res.map.length === MAP * MAP ? 1 : 0;
  const value = task?.on === "resAcc" ? res.acc : task?.on === "depth" ? depth : task?.on === "epoch" ? epoch : task?.on === "mapped" ? mapped : plain.acc;
  const done = useTask(task, value);

  const W = 340;
  const H = 96;
  const lane = 60;
  const bx = (l: number) => 18 + ((l + 0.5) * (W - 36)) / depth;
  const bw = Math.max(3, Math.min(14, ((W - 36) / depth) * 0.62));
  const strength = (s: SideView, l: number) => {
    // signal[l] is ∂L/∂h_l (l = 0..D); compare with the output end
    if (!s.signal.length) return 0.5;
    const ref = Math.max(1e-12, s.signal[depth] ?? s.signal.at(-1)!);
    const v = Math.max(1e-12, s.signal[Math.max(0, Math.min(depth, l))]) / ref;
    return Math.max(0, Math.min(1, 1 + Math.log10(v) / 4));
  };

  const road = (s: SideView) => {
    const pl = Math.round((1 - phase) * depth);
    const k = strength(s, pl);
    const px = 18 + (1 - phase) * (W - 36);
    return (
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${s.res ? "Residual" : "Plain"} network of ${depth} blocks; gradient reaching the first block is ${fmtPow(s.signal[0] ?? 0)}.`}>
        <line x1={8} x2={W - 8} y1={lane} y2={lane} stroke="var(--line)" strokeWidth={2} />
        {s.res && (
          <g {...lS.props}>
            {Array.from({ length: depth }, (_, l) => {
              const x0 = bx(l) - ((W - 36) / depth) / 2;
              const x1 = bx(l) + ((W - 36) / depth) / 2;
              return <path key={l} d={`M${x0},${lane}Q${(x0 + x1) / 2},${lane - 46} ${x1},${lane}`} fill="none" stroke="var(--accent)" strokeWidth={lS.on ? 2.6 : 1.5} strokeOpacity={0.85} />;
            })}
          </g>
        )}
        <g {...lB.props}>
          {Array.from({ length: depth }, (_, l) => (
            <rect key={l} x={bx(l) - bw / 2} y={lane - 9} width={bw} height={18} rx={2} fill="var(--link-2)" fillOpacity={0.25 + 0.75 * strength(s, l + 1)} stroke={lB.on ? "var(--ink)" : "none"} />
          ))}
        </g>
        {!reduced && (
          <g {...lG.props}>
            <circle cx={px} cy={s.res ? lane - 18 : lane} r={3 + 7 * k} fill="var(--link-4)" opacity={0.15 + 0.85 * k} style={{ filter: "blur(0.8px)" }} />
          </g>
        )}
        <text x={8} y={H - 6} fontSize={11} fill="var(--muted)">input</text>
        <text x={W - 8} y={H - 6} fontSize={11} textAnchor="end" fill="var(--muted)">output</text>
        <text x={8} y={14} fontSize={11} fill="var(--muted)">
          gradient at block 1: <tspan fill="var(--link-4)" className="font-mono">{fmtPow(s.signal[0] ?? NaN)}</tspan>
        </text>
      </svg>
    );
  };

  const panel = (s: SideView) => (
    <div className="min-w-0 flex-1 basis-72 rounded-xl border border-line p-2">
      <p className="text-sm font-semibold" style={{ color: s.res ? "var(--accent)" : "var(--link-1)" }}>
        {s.res ? "with skips: h + F(h)" : "plain: F(h)"} · accuracy {Math.round(s.acc * 100)}%
      </p>
      {road(s)}
      <div className="mt-1 flex items-start gap-2">
        <div className="relative aspect-square w-28 shrink-0 overflow-hidden rounded-lg border border-line">
          <Heatmap grid={s.grid} n={28} mode="binary" className="absolute inset-0 h-full w-full" />
          <PlanePoints points={eng.data.filter((_, i) => i % 3 === 0)} r={6}>
            <path d={contourPath(s.grid, 28)} fill="none" stroke="var(--ink)" strokeWidth={5} />
          </PlanePoints>
        </div>
        {landscape && (
          <div className="min-w-0 flex-1">
            <div className="relative aspect-square w-28 overflow-hidden rounded-lg border border-line">
              {s.map.length ? <ValueMap values={Float32Array.from({ length: MAP * MAP }, (_, i) => (i < s.map.length ? s.map[i] : NaN))} n={MAP} className="absolute inset-0 h-full w-full" /> : <p className="p-2 text-xs text-muted">landscape not mapped yet</p>}
            </div>
            {s.map.length === MAP * MAP && (
              <p className="mt-1 font-mono text-[11px] tabular-nums text-muted">
                loss {fmt(Math.min(...s.map), 3)} … {fmt(Math.max(...s.map), 2)}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );

  return (
    <Frame
      title={title}
      desc={`${depth} blocks each. Epoch ${epoch}. Plain: loss ${fmt(plain.loss.at(-1)!, 3)}, accuracy ${Math.round(plain.acc * 100)}%. With skips: loss ${fmt(res.loss.at(-1)!, 3)}, accuracy ${Math.round(res.acc * 100)}%.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing && !reduced} onToggle={() => (reduced ? jump(60) : setPlaying(!playing))} />
            <Button onClick={() => jump(10)}>+10 epochs</Button>
            <Button onClick={() => { setPlaying(false); setMapping(false); eng.reset(depth); publish(); }}>Reset</Button>
            {landscape && <Button onClick={map}>{mapping ? "Mapping…" : "Map the landscape"}</Button>}
          </div>
          <Slider
            label="blocks"
            value={depth}
            min={4}
            max={40}
            onChange={(d) => {
              setDepth(d);
              setPlaying(false);
              setMapping(false);
              eng.reset(d);
              publish();
            }}
            color="var(--link-3)"
          />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-wrap gap-3">
        {panel(plain)}
        {panel(res)}
      </div>
      <div className="mx-auto mt-3 max-w-xl" {...lP.props}>
        <LineChart
          label={`Training loss per epoch: plain ${fmt(plain.loss.at(-1)!, 3)}, with skips ${fmt(res.loss.at(-1)!, 3)}`}
          series={[
            { label: `plain ${fmt(plain.loss.at(-1)!, 3)}`, pts: plain.loss, color: "var(--link-1)", width: lP.on ? 3.5 : 2, dash: "5 3" },
            { label: `with skips ${fmt(res.loss.at(-1)!, 3)}`, pts: res.loss, color: "var(--accent)", width: lS.on ? 3.5 : 2 },
          ]}
          xMax={Math.max(20, plain.loss.length - 1)}
          yMin={0}
          yMax={1}
          xLabel="epoch"
          height={140}
        />
      </div>
    </Frame>
  );
}

export const demo: SkipHighwayProps = { depth: 30 };
