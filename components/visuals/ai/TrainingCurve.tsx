"use client";
// @visual view
// @height 640
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { makeDataset, splitData, type ActName, type DatasetName, type OptName } from "@/lib/ml/nn";
import { useTrainer } from "./useTrainer";
import { Pills } from "./aiKit";

export type CurveSeries = { name: string; values: number[]; /** link colour slot 1–5 (default: 5 for the first, 1 for the second, then 2, 4, 3) */ slot?: number; dashed?: boolean };

export type TrainingCurveProps = {
  /** static mode: curves to draw (x = index × `every` epochs). Ignored when `live`. */
  series?: CurveSeries[];
  /** shorthand for static train / test curves */
  train?: number[];
  test?: number[];
  /** x spacing of static values (default 1) */
  every?: number;
  /** live mode: train a small network in a Web Worker and plot its curves as they grow */
  live?: boolean;
  /** live: data and model (defaults: "xor", 80 points half held out, noise 0.5, hidden [24, 24], relu, adam 0.003:
   *  the test loss bottoms out near epoch 50 and then climbs, a textbook overfit) */
  preset?: DatasetName;
  n?: number;
  noise?: number;
  hidden?: number[];
  activation?: ActName;
  lr?: number;
  optimizer?: OptName;
  l2?: number;
  dropout?: number;
  testFraction?: number;
  seed?: number;
  /** "loss" | "accuracy" | "both" (default "loss"; accuracy only in live mode) */
  metric?: "loss" | "accuracy" | "both";
  /** logarithmic loss axis (default false; learners can toggle) */
  logY?: boolean;
  /** vertical marker lines, e.g. [{ x: 120, label: "early stop" }] */
  marks?: { x: number; label: string }[];
  /** y-axis label (static mode, default "loss") */
  yLabel?: string;
  title?: string;
  /**
   * Visual exercise. `on`: "epoch" (latest epoch, live) | "cursor" (epoch under the scrubber), "train" | "test" (loss at the
   * cursor), "gap" (test − train at the cursor), "bestEpoch" (epoch of the lowest test loss), "testAccuracy" (latest, live).
   */
  task?: TaskSpec & { on?: "epoch" | "cursor" | "train" | "test" | "gap" | "bestEpoch" | "testAccuracy" };
};

const SLOTS = [5, 1, 2, 4, 3];
const slotVar = (s: number) => (s === 5 ? "var(--accent)" : `var(--link-${s})`);

/**
 * TrainingCurve — loss (and accuracy) per epoch, training vs test. Static mode draws the curves you pass
 * (e.g. precomputed runs); live mode trains a network in a Web Worker and the curves grow as you watch,
 * so overfitting shows up as the moment the test curve turns upward while the training curve keeps falling
 * (the gap is shaded). Drag the scrubber or use ←/→ (Shift = ×10, Home/End) to read exact values; the
 * lowest test loss is marked. Toggle a log y-axis. Reduced motion: Play jumps 100 epochs.
 * Links: "train" (5 accent, training curve), "test" (1 blue, test curve), "gap" (4 pink, the shaded gap),
 * "epoch" (3 yellow, the scrubber), "best" (2 green, the best-test-loss marker).
 */
export function TrainingCurve(props: TrainingCurveProps) {
  const {
    series: given, train: tr0, test: te0, every = 1, live = false, preset = "xor", n = 80, noise = 0.5, hidden = [24, 24], activation = "relu", lr = 0.003,
    optimizer = "adam", l2 = 0, dropout = 0, testFraction = 0.5, seed = 1, metric = "loss", logY: log0 = false, marks = [], yLabel = "loss", title, task,
  } = props;
  const [logY, setLogY] = useState(log0);
  const [view, setView] = useState<"loss" | "accuracy">(metric === "accuracy" ? "accuracy" : "loss");
  const data = useMemo(() => splitData(makeDataset(preset, n, noise, seed), testFraction, seed), [preset, n, noise, seed, testFraction]);
  const cfg = useMemo(() => ({ hidden, activation, lr, optimizer, l2, dropout, seed, grid: 0, problem: "classification" as const, classes: 2 }), [hidden, activation, lr, optimizer, l2, dropout, seed]);
  const tr = useTrainer(live ? cfg : { ...cfg, hidden: [] }, live ? data : { train: [], test: [] });

  // assemble series + x values
  const { xs, curves } = useMemo(() => {
    if (live) {
      const h = tr.snap?.history ?? [];
      const acc = view === "accuracy";
      return {
        xs: h.map((p) => p.epoch),
        curves: [
          { name: acc ? "train accuracy" : "train loss", values: h.map((p) => (acc ? p.trainAcc : p.train)), slot: 5 },
          { name: acc ? "test accuracy" : "test loss", values: h.map((p) => (acc ? p.testAcc : p.test)), slot: 1 },
        ] as CurveSeries[],
      };
    }
    const ss: CurveSeries[] = given ?? [...(tr0 ? [{ name: "train", values: tr0 }] : []), ...(te0 ? [{ name: "test", values: te0 }] : [])];
    const len = Math.max(0, ...ss.map((s) => s.values.length));
    return { xs: Array.from({ length: len }, (_, i) => i * every), curves: ss.map((s, i) => ({ ...s, slot: s.slot ?? SLOTS[i % 5] })) };
  }, [live, tr.snap, view, given, tr0, te0, every]);

  const last = Math.max(0, xs.length - 1);
  const [cur, setCur] = useState<number | null>(null);
  const ci = Math.min(cur ?? last, last);
  const a = curves[0]?.values ?? [];
  const b = curves[1]?.values ?? [];
  const isLoss = !live || view === "loss";
  let best = -1;
  if (b.length && isLoss) b.forEach((v, i) => (best < 0 || v < b[best] ? (best = i) : 0));
  const tv: Record<string, number> = {
    epoch: tr.snap?.epoch ?? xs[last] ?? 0, cursor: xs[ci] ?? 0, train: a[ci] ?? NaN, test: b[ci] ?? NaN, gap: (b[ci] ?? NaN) - (a[ci] ?? NaN),
    bestEpoch: best >= 0 ? xs[best] : NaN, testAccuracy: tr.snap?.testAcc ?? NaN,
  };
  const done = useTask(task, tv[task?.on ?? "bestEpoch"] ?? NaN);

  const desc = curves.length
    ? `${curves.map((c) => `${c.name}: ${fmt(c.values[ci] ?? NaN, 3)}`).join(", ")} at epoch ${xs[ci] ?? 0}${best >= 0 ? `. Lowest test loss ${fmt(b[best], 3)} at epoch ${xs[best]}` : ""}.`
    : "No data yet.";

  return (
    <Frame
      title={title ?? (live ? "Training vs test, live" : "Training curves")}
      desc={desc}
      controls={
        <>
          {live && (
            <div className="flex flex-wrap gap-2">
              <PlayButton playing={tr.playing} onToggle={tr.toggle} />
              <Button onClick={() => tr.step(10)}>+10 epochs</Button>
              <Button onClick={() => { tr.reset(); setCur(null); }}>↺ Reset</Button>
            </div>
          )}
          {live && metric === "both" && <Pills label="Show" value={view} options={[{ v: "loss", label: "loss" }, { v: "accuracy", label: "accuracy" }]} onChange={setView} />}
          {isLoss && <Button pressed={logY} onClick={() => setLogY((v) => !v)}>log scale</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <CurveChart xs={xs} curves={curves} logY={isLoss && logY} cursor={ci} onCursor={setCur} best={best} marks={marks} yLabel={live ? view : yLabel} percent={live && view === "accuracy"} />
    </Frame>
  );
}

/**
 * The chart itself (exported for other kits). Keyboard: the plot is a slider over epochs (←/→, Shift = 10, Home/End).
 */
export function CurveChart({
  xs, curves, logY = false, cursor, onCursor, best = -1, marks = [], yLabel = "loss", percent = false,
}: {
  xs: number[];
  curves: CurveSeries[];
  logY?: boolean;
  cursor: number;
  onCursor: (i: number | null) => void;
  best?: number;
  marks?: { x: number; label: string }[];
  yLabel?: string;
  percent?: boolean;
}) {
  const trL = useLink("train");
  const teL = useLink("test");
  const gL = useLink("gap");
  const eL = useLink("epoch");
  const bL = useLink("best");
  // 1 SVG unit = 1 CSS pixel, so labels stay readable from 320 px phones to wide screens
  const box = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(640);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(280, Math.min(760, Math.round(e.contentRect.width)))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const H = W < 480 ? 230 : 300;
  const m = { l: 46, r: 12, t: 14, b: 34 };
  const vals = curves.flatMap((c) => c.values).filter((v) => Number.isFinite(v) && (!logY || v > 0));
  let lo = vals.length ? Math.min(...vals) : 0;
  let hi = vals.length ? Math.max(...vals) : 1;
  if (percent) {
    lo = Math.min(lo, 0.4);
    hi = 1;
  } else if (!logY) lo = Math.min(0, lo);
  if (hi - lo < 1e-9) hi = lo + 1;
  const ty = (v: number) => (logY ? Math.log10(Math.max(v, 1e-6)) : v);
  const y0 = ty(logY ? Math.max(lo, 1e-6) : lo);
  const y1 = ty(hi) + (logY ? 0.05 : (hi - lo) * 0.05);
  const xMax = Math.max(1, xs.at(-1) ?? 1);
  const X = (x: number) => m.l + (x / xMax) * (W - m.l - m.r);
  const Y = (v: number) => H - m.b - ((ty(v) - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const path = (vs: number[]) => {
    let d = "";
    vs.forEach((v, i) => {
      if (!Number.isFinite(v) || (logY && v <= 0) || i >= xs.length) return;
      d += `${d ? "L" : "M"}${X(xs[i]).toFixed(1)},${Y(v).toFixed(1)}`;
    });
    return d;
  };
  // shaded gap where curve 2 (test) is worse than curve 1 (train)
  const a = curves[0]?.values ?? [];
  const b = curves[1]?.values ?? [];
  let gap = "";
  if (a.length && b.length && !percent) {
    const top = b.map((v, i) => [X(xs[i] ?? 0), Y(Math.max(v, a[i]))] as const);
    const bot = a.map((v, i) => [X(xs[i] ?? 0), Y(v)] as const).reverse();
    gap = `M${[...top, ...bot].filter(([, y]) => Number.isFinite(y)).map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join("L")}Z`;
  }
  const ticks = (logY ? [-3, -2, -1, 0, 1].map((p) => 10 ** p).filter((v) => ty(v) >= y0 - 1e-9 && ty(v) <= y1) : Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * i) / 4));
  const last = xs.length - 1;
  const key = (e: React.KeyboardEvent) => {
    const st = e.shiftKey ? 10 : 1;
    const map: Record<string, number> = { ArrowLeft: cursor - st, ArrowRight: cursor + st, Home: 0, End: last };
    if (e.key in map) {
      e.preventDefault();
      onCursor(Math.max(0, Math.min(last, map[e.key])));
    }
  };
  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!xs.length) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = (((e.clientX - r.left) / r.width) * W - m.l) / (W - m.l - m.r);
    const ex = x * xMax;
    let bi = 0;
    xs.forEach((v, i) => (Math.abs(v - ex) < Math.abs(xs[bi] - ex) ? (bi = i) : 0));
    onCursor(bi);
  };
  const f = (v: number) => (percent ? `${Math.round(v * 100)}%` : fmt(v, 3));
  return (
    <div ref={box}>
      <div
        role="slider"
        tabIndex={0}
        aria-label="Epoch scrubber"
        aria-valuemin={xs[0] ?? 0}
        aria-valuemax={xs[last] ?? 0}
        aria-valuenow={xs[cursor] ?? 0}
        aria-valuetext={`epoch ${xs[cursor] ?? 0}: ${curves.map((c) => `${c.name} ${f(c.values[cursor] ?? NaN)}`).join(", ")}`}
        onKeyDown={key}
        className="rounded-lg outline-offset-2"
      >
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full touch-none select-none" aria-hidden onPointerDown={move} onPointerMove={(e) => e.buttons && move(e)}>
          {ticks.map((t) => (
            <g key={t}>
              <path d={`M${m.l},${Y(t)}H${W - m.r}`} stroke="var(--line)" />
              <text x={m.l - 6} y={Y(t) + 4} fontSize={11} textAnchor="end" fill="var(--muted)">{percent ? `${Math.round(t * 100)}%` : fmt(t, 2)}</text>
            </g>
          ))}
          <path d={`M${m.l},${H - m.b}H${W - m.r}`} stroke="var(--muted)" />
          <text x={(W + m.l) / 2} y={H - 6} fontSize={12} textAnchor="middle" fill="var(--muted)">epoch</text>
          <text x={14} y={(H - m.b) / 2} fontSize={12} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 14 ${(H - m.b) / 2})`}>{yLabel}{logY ? " (log)" : ""}</text>
          {[...new Set([0, 0.25, 0.5, 0.75, 1].map((q) => Math.round(q * xMax)))].map((t) => (
            <text key={t} x={X(t)} y={H - m.b + 15} fontSize={11} textAnchor="middle" fill="var(--muted)">{t}</text>
          ))}
          {gap && <path d={gap} {...gL.props} fill="var(--link-4)" fillOpacity={gL.on ? 0.35 : 0.14} />}
          {marks.map((mk) => (
            <g key={mk.label}>
              <path d={`M${X(mk.x)},${m.t}V${H - m.b}`} stroke="var(--muted)" strokeDasharray="4 4" />
              <text x={X(mk.x) + 4} y={m.t + 12} fontSize={11} fill="var(--muted)">{mk.label}</text>
            </g>
          ))}
          {curves.map((c, i) => {
            const L = i === 0 ? trL : i === 1 ? teL : null;
            return <path key={c.name} d={path(c.values)} {...(L?.props ?? {})} fill="none" stroke={slotVar(c.slot ?? SLOTS[i % 5])} strokeWidth={L?.on ? 4 : 2.5} strokeDasharray={c.dashed ? "6 4" : undefined} strokeLinejoin="round" />;
          })}
          {best >= 0 && Number.isFinite(b[best]) && (
            <g {...bL.props}>
              <circle cx={X(xs[best])} cy={Y(b[best])} r={bL.on ? 8 : 6} fill="none" stroke="var(--link-2)" strokeWidth={2.5} />
              <text x={X(xs[best])} y={Y(b[best]) + 20} fontSize={11} textAnchor="middle" fill="var(--link-2)">best test</text>
            </g>
          )}
          {xs.length > 0 && (
            <g {...eL.props}>
              <path d={`M${X(xs[cursor])},${m.t}V${H - m.b}`} stroke="var(--link-3)" strokeWidth={eL.on ? 3 : 1.5} />
              {curves.map((c, i) => Number.isFinite(c.values[cursor]) && <circle key={i} cx={X(xs[cursor])} cy={Y(c.values[cursor])} r={4.5} fill={slotVar(c.slot ?? SLOTS[i % 5])} stroke="var(--surface)" />)}
            </g>
          )}
        </svg>
      </div>
      <p className="mt-1 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
        <span style={{ color: "var(--link-3)" }}>epoch {xs[cursor] ?? 0}</span>
        {curves.map((c, i) => (
          <span key={c.name} style={{ color: slotVar(c.slot ?? SLOTS[i % 5]) }}>
            {c.name} {f(c.values[cursor] ?? NaN)}
          </span>
        ))}
      </p>
    </div>
  );
}

// live overfitting demo: 40 noisy XOR points to train on, a big net; test loss bottoms out (~epoch 50) then climbs
export const demo: TrainingCurveProps = { live: true, metric: "both" };
