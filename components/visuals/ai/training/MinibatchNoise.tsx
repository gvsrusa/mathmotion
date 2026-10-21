"use client";
// @visual view
// @height 760
import { useId, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { batchNoiseRatio, epochBatches, lineData, lineFit, lineGrad, lineLoss, rng32, type Pt } from "@/lib/ml/optim";
import { Contours, Handle, makeView, svgPoint } from "./parts";

export type MinibatchNoiseProps = {
  /** Initial batch size (one of 1, 2, 4, 8, 16, 32, 64; 64 = the whole data set). Default 4. */
  batch?: number;
  /** Learning rate η (default 0.3). */
  lr?: number;
  /** Start (w, b) on the loss map (default [−0.5, 2.5]). */
  start?: [number, number];
  /** "steps": the full-batch ghost takes one step per mini-batch step; "work": one step per epoch (same examples read). Default "steps". */
  compare?: "steps" | "work";
  /** Show the cloud of possible mini-batch steps at the current point (default true). */
  cloud?: boolean;
  seed?: number;
  /** Start playing on load (default false). */
  autoplay?: boolean;
  title?: string;
  /** on: "loss" (full-data loss at the mini-batch point), "batch" (batch size), "spread" (noise ratio √((N−B)/(B(N−1)))), "epochs" */
  task?: TaskSpec & { on?: "loss" | "batch" | "spread" | "epochs" };
};

const N = 64;
const SIZES = [1, 2, 4, 8, 16, 32, 64];
const W = 360;
const H = 300;
const view = makeView([-1, 4], [-2, 3], W, H);
const DW = 300;
const DH = 220;
const dx = (x: number) => 26 + (x / 2) * (DW - 36);
const dy = (y: number) => DH - 20 - ((y + 0.5) / 5) * (DH - 30);

type Sim = { p: Pt; q: Pt; path: Pt[]; ghost: Pt[]; queue: number[][]; batch: number[]; step: number; seen: number; epoch: number; shuffles: number };

/**
 * MinibatchNoise — stochastic vs full-batch gradient descent fitting a line y = wx + b to 64 noisy points. Left: the
 * data, the current line, and the points in the current mini-batch (glowing). Right: contour map of the full-data loss
 * over (w, b) with the mini-batch path (accent) and the full-batch path (blue), plus a "cloud" of the steps other
 * random batches would have taken from the same spot — it shrinks like 1/√B as the batch grows. Drag the start, set
 * the batch size and learning rate, Step / Play / Reset; "Same work" makes the full-batch ghost step once per epoch.
 * Links: "grad" (1 blue, full-batch gradient & path), "mb" (5 accent, mini-batch step & path), "noise" (4 pink, the
 * cloud), "eta" (2 green, learning-rate readout), "batch" (3 yellow, the batch points).
 */
export function MinibatchNoise({ batch: b0 = 4, lr: lr0 = 0.3, start = [-0.5, 2.5], compare: c0 = "steps", cloud = true, seed = 7, autoplay = false, title = "Ask a few points, or ask them all?", task }: MinibatchNoiseProps) {
  const data = useMemo(() => lineData(N, seed), [seed]);
  const fit = useMemo(() => lineFit(data), [data]);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [B, setB] = useState(SIZES.includes(b0) ? b0 : 4);
  const [lr, setLr] = useState(lr0);
  const [compare, setCompare] = useState(c0);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const acc = useRef(0);
  const drag = useRef(false);
  const cid = `mbclip${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const lG = useLink("grad");
  const lM = useLink("mb");
  const lN = useLink("noise");
  const lE = useLink("eta");
  const lB = useLink("batch");

  const fresh = (p: Pt): Sim => ({ p, q: p, path: [p], ghost: [p], queue: [], batch: [], step: 0, seen: 0, epoch: 0, shuffles: 0 });
  const advance = (s: Sim, bs: number, eta: number, mode: string): Sim => {
    let queue = s.queue;
    let epoch = s.epoch;
    let shuffles = s.shuffles;
    if (!queue.length) {
      queue = epochBatches(N, bs, rng32(seed * 1009 + shuffles++));
      if (s.step > 0) epoch += 1;
    }
    const [batch, ...rest] = queue;
    const g = lineGrad(data, s.p[0], s.p[1], batch);
    const p: Pt = [s.p[0] - eta * g[0], s.p[1] - eta * g[1]];
    const seen = s.seen + batch.length;
    // ghost: one full-batch step per mini-batch step ("steps"), or per N examples read ("work")
    const ghostSteps = mode === "work" ? Math.floor(seen / N) - Math.floor(s.seen / N) : 1;
    let q = s.q;
    for (let k = 0; k < ghostSteps; k++) {
      const G = lineGrad(data, q[0], q[1]);
      q = [q[0] - eta * G[0], q[1] - eta * G[1]];
    }
    const ok = (v: Pt) => Number.isFinite(v[0]) && Math.abs(v[0]) < 50 && Math.abs(v[1]) < 50;
    return { p: ok(p) ? p : s.p, q: ok(q) ? q : s.q, path: [...s.path, p].slice(-400), ghost: ghostSteps ? [...s.ghost, q].slice(-400) : s.ghost, queue: rest, batch, step: s.step + 1, seen, epoch, shuffles };
  };
  const [sim, setSim] = useState<Sim>(() => {
    let s = fresh(start);
    if (reduced) for (let k = 0; k < 24; k++) s = advance(s, B, lr, compare);
    return s;
  });

  const run = (n: number) => setSim((s) => {
    let t = s;
    for (let k = 0; k < n; k++) t = advance(t, B, lr, compare);
    return t;
  });
  useRaf(playing, (dt) => {
    acc.current += dt * 10;
    if (acc.current >= 1) {
      const n = Math.floor(acc.current);
      acc.current -= n;
      run(n);
      if (sim.step + n >= 300) setPlaying(false);
    }
  });
  const reset = (p: Pt = start) => {
    setSim(fresh(p));
  };
  const setBatch = (bs: number) => {
    setB(bs);
    setSim((s) => ({ ...s, queue: [] }));
    announce(bs === N ? "Batch = all 64 points: full-batch gradient descent, no noise." : `Batch size ${bs}: noise is ${fmt(batchNoiseRatio(N, bs), 2)} times a single point's.`);
  };

  // cloud: the steps 28 other random batches would take from the current point
  const cloudPts = useMemo(() => {
    if (!cloud || B === N) return [];
    const r = rng32(sim.step * 7919 + B * 13 + 5);
    return Array.from({ length: 28 }, () => {
      const I = epochBatches(N, B, r)[0];
      const g = lineGrad(data, sim.p[0], sim.p[1], I);
      return [sim.p[0] - lr * g[0], sim.p[1] - lr * g[1]] as Pt;
    });
  }, [cloud, B, sim.step, sim.p, data, lr]);
  const G = lineGrad(data, sim.p[0], sim.p[1]);
  const fullStep: Pt = [sim.p[0] - lr * G[0], sim.p[1] - lr * G[1]];
  const loss = lineLoss(data, sim.p[0], sim.p[1]);
  const ghostLoss = lineLoss(data, sim.q[0], sim.q[1]);
  const best = lineLoss(data, fit[0], fit[1]);
  const spread = batchNoiseRatio(N, B);
  const value = task?.on === "batch" ? B : task?.on === "spread" ? spread : task?.on === "epochs" ? sim.seen / N : loss;
  const done = useTask(task, value);

  const pathD = (pts: Pt[]) => pts.map((p, i) => `${i ? "L" : "M"}${view.sx(p[0]).toFixed(1)} ${view.sy(p[1]).toFixed(1)}`).join("");
  const inBatch = new Set(sim.batch);
  const [w, b] = sim.p;
  const moveStart = (p: Pt) => {
    const c: Pt = [Math.max(-0.9, Math.min(3.9, p[0])), Math.max(-1.9, Math.min(2.9, p[1]))];
    setPlaying(false);
    reset(c);
  };

  return (
    <Frame
      title={title}
      desc={`Batch size ${B} of ${N}. After ${sim.step} steps (${fmt(sim.seen / N, 2)} epochs) the mini-batch fit is w = ${fmt(w, 2)}, b = ${fmt(b, 2)} with loss ${fmt(loss, 3)}; the full-batch fit has loss ${fmt(ghostLoss, 3)}. Best possible loss ${fmt(best, 3)}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing && !reduced} onToggle={() => setPlaying(!playing)} />
            <Button onClick={() => run(1)}>Step</Button>
            <Button onClick={() => run(10)}>+10</Button>
            <Button onClick={() => { setPlaying(false); reset(); }}>Reset</Button>
            <Button pressed={compare === "work"} onClick={() => { setCompare(compare === "work" ? "steps" : "work"); reset(sim.path[0]); }}>
              Same work
            </Button>
          </div>
          <Slider label="batch size" value={SIZES.indexOf(B)} min={0} max={SIZES.length - 1} onChange={(i) => setBatch(SIZES[i])} format={(i) => (SIZES[i] === N ? "all 64" : String(SIZES[i]))} color="var(--link-3)" />
          <Slider label="learning rate η" value={lr} min={0.05} max={1.2} step={0.05} onChange={setLr} format={(v) => fmt(v, 2)} color="var(--link-2)" />
          <p className="w-full font-mono text-sm tabular-nums">
            step {sim.step} · epoch {fmt(sim.seen / N, 2)} ·{" "}
            <span style={{ color: "var(--link-5)" }}>mini-batch loss {fmt(loss, 3)}</span> ·{" "}
            <span style={{ color: "var(--link-1)" }}>full-batch loss {fmt(ghostLoss, 3)}</span> · best {fmt(best, 3)} ·{" "}
            <span style={{ color: "var(--link-4)" }}>noise ×{fmt(spread, 2)}</span>
            <span {...lE.props} style={{ color: "var(--link-2)", fontWeight: lE.on ? 700 : undefined }}> · η = {fmt(lr, 2)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-wrap items-start gap-3">
        <svg viewBox={`0 0 ${DW} ${DH}`} className="w-full max-w-[22rem] flex-1 basis-64" role="img" aria-label={`Data: ${N} points. ${B === N ? "All points" : `${B} glowing points`} form the current batch. Line y = ${fmt(w, 2)}x + ${fmt(b, 2)}.`}>
          <defs>
            <clipPath id={cid}>
              <rect x={dx(0)} y={dy(4.5)} width={dx(2) - dx(0) + 4} height={dy(-0.5) - dy(4.5)} />
            </clipPath>
          </defs>
          <line x1={dx(0)} x2={dx(2)} y1={dy(0)} y2={dy(0)} stroke="var(--line)" />
          <line x1={dx(0)} x2={dx(0)} y1={dy(-0.5)} y2={dy(4.5)} stroke="var(--line)" />
          <text x={DW - 8} y={dy(0) + 14} fontSize={11} textAnchor="end" fill="var(--muted)">x</text>
          <text x={10} y={14} fontSize={11} fill="var(--muted)">y</text>
          {data.map((p, i) => {
            const hot = inBatch.has(i) && B < N;
            return <circle key={i} cx={dx(p.x)} cy={dy(p.y)} r={hot ? 5 : 3} fill={hot ? "var(--link-3)" : "var(--muted)"} fillOpacity={hot ? 1 : 0.55} {...(hot ? lB.props : {})} />;
          })}
          <g clipPath={`url(#${cid})`}>
          <line x1={dx(0)} y1={dy(sim.q[1])} x2={dx(2)} y2={dy(2 * sim.q[0] + sim.q[1])} stroke="var(--link-1)" strokeWidth={1.5} strokeDasharray="5 4" />
          <line x1={dx(0)} y1={dy(b)} x2={dx(2)} y2={dy(2 * w + b)} stroke="var(--link-5)" strokeWidth={3} />
          </g>
        </svg>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full max-w-[26rem] flex-1 basis-72 touch-none select-none"
          role="group"
          aria-label="Loss map over slope w (across) and intercept b (up)"
          onPointerMove={(e) => drag.current && e.buttons && moveStart(view.inv(...svgPoint(e, W, H)))}
          onPointerUp={() => (drag.current = false)}
        >
          <rect width={W} height={H} fill="transparent" />
          <Contours f={(a, c) => lineLoss(data, a, c)} view={view} id={`mb${seed}`} fmin={best} fmax={lineLoss(data, 4, 3)} n={13} />
          <text x={W - 6} y={H - 6} fontSize={11} textAnchor="end" fill="var(--muted)">slope w →</text>
          <text x={6} y={14} fontSize={11} fill="var(--muted)">intercept b ↑</text>
          <g {...lG.props}>
            <path d={pathD(sim.ghost)} fill="none" stroke="var(--link-1)" strokeWidth={lG.on ? 3.5 : 2} strokeDasharray="5 4" />
            <circle cx={view.sx(sim.q[0])} cy={view.sy(sim.q[1])} r={5} fill="var(--link-1)" />
            <line x1={view.sx(w)} y1={view.sy(b)} x2={view.sx(fullStep[0])} y2={view.sy(fullStep[1])} stroke="var(--link-1)" strokeWidth={lG.on ? 4 : 2.5} />
          </g>
          <g {...lN.props}>
            {cloudPts.map((c, i) => (
              <line key={i} x1={view.sx(w)} y1={view.sy(b)} x2={view.sx(c[0])} y2={view.sy(c[1])} stroke="var(--link-4)" strokeOpacity={lN.on ? 0.8 : 0.4} strokeWidth={1.2} />
            ))}
          </g>
          <g {...lM.props}>
            <path d={pathD(sim.path)} fill="none" stroke="var(--link-5)" strokeWidth={lM.on ? 3.5 : 2} strokeLinejoin="round" />
          </g>
          <circle cx={view.sx(fit[0])} cy={view.sy(fit[1])} r={4} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
          <Handle
            cx={view.sx(w)}
            cy={view.sy(b)}
            label="Ball on the loss map (arrow keys move the start)"
            valueText={`w ${fmt(w, 2)}, b ${fmt(b, 2)}, loss ${fmt(loss, 3)}`}
            onKey={(ex, ey) => moveStart([sim.path[0][0] + ex * 0.1, sim.path[0][1] + ey * 0.1])}
            onPointerDown={(e) => {
              drag.current = true;
              (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
            }}
          />
        </svg>
      </div>
    </Frame>
  );
}

export const demo: MinibatchNoiseProps = { batch: 4 };
