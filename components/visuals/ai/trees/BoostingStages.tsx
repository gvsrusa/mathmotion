"use client";
// @visual view
// @height 940
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { boost, boostCurve, boostData, boostTruth, evalPiecewise, predictBoost, type BoostLoss } from "@/lib/ml/trees";
import { Pills } from "../aiKit";
import { Axes, Legend, Stat, clamp, lin, polyPts } from "./parts";

export type BoostingStagesProps = {
  /** training dots (default 30) and noise (default 0.18) */
  n?: number;
  noise?: number;
  seed?: number;
  /** learning rate ν (shrinkage) 0.05–1 (default 0.3) */
  lr?: number;
  /** depth of each little tree, 1 = stump (default 1) */
  depth?: number;
  /** loss: "squared" (fit residuals, default) or "absolute" (fit their signs, median leaves) */
  loss?: BoostLoss;
  /** stages shown at the start (default 0) and the most stages (default 80) */
  stage?: number;
  maxStages?: number;
  /** show the loss switch (default false) */
  lossSwitch?: boolean;
  title?: string;
  /** Visual exercise. `on`: "stage", "trainMSE", "testMSE", "lr", "depth". */
  task?: TaskSpec & { on?: "stage" | "trainMSE" | "testMSE" | "lr" | "depth" };
};

const W = 360;

/**
 * BoostingStages — gradient boosting as a team of tiny trees, each fixing what the previous ones got wrong.
 * Top: the dots, the hidden curve (dashed) and the model so far F_m (orange staircase). Middle: the leftovers
 * (residuals, pink stems) and the next little tree h_{m+1} fitted to them (blue). Bottom: training and test error
 * against the number of stages. Step, Play or scrub the stage; change the learning rate ν and tree depth; drag a dot
 * up or down (keyboard: focus the top plot, ←/→ pick a dot, ↑/↓ move it) to make an outlier. With loss "absolute"
 * each tree fits only the signs of the residuals, so one wild dot cannot pull the model far.
 * Links: "model" (5 accent, F_m), "residual" (4 pink), "tree" (1 blue, the next tree), "lr" (2 green, ν), "test" (3 yellow).
 */
export function BoostingStages({
  n = 30, noise = 0.18, seed = 5, lr: lr0 = 0.3, depth: d0 = 1, loss: loss0 = "squared", stage = 0, maxStages = 80, lossSwitch = false,
  title = "Little trees fix each other’s mistakes", task,
}: BoostingStagesProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const base = useMemo(() => boostData(n, noise, seed), [n, noise, seed]);
  const test = useMemo(() => boostData(200, noise, seed + 101), [noise, seed]);
  const [ys, setYs] = useState(base.ys);
  const [m, setM] = useState(stage);
  const [lr, setLr] = useState(lr0);
  const [depth, setDepth] = useState(d0);
  const [loss, setLoss] = useState<BoostLoss>(loss0);
  const [sel, setSel] = useState(Math.floor(n / 2));
  const [drag, setDrag] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const acc = useRef(0);
  const svg = useRef<SVGSVGElement>(null);
  const xs = base.xs;

  const model = useMemo(() => boost(xs, ys, { stages: maxStages, lr, depth, loss, minLeaf: depth >= 3 ? 1 : 2 }), [xs, ys, maxStages, lr, depth, loss]);
  const trainC = useMemo(() => boostCurve(model, xs, ys), [model, xs, ys]);
  const testC = useMemo(() => boostCurve(model, test.xs, test.ys), [model, test]);
  const bestTest = testC.indexOf(Math.min(...testC));

  const gx = useMemo(() => Array.from({ length: 241 }, (_, i) => -1 + i / 120), []);
  const F = gx.map((x) => predictBoost(model, x, m));
  const next = m < maxStages ? model.trees[m] : null;
  const resid = ys.map((y, i) => y - predictBoost(model, xs[i], m));
  const tv: Record<string, number> = { stage: m, trainMSE: trainC[m], testMSE: testC[m], lr, depth };
  const done = useTask(task, tv[task?.on ?? "stage"]);
  const lModel = useLink("model");
  const lRes = useLink("residual");
  const lTree = useLink("tree");
  const lLr = useLink("lr");
  const lTest = useLink("test");

  const go = (v: number) => {
    const s = clamp(v, 0, maxStages);
    setM(s);
    if (s !== m) announce(`Stage ${s}: training error ${fmt(trainC[s], 3)}, test error ${fmt(testC[s], 3)}.`);
  };
  useRaf(playing, (dt) => {
    acc.current += dt;
    if (acc.current > 0.35) {
      acc.current = 0;
      if (m >= maxStages) setPlaying(false);
      else setM(m + 1);
    }
  });

  // top plot
  const sx = lin(-1, 1, 30, W - 8);
  const sy = lin(-1.6, 1.6, 200, 8);
  const moveDot = (i: number, y: number) => setYs((v) => v.map((w, j) => (j === i ? clamp(y, -1.55, 1.55) : w)));
  const toY = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    return sy.inv(((e.clientY - r.top) / r.height) * 212);
  };
  const toX = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    return sx.inv(((e.clientX - r.left) / r.width) * W);
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const s = clamp(sel + (e.key === "ArrowLeft" ? -1 : 1), 0, n - 1);
      setSel(s);
      announce(`Dot ${s + 1} at height ${fmt(ys[s])}.`);
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      moveDot(sel, ys[sel] + (e.key === "ArrowUp" ? 0.1 : -0.1) * (e.shiftKey ? 4 : 1));
    }
  };
  // residual plot
  const rMax = Math.max(0.4, ...resid.map(Math.abs)) * 1.1;
  const ry = lin(-rMax, rMax, 140, 10);
  // error chart
  const eMax = Math.max(...trainC.slice(0, 2), ...testC.slice(0, 2)) * 1.1;
  const ex = lin(0, maxStages, 40, W - 10);
  const ey = lin(0, eMax, 150, 10);
  const stages = trainC.map((_, i) => i);
  const outlier = ys.some((y, i) => Math.abs(y - base.ys[i]) > 0.6);

  const desc = `Gradient boosting, stage ${m} of ${maxStages}, learning rate ${lr}, trees of depth ${depth}, ${loss} loss. Training error ${fmt(trainC[m], 3)}, test error ${fmt(testC[m], 3)}; the best test error ${fmt(testC[bestTest], 3)} is at stage ${bestTest}.${outlier ? " One dot has been dragged far away." : ""}`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Slider label="stage m" value={m} min={0} max={maxStages} onChange={go} />
          <Slider label="learning rate ν" value={lr} min={0.05} max={1} step={0.05} onChange={setLr} format={(v) => fmt(v)} color="var(--link-2)" />
          <Pills label="Tree depth" value={depth} options={[1, 2, 3].map((v) => ({ v, label: v === 1 ? "1 (stump)" : String(v) }))} onChange={setDepth} />
          {lossSwitch && <Pills label="Loss" value={loss} options={[{ v: "squared", label: "squared" }, { v: "absolute", label: "absolute" }]} onChange={setLoss} />}
          {outlier && <Button onClick={() => setYs(base.ys)}>Put the dots back</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Button onClick={() => go(m + 1)}>➕ Next tree</Button>
        {!reduced && <PlayButton playing={playing} onToggle={() => { if (m >= maxStages) setM(0); setPlaying((p) => !p); }} />}
        <Button onClick={() => go(m - 1)}>← Back</Button>
        <Button onClick={() => { setM(0); setPlaying(false); }}>↺ Start over</Button>
        <span className="font-mono text-sm tabular-nums text-muted">
          stage <span className="text-ink">{m}</span> · <span {...lLr.props} style={{ color: "var(--link-2)" }}>ν = {fmt(lr)}</span>
        </span>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <p className="mb-1 text-xs text-muted">The model so far: <span style={{ color: "var(--accent)" }}>F<sub>{m}</sub>(x)</span> = start + ν·(tree 1 + … + tree {m})</p>
          <svg
            ref={svg}
            viewBox={`0 0 ${W} 212`}
            className="w-full touch-none select-none rounded-lg outline-offset-2"
            role="group"
            tabIndex={0}
            aria-label={`Dots and the model. Left and right arrows pick a dot (now dot ${sel + 1}), up and down move it.`}
            onKeyDown={onKey}
            onPointerDown={(e) => {
              const x = toX(e);
              const y = toY(e);
              let b = -1;
              let d = 0.12;
              xs.forEach((v, i) => {
                const e2 = Math.hypot(v - x, (ys[i] - y) / 1.6);
                if (e2 < d) {
                  d = e2;
                  b = i;
                }
              });
              if (b >= 0) {
                setDrag(b);
                setSel(b);
                svg.current!.setPointerCapture(e.pointerId);
              }
            }}
            onPointerMove={(e) => drag !== null && moveDot(drag, toY(e))}
            onPointerUp={() => setDrag(null)}
          >
            <Axes sx={sx} sy={sy} xTicks={[-1, 0, 1]} yTicks={[-1.5, 0, 1.5]} />
            <polyline points={polyPts(gx, gx.map(boostTruth), sx, sy)} fill="none" stroke="var(--muted)" strokeDasharray="3 4" />
            <polyline points={polyPts(gx, F, sx, sy)} {...lModel.props} fill="none" stroke="var(--accent)" strokeWidth={lModel.on ? 5 : 3} strokeLinejoin="round" />
            {xs.map((x, i) => (
              <circle key={i} cx={sx(x)} cy={sy(ys[i])} r={i === sel ? 6.5 : 4.5} fill="var(--ink)" stroke={i === sel ? "var(--accent)" : "var(--surface)"} strokeWidth={i === sel ? 2.5 : 1} className="cursor-grab" />
            ))}
          </svg>
          <p className="mb-1 mt-3 text-xs text-muted">
            What’s left to fix: <span style={{ color: "var(--link-4)" }}>leftovers y − F<sub>{m}</sub></span> and <span style={{ color: "var(--link-1)" }}>tree {m + 1}’s guess</span>
          </p>
          <svg viewBox={`0 0 ${W} 160`} className="w-full" role="img" aria-label={`Residuals after stage ${m}; the next tree is fitted to them`}>
            <Axes sx={sx} sy={ry} xTicks={[-1, 0, 1]} yTicks={[-Math.round(rMax * 10) / 10, 0, Math.round(rMax * 10) / 10]} />
            <line x1={sx(-1)} x2={sx(1)} y1={ry(0)} y2={ry(0)} stroke="var(--ink)" strokeOpacity={0.4} />
            <g {...lRes.props}>
              {xs.map((x, i) => (
                <g key={i}>
                  <line x1={sx(x)} x2={sx(x)} y1={ry(0)} y2={ry(resid[i])} stroke="var(--link-4)" strokeWidth={lRes.on ? 3.5 : 2} />
                  <circle cx={sx(x)} cy={ry(resid[i])} r={3} fill="var(--link-4)" />
                </g>
              ))}
            </g>
            {next && <polyline points={polyPts(gx, gx.map((x) => evalPiecewise(next, x)), sx, ry)} {...lTree.props} fill="none" stroke="var(--link-1)" strokeWidth={lTree.on ? 5 : 3} />}
          </svg>
        </div>
        <div>
          <svg viewBox={`0 0 ${W} 180`} className="w-full" role="img" aria-label={`Error against stage: training ${fmt(trainC[m], 3)}, test ${fmt(testC[m], 3)} at stage ${m}`}>
            <Axes sx={ex} sy={ey} xTicks={[0, maxStages / 2, maxStages]} yTicks={[0, +(eMax / 2).toFixed(2), +eMax.toFixed(2)]} xLabel="stage (number of trees)" yLabel="mean squared error" fmtX={(v) => String(v)} />
            <polyline points={polyPts(stages, trainC.map((v) => Math.min(v, eMax)), ex, ey)} fill="none" stroke="var(--accent)" strokeWidth={2.5} />
            <polyline points={polyPts(stages, testC.map((v) => Math.min(v, eMax)), ex, ey)} {...lTest.props} fill="none" stroke="var(--link-3)" strokeWidth={lTest.on ? 4.5 : 2.5} strokeDasharray="6 3" />
            <line x1={ex(m)} x2={ex(m)} y1={ey(0)} y2={ey(eMax)} stroke="var(--ink)" strokeOpacity={0.5} />
            <circle cx={ex(bestTest)} cy={ey(testC[bestTest])} r={5} fill="none" stroke="var(--link-3)" strokeWidth={2} />
          </svg>
          <Legend items={[{ label: "training error", color: "var(--accent)" }, { label: "test error (new dots)", color: "var(--link-3)", dash: true }]} />
          <div className="mt-3 grid grid-cols-2 gap-2">
            <Stat label="train error" value={fmt(trainC[m], 3)} color="var(--accent)" />
            <Stat label="test error" value={fmt(testC[m], 3)} color="var(--link-3)" note={`best ${fmt(testC[bestTest], 3)} at stage ${bestTest}`} />
          </div>
          <p className="mt-2 text-xs text-muted">Drag a dot far up to make an outlier, then watch which trees chase it.</p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: BoostingStagesProps = { stage: 3, lossSwitch: true };
