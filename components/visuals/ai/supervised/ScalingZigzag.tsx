"use client";
// @visual view
// @height 720
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { gdPath, scaledQuad, stepsToTol, type P2 } from "@/lib/ml/supervised";
import { Contours, makeView } from "../training/parts";

export type ScalingZigzagProps = {
  /** How many times bigger feature 2's numbers are than feature 1's (1–10, default 6). */
  scale?: number;
  /** Correlation ρ between the two features (default 0.4). */
  rho?: number;
  /** Step sizes for the raw and the standardised run (default: each panel's best fixed step 2/(λmax+λmin)). */
  lrRaw?: number;
  lrScaled?: number;
  /** Steps computed (default 200). */
  steps?: number;
  title?: string;
  /** on: "rawSteps" | "scaledSteps" (steps until the loss is 1000× smaller; 999 if never), "kappa" (raw condition number), "scale", "lrRaw" */
  task?: TaskSpec & { on?: "rawSteps" | "scaledSteps" | "kappa" | "scale" | "lrRaw" };
};

const S = 240;
const V = makeView([-0.4, 1.6], [-0.4, 1.6], S, S);

/**
 * ScalingZigzag — the same model trained twice by gradient descent from w = 0. Left: raw features, where feature 2's
 * numbers are `scale` times bigger, so the loss valley is a thin ellipse (condition number κ ∝ scale²) and the
 * biggest safe step only crawls along it while zig-zagging across. Right: standardised features (mean 0, sd 1): the
 * valley is nearly round and the ball heads almost straight for the bottom. Each panel has its own step size (Best
 * sets 2/(λmax+λmin)); push the raw η past 2/λmax and it explodes. Both runs are the same model in different units:
 * the loss at every step is directly comparable.
 * Links: "raw" (4 pink, the raw run), "scaled" (2 green, the standardised run), "kappa" (3 yellow, κ), "scale"
 * (1 blue, the scale slider).
 */
export function ScalingZigzag({ scale: s0 = 6, rho = 0.4, lrRaw, lrScaled, steps = 200, title = "Zig-zag vs straight shot", task }: ScalingZigzagProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [s, setS] = useState(s0);
  const raw = useMemo(() => scaledQuad(s, rho), [s, rho]);
  const sc = useMemo(() => scaledQuad(1, rho), [rho]);
  const [etaR, setEtaR] = useState(lrRaw ?? Math.round(scaledQuad(s0, rho).lrBest * 1e4) / 1e4);
  const [etaS, setEtaS] = useState(lrScaled ?? Math.round(sc.lrBest * 100) / 100);
  const [k, setK] = useState(reduced ? steps : 0);
  const [playing, setPlaying] = useState(!reduced);
  const acc = useRef(0);
  const rL = useLink("raw");
  const sL = useLink("scaled");
  const kL = useLink("kappa");
  const scL = useLink("scale");

  const runR = useMemo(() => gdPath(raw.grad, [0, 0], etaR, steps, 50), [raw, etaR, steps]);
  const runS = useMemo(() => gdPath(sc.grad, [0, 0], etaS, steps, 50), [sc, etaS, steps]);
  const lossR = runR.path.map(raw.f);
  const lossS = runS.path.map(sc.f);
  const nR = runR.diverged ? -1 : stepsToTol(lossR, 0, 1e-3);
  const nS = runS.diverged ? -1 : stepsToTol(lossS, 0, 1e-3);
  const tv = { rawSteps: nR < 0 ? 999 : nR, scaledSteps: nS < 0 ? 999 : nS, kappa: raw.kappa, scale: s, lrRaw: etaR };
  const done = useTask(task, tv[task?.on ?? "scaledSteps"]);

  useRaf(playing, (dt) => {
    acc.current += dt * 30;
    if (acc.current < 1) return;
    const n = Math.floor(acc.current);
    acc.current -= n;
    const nk = Math.min(steps, k + n);
    setK(nk);
    if (nk >= steps) setPlaying(false);
  });
  const restart = () => {
    acc.current = 0;
    setK(reduced ? steps : 0);
    setPlaying(!reduced);
  };

  const panel = (which: "raw" | "scaled") => {
    const q = which === "raw" ? raw : sc;
    const run = which === "raw" ? runR : runS;
    const losses = which === "raw" ? lossR : lossS;
    const n = which === "raw" ? nR : nS;
    const col = which === "raw" ? "var(--link-4)" : "var(--link-2)";
    const lk = which === "raw" ? rL : sL;
    const kk = Math.min(k, run.path.length - 1);
    const pts = run.path.slice(0, kk + 1);
    const d = pts.map((p, i) => `${i ? "L" : "M"}${V.sx(Math.max(-3, Math.min(4, p[0]))).toFixed(1)} ${V.sy(Math.max(-3, Math.min(4, p[1]))).toFixed(1)}`).join("");
    const ball: P2 = run.path[kk];
    const inView = Math.abs(ball[0] - 0.6) < 1 && Math.abs(ball[1] - 0.6) < 1;
    return (
      <div className="min-w-0 flex-1" {...lk.props}>
        <div className="mb-1 flex items-baseline justify-between gap-2 text-xs">
          <span style={{ color: col }} className="font-semibold">{which === "raw" ? `raw: feature 2 is ×${s}` : "standardised"}</span>
          <span className="font-mono text-muted" {...kL.props}>κ = {fmt(q.kappa, 1)}</span>
        </div>
        <svg viewBox={`0 0 ${S} ${S}`} className="w-full rounded-lg border border-line" role="img" aria-label={`${which === "raw" ? "Raw" : "Standardised"} features: loss contours and the gradient-descent path from the origin. ${run.diverged ? "Diverged." : n >= 0 ? `Loss 1000 times smaller after ${n} steps.` : `Not converged in ${steps} steps.`}`}>
          <Contours f={(a, b) => q.f([a, b])} view={V} id={`sz${which}${s}${rho}`} fmin={0} fmax={q.f([0, 0]) * 3} n={11} res={60} />
          <path d={`M0 ${V.sy(0)}H${S}M${V.sx(0)} 0V${S}`} stroke="var(--ink)" strokeOpacity={0.2} />
          <text x={V.sx(q.wstar[0])} y={V.sy(q.wstar[1]) + 5} fontSize={15} textAnchor="middle" fill="var(--link-3)">★</text>
          <path d={d} fill="none" stroke={col} strokeWidth={lk.on ? 3.2 : 2} strokeLinejoin="round" />
          {inView && <circle cx={V.sx(ball[0])} cy={V.sy(ball[1])} r={6} fill={col} stroke="var(--surface)" strokeWidth={2} />}
          <text x={6} y={S - 6} fontSize={10} fill="var(--muted)">w₁ →</text>
          <text x={V.sx(0) + 4} y={12} fontSize={10} fill="var(--muted)">w₂ ↑</text>
        </svg>
        <p className="mt-1 font-mono text-xs tabular-nums">
          step {kk} · loss <span style={{ color: col }}>{fmt(losses[kk] ?? NaN, 4)}</span>
        </p>
        <p className="font-mono text-xs tabular-nums" style={{ color: run.diverged ? "var(--bad)" : undefined }}>
          {run.diverged ? `exploded: η > 2/λmax = ${fmt(q.lrMax, 3)}` : n >= 0 ? `✓ 1000× smaller after ${n} steps` : `still going after ${steps} steps`}
        </p>
      </div>
    );
  };

  return (
    <Frame
      title={title}
      desc={`Feature 2 is ${s} times larger. Raw: κ ${fmt(raw.kappa, 1)}, η ${fmt(etaR, 3)}, ${runR.diverged ? "diverged" : nR >= 0 ? `${nR} steps` : "not converged"}. Standardised: κ ${fmt(sc.kappa, 1)}, η ${fmt(etaS, 2)}, ${runS.diverged ? "diverged" : nS >= 0 ? `${nS} steps` : "not converged"}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing} onToggle={() => (k >= steps ? restart() : reduced ? setK(steps) : setPlaying(!playing))} />
            <Button onClick={restart}>Restart</Button>
            <Button onClick={() => { setEtaR(Math.round(raw.lrBest * 1e4) / 1e4); setEtaS(Math.round(sc.lrBest * 100) / 100); restart(); announce("Best fixed step for each panel."); }}>Best η each</Button>
          </div>
          <div {...scL.props} className="flex min-w-0 flex-1 basis-56">
            <Slider label="feature 2 ×" value={s} min={1} max={10} step={1} onChange={(v) => { setS(v); setEtaR(Math.round(scaledQuad(v, rho).lrBest * 1e4) / 1e4); restart(); }} color="var(--link-1)" />
          </div>
          <Slider label="η raw" value={etaR} min={0.001} max={Math.min(0.9, raw.lrMax * 1.5)} step={0.0001} onChange={(v) => { setEtaR(v); restart(); }} format={(v) => fmt(v, 4)} color="var(--link-4)" />
          <Slider label="η scaled" value={etaS} min={0.01} max={1.2} step={0.01} onChange={(v) => { setEtaS(v); restart(); }} format={(v) => fmt(v, 2)} color="var(--link-2)" />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-col gap-3 sm:flex-row">
        {panel("raw")}
        {panel("scaled")}
      </div>
    </Frame>
  );
}

export const demo: ScalingZigzagProps = {};
