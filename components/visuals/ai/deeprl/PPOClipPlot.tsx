"use client";
// @visual view
// @height 980
import { useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { THROW, expectedThrow, gaussKL, gaussPdf, ppoClip, ppoClipGrad, ppoEpochs, ratioOf, sampleThrows, throwReward, type ThrowBatch } from "@/lib/ml/deeprl";
import { makeRng, type Rng } from "@/lib/ml/nn";
import { LineChart } from "../training/parts";
import { DotFigure } from "./parts";

export type PPOClipPlotProps = {
  /** "objective" (the clipped curve only), "train" (the throwing game only) or "both" (default) */
  mode?: "objective" | "train" | "both";
  /** clip range ε (default 0.2) */
  eps?: number;
  /** epochs re-using each batch (default 10) */
  epochs?: number;
  /** learning rate (default 0.6) */
  lr?: number;
  /** policy spread σ (default 0.8) */
  sigma?: number;
  /** throws per batch (default 16) */
  batch?: number;
  /** start mean throw strength μ (default 3) */
  start?: number;
  /** show the no-clip twin (pink), trained on its own batches with the same settings (default true) */
  twin?: boolean;
  /** advantage A at start in the objective panel (default 1) */
  advantage?: number;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "J" (PPO policy's expected reward, max 1), "round", "ratio" (r at the handle), "objective"
   * (clipped objective at the handle), "kl" (KL(old ‖ new) of the last PPO round), "advantage" (A slider).
   */
  task?: TaskSpec & { on?: "J" | "round" | "ratio" | "objective" | "kl" | "advantage" };
};

type Learner = { mu: number; V: number; rng: Rng; batch: ThrowBatch | null; trace: number[]; J: number[]; clipped: number };
type View = { ppo: Learner; twin: Learner; round: number; frame: number };

const AW = 400;
const AH = 210;
const ax = (a: number) => 14 + (a / THROW.max) * (AW - 28);
const ry = (r: number) => 120 - r * 70; // reward axis: 1 → 50, 0 → 120, −1 → 190

/**
 * PPOClipPlot — PPO's clipped surrogate (Schulman et al. 2017), two ways. (1) The objective: L(r) = min(r·A,
 * clip(r, 1−ε, 1+ε)·A) against the probability ratio r = π_new/π_old, for a positive or negative advantage A; drag the
 * ratio handle and watch the gradient switch off outside the trust band. (2) The throwing game: Dot throws a ball with
 * strength a ∼ N(μ, σ²); the reward is a hill peaked at 7 with the table edge at 8 (fall: −1). Each round Dot throws a
 * batch, a critic (a running average of rewards) turns rewards into advantage bars, and the actor climbs the
 * surrogate for several epochs on that same batch. Orange = PPO (clipped), pink = its twin with no clip, same settings:
 * with many epochs the twin overshoots and can fly off the table. Hollow bars = gradient clipped off. Chart: expected
 * reward per round. Logic: lib/ml/deeprl.ts. Reduced motion: no epoch animation.
 * Links: "ratio" (1 blue, the r handle / ratio axis), "adv" (2 green, advantage bars & A slider), "clip" (5 accent, the
 * clipped curve and ε band), "policy" (4 pink, bells), "reward" (3 yellow, reward hill).
 */
export function PPOClipPlot({ mode = "both", eps: e0 = 0.2, epochs: k0 = 10, lr: lr0 = 0.6, sigma = 0.8, batch = 16, start = 3, twin: tw0 = true, advantage = 1, seed = 2, title, task }: PPOClipPlotProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [eps, setEps] = useState(e0);
  const [epochs, setEpochs] = useState(k0);
  const [lr, setLr] = useState(lr0);
  const [A, setA] = useState(advantage);
  const [r, setR] = useState(1.1);
  const [showTwin, setShowTwin] = useState(tw0);
  const [playing, setPlaying] = useState(false);
  const rL = useLink("ratio");
  const aL = useLink("adv");
  const cL = useLink("clip");
  const pL = useLink("policy");
  const wL = useLink("reward");

  const newLearner = (s: number): Learner => ({ mu: start, V: 0, rng: makeRng(s), batch: null, trace: [start], J: [expectedThrow(start, sigma)], clipped: 0 });
  const fresh = (): View => ({ ppo: newLearner(seed), twin: newLearner(seed), round: 0, frame: 1e9 });
  const [view, setView] = useState<View>(fresh);
  const acc = useRef(0);

  const roundOf = (L: Learner, clip: boolean): Learner => {
    const b = sampleThrows(L.mu, sigma, batch, L.rng, L.V);
    const res = ppoEpochs(b, { epochs, lr, eps, clip });
    const mean = b.R.reduce((s, v) => s + v, 0) / b.R.length;
    const mu = Math.max(-50, Math.min(80, res.mu));
    return { ...L, batch: b, trace: res.trace, mu, V: L.V + 0.5 * (mean - L.V), J: [...L.J, expectedThrow(mu, sigma)].slice(-200), clipped: res.clippedFrac };
  };
  const model = useRef(view);
  const commit = (v: View) => {
    model.current = v;
    setView(v);
  };
  const update = () => {
    const v = model.current;
    const ppo = roundOf(v.ppo, true);
    const tw = roundOf(v.twin, false);
    commit({ ppo, twin: tw, round: v.round + 1, frame: reduced ? 1e9 : 0 });
    announce(`Round ${v.round + 1}: PPO moved from ${fmt(v.ppo.mu, 2)} to ${fmt(ppo.mu, 2)}, expected reward ${fmt(ppo.J.at(-1)!, 2)}. No-clip twin at ${fmt(tw.mu, 2)}, expected reward ${fmt(tw.J.at(-1)!, 2)}.`);
  };
  const animating = view.frame < view.ppo.trace.length - 1;
  useRaf(playing || animating, (dt) => {
    acc.current += dt;
    if (animating) {
      if (acc.current > 0.06) {
        acc.current = 0;
        commit({ ...model.current, frame: model.current.frame + 1 });
      }
    } else if (playing && acc.current > 0.35) {
      acc.current = 0;
      update();
    }
  });

  const shownMu = (L: Learner) => L.trace[Math.min(view.frame, L.trace.length - 1)];
  const muP = shownMu(view.ppo);
  const muT = shownMu(view.twin);
  const JP = view.ppo.J.at(-1)!;
  const kl = view.ppo.batch ? gaussKL(view.ppo.batch.muOld, view.ppo.mu, sigma) : 0;
  const L = ppoClip(r, A, eps);
  const g = ppoClipGrad(r, A, eps);
  const tv: Record<string, number> = { J: JP, round: view.round, ratio: r, objective: L, kl, advantage: A };
  const done = useTask(task, tv[task?.on ?? "J"]);

  // ---------- objective panel geometry
  const OW = 360;
  const OH = 230;
  const ox = (x: number) => 40 + (x / 2) * (OW - 52);
  const oy = (y: number) => OH / 2 - (y / 4.4) * (OH - 40);
  const curve = (f: (x: number) => number) => Array.from({ length: 81 }, (_, i) => i / 40).map((x, i) => `${i ? "L" : "M"}${ox(x).toFixed(1)},${oy(f(x)).toFixed(1)}`).join("");
  const dragR = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.buttons !== 1 && e.type !== "pointerdown") return;
    const b = e.currentTarget.getBoundingClientRect();
    const u = ((e.clientX - b.left) / b.width) * OW;
    setR(Math.max(0, Math.min(2, Math.round((((u - 40) / (OW - 52)) * 2) * 100) / 100)));
  };

  const bell = (mu: number) => {
    const pk = gaussPdf(mu, mu, sigma);
    return Array.from({ length: 121 }, (_, i) => (i / 120) * THROW.max).map((a, i) => `${i ? "L" : "M"}${ax(a).toFixed(1)},${(190 - (gaussPdf(a, mu, sigma) / pk) * 70).toFixed(1)}`).join("");
  };
  const hill = Array.from({ length: 121 }, (_, i) => (i / 120) * THROW.max).map((a, i) => `${i ? "L" : "M"}${ax(a).toFixed(1)},${ry(Math.max(0, throwReward(a))).toFixed(1)}`).join("");
  const b = view.ppo.batch;
  const offChart = (mu: number) => mu < 0 || mu > THROW.max;

  const desc = `PPO clipped objective with ε ${fmt(eps, 2)}: at ratio ${fmt(r, 2)} and advantage ${fmt(A, 2)} the objective is ${fmt(L, 2)}${g === 0 ? " and its gradient is switched off" : ""}. Throwing game round ${view.round}: PPO throws around ${fmt(view.ppo.mu, 2)}, expected reward ${fmt(JP, 2)}; no-clip twin at ${fmt(view.twin.mu, 2)}, expected reward ${fmt(view.twin.J.at(-1)!, 2)}.`;

  return (
    <Frame
      title={title ?? "PPO: improve the policy, but only inside a trust band"}
      desc={desc}
      controls={
        <>
          <span {...cL.props} className="contents"><Slider label="ε clip" value={eps} min={0.05} max={0.6} step={0.05} onChange={setEps} format={(v) => fmt(v, 2)} color="var(--accent)" /></span>
          {mode !== "objective" && <Slider label="epochs" value={epochs} min={1} max={30} onChange={setEpochs} />}
          {mode !== "objective" && <Slider label="step size" value={lr} min={0.05} max={1.5} step={0.05} onChange={setLr} format={(v) => fmt(v, 2)} />}
          {mode !== "train" && <span {...aL.props} className="contents"><Slider label="advantage A" value={A} min={-2} max={2} step={0.1} onChange={setA} format={(v) => fmt(v, 1)} color="var(--link-2)" /></span>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={`grid gap-4 ${mode === "both" ? "lg:grid-cols-2" : "mx-auto max-w-xl"}`}>
        {mode !== "train" && (
          <div>
            <p className="mb-1 text-xs text-muted">The clipped objective for one action. Drag along the curve to set the ratio r.</p>
            <svg viewBox={`0 0 ${OW} ${OH}`} className="w-full touch-none select-none" role="group" aria-label="Clipped objective against the probability ratio" onPointerDown={dragR} onPointerMove={dragR}>
              <rect {...cL.props} x={ox(1 - eps)} y={8} width={ox(1 + eps) - ox(1 - eps)} height={OH - 40} fill="var(--accent)" fillOpacity={cL.on ? 0.22 : 0.1} />
              <path d={`M${ox(0)},${oy(0)}H${ox(2)}M${ox(0)},8V${OH - 32}`} stroke="var(--line)" />
              {[0, 0.5, 1, 1.5, 2].map((t) => <text key={t} x={ox(t)} y={OH - 18} fontSize={13} textAnchor="middle" fill="var(--muted)">{t}</text>)}
              <text {...rL.props} x={OW - 10} y={OH - 4} fontSize={13} textAnchor="end" fill="var(--link-1)">ratio r = π_new / π_old →</text>
              <text x={6} y={oy(0) + 4} fontSize={13} fill="var(--muted)">0</text>
              <path d={curve((x) => x * A)} fill="none" stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="5 4" />
              <path {...cL.props} d={curve((x) => ppoClip(x, A, eps))} fill="none" stroke="var(--accent)" strokeWidth={cL.on ? 5 : 3.5} />
              <text x={ox(1)} y={20} fontSize={13} textAnchor="middle" fill="var(--accent)">trust band 1 ± ε</text>
              <line {...rL.props} x1={ox(r)} x2={ox(r)} y1={8} y2={OH - 32} stroke="var(--link-1)" strokeOpacity={0.5} strokeDasharray="3 3" />
              <g
                role="slider"
                tabIndex={0}
                aria-label="ratio r"
                aria-valuemin={0}
                aria-valuemax={2}
                aria-valuenow={r}
                aria-valuetext={`ratio ${fmt(r, 2)}, objective ${fmt(L, 2)}`}
                onKeyDown={(e) => {
                  const d = e.key === "ArrowRight" || e.key === "ArrowUp" ? 0.05 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -0.05 : 0;
                  if (d) {
                    e.preventDefault();
                    setR((v) => Math.max(0, Math.min(2, Math.round((v + d) * 100) / 100)));
                  }
                }}
                className="cursor-grab outline-none focus-visible:[&>circle:last-child]:stroke-[var(--ink)]"
              >
                <circle cx={ox(r)} cy={oy(L)} r={18} fill="transparent" />
                <circle cx={ox(r)} cy={oy(L)} r={8} fill="var(--link-1)" stroke="var(--surface)" strokeWidth={2} />
              </g>
            </svg>
            <p className="mt-1 flex flex-wrap gap-x-4 font-mono text-xs">
              <span {...rL.props} style={{ color: "var(--link-1)" }}>r {fmt(r, 2)}</span>
              <span {...cL.props} style={{ color: "var(--accent)" }}>L {fmt(L, 2)}</span>
              <span style={{ color: g === 0 ? "var(--link-4)" : "var(--link-2)" }}>{g === 0 ? "gradient off: no more push" : `push ${A >= 0 ? "up" : "down"} (dL/dr = ${fmt(g, 1)})`}</span>
            </p>
          </div>
        )}
        {mode !== "objective" && (
          <div>
            <div className="mb-2 flex flex-wrap items-center gap-2">
              <Button onClick={update}>🎾 1 round</Button>
              <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
              <Button onClick={() => { setPlaying(false); commit(fresh()); }}>↺ Reset</Button>
              <Button pressed={showTwin} onClick={() => setShowTwin((v) => !v)}>no-clip twin</Button>
              <span className="font-mono text-xs text-muted">round {view.round}</span>
            </div>
            <svg viewBox={`0 0 ${AW} ${AH}`} className="w-full" aria-hidden>
              <rect x={ax(THROW.cliff)} y={30} width={ax(THROW.max) - ax(THROW.cliff)} height={170} fill="var(--link-4)" fillOpacity={0.12} />
              <text x={ax(THROW.cliff) + 4} y={46} fontSize={13} fill="var(--link-4)">off the table</text>
              <path d={`M${ax(0)},190H${ax(THROW.max)}`} stroke="var(--line)" />
              {[0, 2, 4, 6, 8, 10, 12].map((t) => <text key={t} x={ax(t)} y={205} fontSize={12} textAnchor="middle" fill="var(--muted)">{t}</text>)}
              <path {...wL.props} d={hill} fill="none" stroke="var(--link-3)" strokeWidth={wL.on ? 3.5 : 2} />
              <text x={ax(THROW.peak) - 20} y={ry(1) - 6} fontSize={13} textAnchor="end" fill="var(--link-3)">🎯 reward</text>
              <g {...pL.props}>
                {b && <path d={bell(b.muOld)} fill="none" stroke="var(--muted)" strokeDasharray="4 4" />}
                {showTwin && !offChart(muT) && <path d={bell(muT)} fill="var(--link-4)" fillOpacity={0.08} stroke="var(--link-4)" strokeWidth={2} strokeDasharray="6 3" />}
                <path d={bell(muP)} fill="var(--accent)" fillOpacity={0.12} stroke="var(--accent)" strokeWidth={pL.on ? 3.5 : 2.5} />
              </g>
              {showTwin && offChart(muT) && (
                <text x={muT > THROW.max ? AW - 6 : 6} y={150} fontSize={13} textAnchor={muT > THROW.max ? "end" : "start"} fill="var(--link-4)">{muT > THROW.max ? `twin flew off: μ = ${fmt(muT, 1)} →` : `← twin lost: μ = ${fmt(muT, 1)}`}</text>
              )}
              <g {...aL.props}>
                {b && b.a.map((a, i) => {
                  if (a < 0 || a > THROW.max) return null;
                  const rr = ratioOf(a, muP, b.muOld, sigma);
                  const off = ppoClipGrad(rr, b.A[i], eps) === 0;
                  const h = Math.max(-60, Math.min(60, b.A[i] * 22));
                  const col = b.A[i] >= 0 ? "var(--link-2)" : "var(--link-4)";
                  return <rect key={i} x={ax(a) - 3} y={h >= 0 ? 120 - h : 120} width={6} height={Math.max(1, Math.abs(h))} fill={off ? "none" : col} stroke={col} strokeWidth={1.5} fillOpacity={aL.on ? 1 : 0.8} />;
                })}
              </g>
              <path d={`M${ax(0)},120H${ax(THROW.max)}`} stroke="var(--ink)" strokeOpacity={0.15} />
              <g transform={`translate(${ax(Math.max(0, Math.min(THROW.max, muP)))} 24)`}>
                <DotFigure scale={0.7} cheer={JP > 0.6} />
              </g>
            </svg>
            <p className="mt-1 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
              <span style={{ color: "var(--accent)" }}>PPO μ {fmt(view.ppo.mu, 2)} · reward {fmt(JP, 2)}</span>
              {showTwin && <span style={{ color: "var(--link-4)" }}>twin μ {fmt(view.twin.mu, 1)} · reward {fmt(view.twin.J.at(-1)!, 2)}</span>}
              <span style={{ color: "var(--link-2)" }}>critic V {fmt(view.ppo.V, 2)}</span>
              <span className="text-muted">KL {fmt(kl, 3)} · clipped {Math.round(view.ppo.clipped * 100)}%</span>
            </p>
            <div className="mt-2">
              <LineChart
                series={[
                  { label: "PPO (clipped)", pts: view.ppo.J, color: "var(--accent)" },
                  ...(showTwin ? [{ label: "no clip", pts: view.twin.J, color: "var(--link-4)", dash: "5 3" }] : []),
                ]}
                xMax={Math.max(10, view.ppo.J.length - 1)}
                yMin={-1}
                yMax={1}
                height={140}
                xLabel="round"
                yLabel="reward"
                label={`Expected reward per round: PPO ${fmt(JP, 2)}, no-clip twin ${fmt(view.twin.J.at(-1)!, 2)}`}
              />
            </div>
          </div>
        )}
      </div>
    </Frame>
  );
}

export const demo: PPOClipPlotProps = {};
