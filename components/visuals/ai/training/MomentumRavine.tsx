"use client";
// @visual view
// @height 700
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { hbOptimal, hbRate, optPath, type Fn2, type Pt } from "@/lib/ml/optim";
import { Contours, Handle, LineChart, makeView, svgPoint } from "./parts";

export type MomentumRavineProps = {
  /** "ravine": f = 0.05x² + 2y² (curvatures 0.1 and 4); "bumpy": the same plus 0.08(1 − cos 3x), little dimples along the floor. */
  surface?: "ravine" | "bumpy";
  /** Show the surface picker (default true). */
  picker?: boolean;
  /** Step size α (default 0.1). */
  alpha?: number;
  /** Momentum β (default 0.8). */
  beta?: number;
  start?: [number, number];
  /** Number of steps drawn (default 150). */
  steps?: number;
  title?: string;
  /** on: "steps" (first step with loss < 0.001; 999 if never), "final" (loss after all steps), "beta", "alpha", "rate" (ravine contraction per step) */
  task?: TaskSpec & { on?: "steps" | "final" | "beta" | "alpha" | "rate" };
};

const A = 0.08;
const FNS: Record<"ravine" | "bumpy", Fn2 & { label: string }> = {
  ravine: { label: "Ravine", f: (x, y) => 0.05 * x * x + 2 * y * y, grad: (x, y) => [0.1 * x, 4 * y] },
  bumpy: { label: "Bumpy floor", f: (x, y) => 0.05 * x * x + 2 * y * y + A * (1 - Math.cos(3 * x)), grad: (x, y) => [0.1 * x + 3 * A * Math.sin(3 * x), 4 * y] },
};
const W = 420;
const H = 210;
const view = makeView([-4, 4], [-2, 2], W, H);
const LAMBDAS = [0.1, 4];

/**
 * MomentumRavine — heavy-ball momentum in a long ravine (after Goh's Distill essay, rebuilt from scratch). The ball's
 * whole path for the chosen step size α and momentum β is drawn at once, then a ball rolls along it; the dashed blue
 * ghost is plain gradient descent with the same α. Drag the start (or Tab + arrows). Chart: loss per step on a log
 * scale. On the ravine the exact contraction per step (spectral radius of the heavy-ball iteration on curvatures 0.1
 * and 4) is shown, with a button for Polyak's optimal (α, β). "Bumpy floor" adds dimples where plain descent gets stuck.
 * Links: "beta" (2 green, β and the velocity arrow), "alpha" (1 blue, α), "grad" (5 accent, the ball and its path),
 * "v" (4 pink, the velocity arrow).
 */
export function MomentumRavine({ surface: s0 = "ravine", picker = true, alpha: a0 = 0.1, beta: b0 = 0.8, start = [-3.6, 1.2], steps = 150, title = "A heavy ball in a ravine", task }: MomentumRavineProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [surf, setSurf] = useState(s0);
  const [alpha, setAlpha] = useState(a0);
  const [beta, setBeta] = useState(b0);
  const [p0, setP0] = useState<Pt>(start);
  const [k, setK] = useState(reduced ? steps : 0);
  const [playing, setPlaying] = useState(!reduced);
  const acc = useRef(0);
  const drag = useRef(false);
  const lB = useLink("beta");
  const lA = useLink("alpha");
  const lG = useLink("grad");
  const lV = useLink("v");
  const F = FNS[surf];

  const mom = useMemo(() => optPath("momentum", F, p0, { lr: alpha, beta }, steps, 60), [F, p0, alpha, beta, steps]);
  const gd = useMemo(() => optPath("sgd", F, p0, { lr: alpha }, steps, 60), [F, p0, alpha, steps]);
  const lossM = mom.path.map(([x, y]) => F.f(x, y));
  const lossG = gd.path.map(([x, y]) => F.f(x, y));
  const hit = lossM.findIndex((v) => v < 1e-3);
  const final = mom.diverged ? Infinity : lossM.at(-1)!;
  const rate = hbRate(alpha, beta, LAMBDAS);
  const value = task?.on === "final" ? final : task?.on === "beta" ? beta : task?.on === "alpha" ? alpha : task?.on === "rate" ? rate : hit < 0 ? 999 : hit;
  const done = useTask(task, value);

  useRaf(playing && k < mom.path.length - 1, (dt) => {
    acc.current += dt * 40;
    if (acc.current >= 1) {
      const n = Math.floor(acc.current);
      acc.current -= n;
      setK((v) => Math.min(mom.path.length - 1, v + n));
    }
  });
  const restart = () => {
    setK(reduced ? steps : 0);
    setPlaying(!reduced);
  };
  const change = (fn: () => void) => {
    fn();
    restart();
  };
  const kk = Math.min(k, mom.path.length - 1);
  const ball = mom.path[kk];
  const prev = mom.path[Math.max(0, kk - 1)];
  const pathD = (pts: Pt[]) => pts.map((p, i) => `${i ? "L" : "M"}${view.sx(p[0]).toFixed(1)} ${view.sy(p[1]).toFixed(1)}`).join("");
  const moveStart = (p: Pt) => change(() => setP0([Math.max(-3.9, Math.min(3.9, p[0])), Math.max(-1.9, Math.min(1.9, p[1]))]));
  const opt = hbOptimal(0.1, 4);
  const stepsTo = rate < 1 ? Math.ceil(Math.log(1e-3) / Math.log(rate)) : Infinity;

  return (
    <Frame
      title={title}
      desc={`${F.label}. Step size ${fmt(alpha, 2)}, momentum ${fmt(beta, 2)}. ${mom.diverged ? "The ball flies off: unstable." : `After ${steps} steps loss ${fmt(final, 4)}${hit >= 0 ? `, below 0.001 at step ${hit}` : ""}.`} Plain descent ends at loss ${fmt(lossG.at(-1)!, 4)}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            {picker &&
              (["ravine", "bumpy"] as const).map((s) => (
                <Button key={s} pressed={surf === s} onClick={() => change(() => { setSurf(s); announce(FNS[s].label); })}>
                  {FNS[s].label}
                </Button>
              ))}
            <PlayButton playing={playing && kk < mom.path.length - 1} onToggle={() => (kk >= mom.path.length - 1 ? restart() : setPlaying(!playing))} />
            <Button onClick={() => { setPlaying(false); setK(Math.min(mom.path.length - 1, kk + 1)); }}>Step</Button>
            {surf === "ravine" && (
              <Button onClick={() => change(() => { setAlpha(Math.round(opt.alpha * 100) / 100); setBeta(Math.round(opt.beta * 100) / 100); announce("Polyak's best settings for this ravine."); })}>
                Best (α, β)
              </Button>
            )}
          </div>
          <Slider label="step size α" value={alpha} min={0.01} max={1} step={0.01} onChange={(v) => change(() => setAlpha(v))} format={(v) => fmt(v, 2)} color="var(--link-1)" />
          <Slider label="momentum β" value={beta} min={0} max={0.99} step={0.01} onChange={(v) => change(() => setBeta(v))} format={(v) => fmt(v, 2)} color="var(--link-2)" />
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            {mom.diverged ? (
              <span style={{ color: "var(--bad)" }}>Unstable: the ball flies out of the ravine.</span>
            ) : (
              <>
                step {kk} · <span style={{ color: "var(--link-5)" }}>loss {fmt(lossM[kk], 4)}</span>
                {hit >= 0 ? ` · below 0.001 at step ${hit}` : ` · not below 0.001 in ${steps} steps`}
              </>
            )}
            {surf === "ravine" && <> · error ×{fmt(rate, 3)} per step{rate < 1 ? ` (≈${stepsTo} steps per ÷1000)` : " (no convergence)"}</>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="group"
        aria-label="Contour map of the ravine with the ball's path"
        onPointerMove={(e) => drag.current && e.buttons && moveStart(view.inv(...svgPoint(e, W, H)))}
        onPointerUp={() => (drag.current = false)}
        onPointerDown={(e) => {
          if (e.target === e.currentTarget) moveStart(view.inv(...svgPoint(e, W, H)));
        }}
      >
        <Contours f={F.f} view={view} id={surf} fmin={0} fmax={F.f(4, 2)} n={12} />
        <circle cx={view.sx(0)} cy={view.sy(0)} r={4} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
        <path d={pathD(gd.path)} fill="none" stroke="var(--link-1)" strokeWidth={lA.on ? 3 : 1.6} strokeDasharray="5 4" strokeOpacity={0.9} {...lA.props} />
        <g {...lG.props}>
          <path d={pathD(mom.path)} fill="none" stroke="var(--link-5)" strokeOpacity={0.3} strokeWidth={1.5} />
          <path d={pathD(mom.path.slice(0, kk + 1))} fill="none" stroke="var(--link-5)" strokeWidth={lG.on ? 4 : 2.4} strokeLinejoin="round" />
        </g>
        <g {...lV.props}>
          <line x1={view.sx(ball[0])} y1={view.sy(ball[1])} x2={view.sx(ball[0] + (ball[0] - prev[0]) * 3)} y2={view.sy(ball[1] + (ball[1] - prev[1]) * 3)} stroke="var(--link-4)" strokeWidth={lV.on || lB.on ? 4 : 2.5} strokeLinecap="round" {...lB.props} />
        </g>
        <circle cx={view.sx(ball[0])} cy={view.sy(ball[1])} r={7} fill="var(--link-5)" stroke="var(--surface)" strokeWidth={2} pointerEvents="none" />
        <Handle
          cx={view.sx(p0[0])}
          cy={view.sy(p0[1])}
          r={6}
          color="var(--ink)"
          label="Start point (arrow keys move it)"
          valueText={`start x ${fmt(p0[0], 1)}, y ${fmt(p0[1], 1)}`}
          onKey={(ex, ey) => moveStart([p0[0] + ex * 0.1, p0[1] + ey * 0.1])}
          onPointerDown={(e) => {
            drag.current = true;
            (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
          }}
        />
      </svg>
      <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs">
        <li style={{ color: "var(--link-5)" }}>━━ with momentum β = {fmt(beta, 2)}</li>
        <li style={{ color: "var(--link-1)" }}>╌╌ plain gradient descent (β = 0)</li>
        <li style={{ color: "var(--link-4)" }}>━ velocity</li>
      </ul>
      <div className="mt-3 max-w-xl">
        <LineChart
          label={`Loss per step, log scale. Momentum ends at ${fmt(final, 4)}, plain descent at ${fmt(lossG.at(-1)!, 4)}.`}
          series={[
            { label: "momentum", pts: lossM, color: "var(--link-5)" },
            { label: "plain descent", pts: lossG, color: "var(--link-1)", dash: "5 4" },
          ]}
          xMax={steps}
          log
          yMin={1e-6}
          yMax={Math.max(10, lossM[0] * 2)}
          marker={kk}
          height={140}
          legend={false}
        />
      </div>
    </Frame>
  );
}

export const demo: MomentumRavineProps = {};
