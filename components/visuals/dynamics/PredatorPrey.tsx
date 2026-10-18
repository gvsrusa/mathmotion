"use client";
// @visual view
// @height 820
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Curve, Legend, Plot, Pt, Rule, type R2 } from "./kit";
import { lotkaVolterra, lvEquilibrium, solveN } from "@/lib/math/dynamics";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const DT = 0.01;

export type PredatorPreyProps = {
  /** Rabbit birth rate α (slider 0.2–2). Default 1. */
  alpha?: number;
  /** Rate foxes eat rabbits β (slider 0.1–1). Default 0.5. */
  beta?: number;
  /** Fox death rate γ (slider 0.2–2). Default 0.75. */
  gamma?: number;
  /** Fox growth per rabbit eaten δ (slider 0.05–1). Default 0.25. */
  delta?: number;
  /** Starting rabbits and foxes (in hundreds). Default 5 and 1. */
  x0?: number;
  y0?: number;
  /** Simulated time. Default 30. */
  T?: number;
  /** Show the meadow animation. Default true. */
  meadow?: boolean;
  /** Show the phase-plane loop. Default true. */
  phase?: boolean;
  title?: string;
  /**
   * on: "alpha" | "beta" | "gamma" | "delta" | "x0" | "y0" (sliders) | "eqx" | "eqy" (equilibrium γ/δ, α/β) |
   * "period" (time between rabbit peaks) | "maxPrey" | "maxPred" (peaks over the run).
   */
  task?: TaskSpec & { on?: "alpha" | "beta" | "gamma" | "delta" | "x0" | "y0" | "eqx" | "eqy" | "period" | "maxPrey" | "maxPred" };
};

/** Seeded pseudo-random positions so the meadow does not jitter between frames. */
function spots(n: number, seed: number): R2[] {
  let s = seed;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  return Array.from({ length: n }, () => [8 + r() * 284, 14 + r() * 92]);
}
const RAB = spots(80, 7);
const FOX = spots(40, 99);

/**
 * Lotka–Volterra foxes and rabbits: x' = αx − βxy, y' = δxy − γy. A meadow shows rabbits (green)
 * and foxes (orange) in proportion to the populations as time runs; the time series shows the
 * fox peak lagging the rabbit peak, and the phase plane (rabbits, foxes) shows a closed loop
 * around the equilibrium (γ/δ, α/β). Precomputed with RK4. Links: "prey" (2 green, rabbits),
 * "pred" (5 accent, foxes), "eq" (3 yellow, equilibrium), "loop" (1 blue, phase-plane orbit).
 */
export function PredatorPrey({ alpha: a0 = 1, beta: b0 = 0.5, gamma: g0 = 0.75, delta: d0 = 0.25, x0: xx0 = 5, y0: yy0 = 1, T = 30, meadow = true, phase = true, title = "Foxes and rabbits", task }: PredatorPreyProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [al, setAl] = useState(a0);
  const [be, setBe] = useState(b0);
  const [ga, setGa] = useState(g0);
  const [de, setDe] = useState(d0);
  const [x0, setX0] = useState(xx0);
  const [y0, setY0] = useState(yy0);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const tRef = useRef(0);

  const sol = useMemo(() => solveN(lotkaVolterra(al, be, ga, de), 0, [x0, y0], DT, Math.round(T / DT)), [al, be, ga, de, x0, y0, T]);
  useRaf(playing, (dt) => {
    let nt = tRef.current + dt * 2;
    if (nt > T) nt = 0;
    tRef.current = nt;
    setT(nt);
  });
  const tt = reduced ? T : t;
  const idx = Math.min(sol.length - 1, Math.round(tt / DT));
  const [x, y] = sol[idx];
  const [ex, ey] = lvEquilibrium(al, be, ga, de);
  const stats = useMemo(() => {
    let mx = 0;
    let my = 0;
    const peaks: number[] = [];
    for (let i = 1; i < sol.length - 1; i++) {
      mx = Math.max(mx, sol[i][0]);
      my = Math.max(my, sol[i][1]);
      if (sol[i][0] > sol[i - 1][0] && sol[i][0] >= sol[i + 1][0]) peaks.push(i * DT);
    }
    const period = peaks.length >= 2 ? (peaks.at(-1)! - peaks[0]) / (peaks.length - 1) : NaN;
    return { mx: Math.max(mx, x0), my: Math.max(my, y0), period };
  }, [sol, x0, y0]);
  const yTop = Math.max(stats.mx, stats.my, ex, ey) * 1.1;
  const stride = 5;
  const prey = useMemo(() => sol.filter((_, i) => i % stride === 0).map((s, i): R2 => [i * stride * DT, s[0]]), [sol]);
  const pred = useMemo(() => sol.filter((_, i) => i % stride === 0).map((s, i): R2 => [i * stride * DT, s[1]]), [sol]);
  const loop = useMemo(() => sol.filter((_, i) => i % stride === 0).map((s): R2 => [s[0], s[1]]), [sol]);
  const k = reduced ? prey.length : Math.floor(idx / stride) + 1;

  const value = { alpha: al, beta: be, gamma: ga, delta: de, x0, y0, eqx: ex, eqy: ey, period: stats.period, maxPrey: stats.mx, maxPred: stats.my }[task?.on ?? "eqx"];
  const done = useTask(task, value);
  const lPrey = useLink("prey");
  const lPred = useLink("pred");
  const lLoop = useLink("loop");

  const scale = 80 / Math.max(stats.mx, 1e-9);
  const nR = Math.round(Math.min(80, x * scale));
  const nF = Math.round(Math.min(40, y * scale));
  const sl = (label: string, v: number, set: (n: number) => void, min: number, max: number, step: number, color?: string) => (
    <Slider
      label={label}
      value={v}
      min={min}
      max={max}
      step={step}
      color={color}
      format={(n) => fmt(n)}
      onChange={(n) => {
        set(n);
        tRef.current = 0;
        setT(0);
      }}
    />
  );

  return (
    <Frame
      title={title}
      desc={`α = ${fmt(al)}, β = ${fmt(be)}, γ = ${fmt(ga)}, δ = ${fmt(de)}. Equilibrium at ${fmt(ex)} rabbits, ${fmt(ey)} foxes. Cycle period about ${fmt(stats.period, 1)}. At t = ${fmt(tt, 1)}: ${fmt(x)} rabbits, ${fmt(y)} foxes (hundreds).`}
      controls={
        <>
          {!reduced && <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />}
          <Button
            onClick={() => {
              tRef.current = 0;
              setT(0);
            }}
          >
            ↺ Restart
          </Button>
          <Button
            onClick={() => {
              setX0(ex);
              setY0(ey);
              tRef.current = 0;
              setT(0);
              announce("Started at the equilibrium: nothing changes.");
            }}
          >
            Start at balance
          </Button>
          {sl("rabbit births α", al, setAl, 0.2, 2, 0.05, "var(--link-2)")}
          {sl("hunting β", be, setBe, 0.1, 1, 0.05)}
          {sl("fox deaths γ", ga, setGa, 0.2, 2, 0.05, "var(--accent)")}
          {sl("fox growth δ", de, setDe, 0.05, 1, 0.05)}
          {sl("rabbits x₀", x0, setX0, 0.5, 10, 0.1, "var(--link-2)")}
          {sl("foxes y₀", y0, setY0, 0.2, 6, 0.1, "var(--accent)")}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            t = {fmt(tt, 1)} · <span style={{ color: "var(--link-2)" }}>rabbits {fmt(x)}</span> · <span style={{ color: "var(--accent)" }}>foxes {fmt(y)}</span> · <span style={{ color: "var(--link-3)" }}>balance (γ/δ, α/β) = ({fmt(ex)}, {fmt(ey)})</span> · period ≈ {fmt(stats.period, 1)}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {meadow && (
        <svg viewBox="0 0 300 120" className="mb-3 block w-full rounded-xl border border-line" role="img" aria-label={`Meadow with about ${nR} rabbits and ${nF} foxes`}>
          <g {...(lPrey.props as React.SVGProps<SVGGElement>)}>
            {RAB.slice(0, nR).map(([a, b], i) => (
              <g key={i} transform={`translate(${a} ${b})`}>
                <ellipse cx={0} cy={0} rx={lPrey.on ? 4.5 : 3.6} ry={lPrey.on ? 3.4 : 2.7} fill="var(--link-2)" />
                <line x1={-1} y1={-2} x2={-2} y2={-6} stroke="var(--link-2)" strokeWidth={1.3} />
                <line x1={1} y1={-2} x2={1.5} y2={-6} stroke="var(--link-2)" strokeWidth={1.3} />
              </g>
            ))}
          </g>
          <g {...(lPred.props as React.SVGProps<SVGGElement>)}>
            {FOX.slice(0, nF).map(([a, b], i) => (
              <polygon key={i} points={`${a - 5},${b + 4} ${a + 5},${b + 4} ${a},${b - 5}`} fill="var(--accent)" stroke="var(--surface)" strokeWidth={lPred.on ? 0 : 0.8} transform={lPred.on ? `translate(${a} ${b}) scale(1.3) translate(${-a} ${-b})` : undefined} />
            ))}
          </g>
        </svg>
      )}
      <div className={`grid gap-3 ${phase ? "sm:grid-cols-[1.3fr_1fr]" : ""}`}>
        <Plot x={[0, T]} y={[0, yTop]} W={phase ? 380 : 480} H={phase ? 300 : 260} label="Rabbits and foxes over time" xLabel="t" yLabel="population">
          <Curve pts={prey} color="var(--link-2)" width={1.2} opacity={0.35} />
          <Curve pts={pred} color="var(--accent)" width={1.2} opacity={0.35} />
          <Curve pts={prey.slice(0, k)} color="var(--link-2)" width={lPrey.on ? 5 : 2.5} link="prey" />
          <Curve pts={pred.slice(0, k)} color="var(--accent)" width={lPred.on ? 5 : 2.5} link="pred" />
          <Rule y={ex} color="var(--link-2)" width={1} link="eq" />
          <Rule y={ey} color="var(--accent)" width={1} link="eq" />
          <Pt at={[tt, x]} color="var(--link-2)" r={4.5} />
          <Pt at={[tt, y]} color="var(--accent)" r={4.5} />
        </Plot>
        {phase && (
          <Plot x={[0, Math.max(stats.mx, ex) * 1.1]} y={[0, Math.max(stats.my, ey) * 1.1]} W={300} H={300} label="Phase plane: foxes against rabbits" xLabel="rabbits" yLabel="foxes">
            <Curve pts={loop} color="var(--link-1)" width={lLoop.on ? 5 : 2} opacity={0.85} link="loop" />
            <Pt at={[ex, ey]} r={6} color="var(--link-3)" link="eq" />
            <Pt at={[x, y]} r={6} color="var(--ink)" />
          </Plot>
        )}
      </div>
      <div className="mt-2">
        <Legend items={[["var(--link-2)", "rabbits x"], ["var(--accent)", "foxes y"], ["var(--link-1)", "orbit (x, y)"], ["var(--link-3)", "balance point"]]} />
      </div>
    </Frame>
  );
}

export const demo: PredatorPreyProps = {};
