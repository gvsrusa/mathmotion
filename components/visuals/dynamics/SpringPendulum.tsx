"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Curve, Legend, Plot, Pt, Rule, type R2 } from "./kit";
import { dampingRegime, pendulumRHS, responseAmplitude, solveN, springRHS } from "@/lib/math/dynamics";
import { pendulumPeriod } from "@/lib/math/physics";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const DT = 0.01;

export type SpringPendulumProps = {
  /** "spring" (mass on a spring, x'' = −ω0²x …) or "pendulum" (θ'' = −ω0² sin θ …). Default "spring". */
  mode?: "spring" | "pendulum";
  /** Show the mode toggle. Default true. */
  toggle?: boolean;
  /** Natural frequency ω0 = √(k/m) (or √(g/L)), slider 0.5–3. Default 2. */
  w0?: number;
  /** Damping ratio ζ (slider 0–1.5). Default 0. */
  zeta?: number;
  /** Driving force amplitude F (slider 0–2; 0 hides the drive-frequency slider unless `forcing`). Default 0. */
  F?: number;
  /** Driving frequency ω (slider 0.2–4). Default 1. */
  w?: number;
  /** Show the forcing sliders and the resonance curve. Default false. */
  forcing?: boolean;
  /** Initial displacement (x₀ in units, θ₀ in radians for the pendulum). Default 1. */
  x0?: number;
  /** Show the phase-plane trace (x against v). Default true. */
  phase?: boolean;
  /** Simulated time span in seconds. Default 30. */
  T?: number;
  title?: string;
  /**
   * on: "w0" | "zeta" | "F" | "w" | "x0" (sliders) | "period" (2π/ω0) | "amp" (steady-state amplitude
   * F/√((ω0²−ω²)² + (2ζω0ω)²)) | "ratio" (ω/ω0) | "energy" (½v² + ½ω0²x² at t = 0).
   */
  task?: TaskSpec & { on?: "w0" | "zeta" | "F" | "w" | "x0" | "period" | "amp" | "ratio" | "energy" };
};

/**
 * An animated mass on a spring (or a pendulum) with sliders for the natural frequency ω0, damping
 * ζ and an optional periodic push F cos ωt. Shows x(t) as it is drawn, the phase-plane trace
 * (x, v) — an ellipse when undamped, a spiral when damped — and, with forcing, the resonance curve
 * of steady-state amplitude against ω with a peak near ω0. The whole run is precomputed with RK4,
 * so every slider updates the curves at once. Links: "x" (1 blue, position / x(t)), "v" (2 green,
 * velocity), "phase" (5 accent, the phase trace and the mass), "damping" (3 yellow, envelope e^{−ζω0t}),
 * "drive" (4 pink, forcing and resonance curve).
 */
export function SpringPendulum({ mode: mode0 = "spring", toggle = true, w0: w00 = 2, zeta: z0 = 0, F: F0 = 0, w: ww0 = 1, forcing = false, x0: xx0 = 1, phase = true, T = 30, title, task }: SpringPendulumProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [mode, setMode] = useState(mode0);
  const [w0, setW0] = useState(w00);
  const [zeta, setZeta] = useState(z0);
  const [F, setF] = useState(F0);
  const [w, setW] = useState(ww0);
  const [x0, setX0] = useState(xx0);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(true);
  const tRef = useRef(0);
  const pend = mode === "pendulum";

  const sol = useMemo(() => {
    const rhs = pend ? pendulumRHS(w0, zeta, F, w) : springRHS(w0, zeta, F, w);
    return solveN(rhs, 0, [x0, 0], DT, Math.round(T / DT));
  }, [pend, w0, zeta, F, w, x0, T]);
  useRaf(playing, (dt) => {
    let nt = tRef.current + dt;
    if (nt > T || nt < 0) nt = 0;
    tRef.current = nt;
    setT(nt);
  });
  const tt = reduced ? T : t;
  const idx = Math.max(0, Math.min(sol.length - 1, Math.round(tt / DT)));
  const [x, v] = sol[idx];
  const xMax = Math.max(1, ...sol.map((s) => Math.abs(s[0]))) * 1.1;
  const vMax = Math.max(1, ...sol.map((s) => Math.abs(s[1]))) * 1.1;
  const stride = 4;
  const xt = useMemo(() => sol.filter((_, i) => i % stride === 0).map((s, i): R2 => [i * stride * DT, s[0]]), [sol]);
  const shownXt = reduced ? xt : xt.slice(0, Math.floor(idx / stride) + 1);
  const ph = useMemo(() => sol.filter((_, i) => i % stride === 0).map((s): R2 => [s[0], s[1]]), [sol]);
  const shownPh = reduced ? ph : ph.slice(Math.max(0, Math.floor(idx / stride) - 1500), Math.floor(idx / stride) + 1);
  const envelope = useMemo(() => (zeta > 0 && zeta < 1 && F === 0 ? Array.from({ length: 121 }, (_, i): R2 => [(T * i) / 120, Math.abs(x0) * Math.exp(-zeta * w0 * ((T * i) / 120))]) : null), [zeta, F, T, x0, w0]);
  const showForce = forcing || F > 0;
  const res = useMemo(() => Array.from({ length: 161 }, (_, i): R2 => [0.05 + (4 * i) / 160, responseAmplitude(w0, Math.max(zeta, 0.02), F || 1, 0.05 + (4 * i) / 160)]), [w0, zeta, F]);
  const amp = responseAmplitude(w0, zeta, F, w);
  const resMax = Math.min(Math.max(...res.map((p) => p[1])) * 1.1, 12 * ((F || 1) / (w0 * w0)));

  const value = { w0, zeta, F, w, x0, period: (2 * Math.PI) / w0, amp, ratio: w / w0, energy: 0.5 * w0 * w0 * x0 * x0 }[task?.on ?? "zeta"];
  const done = useTask(task, value);
  const lPh = useLink("phase");
  const lX = useLink("x");
  const lD = useLink("drive");

  const regime = dampingRegime(zeta);
  const say = (s: string) => announce(s);
  const label = pend ? "θ" : "x";

  return (
    <Frame
      title={title ?? (pend ? "A swinging pendulum" : "A mass on a spring")}
      desc={`${pend ? "Pendulum" : "Spring"}: ω0 = ${fmt(w0)}, damping ζ = ${fmt(zeta)} (${regime})${showForce ? `, forcing F = ${fmt(F)} at ω = ${fmt(w)}, steady amplitude ${fmt(amp)}` : ""}. Period 2π/ω0 = ${fmt((2 * Math.PI) / w0)} s. At t = ${fmt(tt, 1)} s, ${label} = ${fmt(x)}.`}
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
          {toggle && (
            <Button
              pressed={pend}
              onClick={() => {
                setMode(pend ? "spring" : "pendulum");
                tRef.current = 0;
                setT(0);
              }}
            >
              {pend ? "Pendulum" : "Spring"} ⇄
            </Button>
          )}
          <Slider label="ω₀" color="var(--link-1)" value={w0} min={0.5} max={3} step={0.1} format={(v) => fmt(v)} onChange={(v) => { setW0(v); say(`ω0 = ${fmt(v)}, period ${fmt((2 * Math.PI) / v)} seconds`); }} />
          <Slider label="damping ζ" color="var(--link-3)" value={zeta} min={0} max={1.5} step={0.05} format={(v) => fmt(v)} onChange={(v) => { setZeta(v); say(`ζ = ${fmt(v)}: ${dampingRegime(v)}`); }} />
          <Slider label={pend ? "start θ₀" : "start x₀"} value={x0} min={pend ? 0.1 : -1.5} max={pend ? 3 : 1.5} step={0.05} format={(v) => fmt(v)} onChange={(v) => { setX0(v); tRef.current = 0; setT(0); }} />
          {showForce && (
            <>
              <Slider label="push F" color="var(--link-4)" value={F} min={0} max={2} step={0.1} format={(v) => fmt(v)} onChange={(v) => setF(v)} />
              <Slider label="push ω" color="var(--link-4)" value={w} min={0.2} max={4} step={0.05} format={(v) => fmt(v)} onChange={(v) => { setW(v); say(`ω = ${fmt(v)}, ratio to ω0 ${fmt(v / w0)}, amplitude ${fmt(responseAmplitude(w0, zeta, F, v))}`); }} />
            </>
          )}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            t = {fmt(tt, 1)} s · <span style={{ color: "var(--link-1)" }}>{label} = {fmt(x)}</span> · <span style={{ color: "var(--link-2)" }}>v = {fmt(v)}</span> · <span style={{ color: "var(--link-3)" }}>{regime}</span> · {pend ? (zeta === 0 && F === 0 ? `period ${fmt(pendulumPeriod(x0, w0))} s (small swings ${fmt((2 * Math.PI) / w0)} s)` : `small-swing period ${fmt((2 * Math.PI) / w0)} s`) : `period ${fmt((2 * Math.PI) / w0)} s`}
            {showForce && <span style={{ color: "var(--link-4)" }}> · steady amplitude {fmt(amp)}</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-center gap-3 sm:grid-cols-[11rem_1fr]">
        {pend ? <PendulumScene th={x} lit={lPh.on || lX.on} /> : <SpringScene x={x} xMax={Math.max(1.6, xMax)} lit={lPh.on || lX.on} />}
        <Plot x={[0, T]} y={[-xMax, xMax]} H={210} label={`${label}(t) over ${T} seconds`} xLabel="t (s)" yLabel={`${label}(t)`}>
          {envelope && (
            <>
              <Curve pts={envelope} color="var(--link-3)" width={1.5} dash="5 4" link="damping" />
              <Curve pts={envelope.map(([a, b]): R2 => [a, -b])} color="var(--link-3)" width={1.5} dash="5 4" link="damping" />
            </>
          )}
          <Curve pts={shownXt} color="var(--link-1)" width={2.5} link="x" />
          <Pt at={[tt, x]} color="var(--accent)" r={5} link="phase" />
        </Plot>
      </div>
      <div className={`mt-3 grid gap-3 ${phase && showForce ? "sm:grid-cols-2" : ""}`}>
        {phase && (
          <div>
            <Plot x={[-xMax, xMax]} y={[-vMax, vMax]} W={showForce ? 320 : 480} H={showForce ? 240 : 220} maxWidth={showForce ? undefined : 440} label={`Phase plane: ${label} against velocity`} xLabel={label} yLabel="v">
              <Curve pts={shownPh} color="var(--accent)" width={lPh.on ? 4 : 2} opacity={0.9} link="phase" />
              <Curve pts={[[x, 0], [x, v]]} color="var(--link-2)" width={2.5} link="v" />
              <Pt at={[x, v]} color="var(--accent)" r={6} link="phase" />
              <Pt at={[x, 0]} color="var(--link-1)" r={3} link="x" />
            </Plot>
          </div>
        )}
        {showForce && (
          <div>
            <Plot x={[0, 4.05]} y={[0, resMax]} W={320} H={240} label="Resonance: steady-state amplitude against driving frequency" xLabel="ω" yLabel="amplitude">
              <Rule x={w0} color="var(--link-1)" label="ω₀" />
              <Curve pts={res} color="var(--link-4)" width={lD.on ? 5 : 2.5} link="drive" />
              <Pt at={[w, Math.min(responseAmplitude(w0, Math.max(zeta, 0.02), F || 1, w), resMax)]} color="var(--accent)" r={6} />
            </Plot>
          </div>
        )}
      </div>
      <div className="mt-2">
        <Legend items={[["var(--link-1)", `${label}(t)`], ...(phase ? ([["var(--accent)", "phase trace (x, v)"]] as [string, string][]) : []), ...(envelope ? ([["var(--link-3)", "envelope e^(−ζω₀t)"]] as [string, string][]) : []), ...(showForce ? ([["var(--link-4)", "resonance curve"]] as [string, string][]) : [])]} />
      </div>
    </Frame>
  );
}

function SpringScene({ x, xMax, lit }: { x: number; xMax: number; lit: boolean }) {
  const lx = useLink("x");
  // vertical spring: ceiling at y = 10, rest position of mass at y = 120, 1 unit = 50/xMax·… px
  const s = 70 / xMax;
  const my = 125 + x * s;
  const coils = 12;
  const top = 14;
  const pts: string[] = [`80,${top}`, `80,${top + 10}`];
  const len = my - 22 - (top + 10);
  for (let i = 1; i < coils; i++) pts.push(`${i % 2 ? 62 : 98},${top + 10 + (len * i) / coils}`);
  pts.push(`80,${my - 22}`);
  return (
    <svg viewBox="0 0 160 240" className="mx-auto block w-full max-w-[11rem]" role="img" aria-label={`Mass on a spring, displaced ${fmt(x)}`}>
      <line x1={30} x2={130} y1={top} y2={top} stroke="var(--muted)" strokeWidth={3} />
      <polyline points={pts.join(" ")} fill="none" stroke="var(--ink)" strokeWidth={2} strokeLinejoin="round" />
      <line x1={20} x2={140} y1={125} y2={125} stroke="var(--muted)" strokeDasharray="4 4" />
      <text x={142} y={129} fontSize={10} fill="var(--muted)" className="font-mono">
        0
      </text>
      <rect x={58} y={my - 22} width={44} height={44} rx={6} fill="var(--accent)" fillOpacity={lit ? 0.9 : 0.75} stroke="var(--accent)" strokeWidth={lit ? 4 : 2} />
      <line x1={112} x2={112} y1={125} y2={my} stroke="var(--link-1)" strokeWidth={lx.on ? 5 : 3} {...(lx.props as React.SVGProps<SVGLineElement>)} />
    </svg>
  );
}

function PendulumScene({ th, lit }: { th: number; lit: boolean }) {
  const L = 92;
  const cx = 110;
  const cy = 112;
  const bx = cx + L * Math.sin(th);
  const by = cy + L * Math.cos(th);
  const lx = useLink("x");
  const arc = Array.from({ length: 21 }, (_, i) => {
    const a = (th * i) / 20;
    return `${cx + 36 * Math.sin(a)},${cy + 36 * Math.cos(a)}`;
  }).join(" ");
  return (
    <svg viewBox="0 0 220 224" className="mx-auto block w-full max-w-[11rem]" role="img" aria-label={`Pendulum at angle ${fmt(th)} radians`}>
      <line x1={cx} x2={cx} y1={cy} y2={cy + L + 16} stroke="var(--muted)" strokeDasharray="4 4" />
      <polyline points={arc} fill="none" stroke="var(--link-1)" strokeWidth={lx.on ? 5 : 2.5} {...(lx.props as React.SVGProps<SVGPolylineElement>)} />
      <line x1={cx} y1={cy} x2={bx} y2={by} stroke="var(--ink)" strokeWidth={2} />
      <circle cx={cx} cy={cy} r={4} fill="var(--muted)" />
      <circle cx={bx} cy={by} r={lit ? 15 : 13} fill="var(--accent)" />
    </svg>
  );
}

export const demo: SpringPendulumProps = { zeta: 0.1, forcing: true, F: 0.5, w: 1.8 };
