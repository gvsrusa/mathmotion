"use client";
// @visual view
// @height 620
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Curve, Legend, Plot, Pt, type R2 } from "../dynamics/kit";
import { circlePoly, energyLevel, hamStep, hamiltonian, polygonArea, refinePoly, separatrixEnergy, type HamSystem, type Integrator, type P2 } from "@/lib/math/physics";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const DT = 0.05;

export type PhaseSpaceFlowProps = {
  /** "pendulum" (H = p²/2 + ω²(1 − cos q)) or "oscillator" (H = p²/2 + ω²q²/2). Default "pendulum". */
  system?: HamSystem;
  /** Show the system toggle button. Default true. */
  toggle?: boolean;
  /** "leapfrog" (symplectic, area-preserving) or "euler" (explicit Euler, area grows). Default "leapfrog". */
  method?: Integrator;
  /** Show the leapfrog ⇄ Euler toggle. Default false. */
  methodToggle?: boolean;
  /** Blob centre (q₀, p₀) at t = 0. Defaults 1, 0. */
  q0?: number;
  p0?: number;
  /** Blob radius (slider 0.1–0.8). Default 0.35. */
  r?: number;
  /** ω (natural frequency). Default 1. */
  w?: number;
  /** Start playing. Default false. */
  autoplay?: boolean;
  /** Show the swinging-pendulum / sliding-mass picture of the blob. Default true. */
  scene?: boolean;
  title?: string;
  /**
   * on: "area" (current blob area ÷ starting area — 1 for leapfrog, grows for Euler) | "energy"
   * (H at the blob centre) | "time" (seconds of flow) | "q0" | "p0" | "r".
   */
  task?: TaskSpec & { on?: "area" | "energy" | "time" | "q0" | "p0" | "r" };
};

/**
 * Hamiltonian flow in phase space (q = position/angle, p = momentum) for a pendulum or a harmonic
 * oscillator. Faint curves are energy levels H = const (the pendulum's separatrix H = 2ω² in pink);
 * every state slides along its own level. An orange blob of starting states is carried by the flow:
 * it shears and stretches into a filament but its area stays fixed (Liouville). Tap/drag on the
 * plane (or use the sliders) to move the blob; Play / "+1 s" advance time. With `methodToggle`
 * the learner can swap the symplectic leapfrog integrator for explicit Euler and watch the area
 * (and energy) grow. The side picture shows a pendulum (or spring mass) for the blob centre plus
 * faint ghosts for states on the blob's edge. Links: "q" (1 blue), "p" (2 green), "V" (3 yellow,
 * potential / height), "H" (4 pink, energy levels), "area" (5 accent, the blob).
 */
export function PhaseSpaceFlow({ system = "pendulum", toggle = true, method: m0 = "leapfrog", methodToggle = false, q0: qq0 = 1, p0: pp0 = 0, r: r0 = 0.35, w = 1, autoplay = false, scene = true, title, task }: PhaseSpaceFlowProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [sys, setSys] = useState<HamSystem>(system);
  const [method, setMethod] = useState<Integrator>(m0);
  const [c0, setC0] = useState<P2>([qq0, pp0]);
  const [rad, setRad] = useState(r0);
  const [playing, setPlaying] = useState(autoplay);
  const [st, setSt] = useState(() => ({ t: 0, poly: circlePoly(qq0, pp0, r0, 120), c: [qq0, pp0] as P2 }));
  const acc = useRef(0);
  const pend = sys === "pendulum";
  const qMax = pend ? 2 * Math.PI : 3;
  const pMax = 3;
  const A0 = Math.PI * rad * rad;

  const reset = (c: P2, r = rad) => {
    acc.current = 0;
    setSt({ t: 0, poly: circlePoly(c[0], c[1], r, 120), c });
  };

  const advance = (secs: number) => {
    acc.current += secs;
    const n = Math.floor(acc.current / DT);
    if (n <= 0) return;
    acc.current -= n * DT;
    setSt((s) => {
      let poly = s.poly;
      let c = s.c;
      for (let i = 0; i < n; i++) {
        poly = poly.map(([q, p]) => hamStep(sys, q, p, DT, w, method));
        c = hamStep(sys, c[0], c[1], DT, w, method);
        if (i % 4 === 3 || i === n - 1) poly = refinePoly(poly, 0.12, 3000);
      }
      return { t: s.t + n * DT, poly, c };
    });
  };
  useRaf(playing, (dt) => advance(dt * 1.5));

  const contours = useMemo(() => {
    const levels = pend ? [0.2, 0.6, 1.1, 1.6, 2.6, 3.6].map((k) => k * w * w) : [0.25, 0.75, 1.5, 2.5, 3.5].map((k) => k * w * w);
    return levels.map((E) => energyLevel(sys, E, [-qMax, qMax], w, 360));
  }, [sys, pend, w, qMax]);
  const sep = useMemo(() => (pend ? energyLevel(sys, separatrixEnergy(sys, w), [-qMax, qMax], w, 480) : null), [sys, pend, w, qMax]);

  const area = Math.abs(polygonArea(st.poly));
  const ratio = area / A0;
  const H = hamiltonian(sys, st.c[0], st.c[1], w);
  const H0 = hamiltonian(sys, c0[0], c0[1], w);
  const value = { area: ratio, energy: H0, time: st.t, q0: c0[0], p0: c0[1], r: rad }[task?.on ?? "area"];
  const done = useTask(task, value);
  const lA = useLink("area");
  const lH = useLink("H");

  const onPointer = ([q, p]: R2) => {
    const c: P2 = [Math.max(-qMax, Math.min(qMax, q)), Math.max(-pMax, Math.min(pMax, p))];
    setC0(c);
    reset(c);
  };
  const ghosts = useMemo(() => {
    const k = Math.max(1, Math.floor(st.poly.length / 10));
    return st.poly.filter((_, i) => i % k === 0).slice(0, 12);
  }, [st.poly]);

  return (
    <Frame
      title={title ?? (pend ? "Phase space of a pendulum" : "Phase space of a spring")}
      desc={`${pend ? "Pendulum" : "Oscillator"} phase space, ${method === "leapfrog" ? "symplectic leapfrog" : "explicit Euler"} steps. Blob started at q = ${fmt(c0[0])}, p = ${fmt(c0[1])} with radius ${fmt(rad)}. After ${fmt(st.t, 1)} s its area is ${fmt(ratio, 3)} times the start. Centre energy H = ${fmt(H, 3)} (started ${fmt(H0, 3)}).`}
      controls={
        <>
          {!reduced && <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />}
          <Button onClick={() => advance(1)}>+1 s</Button>
          <Button onClick={() => reset(c0)}>↺ Reset</Button>
          {toggle && (
            <Button
              pressed={pend}
              onClick={() => {
                setSys(pend ? "oscillator" : "pendulum");
                reset(c0);
              }}
            >
              {pend ? "Pendulum" : "Spring"} ⇄
            </Button>
          )}
          {methodToggle && (
            <Button
              pressed={method === "euler"}
              onClick={() => {
                const m = method === "leapfrog" ? "euler" : "leapfrog";
                setMethod(m);
                reset(c0);
                announce(m === "euler" ? "Explicit Euler steps: not symplectic" : "Leapfrog steps: symplectic");
              }}
            >
              Steps: {method === "leapfrog" ? "leapfrog" : "Euler"} ⇄
            </Button>
          )}
          <Slider label="start q" color="var(--link-1)" value={c0[0]} min={-qMax} max={qMax} step={0.05} format={(v) => fmt(v)} onChange={(v) => { const c: P2 = [v, c0[1]]; setC0(c); reset(c); }} />
          <Slider label="start p" color="var(--link-2)" value={c0[1]} min={-pMax} max={pMax} step={0.05} format={(v) => fmt(v)} onChange={(v) => { const c: P2 = [c0[0], v]; setC0(c); reset(c); }} />
          <Slider label="blob size" color="var(--accent)" value={rad} min={0.1} max={0.8} step={0.05} format={(v) => fmt(v)} onChange={(v) => { setRad(v); reset(c0, v); announce(`Blob radius ${fmt(v)}, area ${fmt(Math.PI * v * v, 3)}`); }} />
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            t = {fmt(st.t, 1)} s · <span style={{ color: "var(--accent)" }}>area ÷ start = {fmt(ratio, 3)}</span> · <span style={{ color: "var(--link-4)" }}>H = {fmt(H, 3)}</span>
            {method === "euler" && <span style={{ color: "var(--bad)" }}> · energy drifting</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={`grid items-center gap-3 ${scene ? "sm:grid-cols-[1fr_10rem]" : ""}`}>
        <Plot x={[-qMax, qMax]} y={[-pMax, pMax]} H={pend ? 280 : 472} maxWidth={pend ? undefined : 440} label="Phase plane: position q across, momentum p up. Tap to move the blob." role="group" onPointer={onPointer} xLabel={pend ? "q (angle)" : "q"} yLabel="p" xFmt={(v) => fmt(v, 1)}>
          {contours.map((c, i) => (
            <g key={i}>
              <Curve pts={c.upper} color="var(--link-4)" width={lH.on ? 2.5 : 1.2} opacity={lH.on ? 0.9 : 0.4} link="H" />
              <Curve pts={c.lower} color="var(--link-4)" width={lH.on ? 2.5 : 1.2} opacity={lH.on ? 0.9 : 0.4} link="H" />
            </g>
          ))}
          {sep && (
            <>
              <Curve pts={sep.upper} color="var(--link-4)" width={2} dash="6 4" link="H" />
              <Curve pts={sep.lower} color="var(--link-4)" width={2} dash="6 4" link="H" />
            </>
          )}
          <Curve pts={circlePoly(c0[0], c0[1], rad, 64).concat([[c0[0] + rad, c0[1]]])} color="var(--muted)" width={1.2} dash="3 3" />
          <Curve pts={st.poly.concat([st.poly[0]])} color="var(--accent)" width={lA.on ? 3.5 : 2} fill="var(--accent)" link="area" />
          <Pt at={st.c} color="var(--ink)" r={4} />
        </Plot>
        {scene && <SwingScene sys={sys} c={st.c} ghosts={ghosts} />}
      </div>
      <div className="mt-2">
        <Legend items={[["var(--accent)", "blob of starting states"], ["var(--link-4)", pend ? "energy levels (dashed: separatrix)" : "energy levels"], ["var(--muted)", "blob at t = 0"]]} />
      </div>
    </Frame>
  );
}

function SwingScene({ sys, c, ghosts }: { sys: HamSystem; c: P2; ghosts: P2[] }) {
  const lq = useLink("q");
  const lp = useLink("p");
  const lV = useLink("V");
  if (sys === "pendulum") {
    const cx = 80;
    const cy = 80;
    const L = 58;
    const bob = (q: number): P2 => [cx + L * Math.sin(q), cy + L * Math.cos(q)];
    const [bx, by] = bob(c[0]);
    return (
      <svg viewBox="0 0 160 160" className="mx-auto block w-full max-w-[10rem]" role="img" aria-label={`Pendulum at angle ${fmt(c[0])} with momentum ${fmt(c[1])}`}>
        <circle cx={cx} cy={cy} r={L} fill="none" stroke="var(--line)" />
        <line x1={cx} x2={cx} y1={cy} y2={cy + L + 8} stroke="var(--muted)" strokeDasharray="3 3" />
        {ghosts.map(([q], i) => {
          const [gx, gy] = bob(q);
          return <line key={i} x1={cx} y1={cy} x2={gx} y2={gy} stroke="var(--accent)" strokeOpacity={0.3} strokeWidth={1.5} />;
        })}
        <line x1={cx} x2={cx + 160} y1={by} y2={by} stroke="var(--link-3)" strokeWidth={lV.on ? 3 : 1} strokeDasharray="3 3" strokeOpacity={0.8} {...(lV.props as React.SVGProps<SVGLineElement>)} />
        <line x1={cx} y1={cy} x2={bx} y2={by} stroke="var(--link-1)" strokeWidth={lq.on ? 4 : 2} {...(lq.props as React.SVGProps<SVGLineElement>)} />
        <line x1={bx} y1={by} x2={bx + 12 * c[1] * Math.cos(c[0])} y2={by - 12 * c[1] * Math.sin(c[0])} stroke="var(--link-2)" strokeWidth={lp.on ? 5 : 3} strokeLinecap="round" {...(lp.props as React.SVGProps<SVGLineElement>)} />
        <circle cx={cx} cy={cy} r={3} fill="var(--muted)" />
        <circle cx={bx} cy={by} r={9} fill="var(--accent)" />
      </svg>
    );
  }
  const X = (q: number) => 80 + Math.max(-3, Math.min(3, q)) * 22;
  return (
    <svg viewBox="0 0 160 100" className="mx-auto block w-full max-w-[10rem]" role="img" aria-label={`Mass on a spring at q = ${fmt(c[0])} with momentum ${fmt(c[1])}`}>
      <line x1={6} x2={6} y1={30} y2={80} stroke="var(--muted)" strokeWidth={3} />
      <line x1={6} x2={154} y1={80} y2={80} stroke="var(--muted)" />
      {ghosts.map(([q], i) => (
        <rect key={i} x={X(q) - 9} y={52} width={18} height={18} rx={3} fill="var(--accent)" fillOpacity={0.15} />
      ))}
      <polyline points={Array.from({ length: 13 }, (_, i) => `${6 + ((X(c[0]) - 14 - 6) * i) / 12},${i === 0 || i === 12 ? 61 : i % 2 ? 54 : 68}`).join(" ")} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
      <line x1={80} x2={X(c[0])} y1={90} y2={90} stroke="var(--link-1)" strokeWidth={lq.on ? 5 : 3} {...(lq.props as React.SVGProps<SVGLineElement>)} />
      <line x1={X(c[0])} x2={X(c[0]) + 10 * c[1]} y1={40} y2={40} stroke="var(--link-2)" strokeWidth={lp.on ? 5 : 3} strokeLinecap="round" {...(lp.props as React.SVGProps<SVGLineElement>)} />
      <rect x={X(c[0]) - 14} y={47} width={28} height={28} rx={4} fill="var(--accent)" />
      <line x1={80} x2={80} y1={44} y2={96} stroke="var(--muted)" strokeDasharray="3 3" />
    </svg>
  );
}

export const demo: PhaseSpaceFlowProps = { methodToggle: true, autoplay: true };
