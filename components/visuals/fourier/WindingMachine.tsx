"use client";
// @visual view
// @height 720
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { polyD, useSvgUnits } from "./kit";
import { toneSignal, windingCentre, windingSpectrum, type Tone } from "@/lib/math/fourier";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type WindingMachineProps = {
  /** Pure tones in the signal g(t) = 1 + Σ amp·cos(2π·freq·t). Default [{ freq: 3, amp: 1 }]. The first two get frequency sliders. */
  tones?: Tone[];
  /** Starting winding frequency f (cycles per second). Default 0.6. */
  f?: number;
  /** Largest winding frequency on the slider and spectrum. Default 5. */
  fMax?: number;
  /** Seconds of signal wound up. Default 4. */
  duration?: number;
  /** Show the second-tone toggle (default true). */
  mixer?: boolean;
  /** Show the tone-frequency sliders (default true; hide them when a task asks the learner to find the hidden tone). */
  toneSliders?: boolean;
  title?: string;
  /** on: "f" (winding frequency), "com" (distance of the centre of mass from 0), "tones" (number of tones switched on). */
  task?: TaskSpec & { on?: "f" | "com" | "tones" };
};

const TAU = 2 * Math.PI;

/**
 * WindingMachine — the Fourier transform as winding. The signal g(t) (top) is wrapped around the
 * origin at f turns per second: each moment t becomes the point g(t)·e^{−2πift}. The orange dot is
 * the centre of mass of the wound curve. For most f the loops balance and it sits near 0; when f
 * matches a frequency inside the signal the loops pile up on one side and the dot jumps out.
 * Plotting |centre| against f (right) gives the spectrum, with spikes at the signal's frequencies.
 * Sweep f with the slider or ▶. Links: "signal" (1 blue), "wound" (2 green, the wound curve),
 * "com" (5 accent, centre of mass), "spectrum" (3 yellow, the |ĝ(f)| plot).
 */
export function WindingMachine({ tones: tones0 = [{ freq: 3, amp: 1 }], f: f0 = 0.6, fMax = 5, duration = 4, mixer = true, toneSliders = true, title = "Wind the signal around a circle", task }: WindingMachineProps) {
  const announce = useAnnounce();
  const [tones, setTones] = useState<Tone[]>(tones0);
  const [second, setSecond] = useState(tones0.length > 1);
  const [f, setF] = useState(f0);
  const [playing, setPlaying] = useState(false);
  const lSig = useLink("signal");
  const lW = useLink("wound");
  const lC = useLink("com");
  const lS = useLink("spectrum");
  const strip = useRef<SVGSVGElement>(null);
  const fs = Math.max(16, 12 * useSvgUnits(strip)); // strip labels stay ≥ 12 px on phones

  const active = useMemo(() => (second ? (tones.length > 1 ? tones : [...tones, { freq: 1.5, amp: 0.6 }]) : tones.slice(0, 1)), [tones, second]);
  const g = useMemo(() => (t: number) => toneSignal(active, t, 1), [active]);
  const gMax = 1 + active.reduce((s, w) => s + Math.abs(w.amp), 0);
  const spec = useMemo(() => windingSpectrum(g, duration, fMax, 250, 500), [g, duration, fMax]);
  const com = useMemo(() => windingCentre(g, f, duration, 1500), [g, f, duration]);
  const comR = Math.hypot(com[0], com[1]);

  useRaf(playing, (dt) =>
    setF((v) => {
      const nv = v + dt * 0.35;
      if (nv >= fMax) {
        setPlaying(false);
        return fMax;
      }
      return nv;
    }),
  );

  // signal strip
  const SW = 800;
  const SH = 130;
  const sx = (t: number) => 30 + (t / duration) * (SW - 40);
  const sy = (v: number) => SH - 18 - (v / gMax) * (SH - 34);
  const sigD = useMemo(() => {
    const pts: [number, number][] = [];
    for (let i = 0; i <= 800; i++) {
      const t = (i / 800) * duration;
      pts.push([sx(t), sy(g(t))]);
    }
    return polyD(pts);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [g, duration, gMax]);

  // winding
  const R = 150 / gMax;
  const woundD = useMemo(() => {
    const pts: [number, number][] = [];
    const n = 1600;
    for (let i = 0; i <= n; i++) {
      const t = (i / n) * duration;
      const v = g(t);
      pts.push([170 + R * v * Math.cos(-TAU * f * t), 170 - R * v * Math.sin(-TAU * f * t)]);
    }
    return polyD(pts);
  }, [g, f, duration, R]);

  // spectrum
  const PW = 420;
  const PH = 340;
  const peak = Math.max(1, ...spec.map((s) => s.mag));
  const px = (v: number) => 40 + (v / fMax) * (PW - 56);
  const py = (m: number) => PH - 36 - (m / peak) * (PH - 70);
  const specD = polyD(spec.map((s) => [px(s.f), py(s.mag)] as const));
  const sweptD = polyD(spec.filter((s) => s.f <= f + 1e-9).map((s) => [px(s.f), py(s.mag)] as const));

  const near = active.find((w) => Math.abs(w.freq - f) < 0.06);
  const status = `Winding at ${fmt(f)} turns per second. Centre of mass is ${fmt(comR, 2)} from the middle${near ? ` — a spike: the signal contains ${fmt(near.freq)} per second` : f < 0.06 ? " — at f = 0 it is just the average of the signal" : ""}.`;

  const value = !task ? NaN : task.on === "com" ? comR : task.on === "tones" ? active.length : f;
  const done = useTask(task, value);

  const setTone = (i: number, freq: number) => {
    const next = [...active];
    next[i] = { ...next[i], freq };
    setTones(next);
  };

  return (
    <Frame
      title={title}
      desc={status}
      controls={
        <>
          <Slider
            label="Winding f"
            value={Number(f.toFixed(2))}
            min={0}
            max={fMax}
            step={0.01}
            onChange={(v) => {
              setF(v);
              setPlaying(false);
            }}
            format={(v) => `${fmt(v)}/s`}
            color="var(--accent)"
          />
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && f >= fMax - 0.01) setF(0);
              setPlaying(!playing);
            }}
          />
          {toneSliders && <Slider label="Tone 1" value={active[0].freq} min={0.5} max={fMax - 0.5} step={0.5} onChange={(v) => setTone(0, v)} format={(v) => `${fmt(v)}/s`} color="var(--link-1)" />}
          {mixer && (
            <Button
              pressed={second}
              onClick={() => {
                setSecond(!second);
                announce(second ? "Second tone removed." : "Second tone added: the signal is now a chord.");
              }}
            >
              {second ? "− second tone" : "+ second tone"}
            </Button>
          )}
          {toneSliders && second && active[1] && <Slider label="Tone 2" value={active[1].freq} min={0.5} max={fMax - 0.5} step={0.5} onChange={(v) => setTone(1, v)} format={(v) => `${fmt(v)}/s`} color="var(--link-1)" />}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            <span style={{ color: "var(--accent)" }}>|centre| = {fmt(comR, 3)}</span>
            {near && <span className="text-ok">{"  "}← spike at {fmt(near.freq)}/s</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg ref={strip} viewBox={`0 0 ${SW} ${SH}`} className="w-full" role="img" aria-label={`Signal g(t): ${active.map((w) => `${fmt(w.freq)} per second`).join(" plus ")} on top of a constant 1.`} {...lSig.props}>
        <line x1={30} x2={SW - 10} y1={sy(0)} y2={sy(0)} stroke="var(--line)" />
        <text x={34} y={fs * 0.8} fontSize={fs} fill="var(--muted)">
          g(t) over {duration} s
        </text>
        <path d={sigD} fill="none" stroke="var(--link-1)" strokeWidth={lSig.on ? 4 : 2.2} />
        {Array.from({ length: duration + 1 }, (_, k) => (
          <text key={k} x={sx(k)} y={SH - 3} fontSize={fs} textAnchor={k === 0 ? "start" : k === duration ? "end" : "middle"} fill="var(--muted)">
            {k}s
          </text>
        ))}
      </svg>
      <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-[minmax(0,0.85fr)_minmax(0,1fr)]">
        <svg viewBox="0 0 340 340" className="w-full" style={{ maxHeight: 360 }} role="img" aria-label={status}>
          <circle cx={170} cy={170} r={R * gMax} fill="none" stroke="var(--line)" strokeDasharray="3 5" />
          <line x1={10} x2={330} y1={170} y2={170} stroke="var(--line)" />
          <line x1={170} x2={170} y1={10} y2={330} stroke="var(--line)" />
          <path d={woundD} fill="none" stroke="var(--link-2)" strokeWidth={lW.on ? 2.6 : 1.3} opacity={0.9} {...lW.props} />
          <line x1={170} y1={170} x2={170 + R * com[0] * 1} y2={170 - R * com[1]} stroke="var(--accent)" strokeWidth={2} />
          <circle cx={170 + R * com[0]} cy={170 - R * com[1]} r={lC.on ? 10 : 7} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} {...lC.props} />
          <text x={8} y={18} fontSize={13} fill="var(--muted)">
            f = {fmt(f)} turns/s
          </text>
        </svg>
        <svg viewBox={`0 0 ${PW} ${PH}`} className="w-full" style={{ maxHeight: 360 }} role="img" aria-label="Spectrum: distance of the centre of mass from 0 against winding frequency." {...lS.props}>
          <line x1={40} x2={PW - 10} y1={py(0)} y2={py(0)} stroke="var(--line)" />
          <line x1={40} x2={40} y1={20} y2={py(0)} stroke="var(--line)" />
          {Array.from({ length: Math.floor(fMax) + 1 }, (_, k) => (
            <text key={k} x={px(k)} y={py(0) + 16} fontSize={14} textAnchor="middle" fill="var(--muted)">
              {k}
            </text>
          ))}
          <text x={PW - 12} y={PH - 4} fontSize={14} textAnchor="end" fill="var(--muted)">
            winding frequency f
          </text>
          <text x={46} y={18} fontSize={15} fill="var(--muted)">
            |centre of mass|
          </text>
          <path d={specD} fill="none" stroke="var(--link-3)" strokeWidth={1.2} opacity={0.35} />
          <path d={sweptD} fill="none" stroke="var(--link-3)" strokeWidth={lS.on ? 4 : 2.4} />
          <line x1={px(f)} x2={px(f)} y1={20} y2={py(0)} stroke="var(--accent)" strokeDasharray="4 4" />
          <circle cx={px(f)} cy={py(comR)} r={6} fill="var(--accent)" />
        </svg>
      </div>
    </Frame>
  );
}

export const demo: WindingMachineProps = { tones: [{ freq: 3, amp: 1 }], f: 0.6 };
