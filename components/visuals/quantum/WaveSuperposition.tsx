"use client";
// @visual view
// @height 620
import { useMemo, useState } from "react";
import { Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Choice, polyD } from "../fourier/kit";
import { boxWaves, planeWaves, type WaveTerm } from "@/lib/math/quantum-waves";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Show = "wave" | "density" | "both";

export type WaveSuperpositionProps = {
  title?: string;
  /** "free" (plane waves e^{i(kx − ωt)}, ω = k²/2, on the open line) or "box" (standing modes φₙ of a box 0 ≤ x ≤ 1, each turning as e^{−iEₙt}). Default "free". */
  mode?: "free" | "box";
  /** Up to 3 terms as [k, amplitude, phase] (in "box" mode k is the mode number n). Defaults: free [[2, 1, 0], [3, 1, 0]], box [[1, 1, 0], [2, 1, 0]]. */
  terms?: [number, number, number][];
  /** What to draw: "wave" (Re ψ and Im ψ), "density" (|ψ|²) or "both" (default). */
  show?: Show;
  /** Faintly draw each term on its own (default true). */
  parts?: boolean;
  /** Show amplitude / phase sliders for every term (default true). */
  edit?: boolean;
  /** Start the clock running (default false). */
  autoplay?: boolean;
  /** on: "phase2" (phase of term 2 minus term 1, degrees 0–360), "amp2" (amplitude of term 2), "peak" (largest |ψ|² on screen; box mode: normalised), "mean" (⟨x⟩, box mode). */
  task?: TaskSpec & { on?: "phase2" | "amp2" | "peak" | "mean" };
};

const TAU = 2 * Math.PI;
const deg = (a: number) => Math.round(((((a % TAU) + TAU) % TAU) * 180) / Math.PI) % 360;
const NS = 360;

/**
 * WaveSuperposition — add complex waves and watch what is physical. Each term is a complex wave
 * (a spinning arrow at every x); the sum ψ is drawn as its real part (blue) and imaginary part
 * (green), and the probability density |ψ|² as the orange filled curve. One wave alone has a flat
 * (free) or frozen (box) density; two waves interfere, and their *relative* phase moves the bright
 * and dark fringes. In "box" mode the coefficients are normalised (Σ|cₙ|² = 1) and |ψ|² is a true
 * probability density whose centre ⟨x⟩ (yellow tick) sloshes back and forth at the beat frequency
 * (E₂ − E₁)/ħ. Links: "re" (1 blue, Re ψ), "im" (2 green, Im ψ), "parts" (3 yellow, single terms),
 * "density" (5 accent, |ψ|²).
 */
export function WaveSuperposition({ title = "Add two waves", mode = "free", terms: terms0, show: show0 = "both", parts = true, edit = true, autoplay = false, task }: WaveSuperpositionProps) {
  const announce = useAnnounce();
  const box = mode === "box";
  const init = terms0 ?? (box ? [[1, 1, 0], [2, 1, 0]] : [[2, 1, 0], [3, 1, 0]]);
  const [terms, setTerms] = useState<WaveTerm[]>(init.slice(0, 3).map(([k, amp, phase]) => ({ k, amp, phase })));
  const [show, setShow] = useState<Show>(show0);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(autoplay);
  const [speed, setSpeed] = useState(box ? 0.1 : 0.5);
  const lRe = useLink("re");
  const lIm = useLink("im");
  const lParts = useLink("parts");
  const lD = useLink("density");

  useRaf(playing, (dt) => setT((v) => v + dt * speed));

  // normalisation: box → Σ|c|² = 1; free → scale so the biggest possible |ψ| is 1
  const sumSq = terms.reduce((s, w) => s + w.amp * w.amp, 0) || 1;
  const eff = box ? terms.map((w) => ({ ...w, amp: w.amp / Math.sqrt(sumSq) })) : terms;
  const x0 = box ? 0 : -6;
  const x1 = box ? 1 : 6;
  const xs = useMemo(() => Array.from({ length: NS + 1 }, (_, i) => x0 + ((x1 - x0) * i) / NS), [x0, x1]);
  const psi = xs.map((x) => (box ? boxWaves(eff, x, t, 1) : planeWaves(eff, x, t)));
  const dens = psi.map((z) => z.re * z.re + z.im * z.im);
  const ampMax = box ? Math.SQRT2 * eff.reduce((s, w) => s + Math.abs(w.amp), 0) : terms.length;
  const densMax = ampMax * ampMax;
  const peak = Math.max(...dens);
  const mean = box ? dens.reduce((s, d, i) => s + d * xs[i], 0) / (dens.reduce((s, d) => s + d, 0) || 1) : NaN;

  // geometry
  const W = 800;
  const H = 478;
  const X = (x: number) => 30 + ((x - x0) / (x1 - x0)) * (W - 60);
  const showWave = show !== "density";
  const showDens = show !== "wave";
  const midW = showDens && showWave ? 150 : H / 2;
  const ampPx = showDens && showWave ? 95 : 170;
  const baseD = H - 36;
  const densPx = showDens && showWave ? 150 : 340;
  const Yw = (v: number) => midW - (v / ampMax) * ampPx;
  const Yd = (v: number) => baseD - (v / densMax) * densPx;

  const reD = polyD(psi.map((z, i) => [X(xs[i]), Yw(z.re)] as const));
  const imD = polyD(psi.map((z, i) => [X(xs[i]), Yw(z.im)] as const));
  const dD = polyD([[X(x0), baseD] as const, ...dens.map((d, i) => [X(xs[i]), Yd(d)] as const), [X(x1), baseD] as const], true);
  const partD = parts && showWave ? eff.map((w) => polyD(xs.map((x) => [X(x), Yw((box ? boxWaves([w], x, t, 1) : planeWaves([w], x, t)).re)] as const))) : [];

  const rel = terms.length > 1 ? terms[1].phase - terms[0].phase : 0;
  const value = !task ? NaN : task.on === "amp2" ? (terms[1]?.amp ?? 0) : task.on === "peak" ? peak : task.on === "mean" ? mean : deg(rel);
  const done = useTask(task, value);
  const status = `${terms.length} ${box ? "box modes" : "plane waves"}: ${terms.map((w) => `${box ? "n" : "k"}=${w.k} amplitude ${fmt(w.amp)} phase ${deg(w.phase)}°`).join("; ")}. Peak density ${fmt(peak, 2)}.${box ? ` Mean position ${fmt(mean, 2)}.` : ""} t = ${fmt(t, 2)}.`;

  const setTerm = (i: number, patch: Partial<WaveTerm>) => setTerms((ts) => ts.map((w, j) => (j === i ? { ...w, ...patch } : w)));

  return (
    <Frame
      title={title}
      desc={status}
      controls={
        <>
          <Choice
            label="Show"
            value={show}
            options={[
              { id: "wave", label: "ψ (Re, Im)" },
              { id: "density", label: "|ψ|²" },
              { id: "both", label: "Both" },
            ]}
            onChange={setShow}
          />
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <Slider label="Slow-mo" value={speed} min={0.02} max={1} step={0.02} onChange={setSpeed} format={(v) => `×${fmt(v)}`} />
          {edit &&
            terms.map((w, i) => (
              <div key={i} className="flex w-full flex-wrap gap-x-5 gap-y-2">
                <Slider label={`${box ? "n" : "k"} = ${w.k}: size`} value={w.amp} min={0} max={1} step={0.01} onChange={(v) => setTerm(i, { amp: v })} />
                <Slider
                  label={`${box ? "n" : "k"} = ${w.k}: phase`}
                  value={w.phase}
                  min={0}
                  max={TAU}
                  step={0.01}
                  onChange={(v) => {
                    setTerm(i, { phase: v });
                    if (i === 1) announce(`Relative phase ${deg(v - terms[0].phase)} degrees`);
                  }}
                  format={(v) => `${deg(v)}°`}
                  color={i > 0 ? "var(--link-4)" : undefined}
                />
              </div>
            ))}
          <p className="w-full font-mono text-sm tabular-nums">
            t = {fmt(t, 2)}
            <span style={{ color: "var(--accent)" }}>{"  "}max |ψ|² = {fmt(peak, 2)}</span>
            {box && <span style={{ color: "var(--link-3)" }}>{"  "}⟨x⟩ = {fmt(mean, 3)}</span>}
            {terms.length > 1 && <span className="text-muted">{"  "}relative phase {deg(rel)}°</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={status}>
        {box && (
          <>
            <rect x={X(0) - 10} y={10} width={10} height={H - 30} fill="var(--muted)" opacity={0.5} />
            <rect x={X(1)} y={10} width={10} height={H - 30} fill="var(--muted)" opacity={0.5} />
          </>
        )}
        {showWave && (
          <g>
            <line x1={X(x0)} x2={X(x1)} y1={midW} y2={midW} stroke="var(--line)" strokeDasharray="3 6" />
            <g {...lParts.props}>
              {partD.map((d, i) => (
                <path key={i} d={d} fill="none" stroke="var(--link-3)" strokeWidth={lParts.on ? 2.5 : 1.2} opacity={0.55} />
              ))}
            </g>
            <path d={imD} fill="none" stroke="var(--link-2)" strokeWidth={lIm.on ? 4 : 2.2} {...lIm.props} />
            <path d={reD} fill="none" stroke="var(--link-1)" strokeWidth={lRe.on ? 4 : 2.6} {...lRe.props} />
            <text x={X(x0) + 4} y={30} fontSize={30} fill="var(--link-1)">
              Re ψ
            </text>
            <text x={X(x0) + 104} y={30} fontSize={30} fill="var(--link-2)">
              Im ψ
            </text>
            {parts && (
              <text x={X(x0) + 204} y={30} fontSize={30} fill="var(--link-3)">
                single terms
              </text>
            )}
          </g>
        )}
        {showDens && (
          <g>
            <line x1={X(x0)} x2={X(x1)} y1={baseD} y2={baseD} stroke="var(--line)" />
            <path d={dD} fill="var(--accent)" fillOpacity={lD.on ? 0.55 : 0.32} stroke="var(--accent)" strokeWidth={lD.on ? 4 : 2.5} {...lD.props} />
            <text x={X(x1) - 4} y={showWave ? baseD - densPx - 8 : 30} fontSize={30} textAnchor="end" fill="var(--accent)">
              |ψ|² — where the particle is likely
            </text>
            {box && Number.isFinite(mean) && (
              <g>
                <line x1={X(mean)} x2={X(mean)} y1={baseD - 6} y2={baseD + 14} stroke="var(--link-3)" strokeWidth={4} />
                <text x={X(mean)} y={baseD + 34} fontSize={28} textAnchor="middle" fill="var(--link-3)">
                  ⟨x⟩
                </text>
              </g>
            )}
          </g>
        )}
      </svg>
    </Frame>
  );
}

export const demo: WaveSuperpositionProps = { mode: "box", autoplay: true };
