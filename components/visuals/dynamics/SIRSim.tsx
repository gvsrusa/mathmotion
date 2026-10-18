"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Curve, Legend, Plot, Pt, Rule, type R2 } from "./kit";
import { finalSize, herdThreshold, simulateSIR } from "@/lib/math/dynamics";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const H = 0.25;

export type SIRSimProps = {
  /** Basic reproduction number R0 (slider 0.5–6). Default 2.5. */
  R0?: number;
  /** Average days infectious, 1/γ (slider 2–20). Default 7. */
  days?: number;
  /** Vaccinated fraction v (slider 0–0.95). Default 0. */
  vaccinated?: number;
  /** Show the vaccination slider. Default true. */
  vaccine?: boolean;
  /** Starting infected fraction. Default 0.001. */
  i0?: number;
  /** Days simulated. Default 160. */
  T?: number;
  /** Show the town of 200 people coloured by state. Default true. */
  town?: boolean;
  title?: string;
  /**
   * on: "R0" | "days" | "v" (sliders) | "peak" (largest infected fraction) | "peakDay" | "final" (fraction ever
   * infected, excluding vaccinated) | "threshold" (1 − 1/R0) | "protected" (1 when v ≥ 1 − 1/R0).
   */
  task?: TaskSpec & { on?: "R0" | "days" | "v" | "peak" | "peakDay" | "final" | "threshold" | "protected" };
};

/**
 * SIR outbreak curves: S' = −βSI, I' = βSI − γI, R' = γI with R0 = β/γ. Sliders for R0, infectious
 * days and the vaccinated fraction (moved straight to R). Shows S, I, R over time, the line S = 1/R0
 * where infections peak, the herd-immunity threshold 1 − 1/R0, the peak and the final size, and a
 * town of 200 dots coloured by state at the time cursor. Links: "S" (1 blue), "I" (5 accent),
 * "R" (2 green), "herd" (3 yellow, threshold & S = 1/R0), "R0" (4 pink, the R0 readout).
 */
export function SIRSim({ R0: r00 = 2.5, days: d0 = 7, vaccinated: v0 = 0, vaccine = true, i0 = 0.001, T = 160, town = true, title = "An outbreak, day by day", task }: SIRSimProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [R0, setR0] = useState(r00);
  const [days, setDays] = useState(d0);
  const [v, setV] = useState(v0);
  const [t, setT] = useState(T);
  const [playing, setPlaying] = useState(false);
  const tRef = useRef(T);

  const rows = useMemo(() => simulateSIR(R0, 1 / days, v, i0, T, H), [R0, days, v, i0, T]);
  useRaf(playing, (dt) => {
    const nt = Math.min(T, tRef.current + dt * (T / 10));
    tRef.current = nt;
    setT(nt);
    if (nt >= T) setPlaying(false);
  });
  const tt = reduced ? T : t;
  const idx = Math.min(rows.length - 1, Math.round(tt / H));
  const [, S, I, R] = rows[idx];
  const stats = useMemo(() => {
    let pk = 0;
    let pd = 0;
    for (const r of rows)
      if (r[2] > pk) {
        pk = r[2];
        pd = r[0];
      }
    return { peak: pk, peakDay: pd, final: rows.at(-1)![3] - v };
  }, [rows, v]);
  const thr = herdThreshold(R0);
  const prot = v >= thr - 1e-9;
  const stride = 2;
  const series = useMemo(() => {
    const s: R2[] = [];
    const i: R2[] = [];
    const r: R2[] = [];
    rows.forEach((row, k) => {
      if (k % stride) return;
      s.push([row[0], row[1]]);
      i.push([row[0], row[2]]);
      r.push([row[0], row[3]]);
    });
    return { s, i, r };
  }, [rows]);
  const k = Math.floor(idx / stride) + 1;

  const value = { R0, days, v, peak: stats.peak, peakDay: stats.peakDay, final: stats.final, threshold: thr, protected: prot ? 1 : 0 }[task?.on ?? "peak"];
  const done = useTask(task, value);
  const lS = useLink("S");
  const lI = useLink("I");
  const lR = useLink("R");
  const lH = useLink("herd");
  const lR0 = useLink("R0");

  const pct = (x: number) => `${fmt(100 * x, 1)}%`;
  // town: 200 people; order: vaccinated/recovered first, then infected, then susceptible
  const N = 200;
  const nR = Math.round(R * N);
  const nI = Math.min(N - nR, Math.round(I * N));
  const nV = Math.round(v * N);
  const cols = 25;
  const restart = () => {
    tRef.current = 0;
    setT(0);
  };

  return (
    <Frame
      title={title}
      desc={`R0 = ${fmt(R0)}, ${fmt(days)} days infectious, ${pct(v)} vaccinated. Herd-immunity threshold ${pct(thr)} — ${prot ? "reached, so the outbreak fizzles" : "not reached"}. Peak ${pct(stats.peak)} infected on day ${fmt(stats.peakDay, 0)}; ${pct(stats.final)} infected in total.`}
      controls={
        <>
          {!reduced && (
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (!playing && tRef.current >= T) restart();
                setPlaying(!playing);
              }}
            />
          )}
          <Button onClick={restart}>↺ Day 0</Button>
          <Slider
            label="R₀"
            color="var(--link-4)"
            value={R0}
            min={0.5}
            max={6}
            step={0.1}
            format={(x) => fmt(x, 1)}
            onChange={(x) => {
              setR0(x);
              announce(`R0 ${fmt(x, 1)}: herd immunity at ${pct(herdThreshold(x))}, final size ${pct(finalSize(x, 1 - v))}`);
            }}
          />
          <Slider label="days sick" value={days} min={2} max={20} step={1} format={(x) => fmt(x, 0)} onChange={setDays} />
          {vaccine && (
            <Slider
              label="vaccinated"
              color="var(--link-2)"
              value={v}
              min={0}
              max={0.95}
              step={0.01}
              format={pct}
              onChange={(x) => {
                setV(x);
                announce(x >= thr ? `${pct(x)} vaccinated: above the herd-immunity threshold` : `${pct(x)} vaccinated`);
              }}
            />
          )}
          <div className="w-full space-y-0.5 font-mono text-sm tabular-nums" aria-live="polite">
            <p>
              day {fmt(tt, 0)} · <span style={{ color: "var(--link-1)" }}>S {pct(S)}</span> · <span style={{ color: "var(--accent)" }}>I {pct(I)}</span> · <span style={{ color: "var(--link-2)" }}>R {pct(R)}</span>
            </p>
            <p>
              <span style={{ color: "var(--link-4)", fontWeight: lR0.on ? 700 : undefined }} {...lR0.props}>
                R₀ = {fmt(R0, 1)}
              </span>{" "}
              · peak {pct(stats.peak)} on day {fmt(stats.peakDay, 0)} · ever infected {pct(stats.final)} ·{" "}
              <span style={{ color: "var(--link-3)", fontWeight: lH.on ? 700 : undefined }} {...lH.props}>
                herd immunity 1 − 1/R₀ = {pct(thr)}
              </span>
              {vaccine && <span style={{ color: prot ? "var(--ok)" : "var(--muted)" }}> {prot ? "✓ protected" : ""}</span>}
            </p>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plot x={[0, T]} y={[0, 1]} H={280} label={`S, I and R fractions over ${T} days`} xLabel="day" yLabel="fraction" yFmt={(x) => `${Math.round(x * 100)}%`}>
        {R0 > 1 && <Rule y={1 / R0} color="var(--link-3)" width={lH.on ? 4 : 1.5} link="herd" label="S = 1/R₀" />}
        <Curve pts={series.s} color="var(--link-1)" width={lS.on ? 5 : 1.2} opacity={0.35} />
        <Curve pts={series.i} color="var(--accent)" width={1.2} opacity={0.35} />
        <Curve pts={series.r} color="var(--link-2)" width={1.2} opacity={0.35} />
        <Curve pts={series.s.slice(0, k)} color="var(--link-1)" width={lS.on ? 5 : 2.5} link="S" />
        <Curve pts={series.i.slice(0, k)} color="var(--accent)" width={lI.on ? 6 : 3.5} link="I" />
        <Curve pts={series.r.slice(0, k)} color="var(--link-2)" width={lR.on ? 5 : 2.5} link="R" />
        <Pt at={[stats.peakDay, stats.peak]} r={4} color="var(--accent)" hollow />
        <Rule x={tt} color="var(--ink)" dash="2 4" width={1} />
      </Plot>
      {town && (
        <svg viewBox={`0 0 ${cols * 12} ${(N / cols) * 12}`} className="mx-auto mt-3 block w-full max-w-md" role="img" aria-label={`Town of ${N}: ${N - nR - nI} susceptible, ${nI} infected, ${nR} recovered or vaccinated`}>
          {Array.from({ length: N }, (_, i) => {
            const c = i < nV ? "var(--link-2)" : i < nR ? "var(--link-2)" : i < nR + nI ? "var(--accent)" : "var(--link-1)";
            return <circle key={i} cx={6 + (i % cols) * 12} cy={6 + Math.floor(i / cols) * 12} r={i < nV ? 3 : 4.2} fill={c} fillOpacity={i < nR + nI ? 1 : 0.55} stroke={i < nV ? "var(--link-2)" : "none"} strokeWidth={i < nV ? 1.5 : 0} />;
          })}
        </svg>
      )}
      <div className="mt-2">
        <Legend items={[["var(--link-1)", "S susceptible"], ["var(--accent)", "I infected"], ["var(--link-2)", "R recovered / vaccinated"], ["var(--link-3)", "S = 1/R₀"]]} />
      </div>
    </Frame>
  );
}

export const demo: SIRSimProps = {};
