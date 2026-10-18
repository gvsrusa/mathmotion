"use client";
// @visual ssr
// @height 560
import { useMemo, useState } from "react";
import { Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { doublingTime, expValue, linValue, overtake } from "@/lib/math/algebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type GrowthCompareProps = {
  /** "bacteria": a·rᵗ cells in a dish; "decay": a·rᵗ atoms left (r < 1); "race": a·rᵗ vs the line a0 + d·t. */
  mode?: "bacteria" | "decay" | "race";
  /** Start amount and growth factor per step (r = 2 doubles, r = 0.5 halves). */
  a?: number;
  r?: number;
  /** Linear racer (race mode): start a0, plus d each step. */
  a0?: number;
  d?: number;
  /** Time shown on the slider, 0…T steps; starting time t. */
  T?: number;
  t?: number;
  /** Let the learner change r with a slider. */
  editable?: boolean;
  /** Name of one time step, e.g. "hour", "year". */
  unit?: string;
  title?: string;
  /** on: "t" | "value" (a·rᵗ now) | "r" | "lead" (exponential minus linear, race mode). */
  task?: TaskSpec & { on: "t" | "value" | "r" | "lead" };
};

const GOLD = Math.PI * (3 - Math.sqrt(5));
// fixed pseudo-random order so the same atoms decay first every time
const rank = (i: number) => ((i * 2654435761) % 4294967296) / 4294967296;

/**
 * Exponential growth & decay made visible. Bacteria: a dish of cells doubling every step next to
 * the graph a·rᵗ. Decay: a grid of atoms where a fixed fraction survives each step (half-life).
 * Race: the line a0 + d·t against a·rᵗ — the line leads early, the exponential always wins.
 * Time slider + play; optional growth-factor slider.
 * Links: "a" (slot 4, start value), "r" (slot 5, growth factor), "t" (slot 3, time), "exp" (slot 5, the curve), "lin" (slot 1, the line).
 */
export function GrowthCompare({
  mode = "bacteria",
  a = 1,
  r: r0 = 2,
  a0 = 10,
  d = 10,
  T = 8,
  t: t0 = 0,
  editable = false,
  unit = "step",
  title,
  task,
}: GrowthCompareProps) {
  const [t, setT] = useState(t0);
  const [r, setR] = useState(r0);
  const [playing, setPlaying] = useState(false);
  const announce = useAnnounce();
  const race = mode === "race";
  const units = unit.endsWith("life") ? `${unit.slice(0, -4)}lives` : `${unit}s`;
  const decay = mode === "decay";
  const v = expValue(a, r, t);
  const lv = linValue(a0, d, t);
  const value = task ? { t, value: v, r, lead: v - lv }[task.on] : 0;
  const done = useTask(task, value);
  const la = useLink("a");
  const lr = useLink("r");
  const lt = useLink("t");
  const le = useLink("exp");
  const ll = useLink("lin");

  useRaf(playing, (dt) => {
    const nt = Math.min(T, t + dt * (T / 6));
    setT(nt);
    if (nt >= T) setPlaying(false);
  });
  const step = (nt: number) => {
    setT(nt);
    announce(`After ${fmt(nt, 1)} ${units}: ${fmt(expValue(a, r, nt), 1)}${race ? ` versus ${fmt(linValue(a0, d, nt), 1)}` : ""}.`);
  };

  // chart scale: fixed over the whole time range so the curve visibly runs away
  const yMax = useMemo(() => {
    const m = Math.max(expValue(a, r, T), expValue(a, r, 0), race ? linValue(a0, d, T) : 0);
    return race ? Math.min(m, Math.max(linValue(a0, d, T), 1) * 2.2) : m;
  }, [a, r, T, race, a0, d]);
  const W = 340;
  const H = 230;
  const L = 44;
  const B = 26;
  const X = (s: number) => L + ((W - L - 10) * s) / T;
  const Y = (y: number) => H - B - ((H - B - 12) * y) / yMax;
  const path = (g: (s: number) => number, upto: number) => {
    const pts: string[] = [];
    for (let i = 0; i <= 120; i++) {
      const s = (upto * i) / 120;
      const y = g(s);
      pts.push(`${X(s).toFixed(1)},${Math.max(4, Y(Math.min(y, yMax * 1.05))).toFixed(1)}`);
      if (y > yMax * 1.05) break; // ran off the top of the chart
    }
    return `M${pts.join("L")}`;
  };
  const cross = race ? overtake(a, r, a0, d, 500) : -1;

  // dish
  const cap = decay ? Math.round(a) : Math.min(512, Math.round(expValue(a, r, T)));
  const shown = Math.min(cap, Math.round(v));
  const R = 100;
  const dots = Array.from({ length: cap }, (_, i) => {
    const rr = R * 0.92 * Math.sqrt((i + 0.5) / cap);
    return [110 + rr * Math.cos(i * GOLD), 110 + rr * Math.sin(i * GOLD)];
  });
  const alive = decay
    ? new Set(Array.from({ length: cap }, (_, i) => i).sort((p, q) => rank(q) - rank(p)).slice(0, shown))
    : null;
  const dr = Math.max(1.6, Math.min(9, 0.36 * R * 0.92 * Math.sqrt(Math.PI / cap)));

  const ticks = Array.from({ length: Math.min(T, 10) + 1 }, (_, i) => Math.round((T * i) / Math.min(T, 10)));
  const heading = title ?? (race ? "The race: adding vs multiplying" : decay ? "Half-life: decay" : "Doubling bacteria");

  return (
    <Frame
      title={heading}
      desc={`${race ? `After ${fmt(t, 1)} ${units} the line is at ${fmt(lv, 1)} and the exponential at ${fmt(v, 1)}.` : `After ${fmt(t, 1)} ${units} there are ${fmt(v, 1)} ${decay ? "atoms left" : "cells"}.`} Growth factor ${fmt(r)} per ${unit}.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (t >= T) setT(0); setPlaying((p) => !p); }} />
          <Slider label={`t (${units})`} value={t} min={0} max={T} step={race ? 1 : 0.1} onChange={(nt) => { setPlaying(false); step(nt); }} format={(s) => fmt(s, 1)} color="var(--link-3)" />
          {editable && <Slider label="factor r" value={r} min={decay ? 0.1 : 1} max={decay ? 0.95 : 3} step={0.05} onChange={setR} format={(s) => fmt(s)} color="var(--link-5)" />}
          <p className="w-full font-mono text-sm tabular-nums sm:text-base">
            <span style={{ color: "var(--link-5)" }} className={le.on ? "underline" : ""}>
              <span style={{ color: "var(--link-4)" }}>{fmt(a)}</span> · <span className={lr.on ? "underline" : ""}>{fmt(r)}</span>
              <sup style={{ color: "var(--link-3)" }}>{fmt(t, 1)}</sup> = {fmt(v, 1)}
            </span>
            {race && (
              <span style={{ color: "var(--link-1)" }} className={ll.on ? "underline" : ""}>
                {"  "}vs {fmt(a0)} + {fmt(d)}·{fmt(t, 1)} = {fmt(lv, 1)}
              </span>
            )}
            <span className="text-muted">
              {race
                ? cross > 0 ? `  · multiplying wins from t = ${cross}` : ""
                : r !== 1 ? `  · ${decay ? "halves" : "doubles"} every ${fmt(doublingTime(r), 2)} ${fmt(doublingTime(r), 2) === "1" ? unit : units}` : ""}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={race ? "" : "grid items-center gap-3 sm:grid-cols-2"}>
        {!race && (
          <svg viewBox="0 0 220 240" className="mx-auto w-full max-w-[240px]" role="img" aria-label={`${shown} ${decay ? "atoms left" : "cells"}`}>
            <circle cx={110} cy={110} r={R + 4} fill="none" stroke="var(--line)" strokeWidth={3} />
            {dots.map(([x, y], i) => {
              const on = decay ? alive!.has(i) : i < shown;
              if (!decay && !on) return null;
              return <circle key={i} cx={x} cy={y} r={dr} fill={on ? "var(--link-5)" : "var(--line)"} opacity={on ? 0.9 : 0.6} />;
            })}
            <text x={110} y={234} textAnchor="middle" fontSize={13} fill="var(--muted)" className="font-mono">{shown} {decay ? "left" : shown === 1 ? "cell" : "cells"}</text>
          </svg>
        )}
        <svg viewBox={`0 0 ${W} ${H}`} className={`mx-auto w-full ${race ? "max-w-xl" : ""}`} role="img" aria-label="Graph over time">
          <line x1={L} x2={W - 6} y1={H - B} y2={H - B} stroke="var(--line)" />
          <line x1={L} x2={L} y1={8} y2={H - B} stroke="var(--line)" />
          {ticks.map((s) => (
            <text key={s} x={X(s)} y={H - 8} fontSize={11} textAnchor="middle" fill="var(--muted)">{s}</text>
          ))}
          {[0, 0.5, 1].map((f) => (
            <text key={f} x={L - 5} y={Y(f * yMax) + 4} fontSize={11} textAnchor="end" fill="var(--muted)">{fmt(f * yMax, 0)}</text>
          ))}
          {/* ghost of the whole curve */}
          <path d={path((s) => expValue(a, r, s), T)} fill="none" stroke="var(--link-5)" strokeOpacity={0.2} strokeWidth={2} />
          {race && <path d={path((s) => linValue(a0, d, s), T)} fill="none" stroke="var(--link-1)" strokeOpacity={0.2} strokeWidth={2} />}
          {race && (
            <g {...ll.props}>
              <path d={path((s) => linValue(a0, d, s), t)} fill="none" stroke="var(--link-1)" strokeWidth={ll.on ? 5 : 3} />
              <circle cx={X(t)} cy={Y(Math.min(lv, yMax))} r={5} fill="var(--link-1)" />
            </g>
          )}
          <g {...le.props}>
            <path d={path((s) => expValue(a, r, s), t)} fill="none" stroke="var(--link-5)" strokeWidth={le.on ? 5 : 3} />
            <circle cx={X(t)} cy={Math.max(4, Y(Math.min(v, yMax * 1.05)))} r={6} fill="var(--link-5)" />
          </g>
          <g {...la.props}>
            <circle cx={X(0)} cy={Y(a)} r={la.on ? 6 : 4} fill="var(--link-4)" />
          </g>
          <g {...lt.props}>
            <line x1={X(t)} x2={X(t)} y1={H - B} y2={12} stroke="var(--link-3)" strokeDasharray="3 3" strokeWidth={lt.on ? 2.5 : 1} />
          </g>
          {race && v > yMax && <text x={W - 12} y={20} textAnchor="end" fontSize={12} fill="var(--link-5)">↑ off the chart: {fmt(v, 0)}</text>}
        </svg>
      </div>
    </Frame>
  );
}

export const demo: GrowthCompareProps = { mode: "bacteria", T: 8, t: 3 };
