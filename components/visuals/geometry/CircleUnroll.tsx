"use client";
// @visual ssr
// @height 360
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { archimedesBounds, circumference } from "@/lib/math/geometry";

type Mode = "roll" | "squeeze";
export type CircleUnrollProps = {
  d?: number;
  mode?: Mode;
  sides?: number;
  autoplay?: boolean;
  title?: string;
  task?: TaskSpec & { on?: "C" | "d" | "turns" | "sides" | "gap" };
};

const S = 50; // px per unit
const X0 = 20;
const GROUND = 168;
const TAU = Math.PI * 2;

/**
 * π as "how many diameters fit around a circle". Mode "roll": a wheel of diameter `d` (0.5–2)
 * rolls one full turn and lays its rim flat on the ground; diameter-sticks mark d, 2d, 3d and the
 * leftover ≈ 0.14d. Mode "squeeze": Archimedes' inscribed and circumscribed regular `sides`-gons
 * (3–96) trap π between their perimeters. Props: d, mode, sides, autoplay, title.
 * Task `on`: "C" (circumference π·d), "d", "turns" (fraction of a turn rolled, 0–1),
 * "sides" (n), "gap" (outer − inner perimeter). Links: d (slot 1, diameter), C (slot 5, rim /
 * unrolled length), inner (slot 2, inscribed polygon), outer (slot 4, circumscribed polygon).
 */
export function CircleUnroll({ d: d0 = 1.5, mode: m0 = "roll", sides: n0 = 6, autoplay = false, title, task }: CircleUnrollProps) {
  const [mode, setMode] = useState<Mode>(m0);
  const [d, setD] = useState(d0);
  const [p, setP] = useState(autoplay ? 0 : 1);
  const [playing, setPlaying] = useState(autoplay);
  const [n, setN] = useState(n0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { d: useLink("d"), C: useLink("C"), inner: useLink("inner"), outer: useLink("outer") };
  const C = circumference(d);
  const { lower, upper } = archimedesBounds(n);
  const value = { C, d, turns: p, sides: n, gap: upper - lower }[task?.on ?? "C"];
  const done = useTask(task, value);

  useRaf(playing, (dt) => {
    setP((q) => {
      const next = q + dt * 0.25;
      if (next >= 1) {
        setPlaying(false);
        announce(`One full turn: the rim is ${fmt(C, 3)} long, about ${fmt(Math.PI, 4)} diameters.`);
        return 1;
      }
      return next;
    });
  });
  const shownP = reduced && playing ? 1 : p;

  const roll = () => {
    if (shownP >= 1) setP(0);
    setPlaying((v) => !v);
  };

  // ---- roll scene ----
  const r = d / 2;
  const th = shownP * TAU;
  const cx = X0 + th * r * S;
  const cy = GROUND - r * S;
  const rim = (phi: number) => [cx - r * S * Math.sin(phi), cy + r * S * Math.cos(phi)] as const;
  const left: string[] = [];
  for (let i = 0; i <= 64; i++) left.push(rim(th + ((TAU - th) * i) / 64).map((v) => v.toFixed(1)).join(","));
  const P = rim(th);
  const sticks = [1, 2, 3].map((k) => X0 + k * d * S);

  // ---- squeeze scene ----
  const R = Math.min(78, 92 * Math.cos(Math.PI / n)); // outer polygon stays in view
  const sq = (rad: number) =>
    Array.from({ length: n }, (_, i) => {
      const a = -Math.PI / 2 + (TAU * i) / n;
      return `${(200 + rad * Math.cos(a)).toFixed(2)},${(96 + rad * Math.sin(a)).toFixed(2)}`;
    }).join(" ");

  return (
    <Frame
      title={title ?? (mode === "roll" ? "Unroll the circle" : "Archimedes squeezes π")}
      desc={
        mode === "roll"
          ? `Wheel of diameter ${fmt(d)} rolled ${fmt(shownP * 100, 0)}% of a turn. Circumference ${fmt(C, 3)} = ${fmt(Math.PI, 4)} × ${fmt(d)}.`
          : `${n}-sided polygons: inside perimeter ${fmt(lower, 4)}, outside ${fmt(upper, 4)}; π is between.`
      }
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Mode">
            <Button pressed={mode === "roll"} onClick={() => setMode("roll")}>Roll</Button>
            <Button pressed={mode === "squeeze"} onClick={() => setMode("squeeze")}>Squeeze (Archimedes)</Button>
          </div>
          {mode === "roll" ? (
            <>
              <PlayButton playing={playing} onToggle={roll} />
              <Slider label="d" value={d} min={0.5} max={2} step={0.1} onChange={(v) => { setD(v); announce(`Diameter ${fmt(v)}, circumference ${fmt(circumference(v), 3)}.`); }} color="var(--link-1)" format={(v) => fmt(v)} />
              <Slider label="turn" value={Number(shownP.toFixed(2))} min={0} max={1} step={0.01} onChange={(v) => { setPlaying(false); setP(v); }} format={(v) => `${Math.round(v * 100)}%`} />
              <p className="font-mono text-sm tabular-nums">
                <span style={{ color: "var(--link-5)" }}>C = {fmt(C, 3)}</span> ÷ <span style={{ color: "var(--link-1)" }}>d = {fmt(d)}</span> ={" "}
                <span className="text-ink">{fmt(Math.PI, 5)}…</span>
              </p>
            </>
          ) : (
            <>
              <Slider label="sides" value={n} min={3} max={96} onChange={(v) => { setN(v); announce(`${v} sides: π is between ${fmt(archimedesBounds(v).lower, 4)} and ${fmt(archimedesBounds(v).upper, 4)}.`); }} />
              <p className="font-mono text-sm tabular-nums">
                <span style={{ color: "var(--link-2)" }}>{fmt(lower, 5)}</span> {"<"} π {"<"} <span style={{ color: "var(--link-4)" }}>{fmt(upper, 5)}</span>
              </p>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "roll" ? (
        <svg viewBox="0 50 400 150" className="w-full" role="img" aria-label="A wheel rolling along a line, leaving its rim flat on the ground">
          <line x1={0} y1={GROUND} x2={400} y2={GROUND} stroke="var(--muted)" />
          {/* diameter sticks */}
          {sticks.map((x, k) => (
            <g key={k}>
              <line x1={x} y1={GROUND + 4} x2={x} y2={GROUND + 14} stroke="var(--link-1)" strokeWidth={2} />
              <text x={x} y={GROUND + 28} textAnchor="middle" fontSize={11} fill="var(--link-1)">{k + 1}d</text>
            </g>
          ))}
          <line x1={X0} y1={GROUND + 9} x2={X0 + 3 * d * S} y2={GROUND + 9} stroke="var(--link-1)" strokeWidth={L.d.on ? 4 : 2} strokeOpacity={0.7} {...L.d.props} />
          <line x1={X0 + 3 * d * S} y1={GROUND + 9} x2={X0 + Math.PI * d * S} y2={GROUND + 9} stroke="var(--link-3)" strokeWidth={3} />
          {shownP >= 0.999 && d >= 1 && (
            <text x={X0 + Math.PI * d * S} y={GROUND + 28} textAnchor="start" dx={4} fontSize={11} fill="var(--link-3)">+0.14d</text>
          )}
          {/* the unrolled part of the rim */}
          <line x1={X0} y1={GROUND} x2={cx} y2={GROUND} stroke="var(--link-5)" strokeWidth={L.C.on ? 7 : 4} strokeLinecap="round" {...L.C.props} />
          {/* the wheel */}
          <circle cx={cx} cy={cy} r={r * S} fill="var(--surface-2)" stroke="var(--line)" />
          {shownP < 0.999 && <polyline points={left.join(" ")} fill="none" stroke="var(--link-5)" strokeWidth={L.C.on ? 7 : 4} strokeLinecap="round" {...L.C.props} />}
          <line x1={cx - r * S * Math.cos(th)} y1={cy - r * S * Math.sin(th)} x2={cx + r * S * Math.cos(th)} y2={cy + r * S * Math.sin(th)} stroke="var(--link-1)" strokeWidth={L.d.on ? 5 : 2.5} {...L.d.props} />
          <circle cx={cx} cy={cy} r={2.5} fill="var(--ink)" />
          <circle cx={P[0]} cy={P[1]} r={5} fill="var(--accent)" stroke="var(--bg)" />
          <text x={cx} y={cy - r * S - 8} textAnchor="middle" fontSize={12} fill="var(--ink)">d = {fmt(d)}</text>
        </svg>
      ) : (
        <svg viewBox="100 0 200 200" className="mx-auto w-full max-w-sm" role="img" aria-label="A circle trapped between an inside and an outside polygon">
          <polygon points={sq(R / Math.cos(Math.PI / n))} fill="none" stroke="var(--link-4)" strokeWidth={L.outer.on ? 5 : 2.5} {...L.outer.props} />
          <circle cx={200} cy={96} r={R} fill="none" stroke="var(--link-5)" strokeWidth={L.C.on ? 5 : 2} {...L.C.props} />
          <polygon points={sq(R)} fill="var(--link-2)" fillOpacity={0.12} stroke="var(--link-2)" strokeWidth={L.inner.on ? 5 : 2.5} {...L.inner.props} />
          <line x1={200 - R} y1={96} x2={200 + R} y2={96} stroke="var(--link-1)" strokeWidth={2} {...L.d.props} />
          <text x={200} y={90} textAnchor="middle" fontSize={11} fill="var(--link-1)">d = 1</text>
          <text x={104} y={196} fontSize={12} fill="var(--muted)">n = {n}</text>
        </svg>
      )}
    </Frame>
  );
}

export const demo: CircleUnrollProps = { d: 1.5 };
