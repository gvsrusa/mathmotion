"use client";
// @visual ssr
// @height 380
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { sectorOutline } from "@/lib/math/geometry";

export type CircleSlicesProps = {
  slices?: number;
  t?: number;
  title?: string;
  task?: TaskSpec & { on?: "slices" | "t" | "strip" };
};

const R = 1;
const S = 66; // px per unit
const CX = 200;
const CY = 105;

/**
 * Cut a circle (radius r) into `slices` equal wedges (even, 4–64) and lay them head-to-tail.
 * `t` (0–1) morphs circle → strip. The strip is r tall and half the circumference (πr) wide,
 * so its area is πr·r = πr². More slices ⇒ straighter sides. Props: slices, t, title.
 * Task `on`: "slices" (wedge count), "t" (morph amount) or "strip" (wedge count once fully
 * rearranged, 0 before). Links: r (slot 4, height = radius),
 * half (slot 5, the scalloped top/bottom edges = half the circumference each), area (slot 1, fill).
 */
export function CircleSlices({ slices = 8, t: t0 = 0, title = "Slice the circle, rearrange the pieces", task }: CircleSlicesProps) {
  const [n, setN] = useState(slices);
  const [t, setT] = useState(t0);
  const [dir, setDir] = useState(0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { r: useLink("r"), half: useLink("half"), area: useLink("area") };
  // "strip": the slice count, but only once the pieces are fully laid out as a strip (else 0)
  const done = useTask(task, task?.on === "t" ? t : task?.on === "strip" ? (t > 0.98 ? n : 0) : n);

  useRaf(dir !== 0, (dt) => {
    setT((v) => {
      const next = Math.min(1, Math.max(0, v + dir * dt * 0.7));
      if (next === 0 || next === 1) {
        setDir(0);
        announce(next === 1 ? `Rearranged into a strip about π·r wide and r tall.` : "Back to a circle.");
      }
      return next;
    });
  });

  const go = () => {
    const to = t < 0.5 ? 1 : -1;
    if (reduced) {
      setT(to === 1 ? 1 : 0);
      announce(to === 1 ? "Rearranged into a strip." : "Back to a circle.");
    } else setDir(to);
  };

  const pt = ([x, y]: [number, number]) => `${(CX + x * S).toFixed(2)},${(CY - y * S).toFixed(2)}`;
  const steps = Math.max(2, Math.round(48 / n) + 2);
  const wedges = Array.from({ length: n }, (_, k) => sectorOutline(k, n, R, t, steps));
  const s = (2 * Math.PI * R) / n;
  const left = CX + (-(Math.PI * R) / 2 - s / 4 + s / 2) * S; // left edge of the parallelogram (mid-height)
  const right = left + Math.PI * R * S;

  return (
    <Frame
      title={title}
      desc={`${n} wedges, ${t > 0.99 ? "laid out as a strip about π r wide and r tall" : t < 0.01 ? "forming a circle" : "moving"}. Area stays π r².`}
      controls={
        <>
          <PlayButton playing={dir !== 0} onToggle={go} />
          <Slider label="slices" value={n} min={4} max={64} step={2} onChange={(v) => { setN(v); announce(`${v} slices.`); }} />
          <Slider label="rearrange" value={Number(t.toFixed(2))} min={0} max={1} step={0.01} onChange={(v) => { setDir(0); setT(v); }} format={(v) => `${Math.round(v * 100)}%`} />
          <Button onClick={() => { setN(64); setDir(0); setT(1); announce("64 slices, fully rearranged: almost a perfect rectangle."); }}>Lots of slices</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 30 400 160" className="w-full" role="img" aria-label="Circle wedges rearranging into a near-rectangle">
        <g {...L.area.props}>
          {wedges.map((w, k) => (
            <polygon
              key={k}
              points={w.map(pt).join(" ")}
              fill={k < n / 2 ? "var(--link-1)" : "var(--link-2)"}
              fillOpacity={L.area.on ? 0.65 : 0.35}
              stroke="var(--ink)"
              strokeOpacity={0.5}
              strokeWidth={n > 32 ? 0.5 : 1}
            />
          ))}
        </g>
        {/* rim arcs: half the circumference on top, half on the bottom */}
        <g {...L.half.props}>
          {wedges.map((w, k) => (
            <polyline key={k} points={w.slice(1).map(pt).join(" ")} fill="none" stroke="var(--link-5)" strokeWidth={L.half.on ? 5 : 2.5} />
          ))}
        </g>
        {t > 0.98 && (
          <>
            <g {...L.r.props}>
              <line x1={right + 14} y1={CY - (R / 2) * S} x2={right + 14} y2={CY + (R / 2) * S} stroke="var(--link-4)" strokeWidth={L.r.on ? 5 : 2.5} />
              <text x={right + 20} y={CY + 4} fontSize={14} fill="var(--link-4)">r</text>
            </g>
            <g {...L.half.props}>
              <line x1={left} y1={CY - (R / 2) * S - 14} x2={right} y2={CY - (R / 2) * S - 14} stroke="var(--link-5)" strokeWidth={2} markerEnd="" />
              <text x={(left + right) / 2} y={CY - (R / 2) * S - 20} textAnchor="middle" fontSize={14} fill="var(--link-5)">
                πr ≈ {fmt(Math.PI * R, 2)}r
              </text>
            </g>
          </>
        )}
        {t < 0.02 && (
          <g {...L.r.props}>
            <line x1={CX} y1={CY} x2={CX + R * S} y2={CY} stroke="var(--link-4)" strokeWidth={L.r.on ? 5 : 2.5} />
            <text x={CX + (R * S) / 2} y={CY - 6} textAnchor="middle" fontSize={14} fill="var(--link-4)">r</text>
          </g>
        )}
      </svg>
    </Frame>
  );
}

export const demo: CircleSlicesProps = { slices: 12 };
