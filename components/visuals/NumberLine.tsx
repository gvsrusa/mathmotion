"use client";
// @visual ssr
import { useEffect, useRef, useState } from "react";
import { motion } from "motion/react";
import { Frame, fmt } from "./shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { linkColor, useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type NumberLineProps = {
  min?: number;
  max?: number;
  value?: number;
  step?: number;
  /** Draw hops from `start` (addition/subtraction as jumps). */
  start?: number;
  /** Show the mirror image −x (negative numbers). */
  mirror?: boolean;
  /** Elevator mode: vertical, with floors. */
  vertical?: boolean;
  title?: string;
  task?: TaskSpec;
  link?: string;
  linkColorSlot?: number;
  /** Show values as fractions with this denominator (e.g. 4 → "3/4", "5/4") on the handle and the step ticks. */
  frac?: number;
};

const fracText = (v: number, d: number) => {
  const n = Math.round(v * d);
  return n % d === 0 ? String(n / d).replace("-", "−") : `${n < 0 ? "−" : ""}${Math.abs(n)}/${d}`;
};

/** Draggable number line. Keyboard: ←/→ (or ↓/↑) step, Home/End jump to ends. On narrow screens the
 * horizontal line keeps its labels readable (it re-fits its drawing width and labels every 2nd/5th… number
 * when space is short). `frac` shows values as fractions. task value = position. */
export function NumberLine({
  min = -10,
  max = 10,
  value: initial = 0,
  step = 1,
  start,
  mirror = false,
  vertical = false,
  title = "Number line",
  task,
  link,
  linkColorSlot = 1,
  frac,
}: NumberLineProps) {
  const [value, setValue] = useState(initial);
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const done = useTask(task, value);
  const l = useLink(link);

  // Horizontal: the drawing width follows the real width on narrow screens (≥ 300, ≤ 640 viewBox units),
  // so labels and the handle keep their pixel size on phones instead of shrinking to ~6 px.
  const [Lh, setLh] = useState(640);
  useEffect(() => {
    const el = svg.current?.parentElement;
    if (vertical || !el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => setLh(Math.round(Math.max(300, Math.min(640, e.contentRect.width)))));
    ro.observe(el);
    return () => ro.disconnect();
  }, [vertical]);
  const L = vertical ? 300 : Lh;
  const pad = 30;
  const pos = (v: number) => pad + ((v - min) / (max - min)) * (L - 2 * pad);
  const set = (v: number) => {
    const s = Math.round(Math.min(max, Math.max(min, v)) / step) * step;
    const nv = Number(s.toFixed(6));
    if (nv !== value) {
      setValue(nv);
      announce(`${nv}${start !== undefined ? `, a hop of ${fmt(nv - start)} from ${start}` : ""}${mirror ? `, mirror ${-nv}` : ""}`);
    }
  };
  const fromPointer = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const frac = vertical ? 1 - (e.clientY - r.top) / r.height : (e.clientX - r.left) / r.width;
    set(min + ((frac * L - pad) / (L - 2 * pad)) * (max - min));
  };

  const ticks = [];
  for (let v = Math.ceil(min); v <= max; v++) ticks.push(v);
  // label every k-th whole number so labels never overlap (k = 1, 2, 5, 10, …)
  const unit = (L - 2 * pad) / Math.max(1e-9, max - min);
  const every = vertical ? 1 : [1, 2, 5, 10, 20, 50, 100].find((k) => unit * k >= 24) ?? 100;
  const fracLabels = !!frac && !vertical && step < 1 && unit * step >= 30;
  const color = linkColor(linkColorSlot);
  // in vertical mode the axis runs bottom→top
  const P = (v: number) => (vertical ? L - pos(v) : pos(v));
  const at = (v: number, off = 0) => (vertical ? { x: 60 + off, y: P(v) } : { x: P(v), y: 60 + off });
  const spring = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 400, damping: 30 };
  const hop = start !== undefined ? value - start : 0;

  return (
    <Frame title={title} desc={`A number line from ${min} to ${max}. Current value ${value}.`}>
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox={vertical ? `0 0 160 ${L}` : `0 0 ${L} 110`}
        className={`w-full touch-none select-none ${vertical ? "mx-auto max-h-96 max-w-48" : ""}`}
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          fromPointer(e);
        }}
        onPointerMove={(e) => e.buttons && fromPointer(e)}
      >
        {/* axis */}
        <line
          {...(vertical ? { x1: 60, x2: 60, y1: pad - 10, y2: L - pad + 10 } : { x1: pad - 10, x2: L - pad + 10, y1: 60, y2: 60 })}
          stroke="var(--muted)"
          strokeWidth={2}
        />
        {step < 1 &&
          Array.from({ length: Math.round((max - min) / step) + 1 }, (_, i) => min + i * step)
            .filter((v) => Math.abs(v - Math.round(v)) > 1e-9)
            .map((v) => {
              const p = at(v);
              return (
                <g key={`m${v}`}>
                  <line {...(vertical ? { x1: 57, x2: 63, y1: p.y, y2: p.y } : { x1: p.x, x2: p.x, y1: 57, y2: 63 })} stroke="var(--muted)" strokeOpacity={0.6} />
                  {fracLabels && (
                    <text x={p.x} y={86} textAnchor="middle" fontSize={11} fill="var(--muted)" className="font-mono">
                      {fracText(v, frac!)}
                    </text>
                  )}
                </g>
              );
            })}
        {ticks.map((v) => {
          const p = at(v);
          return (
            <g key={v}>
              <line
                {...(vertical ? { x1: 54, x2: 66, y1: p.y, y2: p.y } : { x1: p.x, x2: p.x, y1: 54, y2: 66 })}
                stroke={v === 0 ? "var(--ink)" : "var(--muted)"}
                strokeWidth={v === 0 ? 2.5 : 1}
              />
              <text
                {...(vertical ? { x: 80, y: p.y + 4 } : { x: p.x, y: 86 })}
                textAnchor={vertical ? "start" : "middle"}
                fontSize={12}
                fill={v === 0 ? "var(--ink)" : "var(--muted)"}
                className="font-mono"
              >
                {vertical && v === 0 ? "0 ground" : v % every === 0 ? String(v).replace("-", "−") : ""}
              </text>
            </g>
          );
        })}
        {/* hops: one arc per unit step, coloured by direction */}
        {start !== undefined &&
          Array.from({ length: Math.round(Math.abs(hop) / step) }, (_, i) => {
            const a = start + Math.sign(hop) * i * step;
            const b = a + Math.sign(hop) * step;
            const pa = at(a);
            const pb = at(b);
            const d = vertical
              ? `M60,${pa.y} Q30,${(pa.y + pb.y) / 2} 60,${pb.y}`
              : `M${pa.x},60 Q${(pa.x + pb.x) / 2},${hop > 0 ? 25 : 25} ${pb.x},60`;
            return <path key={i} d={d} fill="none" stroke={hop > 0 ? "var(--link-2)" : "var(--bad)"} strokeWidth={2} />;
          })}
        {start !== undefined && <circle {...(vertical ? { cx: 60, cy: P(start) } : { cx: P(start), cy: 60 })} r={5} fill="var(--muted)" />}
        {/* mirror image */}
        {mirror && value !== 0 && (
          <>
            <motion.circle
              animate={vertical ? { cx: 60, cy: P(-value) } : { cx: P(-value), cy: 60 }}
              transition={spring}
              r={8}
              fill="none"
              stroke="var(--link-4)"
              strokeWidth={2}
              strokeDasharray="3 3"
            />
            <text {...at(-value, -22)} textAnchor="middle" fontSize={12} fill="var(--link-4)" className="font-mono">
              {fmt(-value)}
            </text>
          </>
        )}
        {/* draggable handle */}
        <motion.g
          animate={at(value)}
          transition={spring}
          role="slider"
          tabIndex={0}
          aria-label={title}
          aria-valuemin={min}
          aria-valuemax={max}
          aria-valuenow={value}
          aria-valuetext={(frac ? fracText(value, frac) : String(value)).replace(/[-−]/, "minus ")}
          onKeyDown={(e) => {
            const k = e.key;
            if (k === "ArrowRight" || k === "ArrowUp") set(value + step);
            else if (k === "ArrowLeft" || k === "ArrowDown") set(value - step);
            else if (k === "Home") set(min);
            else if (k === "End") set(max);
            else return;
            e.preventDefault();
          }}
          className="cursor-grab outline-none focus-visible:[&>circle]:stroke-[var(--ink)]"
          {...l.props}
        >
          <circle r={l.on ? 13 : 11} fill={color} stroke="var(--surface)" strokeWidth={3} />
          <text y={vertical ? 4 : -20} x={vertical ? -38 : 0} textAnchor="middle" fontSize={15} fill={color} className="font-mono font-bold">
            {frac ? fracText(value, frac) : fmt(value)}
          </text>
        </motion.g>
      </svg>
    </Frame>
  );
}

export const demo: NumberLineProps = { start: 2, value: -3, mirror: true };
