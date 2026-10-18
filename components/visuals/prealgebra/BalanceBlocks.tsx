"use client";
// @visual ssr
// @height 500
import { useRef, useState } from "react";
import { motion } from "motion/react";
import { Button, Frame, fmt, useRaf } from "../shared";
import { mean, median, modes, range, torque } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type BalanceBlocksProps = {
  /** Data values (whole numbers between 0 and max). */
  data?: number[];
  /** Right end of the beam. */
  max?: number;
  /** The learner slides the pivot to find the balance point (otherwise it sits at the mean). */
  findBalance?: boolean;
  /** Which markers start visible. */
  show?: ("median" | "mode")[];
  title?: string;
  /** on "mean" | "median" | "mode" (smallest mode, NaN if none) | "range" | "n" | "tilt" (|pull| about the pivot: 0 = balanced). */
  task?: TaskSpec & { on: "mean" | "median" | "mode" | "range" | "n" | "tilt" };
};

const X0 = 34;
const BEAM_Y = 200;
const BW = 46;
const BH = 36;

/**
 * Data as blocks on a seesaw. Each value is a block sitting at its number. The mean is the balance
 * point: the pivot under it makes the total pull Σ(x − mean) zero, so the beam is level. With
 * `findBalance` the learner slides the pivot and the beam tilts toward the heavier side until it
 * is under the mean. Median (middle block when sorted) and mode (tallest stack) can be shown.
 * Drag blocks, or focus one and use ←/→; Delete removes it.
 * Links: "mean" (5, accent — pivot), "median" (1, blue), "mode" (2, green), "sum" (3, yellow — the total), "n" (4, pink — the count).
 */
export function BalanceBlocks({ data: d0 = [2, 3, 3, 5, 7], max = 10, findBalance = false, show = [], title = "Balancing blocks", task }: BalanceBlocksProps) {
  const [data, setData] = useState(d0);
  const [pivot, setPivot] = useState(findBalance ? max / 2 + 1.5 : mean(d0));
  const [showMed, setShowMed] = useState(show.includes("median"));
  const [showMode, setShowMode] = useState(show.includes("mode"));
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const m = mean(data);
  const med = median(data);
  const mo = modes(data);
  const p = findBalance ? pivot : m;
  const pull = torque(data, p);
  // the pivot moves in steps of 0.1, so "balanced" means it is at the mean to the nearest tenth
  const balanced = Math.abs(p - m) < 0.05 + 1e-9;
  const tilt = balanced ? 0 : Math.max(-8, Math.min(8, pull * 2)); // degrees, clockwise when right side heavier
  const [shown, setShown] = useState(tilt);
  useRaf(Math.abs(shown - tilt) > 0.01, (dt) => setShown((s) => (Math.abs(tilt - s) < 0.02 ? tilt : s + (tilt - s) * Math.min(1, dt * 7))));
  const angle = reduced ? tilt : shown;
  const value = { mean: m, median: med, mode: mo.length ? mo[0] : NaN, range: range(data), n: data.length, tilt: balanced ? 0 : Math.abs(p - m) }[task?.on ?? "mean"];
  const done = useTask(task, value);
  const L = { mean: useLink("mean"), median: useLink("median"), mode: useLink("mode"), sum: useLink("sum"), n: useLink("n") };
  const U = (640 - 2 * X0) / max;
  const X = (v: number) => X0 + v * U;

  const describe = (ds: number[]) =>
    ds.length ? `Mean ${fmt(mean(ds))}, median ${fmt(median(ds))}, mode ${modes(ds).join(" and ") || "none"}.` : "No data.";
  const moveBlock = (i: number, v: number) => {
    const nv = Math.max(0, Math.min(max, Math.round(v)));
    if (nv === data[i]) return;
    const nd = data.map((x, j) => (j === i ? nv : x));
    setData(nd);
    announce(`Block moved to ${nv}. ${describe(nd)}`);
  };
  const xFromPointer = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    return (((e.clientX - r.left) / r.width) * 640 - X0) / U;
  };
  const setPv = (v: number) => {
    const nv = Math.max(0, Math.min(max, Math.round(v * 10) / 10));
    setPivot(nv);
    const tq = torque(data, nv);
    announce(Math.abs(nv - mean(data)) < 0.05 + 1e-9 ? `Pivot at ${fmt(nv)}: balanced!` : `Pivot at ${fmt(nv)}: tips ${tq > 0 ? "right" : "left"}.`);
  };

  // stack heights: blocks with equal values pile up (in input order)
  const level: number[] = [];
  const seen = new Map<number, number>();
  data.forEach((v, i) => {
    level[i] = seen.get(v) ?? 0;
    seen.set(v, level[i] + 1);
  });
  const sorted = [...data].sort((a, b) => a - b);

  return (
    <Frame
      title={title}
      desc={`${data.length} blocks at ${sorted.join(", ")}. ${describe(data)}${findBalance ? ` Pivot at ${fmt(pivot)}: ${balanced ? "balanced" : "tilted"}.` : ""}`}
      controls={
        <>
          <Button onClick={() => { const nd = [...data, Math.round(max / 2)]; setData(nd); announce(`Block added at ${Math.round(max / 2)}. ${describe(nd)}`); }}>+ block</Button>
          <Button onClick={() => { if (data.length > 1) { const nd = data.slice(0, -1); setData(nd); announce(`Block removed. ${describe(nd)}`); } }}>− block</Button>
          <Button pressed={showMed} onClick={() => setShowMed((s) => !s)}>median</Button>
          <Button pressed={showMode} onClick={() => setShowMode((s) => !s)}>mode</Button>
          <Button onClick={() => { setData(d0); announce(`Reset. ${describe(d0)}`); }}>Reset</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-sm sm:text-base">
        <span className="whitespace-nowrap">
        mean ={" "}
        <span style={{ color: "var(--link-3)" }} {...L.sum.props} className={L.sum.on ? "underline" : ""}>
          {data.reduce((a, b) => a + b, 0)}
        </span>{" "}
        ÷{" "}
        <span style={{ color: "var(--link-4)" }} {...L.n.props} className={L.n.on ? "underline" : ""}>
          {data.length}
        </span>{" "}
        = <span style={{ color: "var(--accent)" }}>{fmt(m)}</span>
        </span>
        {showMed && (
          <span style={{ color: "var(--link-1)" }} className="ml-3 whitespace-nowrap">
            median = {fmt(med)}
          </span>
        )}
        {showMode && (
          <span style={{ color: "var(--link-2)" }} className="ml-3 whitespace-nowrap">
            mode = {mo.length ? mo.join(", ") : "none"}
          </span>
        )}
        <span className="ml-3 whitespace-nowrap text-muted">range = {fmt(range(data))}</span>
      </p>
      <svg
        ref={svg}
        viewBox="0 0 640 318"
        className="w-full touch-none select-none"
        role="group"
        aria-label="Seesaw with data blocks"
      >
        {/* the beam (rotates about the pivot) */}
        <g transform={`rotate(${angle} ${X(p)} ${BEAM_Y})`}>
          <rect x={X0 - 14} y={BEAM_Y} width={640 - 2 * X0 + 28} height={8} rx={3} fill="var(--muted)" />
          {Array.from({ length: max + 1 }, (_, v) => (
            <text key={v} x={X(v)} y={BEAM_Y + 32} textAnchor="middle" fontSize={23} fill="var(--muted)" className="font-mono">
              {v}
            </text>
          ))}
          {showMed && (
            <g {...L.median.props}>
              <line x1={X(med)} x2={X(med)} y1={BEAM_Y - 175} y2={BEAM_Y} stroke="var(--link-1)" strokeWidth={L.median.on ? 4 : 2} strokeDasharray="6 4" />
              <text x={X(med)} y={BEAM_Y - 182} textAnchor="middle" fontSize={22} fill="var(--link-1)">
                median
              </text>
            </g>
          )}
          {data.map((v, i) => {
            const isMode = showMode && mo.includes(v);
            return (
              <motion.g
                key={i}
                initial={false}
                animate={{ x: X(v) - BW / 2, y: BEAM_Y - (level[i] + 1) * BH }}
                transition={reduced ? { duration: 0 } : { type: "spring", stiffness: 500, damping: 35 }}
                role="slider"
                tabIndex={0}
                aria-label={`Block ${i + 1}`}
                aria-valuemin={0}
                aria-valuemax={max}
                aria-valuenow={v}
                className="cursor-grab outline-none focus-visible:[&>rect]:stroke-[var(--ink)]"
                onPointerDown={(e) => {
                  (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
                }}
                onPointerMove={(e) => e.buttons && moveBlock(i, xFromPointer(e))}
                onKeyDown={(e) => {
                  if (e.key === "ArrowRight" || e.key === "ArrowUp") moveBlock(i, v + 1);
                  else if (e.key === "ArrowLeft" || e.key === "ArrowDown") moveBlock(i, v - 1);
                  else if ((e.key === "Delete" || e.key === "Backspace") && data.length > 1) {
                    const nd = data.filter((_, j) => j !== i);
                    setData(nd);
                    announce(`Block removed. ${describe(nd)}`);
                  } else return;
                  e.preventDefault();
                }}
                {...(isMode ? L.mode.props : {})}
              >
                <rect width={BW} height={BH - 2} rx={4} fill={isMode ? "var(--link-2)" : "var(--ink)"} fillOpacity={isMode ? (L.mode.on ? 0.9 : 0.6) : 0.85} stroke="var(--surface)" strokeWidth={2} />
                <text x={BW / 2} y={BH / 2 + 7} textAnchor="middle" fontSize={22} fill="var(--surface)" className="font-mono font-bold">
                  {v}
                </text>
              </motion.g>
            );
          })}
        </g>
        {/* pivot (the mean) */}
        <g
          {...L.mean.props}
          {...(findBalance
            ? {
                role: "slider",
                tabIndex: 0,
                "aria-label": "Pivot",
                "aria-valuemin": 0,
                "aria-valuemax": max,
                "aria-valuenow": pivot,
                className: "cursor-grab outline-none focus-visible:[&>path]:stroke-[var(--ink)]",
                onPointerDown: (e: React.PointerEvent) => (e.currentTarget as Element).setPointerCapture?.(e.pointerId),
                onPointerMove: (e: React.PointerEvent) => e.buttons && setPv(xFromPointer(e)),
                onKeyDown: (e: React.KeyboardEvent) => {
                  if (e.key === "ArrowRight") setPv(pivot + (e.shiftKey ? 1 : 0.1));
                  else if (e.key === "ArrowLeft") setPv(pivot - (e.shiftKey ? 1 : 0.1));
                  else return;
                  e.preventDefault();
                },
              }
            : {})}
        >
          <path d={`M${X(p)},${BEAM_Y + 8} l-24,${46} h48 Z`} fill="var(--accent)" fillOpacity={L.mean.on ? 1 : 0.85} stroke={balanced ? "var(--ok)" : "var(--accent)"} strokeWidth={2} />
          <text x={X(p)} y={BEAM_Y + 80} textAnchor="middle" fontSize={24} fill="var(--accent)" className="font-mono font-bold">
            {findBalance ? `pivot ${fmt(pivot)}` : `mean ${fmt(m)}`}
          </text>
        </g>
        <line x1={20} x2={620} y1={BEAM_Y + 55} y2={BEAM_Y + 55} stroke="var(--line)" strokeWidth={2} />
        {findBalance && (
          <text x={320} y={310} textAnchor="middle" fontSize={21} fill={balanced ? "var(--ok)" : "var(--muted)"}>
            {balanced ? "Balanced! The pivot is at the mean." : `Tipping ${pull > 0 ? "right" : "left"}: drag the orange pivot`}
          </text>
        )}
      </svg>
    </Frame>
  );
}

export const demo: BalanceBlocksProps = { data: [2, 3, 3, 5, 7], findBalance: true };
