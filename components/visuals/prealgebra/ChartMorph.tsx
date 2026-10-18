"use client";
// @visual ssr
// @height 560
import { useMemo, useState } from "react";
import { animate } from "motion";
import { interpolate } from "flubber";
import { Button, Frame, fmt } from "../shared";
import { mean, pieAngles } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type ChartMorphProps = {
  /** Category names. */
  labels?: string[];
  /** Starting values (non-negative). */
  values?: number[];
  /** Starting chart. */
  mode?: "bar" | "pie" | "line";
  /** Unit shown after values, e.g. "votes". */
  unit?: string;
  title?: string;
  /** on "total"; "share" (percent of category `index`); "value" (value of category `index`). */
  task?: TaskSpec & { on: "total" | "share" | "value"; index?: number };
};

const BASE = 300;
const TOP = 50;
const CX = 320;
const CY = 175;
const R = 125;

function barPath(i: number, k: number, v: number, vmax: number) {
  const slot = 540 / k;
  const w = slot * 0.62;
  const x = 60 + i * slot + (slot - w) / 2;
  const h = vmax ? (v / vmax) * (BASE - TOP) : 0;
  const hh = Math.max(h, 0.5);
  return `M${x},${BASE} L${x + w},${BASE} L${x + w},${BASE - hh} L${x},${BASE - hh} Z`;
}
function slicePath(a0: number, a1: number) {
  const p = (a: number) => `${(CX + R * Math.sin(a)).toFixed(2)},${(CY - R * Math.cos(a)).toFixed(2)}`;
  if (a1 - a0 >= 2 * Math.PI - 1e-6) return `M${CX},${CY - R} A${R},${R} 0 1 1 ${CX - 0.01},${CY - R} Z`;
  if (a1 - a0 < 1e-4) return `M${CX},${CY} L${p(a0)} L${CX},${CY} Z`;
  return `M${CX},${CY} L${p(a0)} A${R},${R} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${p(a1)} Z`;
}

/**
 * One data set, three charts. Bars morph into pie slices (each bar's area becomes a share of the
 * circle) and into a line through the bar tops. Drag a bar top (or focus it and press ↑/↓), or use
 * the − / + buttons, and every chart updates. Bar = compare sizes, pie = parts of a whole,
 * line = change across an ordered axis.
 * Links: "total" (5, accent — sum of all values), "part" (1, blue — first category), "share" (2, green — part ÷ total).
 */
export function ChartMorph({
  labels = ["Mon", "Tue", "Wed", "Thu", "Fri"],
  values: v0 = [4, 7, 5, 9, 5],
  mode: m0 = "bar",
  unit = "",
  title = "Bar, pie or line?",
  task,
}: ChartMorphProps) {
  const [values, setValues] = useState(v0);
  const [mode, setMode] = useState(m0);
  const [t, setT] = useState(m0 === "pie" ? 1 : 0); // 0 bar, 1 pie
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const total = values.reduce((a, b) => a + b, 0);
  const idx = task?.index ?? 0;
  const done = useTask(task, task?.on === "total" ? total : task?.on === "share" ? (total ? (100 * values[idx]) / total : NaN) : values[idx]);
  const lt = useLink("total");
  const lp = useLink("part");
  const ls = useLink("share");
  const k = values.length;
  const vmax = Math.max(1, ...values, ...v0) * 1.1;
  const angles = pieAngles(values);
  const interps = useMemo(() => {
    const ang = pieAngles(values);
    return values.map((v, i) => interpolate(barPath(i, values.length, v, vmax), slicePath(ang[i].start, ang[i].end), { maxSegmentLength: 8 }));
  }, [values, vmax]);
  const slot = 540 / k;
  // whole-number gridlines, at most 5 of them
  const tickStep = Math.max(1, Math.ceil(vmax / 5));
  const topOf = (i: number) => [60 + i * slot + slot / 2, BASE - (values[i] / vmax) * (BASE - TOP)] as const;

  const go = (to: "bar" | "pie" | "line") => {
    setMode(to);
    const target = to === "pie" ? 1 : 0;
    announce(to === "pie" ? "Pie chart: each slice is a share of the total." : to === "bar" ? "Bar chart: heights compare amounts." : "Line chart: the line connects the values in order.");
    if (reduced) return setT(target);
    animate(t, target, { duration: 0.9, ease: "easeInOut", onUpdate: setT });
  };
  const setV = (i: number, v: number) => {
    const nv = Math.max(0, Math.min(20, Math.round(v)));
    if (nv === values[i]) return;
    const next = values.map((x, j) => (j === i ? nv : x));
    setValues(next);
    const tot = next.reduce((a, b) => a + b, 0);
    announce(`${labels[i]}: ${nv}${unit ? " " + unit : ""}, ${tot ? Math.round((100 * nv) / tot) : 0} percent of ${tot}.`);
  };

  return (
    <Frame
      title={title}
      desc={`${mode} chart. ${labels.map((l, i) => `${l} ${values[i]}`).join(", ")}. Total ${total}.`}
      controls={
        <>
          {(["bar", "pie", "line"] as const).map((m) => (
            <Button key={m} pressed={mode === m} onClick={() => go(m)}>
              {m === "bar" ? "▮ bar" : m === "pie" ? "◔ pie" : "⟋ line"}
            </Button>
          ))}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-sm sm:text-base">
        <span style={{ color: "var(--accent)" }} {...lt.props} className={lt.on ? "underline" : ""}>
          total {total}
        </span>
        <span className="mx-3 text-muted">·</span>
        <span className="text-muted">mean {fmt(mean(values))}</span>
        <span className="mx-3 text-muted">·</span>
        <span className="whitespace-nowrap">
          <span style={{ color: "var(--link-1)" }} {...lp.props} className={lp.on ? "underline" : ""}>
            {labels[0]} {values[0]}
          </span>{" "}
          ÷ {total} ={" "}
          <span style={{ color: "var(--link-2)" }} {...ls.props} className={ls.on ? "underline" : ""}>
            {total ? fmt((100 * values[0]) / total, 1) : 0}%
          </span>
        </span>
      </p>
      <svg viewBox="0 0 640 345" className="w-full touch-none select-none" role="group" aria-label={`${mode} chart`}>
        {/* axis (fades out for the pie) */}
        <g opacity={1 - t}>
          <line x1={50} x2={610} y1={BASE} y2={BASE} stroke="var(--muted)" />
          <line x1={56} x2={56} y1={TOP - 10} y2={BASE} stroke="var(--muted)" />
          {Array.from({ length: Math.floor(vmax / tickStep) }, (_, j) => (j + 1) * tickStep).map((g) => (
            <g key={g}>
              <line x1={50} x2={610} y1={BASE - (g / vmax) * (BASE - TOP)} y2={BASE - (g / vmax) * (BASE - TOP)} stroke="var(--line)" strokeDasharray="2 4" />
              <text x={48} y={BASE - (g / vmax) * (BASE - TOP) + 4} textAnchor="end" fontSize={22} fill="var(--muted)" className="font-mono">
                {g}
              </text>
            </g>
          ))}
          {labels.map((l, i) => (
            <text key={l} x={topOf(i)[0]} y={BASE + 28} textAnchor="middle" fontSize={23} fill="var(--muted)">
              {l}
            </text>
          ))}
        </g>
        {values.map((v, i) => {
          const c = `var(--link-${(i % 5) + 1})`;
          const isPart = i === 0 && (lp.on || ls.on);
          return (
            <path
              key={i}
              d={interps[i](t)}
              fill={c}
              fillOpacity={mode === "line" ? 0.12 : isPart ? 0.95 : 0.7}
              stroke="var(--surface)"
              strokeWidth={t > 0.5 ? 2 : 1}
              {...(i === 0 ? lp.props : {})}
            />
          );
        })}
        {/* pie labels */}
        {t > 0.95 &&
          angles.map((a, i) => {
            const mid = (a.start + a.end) / 2;
            const big = a.share > 0.07;
            return big ? (
              <text key={i} x={CX + R * 0.68 * Math.sin(mid)} y={CY - R * 0.68 * Math.cos(mid) + 5} textAnchor="middle" fontSize={22} fill="var(--surface)" className="font-mono font-bold">
                {Math.round(a.share * 100)}%
              </text>
            ) : null;
          })}
        {t > 0.95 &&
          angles.map((a, i) => {
            const mid = (a.start + a.end) / 2;
            const x = CX + (R + 16) * Math.sin(mid);
            return (
              <text key={`l${i}`} x={x} y={CY - (R + 18) * Math.cos(mid) + 6} textAnchor={x > CX + 4 ? "start" : x < CX - 4 ? "end" : "middle"} fontSize={23} fill={`var(--link-${(i % 5) + 1})`}>
                {labels[i]}
              </text>
            );
          })}
        {/* line */}
        {mode === "line" && t < 0.05 && (
          <g>
            <polyline points={values.map((_, i) => topOf(i).join(",")).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={3} strokeLinejoin="round" />
            {values.map((_, i) => (
              <circle key={i} cx={topOf(i)[0]} cy={topOf(i)[1]} r={6} fill="var(--accent)" />
            ))}
          </g>
        )}
        {/* draggable tops (bar and line) */}
        {t < 0.05 &&
          values.map((v, i) => (
            <g
              key={`h${i}`}
              role="slider"
              tabIndex={0}
              aria-label={`${labels[i]} value`}
              aria-valuemin={0}
              aria-valuemax={20}
              aria-valuenow={v}
              className="cursor-ns-resize outline-none focus-visible:[&>rect]:stroke-[var(--ink)]"
              onPointerDown={(e) => (e.currentTarget as Element).setPointerCapture?.(e.pointerId)}
              onPointerMove={(e) => {
                if (!e.buttons) return;
                const svg = (e.currentTarget as SVGGElement).ownerSVGElement!;
                const r = svg.getBoundingClientRect();
                const y = ((e.clientY - r.top) / r.height) * 345;
                setV(i, ((BASE - y) / (BASE - TOP)) * vmax);
              }}
              onKeyDown={(e) => {
                if (e.key === "ArrowUp" || e.key === "ArrowRight") setV(i, v + 1);
                else if (e.key === "ArrowDown" || e.key === "ArrowLeft") setV(i, v - 1);
                else return;
                e.preventDefault();
              }}
            >
              <rect x={topOf(i)[0] - slot * 0.31} y={topOf(i)[1] - 9} width={slot * 0.62} height={18} fill="transparent" stroke="transparent" strokeWidth={2} rx={4} />
              <text x={topOf(i)[0]} y={topOf(i)[1] - 12} textAnchor="middle" fontSize={24} fill="var(--ink)" className="font-mono font-bold">
                {v}
              </text>
            </g>
          ))}
      </svg>
      <div className="mt-2 flex flex-wrap justify-center gap-2 text-sm">
        {labels.map((l, i) => (
          <span key={l} className="inline-flex items-center gap-1 rounded-lg border border-line px-1.5 py-0.5">
            <span className="inline-block h-3 w-3 rounded-sm" style={{ background: `var(--link-${(i % 5) + 1})` }} />
            {l}
            <button type="button" aria-label={`decrease ${l}`} className="min-h-8 min-w-8 rounded hover:text-accent" onClick={() => setV(i, values[i] - 1)}>
              −
            </button>
            <span className="w-5 text-center font-mono">{values[i]}</span>
            <button type="button" aria-label={`increase ${l}`} className="min-h-8 min-w-8 rounded hover:text-accent" onClick={() => setV(i, values[i] + 1)}>
              +
            </button>
          </span>
        ))}
      </div>
    </Frame>
  );
}

export const demo: ChartMorphProps = {};
