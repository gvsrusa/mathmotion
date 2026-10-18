"use client";
// @visual ssr
// @height 460
import { useRef, useState } from "react";
import { motion } from "motion/react";
import { Frame, fmt } from "../shared";
import { BigButton, Readout } from "./kit";
import { clockAngles, clockText, clockWords, fewestCoins, money } from "@/lib/math/foundations";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type MeasureToolsProps = {
  mode?: "ruler" | "clock" | "coins";
  /** Ruler: length of the ruler, and where the object starts / ends (cm). */
  max?: number;
  start?: number;
  end?: number;
  /** Ruler step (cm) or clock step (minutes). */
  step?: number;
  unit?: string;
  /** Clock: minutes after 12:00 (0–719). */
  time?: number;
  /** Coins: cents in the tray at the start, and an optional goal amount. */
  coins?: number[];
  goal?: number;
  title?: string;
  /**
   * on: ruler "length" (default) | "start" | "end"; clock "minutes" (since 12:00, default) | "minute" (0–59);
   * coins "total" (cents, default) | "count" | "goalCoins" (number of coins, only when the total equals `goal`).
   */
  task?: TaskSpec & { on?: "length" | "start" | "end" | "minutes" | "minute" | "total" | "count" | "goalCoins" };
};

const COIN_INFO: Record<number, { name: string; mm: number }> = {
  1: { name: "penny", mm: 19.05 },
  5: { name: "nickel", mm: 21.21 },
  10: { name: "dime", mm: 17.91 },
  25: { name: "quarter", mm: 24.26 },
};

/**
 * Three measuring tools.
 * Ruler: drag the two ends of the orange bar (or use arrow keys); length = end − start, even when it does not start at 0.
 * Clock: drag the long minute hand (or arrow keys ±step, PageUp/PageDown ±1 hour); the hour hand follows; the shaded
 * slice shows how much of the hour has passed. Coins: tap coins to add them to the tray, tap a tray coin to take it out.
 * Links: ruler "length" (slot 5), "start" (slot 1), "end" (slot 2); clock "hour" (slot 1), "minute" (slot 2), "slice" (slot 5);
 * coins "total" (slot 5).
 */
export function MeasureTools(props: MeasureToolsProps) {
  const mode = props.mode ?? "ruler";
  if (mode === "clock") return <Clock {...props} />;
  if (mode === "coins") return <Coins {...props} />;
  return <Ruler {...props} />;
}

function Ruler({ max = 12, start: s0 = 0, end: e0 = 7, step = 0.5, unit = "cm", title = "Measure with a ruler", task }: MeasureToolsProps) {
  const [ends, setEnds] = useState<[number, number]>([s0, e0]);
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<0 | 1>(1);
  const announce = useAnnounce();
  const L = { length: useLink("length"), start: useLink("start"), end: useLink("end") };
  const [a, b] = ends;
  const len = Math.abs(b - a);
  const on = task?.on ?? "length";
  const done = useTask(task, on === "start" ? a : on === "end" ? b : len);
  const X = (v: number) => 20 + (v / max) * 380;

  const set = (i: 0 | 1, v: number) => {
    const nv = Number((Math.round(Math.max(0, Math.min(max, v)) / step) * step).toFixed(4));
    if (nv === ends[i]) return;
    const next: [number, number] = i === 0 ? [nv, b] : [a, nv];
    setEnds(next);
    announce(`${i === 0 ? "Start" : "End"} at ${fmt(nv)}. Length ${fmt(Math.abs(next[1] - next[0]))} ${unit}.`);
  };
  const fromPointer = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    return (((e.clientX - r.left) / r.width) * 420 - 20) / 380 * max;
  };
  const ticks = [];
  for (let k = 0; k <= max * 10; k++) {
    const v = k / 10;
    const big = k % 10 === 0;
    const mid = k % 5 === 0;
    ticks.push(<line key={k} x1={X(v)} x2={X(v)} y1={96} y2={96 + (big ? 22 : mid ? 15 : 9)} stroke="var(--muted)" strokeWidth={big ? 1.6 : 0.7} />);
    if (big)
      ticks.push(
        <text key={`t${k}`} x={X(v)} y={136} textAnchor="middle" fontSize={max > 15 ? 12 : 15} fill="var(--ink)" className="font-mono">
          {v}
        </text>,
      );
  }
  const handle = (i: 0 | 1) => {
    const v = ends[i];
    const l = i === 0 ? L.start : L.end;
    return (
      <g
        role="slider"
        tabIndex={0}
        aria-label={i === 0 ? "Start of bar" : "End of bar"}
        aria-valuemin={0}
        aria-valuemax={max}
        aria-valuenow={v}
        onPointerDown={() => (drag.current = i)}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight" || e.key === "ArrowUp") set(i, v + step);
          else if (e.key === "ArrowLeft" || e.key === "ArrowDown") set(i, v - step);
          else return;
          e.preventDefault();
        }}
        className="cursor-ew-resize outline-none [&:focus-visible>circle]:stroke-[var(--ink)]"
        {...l.props}
      >
        <line x1={X(v)} x2={X(v)} y1={40} y2={118} stroke={`var(--link-${i + 1})`} strokeWidth={l.on ? 4 : 2} strokeDasharray="4 3" />
        <circle cx={X(v)} cy={26} r={l.on ? 19 : 17} fill={`var(--link-${i + 1})`} stroke="var(--surface)" strokeWidth={3} />
        <text x={X(v)} y={31} textAnchor="middle" fontSize={14} fill="var(--surface)" className="font-mono font-bold" pointerEvents="none">
          {fmt(v)}
        </text>
      </g>
    );
  };
  return (
    <Frame
      title={title}
      desc={`A ruler from 0 to ${max} ${unit}. The bar goes from ${fmt(a)} to ${fmt(b)}, so it is ${fmt(len)} ${unit} long.`}
      controls={
        <Readout>
          <span style={{ color: "var(--link-2)" }}>{fmt(Math.max(a, b))}</span> − <span style={{ color: "var(--link-1)" }}>{fmt(Math.min(a, b))}</span> ={" "}
          <span className="text-accent" {...L.length.props}>
            {fmt(len)} {unit}
          </span>
          {unit === "cm" && <span className="text-base text-muted"> = {fmt(len * 10)} mm</span>}
        </Readout>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox="0 0 420 145"
        className="w-full touch-none select-none"
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          const v = fromPointer(e);
          if (!(e.target as Element).closest("[role=slider]")) drag.current = Math.abs(v - a) < Math.abs(v - b) ? 0 : 1;
          set(drag.current, v);
        }}
        onPointerMove={(e) => e.buttons && set(drag.current, fromPointer(e))}
      >
        <rect x={8} y={92} width={404} height={50} rx={6} fill="var(--surface-2)" stroke="var(--line)" />
        {ticks}
        <rect
          x={X(Math.min(a, b))}
          y={60}
          width={Math.abs(X(b) - X(a))}
          height={26}
          rx={6}
          fill="var(--accent)"
          fillOpacity={L.length.on ? 0.95 : 0.75}
          {...L.length.props}
        />
        {handle(0)}
        {handle(1)}
      </svg>
    </Frame>
  );
}

function Clock({ time = 3 * 60, step = 5, title = "Set the clock", task }: MeasureToolsProps) {
  const [t, setT] = useState(((time % 720) + 720) % 720);
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const L = { hour: useLink("hour"), minute: useLink("minute"), slice: useLink("slice") };
  const on = task?.on ?? "minutes";
  const { hour, minute, min } = clockAngles(t);
  const done = useTask(task, on === "minute" ? min : t);

  const set = (nv: number) => {
    const v = ((Math.round(nv / step) * step) % 720 + 720) % 720;
    if (v === t) return;
    setT(v);
    announce(`${clockText(v)}, ${clockWords(v)}.`);
  };
  const fromPointer = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 300 - 150;
    const y = ((e.clientY - r.top) / r.height) * 300 - 150;
    const m = ((Math.atan2(x, -y) * 180) / Math.PI / 6 + 60) % 60;
    let base = t - min;
    // crossing 12 going forwards / backwards changes the hour
    if (min > 45 && m < 15) base += 60;
    else if (min < 15 && m > 45) base -= 60;
    set(base + m);
  };
  const hand = (deg: number, len: number) => ({ x2: 150 + len * Math.sin((deg * Math.PI) / 180), y2: 150 - len * Math.cos((deg * Math.PI) / 180) });
  const sliceEnd = hand(minute, 112);
  const slice =
    min === 0 ? "" : `M150,150 L150,38 A112,112 0 ${minute > 180 ? 1 : 0} 1 ${sliceEnd.x2.toFixed(2)},${sliceEnd.y2.toFixed(2)} Z`;
  const spring = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 300, damping: 30 };

  return (
    <Frame
      title={title}
      desc={`An analogue clock showing ${clockText(t)}, ${clockWords(t)}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <BigButton onClick={() => set(t - step)}>− {step} min</BigButton>
            <BigButton onClick={() => set(t + step)}>+ {step} min</BigButton>
            <BigButton onClick={() => set(t + 60)}>+ 1 hour</BigButton>
          </div>
          <Readout>
            <span style={{ color: "var(--link-1)" }}>{clockAngles(t).h}</span>:<span style={{ color: "var(--link-2)" }}>{String(min).padStart(2, "0")}</span>
            <span className="text-accent"> · {clockWords(t)}</span>
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox="0 0 300 300"
        className="mx-auto w-full max-w-xs touch-none select-none"
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          fromPointer(e);
        }}
        onPointerMove={(e) => e.buttons && fromPointer(e)}
      >
        <circle cx={150} cy={150} r={135} fill="var(--surface-2)" stroke="var(--ink)" strokeWidth={3} />
        {slice && <path d={slice} fill="var(--accent)" fillOpacity={L.slice.on ? 0.4 : 0.18} {...L.slice.props} />}
        {Array.from({ length: 60 }, (_, i) => {
          const big = i % 5 === 0;
          const p1 = hand(i * 6, 128);
          const p2 = hand(i * 6, big ? 116 : 123);
          return <line key={i} x1={p1.x2} y1={p1.y2} x2={p2.x2} y2={p2.y2} stroke="var(--muted)" strokeWidth={big ? 2.5 : 1} />;
        })}
        {Array.from({ length: 12 }, (_, i) => {
          const p = hand((i + 1) * 30, 98);
          return (
            <text key={i} x={p.x2} y={p.y2 + 7} textAnchor="middle" fontSize={20} fill="var(--ink)" className="font-mono">
              {i + 1}
            </text>
          );
        })}
        <motion.line x1={150} y1={150} initial={false} animate={hand(hour, 62)} transition={spring} stroke="var(--link-1)" strokeWidth={L.hour.on ? 11 : 8} strokeLinecap="round" {...L.hour.props} />
        <g
          role="slider"
          tabIndex={0}
          aria-label="Minute hand"
          aria-valuemin={0}
          aria-valuemax={719}
          aria-valuenow={t}
          aria-valuetext={`${clockText(t)}, ${clockWords(t)}`}
          onKeyDown={(e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowUp") set(t + step);
            else if (e.key === "ArrowLeft" || e.key === "ArrowDown") set(t - step);
            else if (e.key === "PageUp") set(t + 60);
            else if (e.key === "PageDown") set(t - 60);
            else return;
            e.preventDefault();
          }}
          className="cursor-grab outline-none [&:focus-visible>circle]:stroke-[var(--ink)]"
          {...L.minute.props}
        >
          <motion.line x1={150} y1={150} initial={false} animate={hand(minute, 120)} transition={spring} stroke="var(--link-2)" strokeWidth={L.minute.on ? 8 : 5} strokeLinecap="round" />
          <motion.circle initial={false} animate={{ cx: hand(minute, 120).x2, cy: hand(minute, 120).y2 }} transition={spring} r={11} fill="var(--link-2)" stroke="var(--surface)" strokeWidth={3} />
        </g>
        <circle cx={150} cy={150} r={7} fill="var(--ink)" />
      </svg>
    </Frame>
  );
}

function Coins({ coins: c0 = [], goal, title = "Count the coins", task }: MeasureToolsProps) {
  const [tray, setTray] = useState<number[]>(c0);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const total = tray.reduce((s, c) => s + c, 0);
  const totalL = useLink("total");
  const on = task?.on ?? "total";
  const done = useTask(task, on === "count" ? tray.length : on === "goalCoins" ? (total === goal ? tray.length : NaN) : total);
  const sorted = [...tray].map((c, i) => ({ c, i }));
  const R = (c: number) => COIN_INFO[c].mm * 1.3;
  const TH = 36 + Math.max(1, Math.ceil(tray.length / 6)) * 70;

  const add = (c: number) => {
    if (tray.length >= 18) return announce("The tray is full.");
    const next = [...tray, c];
    setTray(next);
    announce(`Added a ${COIN_INFO[c].name}. Total ${money(next.reduce((s, x) => s + x, 0))}.`);
  };
  const remove = (i: number) => {
    const next = tray.filter((_, j) => j !== i);
    setTray(next);
    announce(`Removed a ${COIN_INFO[tray[i]].name}. Total ${money(next.reduce((s, x) => s + x, 0))}.`);
  };

  return (
    <Frame
      title={title}
      desc={`${tray.length} coins in the tray, total ${total} cents.${goal !== undefined ? ` Goal ${goal} cents.` : ""}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Add a coin">
            {[1, 5, 10, 25].map((c) => (
              <BigButton key={c} onClick={() => add(c)} label={`Add a ${COIN_INFO[c].name}, ${c} cents`}>
                + {c}¢
              </BigButton>
            ))}
            <BigButton onClick={() => setTray([])}>Empty</BigButton>
            {goal !== undefined && (
              <BigButton
                onClick={() => {
                  setTray(fewestCoins(goal));
                  announce(`Fewest coins for ${goal} cents: ${fewestCoins(goal).length}.`);
                }}
              >
                Show fewest
              </BigButton>
            )}
          </div>
          <Readout>
            <span className="text-accent" {...totalL.props}>
              {total}¢ = {money(total)}
            </span>
            <span className="text-base text-muted">
              {" "}
              · {tray.length} coin{tray.length === 1 ? "" : "s"}
              {goal !== undefined && (total === goal ? " · goal reached!" : ` · goal ${goal}¢`)}
            </span>
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 400 ${TH}`} className="w-full select-none">
        <rect x={4} y={4} width={392} height={TH - 8} rx={14} fill="var(--surface-2)" stroke={totalL.on ? "var(--accent)" : "var(--line)"} strokeWidth={totalL.on ? 3 : 1.5} />
        {tray.length === 0 && (
          <text x={200} y={TH / 2 + 6} textAnchor="middle" fontSize={17} fill="var(--muted)">
            Tap a coin button to add money
          </text>
        )}
        {sorted.map(({ c, i }) => {
          const x = 42 + (i % 6) * 63;
          const y = 52 + Math.floor(i / 6) * 70;
          return (
            <motion.g
              key={`${i}-${c}`}
              initial={reduced ? false : { opacity: 0, y: y - 30, x }}
              animate={{ opacity: 1, x, y }}
              transition={reduced ? { duration: 0 } : { type: "spring", stiffness: 260, damping: 20 }}
              role="button"
              tabIndex={0}
              aria-label={`${COIN_INFO[c].name}, ${c} cents. Remove.`}
              onClick={() => remove(i)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  remove(i);
                }
              }}
              className="cursor-pointer outline-none [&:focus-visible>circle]:stroke-[var(--ink)]"
            >
              <circle r={R(c)} fill={c === 1 ? "var(--accent)" : "var(--muted)"} fillOpacity={c === 1 ? 0.55 : 0.35} stroke={c === 1 ? "var(--accent)" : "var(--ink)"} strokeWidth={2} />
              <text y={6} textAnchor="middle" fontSize={17} fill="var(--ink)" className="font-mono font-bold" pointerEvents="none">
                {c}¢
              </text>
            </motion.g>
          );
        })}
      </svg>
    </Frame>
  );
}

export const demo: MeasureToolsProps = { mode: "clock", time: 225 };
