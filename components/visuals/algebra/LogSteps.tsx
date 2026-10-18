"use client";
// @visual ssr
// @height 480
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { logBase } from "@/lib/math/algebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type LogStepsProps = {
  /** Base b (2–10) and starting number of multiplications s (n = bˢ). */
  base?: number;
  steps?: number;
  /** Length of the ruler in multiplications (default 5). */
  maxSteps?: number;
  /** Show a base slider. */
  editableBase?: boolean;
  /** Hide the ordinary (linear) ruler. */
  hideLinear?: boolean;
  title?: string;
  /** on: "steps" (= log_b n) | "n" (= bˢ) | "base". */
  task?: TaskSpec & { on: "steps" | "n" | "base" };
};

/** Ruler label for bᵏ: the plain number while it is short, else "bᵏ" so big powers don't collide. */
const tick = (b: number, k: number) =>
  b ** k < 10000 ? fmt(b ** k, 0) : (
    <>
      {b}
      <tspan dy="-0.45em" fontSize="0.7em">{k}</tspan>
    </>
  );
const nice = (v: number) => (v >= 1000 ? fmt(v, 0) : v >= 10 ? fmt(v, 1) : fmt(v, 3));

/**
 * "How many multiplications?" Starting at 1, each hop multiplies by the base b. On the bottom
 * (log) ruler every hop is the same length, so the distance to n IS log_b(n) — the number of
 * hops, fractional when n is between powers. The top ruler is an ordinary ruler: the same powers
 * crowd at the left and then race away. Controls: steps slider (fine), ×b / ÷b buttons, optional base slider.
 * Links: "b" (slot 5, the base / each hop), "n" (slot 2, the target number), "log" (slot 1, the hop count).
 */
export function LogSteps({ base = 2, steps: s0 = 3, maxSteps = 5, editableBase = false, hideLinear = false, title = "Logarithm = how many multiplications?", task }: LogStepsProps) {
  const [b, setB] = useState(base);
  const [s, setS] = useState(s0);
  const announce = useAnnounce();
  const n = b ** s;
  const done = useTask(task, task?.on === "n" ? n : task?.on === "base" ? b : s);
  const lb = useLink("b");
  const ln = useLink("n");
  const ll = useLink("log");

  const set = (ns: number) => {
    const c = Math.max(0, Math.min(maxSteps, Math.round(ns * 100) / 100));
    setS(c);
    announce(`${fmt(c)} multiplications by ${b} reach ${nice(b ** c)}. log base ${b} of ${nice(b ** c)} is ${fmt(c)}.`);
  };

  const W = 420;
  const L = 24;
  const R = W - 24;
  const lx = (k: number) => L + ((R - L) * k) / maxSteps; // log ruler
  const top = b ** maxSteps;
  const linx = (v: number) => L + ((R - L) * v) / top; // linear ruler
  const whole = Math.floor(s + 1e-9);
  const Y = hideLinear ? 70 : 182;
  const hop = (k0: number, k1: number, dashed: boolean, key: string) => {
    const x0 = lx(k0);
    const x1 = lx(k1);
    const hgt = Math.min(48, 14 + (x1 - x0) * 0.4);
    return (
      <path key={key} d={`M${x0},${Y} Q${(x0 + x1) / 2},${Y - hgt * 2} ${x1},${Y}`} fill="none" stroke="var(--link-5)" strokeWidth={lb.on ? 4 : 2.5} strokeDasharray={dashed ? "5 4" : undefined} />
    );
  };

  return (
    <Frame
      title={title}
      desc={`Base ${b}. ${fmt(s)} hops of times ${b} take 1 to ${nice(n)}, so log base ${b} of ${nice(n)} equals ${fmt(s)}.`}
      controls={
        <>
          <Button onClick={() => set(Math.max(0, Math.ceil(s - 1 - 1e-9)))}>÷ {b}</Button>
          <Button onClick={() => set(Math.min(maxSteps, Math.floor(s + 1 + 1e-9)))}>× {b}</Button>
          <Slider label="hops" value={s} min={0} max={maxSteps} step={0.05} onChange={set} format={(v) => fmt(v)} color="var(--link-1)" />
          {editableBase && <Slider label="base b" value={b} min={2} max={10} step={1} onChange={(v) => { setB(v); announce(`Base ${v}.`); }} color="var(--link-5)" />}
          <p className="w-full font-mono text-base tabular-nums">
            <span style={{ color: "var(--link-5)" }}>{b}</span>
            <sup style={{ color: "var(--link-1)" }}>{fmt(s)}</sup> = <span style={{ color: "var(--link-2)" }}>{nice(n)}</span>
            <span className="text-muted">  ⇔  </span>
            log<sub style={{ color: "var(--link-5)" }}>{b}</sub>(<span style={{ color: "var(--link-2)" }}>{nice(n)}</span>) ={" "}
            <span style={{ color: "var(--link-1)" }} className={ll.on ? "underline" : ""}>{fmt(logBase(b, n))}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${hideLinear ? 132 : 244}`} className="w-full" role="img" aria-label={`${fmt(s)} hops of times ${b}`}>
        {!hideLinear && (
          <g>
            <text x={L} y={24} fontSize={15} fill="var(--muted)">ordinary ruler (adding)</text>
            <line x1={L} x2={R} y1={60} y2={60} stroke="var(--line)" strokeWidth={2} />
            {Array.from({ length: maxSteps + 1 }, (_, k) => (
              <g key={k}>
                <line x1={linx(b ** k)} x2={linx(b ** k)} y1={52} y2={68} stroke="var(--link-5)" strokeWidth={1.5} />
                {(k === 0 || linx(b ** k) - linx(b ** (k - 1)) > 30) && (
                  <text x={linx(b ** k)} y={88} textAnchor="middle" fontSize={15} fill="var(--muted)" className="font-mono">{tick(b, k)}</text>
                )}
              </g>
            ))}
            <g {...ln.props}>
              <circle cx={linx(n)} cy={60} r={ln.on ? 8 : 6} fill="var(--link-2)" />
            </g>
            <text x={L} y={114} fontSize={15} fill="var(--muted)">log ruler (multiplying): every hop is × {b}</text>
          </g>
        )}
        <line x1={L} x2={R} y1={Y} y2={Y} stroke="var(--line)" strokeWidth={2} />
        <g {...lb.props}>
          {Array.from({ length: whole }, (_, k) => hop(k, k + 1, false, `h${k}`))}
          {s - whole > 0.01 && hop(whole, s, true, "part")}
          {Array.from({ length: Math.min(whole, maxSteps) }, (_, k) => (
            <text key={`t${k}`} x={(lx(k) + lx(k + 1)) / 2} y={Y - Math.min(48, 14 + (lx(k + 1) - lx(k)) * 0.4) - 6} textAnchor="middle" fontSize={15} fill="var(--link-5)" className="font-mono">×{b}</text>
          ))}
        </g>
        {Array.from({ length: maxSteps + 1 }, (_, k) => (
          <g key={k}>
            <line x1={lx(k)} x2={lx(k)} y1={Y - 8} y2={Y + 8} stroke="var(--ink)" strokeWidth={1.5} />
            <text x={lx(k)} y={Y + 28} textAnchor="middle" fontSize={17} fill="var(--ink)" className="font-mono">{tick(b, k)}</text>
            <text x={lx(k)} y={Y + 46} textAnchor="middle" fontSize={12} fill="var(--muted)" className="font-mono">{k}</text>
          </g>
        ))}
        <g {...ln.props}>
          <circle cx={lx(s)} cy={Y} r={ln.on ? 10 : 8} fill="var(--link-2)" stroke="var(--surface)" strokeWidth={2} />
        </g>
        <g {...ll.props}>
          <line x1={L} x2={lx(s)} y1={Y + 52} y2={Y + 52} stroke="var(--link-1)" strokeWidth={ll.on ? 5 : 3} />
        </g>
      </svg>
    </Frame>
  );
}

export const demo: LogStepsProps = { base: 2, steps: 3, editableBase: true };
