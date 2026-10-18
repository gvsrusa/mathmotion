"use client";
// @visual ssr
// @height 400
import { useState } from "react";
import { motion } from "motion/react";
import { Frame, Slider } from "../shared";
import { BigButton, Readout } from "./kit";
import { pairUp } from "@/lib/math/foundations";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type PairDotsProps = {
  /** single = one number of dots; sum = two numbers a + b whose leftovers can meet. */
  mode?: "single" | "sum";
  n?: number;
  a?: number;
  b?: number;
  max?: number;
  /** Start already paired up. */
  paired?: boolean;
  title?: string;
  /**
   * on: "n" (dots, single; default), "sum" (a + b), "oddSum" (a + b, counted only when a and b are both odd and
   * "Put together" is pressed), "pairs", "leftover" (0 or 1, counted only once paired).
   */
  task?: TaskSpec & { on?: "n" | "sum" | "oddSum" | "pairs" | "leftover" };
};

type D = { g: "a" | "b"; x: number; y: number; lone: boolean };

/**
 * Even and odd as pairing: dots line up two by two like partners in a dance. Even = everyone has a partner;
 * odd = one dot is left alone. Sum mode pairs a and b separately, then "Put together" lets the two lonely dots
 * meet: odd + odd = even.
 * Links: "pairs" (slot 1, the partner lines), "leftover" (slot 5, the lonely dot), "a" (slot 1), "b" (slot 2).
 */
export function PairDots({ mode = "single", n: n0 = 7, a: a0 = 3, b: b0 = 5, max = 20, paired: p0 = false, title, task }: PairDotsProps) {
  const [n, setN] = useState(n0);
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const [paired, setPaired] = useState(p0);
  const [joined, setJoined] = useState(false);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const L = { pairs: useLink("pairs"), leftover: useLink("leftover"), a: useLink("a"), b: useLink("b") };
  const total = mode === "sum" ? a + b : n;
  const { pairs, leftover } = pairUp(total);
  const on = task?.on ?? (mode === "sum" ? "sum" : "n");
  const val =
    on === "pairs" ? (paired ? pairs : NaN)
    : on === "leftover" ? (paired ? leftover : NaN)
    : on === "sum" ? a + b
    : on === "oddSum" ? (a % 2 === 1 && b % 2 === 1 && joined ? a + b : NaN)
    : n;
  const done = useTask(task, val);
  const spring = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 220, damping: 20 };

  // ---------- layout ----------
  const dots: D[] = [];
  const links: [number, number][] = [];
  const Y1 = 75;
  const Y2 = 135;
  if (mode === "single") {
    if (!paired) {
      const sp = Math.min(34, 370 / Math.max(1, n));
      for (let i = 0; i < n; i++) dots.push({ g: "a", x: 200 - ((n - 1) * sp) / 2 + i * sp, y: 105 + (i % 2 ? 14 : -14), lone: false });
    } else {
      const cols = Math.ceil(n / 2);
      const sp = Math.min(40, 360 / Math.max(1, cols));
      const x0 = 200 - ((cols - 1) * sp) / 2;
      for (let i = 0; i < n; i++) {
        const lone = i === n - 1 && n % 2 === 1;
        dots.push({ g: "a", x: x0 + Math.floor(i / 2) * sp, y: lone ? 105 : i % 2 ? Y2 : Y1, lone });
        if (i % 2 === 1) links.push([i - 1, i]);
      }
    }
  } else {
    // sum: a then b, each paired; leftovers can meet when joined
    const colsA = Math.ceil(a / 2);
    const colsB = Math.ceil(b / 2);
    const nCols = colsA + colsB + 1;
    const sp = Math.min(38, 360 / nCols);
    const gap = joined ? 0 : sp;
    let x = 200 - ((colsA + colsB - 1) * sp + gap) / 2;
    const place = (cnt: number, g: "a" | "b") => {
      const start = dots.length;
      for (let i = 0; i < Math.floor(cnt / 2) * 2; i++) {
        dots.push({ g, x: x + Math.floor(i / 2) * sp, y: i % 2 ? Y2 : Y1, lone: false });
        if (i % 2 === 1) links.push([dots.length - 2, dots.length - 1]);
      }
      x += Math.floor(cnt / 2) * sp;
      return start;
    };
    place(a, "a");
    const loneA = a % 2 ? dots.push({ g: "a", x, y: 105, lone: true }) - 1 : -1;
    if (a % 2 && !joined) x += sp;
    if (!joined) x += gap;
    place(b, "b");
    if (b % 2) {
      if (joined && loneA >= 0) {
        // the two lonely dots become partners at the end
        const xe = x;
        dots[loneA] = { ...dots[loneA], x: xe, y: Y1, lone: false };
        dots.push({ g: "b", x: xe, y: Y2, lone: false });
        links.push([loneA, dots.length - 1]);
      } else dots.push({ g: "b", x, y: 105, lone: true });
    } else if (joined && loneA >= 0) dots[loneA] = { ...dots[loneA], x, y: 105 };
  }

  const showPairs = mode === "sum" || paired;
  const isEven = total % 2 === 0;
  const word = (k: number) => (k % 2 === 0 ? "even" : "odd");

  return (
    <Frame
      title={title ?? (mode === "sum" ? "Add two numbers: who gets a partner?" : "Can every dot find a partner?")}
      desc={`${total} dots${showPairs ? `: ${pairs} pairs and ${leftover} left over, so ${word(total)}` : ""}.`}
      controls={
        <>
          {mode === "single" ? (
            <Slider label="dots" value={n} min={1} max={max} onChange={(v) => {
                setN(v);
                announce(`${v} dots`);
              }} />
          ) : (
            <>
              <Slider label="first" value={a} min={1} max={Math.floor(max / 2)} onChange={(v) => {
                  setA(v);
                  setJoined(false);
                }} color="var(--link-1)" />
              <Slider label="second" value={b} min={1} max={Math.floor(max / 2)} onChange={(v) => {
                  setB(v);
                  setJoined(false);
                }} color="var(--link-2)" />
            </>
          )}
          {mode === "single" ? (
            <BigButton
              tone="accent"
              pressed={paired}
              onClick={() => {
                setPaired((p) => !p);
                if (!paired) announce(`${pairs} pairs${leftover ? " and one dot left alone: odd" : ", nobody left out: even"}.`);
              }}
            >
              {paired ? "Mix up" : "Pair up!"}
            </BigButton>
          ) : (
            <BigButton
              tone="accent"
              pressed={joined}
              onClick={() => {
                setJoined((j) => !j);
                if (!joined) announce(`${a} plus ${b} is ${a + b}: ${word(a + b)}.`);
              }}
            >
              {joined ? "Pull apart" : "Put together"}
            </BigButton>
          )}
          <Readout>
            {mode === "sum" ? (
              <>
                <span style={{ color: "var(--link-1)" }}>{a}</span> + <span style={{ color: "var(--link-2)" }}>{b}</span> = {a + b}
                <span className="text-base text-muted">
                  {" "}
                  ({word(a)} + {word(b)} = <span className="text-accent">{word(a + b)}</span>)
                </span>
              </>
            ) : paired ? (
              <>
                {n} = 2 × <span style={{ color: "var(--link-1)" }}>{pairs}</span>
                {leftover ? (
                  <>
                    {" "}
                    + <span className="text-accent">1</span>
                  </>
                ) : null}
                <span className="text-base text-muted"> → {isEven ? "even" : "odd"}</span>
              </>
            ) : (
              <span className="text-muted">{n} dots: even or odd? Pair them up!</span>
            )}
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 45 400 145" className="w-full select-none">
        {links.map(([i, j]) => (
          <motion.line
            key={`l${i}-${j}`}
            initial={false}
            animate={{ x1: dots[i].x, y1: dots[i].y, x2: dots[j].x, y2: dots[j].y, opacity: 1 }}
            transition={spring}
            stroke="var(--link-1)"
            strokeWidth={L.pairs.on ? 6 : 3}
            strokeLinecap="round"
            {...L.pairs.props}
          />
        ))}
        {dots.map((d, i) => {
          const link = d.lone ? L.leftover : mode === "sum" ? L[d.g] : L.pairs;
          const fill = d.lone ? "var(--accent)" : mode === "sum" ? (d.g === "a" ? "var(--link-1)" : "var(--link-2)") : "var(--ink)";
          return (
            <motion.circle
              key={`${d.g}${i}`}
              initial={false}
              animate={{ cx: d.x, cy: d.y, r: d.lone ? (link.on ? 15 : 12) : link.on ? 12 : 10 }}
              transition={{ ...spring, delay: reduced ? 0 : i * 0.02 }}
              fill={fill}
              stroke={d.lone ? "var(--accent)" : "none"}
              strokeWidth={d.lone ? 0 : 0}
              {...link.props}
            />
          );
        })}
        {dots
          .filter((d) => d.lone)
          .map((d, i) => (
            <text key={i} x={d.x} y={178} textAnchor="middle" fontSize={16} fill="var(--accent)">
              alone!
            </text>
          ))}
      </svg>
    </Frame>
  );
}

export const demo: PairDotsProps = { n: 7, paired: true };
