"use client";
// @visual ssr
// @height 420
import { useState } from "react";
import { motion } from "motion/react";
import { Button, Frame, Slider } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type VariableBoxesProps = {
  /** Number of identical boxes (the coefficient, 1–5). */
  a?: number;
  /** Loose counters added (the constant, 0–9). */
  b?: number;
  /** Starting number inside each box. */
  x?: number;
  /** Name written on the boxes. */
  letter?: string;
  /** Mystery mode: the boxes really hold this many; only the total is shown. Find it. */
  mystery?: number;
  title?: string;
  /** on "x": the number in each box; "value": a·x + b. */
  task?: TaskSpec & { on: "x" | "value" };
};

/**
 * A variable is a box with a number inside. a identical boxes labelled x plus b loose counters
 * picture the expression a·x + b. Slide x to change what is inside every box at once (same
 * letter → same number) and open the lids to count. In mystery mode the total is known and the
 * learner guesses what each box holds; the scale of the guess vs. the real total is shown.
 * Links: "x" (1, blue — the box/variable), "a" (2, green — how many boxes), "b" (3, yellow — loose counters), "value" (5, accent — the total).
 */
export function VariableBoxes({ a = 3, b = 2, x: x0 = 4, letter = "x", mystery, title = "Boxes that hold numbers", task }: VariableBoxesProps) {
  const [x, setX] = useState(x0);
  const [open, setOpen] = useState(mystery === undefined);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const value = a * x + b;
  const done = useTask(task, task?.on === "value" ? value : x);
  const lx = useLink("x");
  const la = useLink("a");
  const lb = useLink("b");
  const lv = useLink("value");
  const goal = mystery !== undefined ? a * mystery + b : undefined;

  const BOX = 92;
  const GAP = 18;
  const loose = Math.ceil(b / 3);
  const W = Math.max(400, 20 + a * (BOX + GAP) + 40 + loose * 30 + 20);
  const dots = (n: number, cx: number, cy: number, r: number, color: string, key: string) =>
    Array.from({ length: n }, (_, i) => {
      const cols = n <= 4 ? 2 : 3;
      const row = Math.floor(i / cols);
      const col = i % cols;
      const rows = Math.ceil(n / cols);
      return (
        <motion.circle
          key={`${key}${i}`}
          initial={reduced ? false : { scale: 0 }}
          animate={{ scale: 1 }}
          cx={cx + (col - (cols - 1) / 2) * r * 2.6}
          cy={cy + (row - (rows - 1) / 2) * r * 2.6}
          r={r}
          fill={color}
        />
      );
    });
  const lidLift = open ? -14 : 0;

  const setVal = (v: number) => {
    setX(v);
    announce(
      mystery !== undefined
        ? `Guess ${v}: ${a} times ${v} plus ${b} is ${a * v + b}${a * v + b === goal ? " — matches the total!" : a * v + b < goal! ? ", too small" : ", too big"}.`
        : `Each box holds ${v}. ${a} boxes plus ${b} make ${a * v + b}.`,
    );
  };

  return (
    <Frame
      title={title}
      desc={`${a} boxes labelled ${letter}, each holding ${open ? x : "a hidden number"}, plus ${b} loose counters. Total ${a}·${letter} + ${b} = ${open ? value : "?"}.`}
      controls={
        <>
          <Slider label={mystery !== undefined ? `guess ${letter}` : `${letter} =`} value={x} min={0} max={9} onChange={setVal} color="var(--link-1)" />
          <Button pressed={open} onClick={() => { setOpen((o) => !o); announce(open ? "Lids closed." : `Lids open: ${x} in each box.`); }}>
            {open ? "Close lids" : mystery !== undefined ? "Put my guess inside" : "Open lids"}
          </Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-lg sm:text-2xl">
        <span style={{ color: "var(--link-2)" }} {...la.props} className={la.on ? "underline" : ""}>
          {a}
        </span>
        <span style={{ color: "var(--link-1)" }} {...lx.props} className={lx.on ? "underline" : ""}>
          {letter}
        </span>{" "}
        +{" "}
        <span style={{ color: "var(--link-3)" }} {...lb.props} className={lb.on ? "underline" : ""}>
          {b}
        </span>
        <span className="mx-2 text-muted">→</span>
        <span style={{ color: "var(--link-2)" }}>{a}</span> · <span style={{ color: "var(--link-1)" }}>{x}</span> + <span style={{ color: "var(--link-3)" }}>{b}</span> ={" "}
        <span style={{ color: "var(--accent)" }} {...lv.props} className={lv.on ? "underline" : ""}>
          {value}
        </span>
      </p>
      {goal !== undefined && (
        <p className={`mb-1 text-center text-sm ${value === goal ? "text-ok" : "text-muted"}`}>
          The real total is <b className="text-ink">{goal}</b>. {value === goal ? `Your guess fits: ${letter} = ${x}.` : `Your guess gives ${value} — ${value < goal ? "too small" : "too big"}.`}
        </p>
      )}
      <svg viewBox={`0 0 ${W} 206`} className="mx-auto w-full select-none" style={{ maxWidth: W * 1.1 }} role="img" aria-label={`${a} boxes and ${b} counters`}>
        {Array.from({ length: a }, (_, i) => {
          const bx = 20 + i * (BOX + GAP);
          return (
            <g key={i} {...lx.props}>
              <rect x={bx} y={70} width={BOX} height={BOX} rx={8} fill="var(--link-1)" fillOpacity={lx.on ? 0.25 : 0.1} stroke="var(--link-1)" strokeWidth={lx.on ? 4 : 2.5} />
              {open && dots(x, bx + BOX / 2, 70 + BOX / 2 + 4, 6.5, "var(--ink)", `b${i}-`)}
              {!open && (
                <text x={bx + BOX / 2} y={70 + BOX / 2 + 12} textAnchor="middle" fontSize={34} fill="var(--link-1)" className="font-mono font-bold">
                  {letter}
                </text>
              )}
              <g transform={`translate(0 ${lidLift}) rotate(${open ? -10 : 0} ${bx - 6} 72)`} style={{ transition: reduced ? "none" : "transform 0.4s ease" }}>
                <rect x={bx - 6} y={58} width={BOX + 12} height={14} rx={4} fill="var(--link-1)" fillOpacity={0.85} />
                {open && (
                  <text x={bx + BOX / 2} y={69} textAnchor="middle" fontSize={11} fill="var(--surface)" className="font-mono font-bold">
                    {letter}
                  </text>
                )}
              </g>
            </g>
          );
        })}
        <text x={20 + a * (BOX + GAP) + 4} y={126} fontSize={30} fill="var(--muted)">
          +
        </text>
        <g {...lb.props}>{dots(b, 20 + a * (BOX + GAP) + 50 + (loose - 1) * 13, 116, 8, "var(--link-3)", "loose")}</g>
        <text x={20} y={196} fontSize={17} fill="var(--muted)">
          {mystery !== undefined && open ? `Showing your guess: ${x} in every box.` : `Every box marked ${letter} holds the same number.`}
        </text>
      </svg>
    </Frame>
  );
}

export const demo: VariableBoxesProps = { a: 3, b: 2, x: 4 };
