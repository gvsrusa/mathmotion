"use client";
// @visual ssr
// @height 520
import { useRef, useState } from "react";
import { Button, Frame, fmt } from "../shared";
import { SimButtons, pct } from "./parts";
import { useSim } from "./useSim";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { gcd } from "@/lib/math/numbers";

export type DiceEventId = "none" | "sum7" | "sum8" | "doubles" | "sum10" | "first6" | "second6" | "any6" | "sumEven" | "firstEven";
const EVENTS: Record<DiceEventId, { label: string; f: (a: number, b: number) => boolean }> = {
  none: { label: "none", f: () => false },
  sum7: { label: "sum = 7", f: (a, b) => a + b === 7 },
  sum8: { label: "sum = 8", f: (a, b) => a + b === 8 },
  doubles: { label: "doubles", f: (a, b) => a === b },
  sum10: { label: "sum ≥ 10", f: (a, b) => a + b >= 10 },
  first6: { label: "first = 6", f: (a) => a === 6 },
  second6: { label: "second = 6", f: (_, b) => b === 6 },
  any6: { label: "a 6 shows", f: (a, b) => a === 6 || b === 6 },
  sumEven: { label: "sum even", f: (a, b) => (a + b) % 2 === 0 },
  firstEven: { label: "first even", f: (a) => a % 2 === 0 },
};
const A_PRESETS: DiceEventId[] = ["sum7", "doubles", "sum10", "any6", "none"];
const B_PRESETS: DiceEventId[] = ["none", "first6", "any6", "sum10", "firstEven"];

const fill = (id: DiceEventId) => Array.from({ length: 36 }, (_, i) => EVENTS[id].f(Math.floor(i / 6) + 1, (i % 6) + 1));
const frac = (k: number, n: number) => {
  if (n === 0) return "—";
  const g = gcd(k, n) || 1;
  return `${k}/${n}${g > 1 && k ? ` = ${k / g}/${n / g}` : ""}`;
};

export type DiceGridProps = {
  /** event A to shade at start (cells can then be toggled by clicking) */
  event?: DiceEventId;
  /** show the "given B" row for conditional probability; `given` = starting B */
  conditional?: boolean;
  given?: DiceEventId;
  seed?: number;
  title?: string;
  /** show the A preset buttons (default true; hide them when the task is to find the outcomes yourself) */
  presets?: boolean;
  /** with task on "match": the event the shaded cells must equal exactly */
  match?: DiceEventId;
  /** on: "p" = P(A) (or P(A | B) when a B is chosen), "cells" = number of shaded outcomes, "rolls" = dice rolled,
   *  "match" = 1 when the shaded cells are exactly the event `match` */
  task?: TaskSpec & { on?: "p" | "cells" | "rolls" | "match" };
};

const GX = 46;
const GY = 44;
const C = 42;

/** Two-dice sample space as a 6×6 grid (first die → columns, second die → rows). Click cells or pick a preset to
 *  shade an event A; its probability is its share of the area. Roll the dice (seeded) to watch the frequency
 *  approach the area. With `conditional`, choose a B: everything outside B dims and P(A | B) = |A∩B| / |B|.
 *  Links: "A" (5, shaded event), "omega" (1, the whole grid), "B" (2, the given event). */
export function DiceGrid({ event = "sum7", conditional = false, given = "none", seed = 7, title = "Two dice: 36 equally likely outcomes", presets = true, match, task }: DiceGridProps) {
  const [A, setA] = useState<boolean[]>(() => fill(event));
  const [bId, setBId] = useState<DiceEventId>(conditional ? given : "none");
  const [focus, setFocus] = useState(0);
  const cellRefs = useRef<(SVGGElement | null)[]>([]);
  const announce = useAnnounce();
  const lA = useLink("A");
  const lO = useLink("omega");
  const lB = useLink("B");
  const sim = useSim({
    seed,
    init: () => ({ counts: new Array(36).fill(0) as number[], last: -1 }),
    step: (s, rng) => {
      const i = rng.int(6) * 6 + rng.int(6);
      s.counts[i]++;
      s.last = i;
    },
  });
  const B = fill(bId);
  const hasB = bId !== "none";
  const inB = (i: number) => !hasB || B[i];
  const nA = A.filter(Boolean).length;
  const nB = hasB ? B.filter(Boolean).length : 36;
  const nAB = A.filter((v, i) => v && inB(i)).length;
  const p = nB ? nAB / nB : NaN;
  const rolls = sim.count;
  const hitsB = sim.state.counts.reduce((s, c, i) => s + (inB(i) ? c : 0), 0);
  const hitsAB = sim.state.counts.reduce((s, c, i) => s + (inB(i) && A[i] ? c : 0), 0);
  const freq = hitsB ? hitsAB / hitsB : NaN;
  const matchCells = match ? fill(match) : null;
  const value = task?.on === "cells" ? nA : task?.on === "rolls" ? rolls : task?.on === "match" ? (matchCells && A.every((v, i) => v === matchCells[i]) ? 1 : 0) : p;
  const done = useTask(task, value);

  const say = (next: boolean[], b = bId) => {
    const BB = fill(b);
    const hb = b !== "none";
    const k = next.filter((v, i) => v && (!hb || BB[i])).length;
    const n = hb ? BB.filter(Boolean).length : 36;
    announce(hb ? `${k} of the ${n} outcomes in B are in A: P(A given B) = ${k} over ${n}.` : `${k} of 36 outcomes shaded: probability ${k} over 36.`);
  };
  const toggle = (i: number) => {
    const next = A.map((v, j) => (j === i ? !v : v));
    setA(next);
    say(next);
  };
  const preset = (id: DiceEventId) => {
    const next = fill(id);
    setA(next);
    say(next);
  };
  const moveFocus = (i: number) => {
    setFocus(i);
    cellRefs.current[i]?.focus();
  };
  const last = sim.state.last;
  const lastPair = last >= 0 ? [Math.floor(last / 6) + 1, (last % 6) + 1] : null;

  return (
    <Frame
      title={title}
      desc={`${nA} of 36 outcomes shaded as event A.${hasB ? ` Given ${EVENTS[bId].label}: ${nAB} of ${nB}.` : ""} Probability ${fmt(p, 3)}. ${rolls} rolls so far, relative frequency ${fmt(freq, 3)}.`}
      controls={
        <>
          {presets ? (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm" style={{ color: "var(--link-5)" }}>A:</span>
              {A_PRESETS.map((id) => (
                <Button key={id} onClick={() => preset(id)}>{EVENTS[id].label}</Button>
              ))}
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm text-muted">Tap squares to shade event <span style={{ color: "var(--link-5)" }}>A</span>.</span>
              <Button onClick={() => preset("none")}>clear</Button>
            </div>
          )}
          {conditional && (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm" style={{ color: "var(--link-2)" }}>given B:</span>
              {B_PRESETS.map((id) => (
                <Button key={id} pressed={bId === id} onClick={() => { setBId(id); say(A, id); }}>{EVENTS[id].label}</Button>
              ))}
            </div>
          )}
          <SimButtons count={rolls} running={sim.running} onRun={sim.run} onReset={() => sim.reset()} onStop={sim.stop} noun="rolls" slow={20} />
          <p className="w-full font-mono text-sm tabular-nums">
            {hasB ? (
              <>
                P(<span style={{ color: "var(--link-5)" }}>A</span> | <span style={{ color: "var(--link-2)" }}>B</span>) = {frac(nAB, nB)} ≈{" "}
                <b>{fmt(p, 3)}</b>
              </>
            ) : (
              <>
                P(<span style={{ color: "var(--link-5)" }}>A</span>) = {frac(nA, 36)} ≈ <b>{fmt(p, 3)}</b>
              </>
            )}
            <span className="text-muted">
              {"  "}· rolled: {hitsAB.toLocaleString("en-US")}/{hitsB.toLocaleString("en-US")} = {pct(freq)}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 420 330" className="w-full max-w-xl" role="group" aria-label="Sample space grid">
        <text x={GX + 3 * C} y={14} textAnchor="middle" fontSize={14} fill="var(--muted)">first die →</text>
        <text x={13} y={GY + 3 * C} textAnchor="middle" fontSize={14} fill="var(--muted)" transform={`rotate(-90 12 ${GY + 3 * C})`}>second die →</text>
        {[1, 2, 3, 4, 5, 6].map((d) => (
          <g key={d} fontSize={15} fill="var(--ink)" className="font-mono" textAnchor="middle">
            <text x={GX + (d - 0.5) * C} y={GY - 8}>{d}</text>
            <text x={GX - 12} y={GY + (d - 0.5) * C + 5}>{d}</text>
          </g>
        ))}
        {A.map((on, i) => {
          const a = Math.floor(i / 6) + 1;
          const b = (i % 6) + 1;
          const x = GX + (a - 1) * C;
          const y = GY + (b - 1) * C;
          const dim = !inB(i);
          return (
            <g
              key={i}
              ref={(el) => { cellRefs.current[i] = el; }}
              role="checkbox"
              aria-checked={on}
              aria-label={`First ${a}, second ${b}, sum ${a + b}`}
              tabIndex={i === focus ? 0 : -1}
              onClick={() => { setFocus(i); toggle(i); }}
              onKeyDown={(e) => {
                const k = e.key;
                if (k === " " || k === "Enter") toggle(i);
                else if (k === "ArrowRight") moveFocus(Math.min(35, i + 6));
                else if (k === "ArrowLeft") moveFocus(Math.max(0, i - 6));
                else if (k === "ArrowDown") moveFocus(b < 6 ? i + 1 : i);
                else if (k === "ArrowUp") moveFocus(b > 1 ? i - 1 : i);
                else return;
                e.preventDefault();
              }}
              className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--ink)] [&:focus-visible>rect]:[stroke-width:3]"
              opacity={dim ? 0.28 : 1}
              {...(on ? lA.props : {})}
            >
              <rect x={x + 1.5} y={y + 1.5} width={C - 3} height={C - 3} rx={5} fill={on ? "var(--link-5)" : "transparent"} fillOpacity={on ? (lA.on ? 0.9 : 0.6) : 1} stroke="var(--line)" strokeWidth={1} />
              <text x={x + C / 2} y={y + C / 2 + 5} textAnchor="middle" fontSize={14.5} fill={on ? "var(--ink)" : "var(--muted)"} className="pointer-events-none font-mono">
                {a + b}
              </text>
            </g>
          );
        })}
        {/* outline of the whole space and of B */}
        <rect x={GX} y={GY} width={6 * C} height={6 * C} fill="none" stroke="var(--link-1)" strokeWidth={lO.on ? 4 : 1.5} rx={6} {...lO.props} />
        {hasB && (
          <g {...lB.props}>
          {B.map((on, i) =>
            on ? (
              <rect key={i} x={GX + Math.floor(i / 6) * C + 0.5} y={GY + (i % 6) * C + 0.5} width={C - 1} height={C - 1} fill="none" stroke="var(--link-2)" strokeWidth={lB.on ? 3.5 : 2} className="pointer-events-none" />
            ) : null,
          )}
          </g>
        )}
        {lastPair && (
          <rect x={GX + (lastPair[0] - 1) * C - 1} y={GY + (lastPair[1] - 1) * C - 1} width={C + 2} height={C + 2} rx={6} fill="none" stroke="var(--ink)" strokeWidth={2.5} className="pointer-events-none" />
        )}
        {/* last roll panel */}
        <g transform="translate(312 44)">
          <text x={50} y={-8} textAnchor="middle" fontSize={14} fill="var(--muted)">last roll</text>
          <Die x={4} y={4} v={lastPair?.[0]} />
          <Die x={56} y={4} v={lastPair?.[1]} />
          <text x={50} y={78} textAnchor="middle" fontSize={14.5} fill="var(--ink)" className="font-mono">{lastPair ? `sum ${lastPair[0] + lastPair[1]}` : "—"}</text>
          {/* frequency vs probability gauge */}
          <text x={50} y={112} textAnchor="middle" fontSize={14} fill="var(--muted)">area vs rolls</text>
          <rect x={20} y={122} width={22} height={140} fill="none" stroke="var(--line)" />
          <rect x={20} y={122 + 140 * (1 - (Number.isFinite(p) ? p : 0))} width={22} height={140 * (Number.isFinite(p) ? p : 0)} fill="var(--link-5)" fillOpacity={0.6} />
          <rect x={58} y={122} width={22} height={140} fill="none" stroke="var(--line)" />
          <rect x={58} y={122 + 140 * (1 - (Number.isFinite(freq) ? freq : 0))} width={22} height={140 * (Number.isFinite(freq) ? freq : 0)} fill="var(--ink)" fillOpacity={0.55} />
          <text x={31} y={262} dy={17} textAnchor="middle" fontSize={14} fill="var(--muted)">P</text>
          <text x={69} y={262} dy={17} textAnchor="middle" fontSize={14} fill="var(--muted)">freq</text>
        </g>
      </svg>
    </Frame>
  );
}

const PIPS: Record<number, [number, number][]> = {
  1: [[1, 1]],
  2: [[0, 0], [2, 2]],
  3: [[0, 0], [1, 1], [2, 2]],
  4: [[0, 0], [2, 0], [0, 2], [2, 2]],
  5: [[0, 0], [2, 0], [1, 1], [0, 2], [2, 2]],
  6: [[0, 0], [2, 0], [0, 1], [2, 1], [0, 2], [2, 2]],
};
function Die({ x, y, v }: { x: number; y: number; v?: number }) {
  return (
    <g transform={`translate(${x} ${y})`}>
      <rect width={40} height={40} rx={7} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
      {v ? PIPS[v].map(([i, j], k) => <circle key={k} cx={9 + i * 11} cy={9 + j * 11} r={3.4} fill="var(--accent)" />) : null}
    </g>
  );
}

export const demo: DiceGridProps = { event: "sum7", conditional: true };
