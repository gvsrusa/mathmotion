"use client";
// @visual ssr
import { useEffect, useMemo, useState } from "react";
import { motion } from "motion/react";
import { Button, Frame, Slider } from "./shared";
import { useLesson } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type DotGroupsProps = {
  count?: number;
  max?: number;
  /** Subitizing game: dots flash briefly, learner says how many. */
  flash?: boolean;
  title?: string;
};

// Deterministic scatter so server and client render the same picture.
function scatter(n: number, seed: number) {
  let s = seed * 9301 + 49297;
  const rnd = () => ((s = (s * 9301 + 49297) % 233280) / 233280);
  const pts: [number, number][] = [];
  while (pts.length < n) {
    const p: [number, number] = [30 + rnd() * 340, 30 + rnd() * 140];
    if (pts.every((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) > 26)) pts.push(p);
  }
  return pts;
}

/** Dots that scatter, then snap into groups of five (ten-frame style) so the count pops out. */
export function DotGroups({ count: c0 = 7, max = 20, flash = false, title = "How many dots?" }: DotGroupsProps) {
  const [count, setCount] = useState(c0);
  const [grouped, setGrouped] = useState(false);
  const [round, setRound] = useState(1);
  const [hidden, setHidden] = useState(false);
  const [guess, setGuess] = useState<number | null>(null);
  const { solve, react } = useLesson();
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const loose = useMemo(() => scatter(count, round), [count, round]);

  const target = (i: number): [number, number] => {
    const group = Math.floor(i / 5);
    const k = i % 5;
    return [40 + (group % 4) * 92 + k * 16, 60 + Math.floor(group / 4) * 60 + (k % 2) * 0];
  };

  useEffect(() => {
    if (!flash || guess !== null) return;
    const t = setTimeout(() => setHidden(true), reduced ? 2500 : 1200);
    return () => clearTimeout(t);
  }, [flash, round, guess, reduced]);

  const newRound = () => {
    setCount(3 + Math.floor(Math.random() * 6));
    setRound((r) => r + 1);
    setHidden(false);
    setGuess(null);
    setGrouped(false);
  };

  return (
    <Frame
      title={title}
      desc={`${hidden ? "Hidden" : count} dots, ${grouped ? "grouped in fives" : "scattered"}.`}
      controls={
        flash ? (
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="How many did you see?">
            {Array.from({ length: Math.max(10, count) }, (_, i) => i + 1).map((k) => (
              <Button
                key={k}
                pressed={guess === k}
                onClick={() => {
                  setGuess(k);
                  setHidden(false);
                  if (k === count) solve(`flash-${round}`);
                  else react("think", `It was ${count}. Groups help!`);
                  announce(k === count ? "Correct!" : `Not quite, it was ${count}.`);
                }}
              >
                {k}
              </Button>
            ))}
            <Button onClick={newRound}>New flash</Button>
          </div>
        ) : (
          <>
            <Slider label="dots" value={count} min={1} max={max} onChange={(v) => setCount(v)} />
            <Button pressed={grouped} onClick={() => setGrouped((g) => !g)}>
              {grouped ? "Scatter" : "Group in fives"}
            </Button>
            <p className="font-mono text-lg text-accent" aria-live="polite">
              {grouped ? `${Math.floor(count / 5)} five${Math.floor(count / 5) === 1 ? "" : "s"} + ${count % 5} = ${count}` : "?"}
            </p>
          </>
        )
      }
    >
      <svg viewBox="0 0 400 200" className="w-full">
        {grouped &&
          Array.from({ length: Math.ceil(count / 5) }, (_, g) => (
            <rect key={g} x={30 + (g % 4) * 92} y={46 + Math.floor(g / 4) * 60} width={84} height={28} rx={14} fill="none" stroke="var(--line)" />
          ))}
        {loose.map((p, i) => {
          const [x, y] = grouped ? target(i) : p;
          return (
            <motion.circle
              key={`${round}-${i}`}
              r={9}
              fill="var(--accent)"
              initial={false}
              animate={{ cx: x, cy: y, opacity: hidden ? 0 : 1 }}
              transition={reduced ? { duration: 0 } : { type: "spring", stiffness: 200, damping: 20, delay: i * 0.02 }}
            />
          );
        })}
        {hidden && (
          <text x={200} y={105} textAnchor="middle" fill="var(--muted)" fontSize={18}>
            How many did you see?
          </text>
        )}
      </svg>
    </Frame>
  );
}

export const demo: DotGroupsProps = { count: 13 };
