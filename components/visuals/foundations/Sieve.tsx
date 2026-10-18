"use client";
// @visual ssr
// @height 520
import { useMemo, useState } from "react";
import { motion } from "motion/react";
import { Frame, PlayButton, Slider, useRaf } from "../shared";
import { BigButton, Readout } from "./kit";
import { divisors, factorPairs, primeFactors, sieve } from "@/lib/math/foundations";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type SieveProps = {
  /** sieve = cross out multiples to find primes; rainbow = factor pairs of one number as nested arcs. */
  mode?: "sieve" | "rainbow";
  /** Sieve: numbers 1..n (10 per row, 20–120). Rainbow: largest number on the slider. */
  n?: number;
  /** Rainbow: starting number. Sieve: starting selected number. */
  value?: number;
  title?: string;
  /** on: sieve "primes" (primes circled so far; default) | "stage"; rainbow "divisors" (how many factors; default) | "n". */
  task?: TaskSpec & { on?: "primes" | "stage" | "divisors" | "n" };
};

const CROSS = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--muted)"];

/**
 * Sieve of Eratosthenes: press "Next prime" to circle the next number that is not crossed out and cross out all
 * its multiples (each prime gets its own colour). After the primes up to √n, everything left is prime.
 * Tap any number to see its factors. Rainbow mode: the factors of a number in a row, with arcs joining each
 * factor pair (a × b = n); a prime has a single arc.
 * Links: "prime" (slot 5, circled primes / the lone arc), "multiple" (slot 1, crossed numbers), "pair" (slot 2, arcs).
 */
export function Sieve({ mode = "sieve", n: n0, value, title, task }: SieveProps) {
  if (mode === "rainbow") return <Rainbow max={n0 ?? 60} value={value ?? 12} title={title} task={task} />;
  return <Grid n={n0 ?? 100} value={value} title={title} task={task} />;
}

function Grid({ n: nRaw, value, title, task }: { n: number; value?: number; title?: string; task?: SieveProps["task"] }) {
  const n = Math.max(20, Math.min(120, Math.round(nRaw / 10) * 10));
  const { primes, by } = useMemo(() => sieve(n), [n]);
  const small = primes.filter((p) => p * p <= n);
  const K = small.length + 1; // last stage: circle the rest
  const [stage, setStage] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [sel, setSel] = useState<number | null>(value ?? null);
  const [acc, setAcc] = useState(0);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const Lp = useLink("prime");
  const Lm = useLink("multiple");
  const pMax = stage === 0 ? 1 : stage >= K ? Infinity : small[stage - 1];
  const circled = (k: number) => k >= 2 && by[k] === 0 && (k <= pMax || stage >= K);
  const crossed = (k: number) => k >= 2 && by[k] !== 0 && by[k] <= pMax;
  const nPrimes = primes.filter(circled).length;
  const done = useTask(task, task?.on === "stage" ? stage : nPrimes);

  const step = () => {
    if (stage >= K) return;
    const s = stage + 1;
    setStage(s);
    if (s >= K) {
      setPlaying(false);
      announce(`Every number left is prime. There are ${primes.length} primes up to ${n}.`);
    } else announce(`${small[s - 1]} is prime. Cross out its multiples.`);
  };
  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a > 1.4) {
      setAcc(0);
      step();
    } else setAcc(a);
  });

  const C = 40;
  const rows = n / 10;
  const info = sel
    ? sel === 1
      ? "1 has only one factor, so it is not prime."
      : `${sel} = ${primeFactors(sel).join(" × ")} · factors: ${divisors(sel).join(", ")}${divisors(sel).length === 2 ? " → prime!" : ""}`
    : null;

  return (
    <Frame
      title={title ?? "Sieve of Eratosthenes"}
      desc={`Numbers 1 to ${n}. ${nPrimes} primes circled so far.${sel ? ` Selected ${sel}.` : ""}`}
      controls={
        <>
          <BigButton tone="accent" onClick={step} disabled={stage >= K}>
            {stage + 1 >= K ? "Circle the rest" : "Next prime"}
          </BigButton>
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p && stage < K)} />
          <BigButton
            onClick={() => {
              setStage(0);
              setPlaying(false);
            }}
          >
            Reset
          </BigButton>
          <Readout>
            <span className="text-accent">{nPrimes} primes</span>
            {stage > 0 && stage < K && <span className="text-base text-muted"> · now crossing multiples of {small[stage - 1]}</span>}
            {info && <span className="block text-sm text-muted">{info}</span>}
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${10 * C} ${rows * C}`} className="mx-auto w-full max-w-lg select-none">
        {Array.from({ length: n }, (_, i) => {
          const k = i + 1;
          const x = (i % 10) * C;
          const y = Math.floor(i / 10) * C;
          const isC = circled(k);
          const isX = crossed(k);
          const col = isX ? CROSS[Math.min(4, small.indexOf(by[k]))] : "var(--ink)";
          return (
            <g
              key={k}
              role="button"
              tabIndex={-1}
              aria-label={`${k}${isC ? ", prime" : isX ? `, crossed out by ${by[k]}` : ""}`}
              onClick={() => {
                setSel(k);
                announce(k === 1 ? "1 is not prime." : `${k}: factors ${divisors(k).join(", ")}.`);
              }}
              className="cursor-pointer"
              {...(isC ? Lp.props : isX ? Lm.props : {})}
            >
              <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={6} fill={sel === k ? "var(--surface-2)" : "transparent"} stroke={sel === k ? "var(--ink)" : "var(--line)"} />
              {isC && <circle cx={x + C / 2} cy={y + C / 2} r={Lp.on ? 18 : 16} fill="var(--accent)" fillOpacity={0.2} stroke="var(--accent)" strokeWidth={2.5} />}
              <text
                x={x + C / 2}
                y={y + C / 2 + 5}
                textAnchor="middle"
                fontSize={15}
                fill={k === 1 ? "var(--muted)" : isX ? col : "var(--ink)"}
                fillOpacity={isX ? (Lm.on ? 1 : 0.55) : 1}
                className="font-mono"
              >
                {k}
              </text>
              {isX && (
                <motion.line
                  x1={x + 8}
                  y1={y + C - 8}
                  initial={reduced ? false : { x2: x + 8, y2: y + C - 8 }}
                  animate={{ x2: x + C - 8, y2: y + 8 }}
                  transition={reduced ? { duration: 0 } : { duration: 0.25, delay: (k / by[k]) * 0.015 }}
                  stroke={col}
                  strokeWidth={Lm.on ? 3.5 : 2.5}
                  strokeLinecap="round"
                />
              )}
            </g>
          );
        })}
      </svg>
    </Frame>
  );
}

function Rainbow({ max, value, title, task }: { max: number; value: number; title?: string; task?: SieveProps["task"] }) {
  const [n, setN] = useState(Math.min(max, Math.max(1, value)));
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const Lp = useLink("pair");
  const Lprime = useLink("prime");
  const ds = divisors(n);
  const pairs = factorPairs(n);
  const done = useTask(task, task?.on === "n" ? n : ds.length);
  const X = (i: number) => (ds.length === 1 ? 200 : 26 + (i * 348) / (ds.length - 1));
  const isP = ds.length === 2;
  return (
    <Frame
      title={title ?? "Factor rainbow"}
      desc={`${n} has ${ds.length} factors: ${ds.join(", ")}.${isP ? " It is prime." : ""}`}
      controls={
        <>
          <Slider
            label="number"
            value={n}
            min={1}
            max={max}
            onChange={(v) => {
              setN(v);
              announce(`${v}: ${divisors(v).length} factors${divisors(v).length === 2 ? ", prime" : ""}.`);
            }}
          />
          <Readout>
            {n} has <span className="text-accent">{ds.length}</span> factor{ds.length === 1 ? "" : "s"}
            {isP && <span className="text-accent"> → prime!</span>}
            <span className="block text-sm text-muted">{pairs.map(([a, b]) => `${a} × ${b}`).join(" · ")}</span>
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 400 220" className="w-full select-none">
        {pairs.map(([a, b], k) => {
          const i = ds.indexOf(a);
          const j = ds.indexOf(b);
          const color = isP ? "var(--accent)" : `var(--link-${(k % 4) + 1})`;
          const link = isP ? Lprime : Lp;
          if (i === j)
            return (
              <motion.circle key={`${n}-${k}`} cx={X(i)} cy={160} r={22} fill="none" stroke={color} strokeWidth={link.on ? 6 : 4} initial={reduced ? false : { opacity: 0 }} animate={{ opacity: 1 }} {...link.props} />
            );
          const r = (X(j) - X(i)) / 2;
          return (
            <motion.path
              key={`${n}-${k}`}
              d={`M${X(i)},180 A${r},${Math.min(r, 160)} 0 0 1 ${X(j)},180`}
              fill="none"
              stroke={color}
              strokeWidth={link.on ? 7 : 5}
              strokeLinecap="round"
              initial={reduced ? false : { pathLength: 0 }}
              animate={{ pathLength: 1 }}
              transition={{ duration: 0.6, delay: k * 0.12 }}
              {...link.props}
            />
          );
        })}
        {ds.map((d, i) => (
          <g key={d}>
            <circle cx={X(i)} cy={196} r={14} fill="var(--surface-2)" stroke="var(--line)" />
            <text x={X(i)} y={201} textAnchor="middle" fontSize={ds.length > 10 ? 11 : 14} fill="var(--ink)" className="font-mono">
              {d}
            </text>
          </g>
        ))}
      </svg>
    </Frame>
  );
}

export const demo: SieveProps = { n: 100 };
