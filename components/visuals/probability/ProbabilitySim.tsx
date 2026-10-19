"use client";
// @visual ssr
// @height 560
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Bars, SimButtons } from "./parts";
import { useSim } from "./useSim";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { binomialPmf, type Rng } from "@/lib/math/probability";

export type Experiment = "coins" | "die" | "diceSum" | "walk";
export type ProbabilitySimProps = {
  /** coins = heads in k flips; die = one die; diceSum = sum of k dice; walk = position after k ±1 steps */
  experiment?: Experiment;
  /** flips / dice / steps */
  k?: number;
  /** chance of heads (coins) or of a +1 step (walk) */
  p?: number;
  /** show the experiment picker */
  picker?: boolean;
  seed?: number;
  title?: string;
  /** on: "trials" run, "mean" = average outcome so far */
  task?: TaskSpec & { on?: "trials" | "mean" };
};

type Model = { values: number[]; pmf: number[]; draw: (r: Rng) => number; label: string; kMax: number; noun: string };

function diceSumPmf(k: number) {
  let dist = [1];
  for (let d = 0; d < k; d++) {
    const next = new Array(dist.length + 6).fill(0);
    dist.forEach((q, i) => {
      for (let f = 1; f <= 6; f++) next[i + f] += q / 6;
    });
    dist = next;
  }
  return dist.slice(k); // values k … 6k
}

function model(e: Experiment, k: number, p: number): Model {
  const range = (a: number, b: number, s = 1) => Array.from({ length: Math.floor((b - a) / s) + 1 }, (_, i) => a + i * s);
  switch (e) {
    case "die":
      return { values: range(1, 6), pmf: new Array(6).fill(1 / 6), draw: (r) => 1 + r.int(6), label: "face of one die", kMax: 1, noun: "rolls" };
    case "diceSum":
      return {
        values: range(k, 6 * k), pmf: diceSumPmf(k), label: `sum of ${k} dice`, kMax: 6, noun: "rolls",
        draw: (r) => { let s = 0; for (let i = 0; i < k; i++) s += 1 + r.int(6); return s; },
      };
    case "walk":
      return {
        values: range(-k, k, 2), pmf: range(0, k).map((j) => binomialPmf(k, j, p)), label: `position after ${k} steps`, kMax: 30, noun: "walks",
        draw: (r) => { let s = 0; for (let i = 0; i < k; i++) s += r.next() < p ? 1 : -1; return s; },
      };
    default:
      return {
        values: range(0, k), pmf: range(0, k).map((j) => binomialPmf(k, j, p)), label: `heads in ${k} flips`, kMax: 30, noun: "runs",
        draw: (r) => { let s = 0; for (let i = 0; i < k; i++) if (r.next() < p) s++; return s; },
      };
  }
}

const L = 24;
const R = 400;
const BASE = 230;
const H = 200;

/** The generic probability simulator (also the Playground's). Pick an experiment — coin flips, one die, a sum of
 *  dice, a ±1 random walk — then run 1…10 000 seeded trials batched per frame. Bars = observed share of each outcome,
 *  dots = the exact probabilities; the bars close in on the dots (law of large numbers).
 *  Links: "freq" (2, observed bars), "exact" (5, exact dots), "mean" (1, running mean marker). */
export function ProbabilitySim({ experiment = "coins", k: k0 = 10, p: p0 = 0.5, picker = true, seed = 1, title = "Probability simulator", task }: ProbabilitySimProps) {
  const [exp, setExp] = useState<Experiment>(experiment);
  const [k, setK] = useState(k0);
  const [p, setP] = useState(p0);
  const announce = useAnnounce();
  const lF = useLink("freq");
  const lE = useLink("exact");
  const lM = useLink("mean");
  const m = model(exp, Math.max(1, Math.min(model(exp, 1, p).kMax, k)), p);
  const v0 = m.values[0];
  const step = m.values.length > 1 ? m.values[1] - m.values[0] : 1;
  const sim = useSim({
    seed,
    init: () => ({ counts: new Array(200).fill(0) as number[], sum: 0 }),
    step: (s, rng) => {
      const v = m.draw(rng);
      s.counts[Math.round((v - v0) / step)]++;
      s.sum += v;
    },
  });
  const N = sim.count;
  const counts = sim.state.counts.slice(0, m.values.length);
  const freq = counts.map((c) => (N ? c / N : 0));
  const mean = N ? sim.state.sum / N : NaN;
  const ev = m.values.reduce((s, v, i) => s + v * m.pmf[i], 0);
  const value = task?.on === "mean" ? mean : N;
  const done = useTask(task, value);
  const peak = Math.max(...m.pmf, ...freq) * 1.1;
  const bw = (R - L) / m.values.length;
  const cx = (i: number) => L + (i + 0.5) * bw;
  const sy = (q: number) => BASE - (q / peak) * H;
  const mx = Number.isFinite(mean) ? L + ((mean - v0) / step + 0.5) * bw : NaN;
  const change = (e: Experiment, kk: number, pp: number) => {
    sim.reset();
    const mm = model(e, Math.min(model(e, 1, pp).kMax, kk), pp);
    announce(`${mm.label}: ${mm.values.length} possible outcomes.`);
  };
  const tickEvery = Math.ceil(m.values.length / 12);

  return (
    <Frame
      title={title}
      desc={`${m.label}. ${N} trials, average ${N ? fmt(mean, 3) : "none yet"} (expected ${fmt(ev, 3)}).`}
      controls={
        <>
          {picker && (
            <div className="flex flex-wrap gap-2">
              {(["coins", "die", "diceSum", "walk"] as Experiment[]).map((e) => (
                <Button key={e} pressed={exp === e} onClick={() => { setExp(e); change(e, k, p); }}>
                  {e === "coins" ? "coin flips" : e === "die" ? "one die" : e === "diceSum" ? "sum of dice" : "random walk"}
                </Button>
              ))}
            </div>
          )}
          <SimButtons count={N} running={sim.running} onRun={sim.run} onReset={() => sim.reset()} onStop={sim.stop} noun={m.noun} slow={20} />
          {m.kMax > 1 && (
            <Slider label={exp === "diceSum" ? "dice" : exp === "walk" ? "steps" : "flips"} value={Math.min(k, m.kMax)} min={1} max={m.kMax} onChange={(v) => { setK(v); change(exp, v, p); }} />
          )}
          {(exp === "coins" || exp === "walk") && (
            <Slider label={exp === "coins" ? "P(heads)" : "P(step +1)"} value={p} min={0.05} max={0.95} step={0.05} format={(v) => fmt(v, 2)} onChange={(v) => { setP(v); change(exp, k, v); }} />
          )}
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>average {N ? fmt(mean, 3) : "—"}</span> <span className="text-muted">· expected value {fmt(ev, 3)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 420 260" className="w-full max-w-xl">
        <text x={L} y={14} fontSize={14.5} fill="var(--muted)">{m.label}: share of {m.noun}</text>
        <g {...lF.props}>
          <Bars counts={freq} x0={L} x1={R} y={BASE} scale={H / peak} fill="var(--link-2)" opacity={lF.on ? 0.95 : 0.7} gap={Math.min(4, bw * 0.2)} />
        </g>
        <g {...lE.props}>
          {m.pmf.map((q, i) => (
            <g key={i}>
              <line x1={cx(i) - bw * 0.35} x2={cx(i) + bw * 0.35} y1={sy(q)} y2={sy(q)} stroke="var(--link-5)" strokeWidth={lE.on ? 3.5 : 2} />
              <circle cx={cx(i)} cy={sy(q)} r={lE.on ? 4 : 2.8} fill="var(--link-5)" />
            </g>
          ))}
        </g>
        <line x1={L} x2={R} y1={BASE} y2={BASE} stroke="var(--muted)" />
        {m.values.map((v, i) =>
          i % tickEvery === 0 ? (
            <text key={v} x={cx(i)} y={BASE + 15} fontSize={14} fill="var(--muted)" textAnchor="middle" className="font-mono">{fmt(v)}</text>
          ) : null,
        )}
        {Number.isFinite(mx) && (
          <g {...lM.props}>
            <path d={`M${mx},${BASE + 18} l-5,8 l10,0 Z`} fill="var(--link-1)" />
          </g>
        )}
      </svg>
    </Frame>
  );
}

export const demo: ProbabilitySimProps = { experiment: "coins", k: 10 };
