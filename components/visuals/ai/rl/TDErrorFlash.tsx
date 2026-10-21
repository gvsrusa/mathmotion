"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { MCPredictor, TDLambdaPredictor, envStep, randomWalk, sampleAction, type EpisodeStep } from "@/lib/ml/rl";
import { Pills } from "../aiKit";
import { DotFigure, LineChart } from "./parts";

export type TDErrorFlashProps = {
  /** number of middle states (default 5: A–E, Sutton & Barto Example 6.2) */
  states?: number;
  /** step size α (default 0.1) and trace decay λ (default 0 = TD(0)) */
  alpha?: number;
  lambda?: number;
  /** show the λ slider (default false) and the MC comparison (default true) */
  lambdaSlider?: boolean;
  compareMC?: boolean;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "episodes", "tdRms" (TD's RMS error vs the true values), "mcRms", "lambda" (slider value),
   * "averaged" (1 after "average 100 runs"), "flashes" (TD updates that changed a value).
   */
  task?: TaskSpec & { on?: "episodes" | "tdRms" | "mcRms" | "lambda" | "averaged" | "flashes" };
};

const BOX = 70;

/**
 * TDErrorFlash — temporal-difference learning on Sutton's random walk. Dot hops left or right at random from C;
 * falling off the left pays 0, off the right pays +1, so the true values are 1/6 … 5/6 (blue ticks). After EVERY
 * hop, TD compares its old guess with "reward + guess at the next square" and the difference δ flashes over the
 * square (orange = better than expected, blue = worse), nudging the orange bar by α·δ. Monte Carlo (pink outline)
 * must wait for the episode to end. With λ > 0, yellow eligibility traces glow behind Dot and every recently visited
 * square shares the update (TD(λ)). The chart shows RMS error per episode; "average 100 runs" draws the expected
 * curves (Sutton & Barto Fig. 6.2). Logic: lib/ml/rl.ts (randomWalk, TDLambdaPredictor, MCPredictor).
 * Reduced motion: no flashes; Play adds 10 episodes.
 * Links: "td" (5 accent, TD bars), "delta" (3 yellow… shown orange/blue, the δ flashes), "truth" (1 blue),
 * "mc" (4 pink, MC bars), "trace" (3 yellow, eligibility glow), "alpha" (2 green, α slider).
 */
export function TDErrorFlash(props: TDErrorFlashProps) {
  const { states = 5, alpha: a0 = 0.1, lambda: l0 = 0, lambdaSlider = false, compareMC = true, seed = 8, title, task } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const walk = useMemo(() => randomWalk(states), [states]);
  const { m, P, truth } = walk;
  const n = m.cells.length;
  const [alpha, setAlpha] = useState(a0);
  const [lambda, setLambda] = useState(l0);
  const [speed, setSpeed] = useState<"hop" | "fast">("hop");
  const [playing, setPlaying] = useState(false);
  const [avg, setAvg] = useState<{ td: number[]; mc: number[] } | null>(null);
  const tdL = useLink("td");
  const dL = useLink("delta");
  const trL = useLink("truth");
  const mcL = useLink("mc");
  const eL = useLink("trace");
  const aL = useLink("alpha");

  const rmsOf = (V: ArrayLike<number>) => Math.sqrt(walk.states.reduce((s, i, k) => s + (V[i] - truth[k]) ** 2, 0) / walk.states.length);
  type Sim = { td: TDLambdaPredictor; mc: MCPredictor; rng: ReturnType<typeof makeRng>; s: number; steps: EpisodeStep[]; episodes: number; tdErr: number[]; mcErr: number[]; flash: { s: number; d: number; k: number } | null; flashes: number; acc: number; k: number };
  const make = (): Sim => {
    const mc = new MCPredictor(n, false, alpha);
    mc.V.fill(0.5);
    const td = new TDLambdaPredictor(n, alpha, 1, lambda, "accumulating", 0.5);
    return { td, mc, rng: makeRng(seed), s: m.start, steps: [], episodes: 0, tdErr: [rmsOf(td.V)], mcErr: [rmsOf(mc.V)], flash: null, flashes: 0, acc: 0, k: 0 };
  };
  const sim = useRef<Sim | null>(null);
  const get = () => (sim.current ??= make());
  const [tick, setTick] = useState(0);
  const key = `${states}|${alpha}|${lambda}|${seed}`;
  const prevKey = useRef(key);
  useEffect(() => {
    if (prevKey.current === key) return;
    prevKey.current = key;
    sim.current = null;
    setAvg(null);
    setPlaying(false);
    setTick((t) => t + 1);
  }, [key]);

  /** One hop; returns true if the episode ended. */
  const hop = (x: Sim) => {
    const a = sampleAction(P, x.s, x.rng);
    const o = envStep(m, x.s, a, x.rng);
    x.steps.push({ s: x.s, a, r: o.r });
    const d = x.td.step(x.s, o.r, o.s, o.done);
    x.k++;
    if (Math.abs(d) > 1e-9) {
      x.flash = { s: x.s, d, k: x.k };
      x.flashes++;
    }
    if (o.done) {
      x.mc.update(x.steps, 1);
      x.episodes++;
      x.tdErr.push(rmsOf(x.td.V));
      x.mcErr.push(rmsOf(x.mc.V));
      x.steps = [];
      x.s = m.start;
      return true;
    }
    x.s = o.s;
    return false;
  };
  const episodes = (k: number) => {
    const x = get();
    const target = x.episodes + k;
    while (x.episodes < target) hop(x);
    x.flash = null;
    setTick((t) => t + 1);
    announce(`${x.episodes} episodes. RMS error: TD ${fmt(x.tdErr.at(-1)!, 3)}, Monte Carlo ${fmt(x.mcErr.at(-1)!, 3)}.`);
  };
  useRaf(playing, (dt) => {
    const x = get();
    x.acc += dt * (speed === "hop" ? 5 : 120);
    const k = Math.floor(x.acc);
    x.acc -= k;
    for (let i = 0; i < k; i++) if (hop(x) && speed === "hop") break;
    setTick((t) => t + 1);
  });
  const average = () => {
    const E = 100;
    const td = new Array(E + 1).fill(0);
    const mc = new Array(E + 1).fill(0);
    for (let run = 0; run < 100; run++) {
      const rng = makeRng(1000 + run);
      const T = new TDLambdaPredictor(n, alpha, 1, lambda, "accumulating", 0.5);
      const M = new MCPredictor(n, false, alpha);
      M.V.fill(0.5);
      td[0] += rmsOf(T.V) / 100;
      mc[0] += rmsOf(M.V) / 100;
      for (let e = 1; e <= E; e++) {
        let s = m.start;
        const steps: EpisodeStep[] = [];
        for (;;) {
          const a = sampleAction(P, s, rng);
          const o = envStep(m, s, a, rng);
          steps.push({ s, a, r: o.r });
          T.step(s, o.r, o.s, o.done);
          if (o.done) break;
          s = o.s;
        }
        M.update(steps, 1);
        td[e] += rmsOf(T.V) / 100;
        mc[e] += rmsOf(M.V) / 100;
      }
    }
    setAvg({ td, mc });
    announce(`Average of 100 runs after 100 episodes: TD ${fmt(td[E], 3)}, Monte Carlo ${fmt(mc[E], 3)}.`);
  };

  void tick;
  const x = get();
  const tv: Record<string, number> = { episodes: x.episodes, tdRms: x.tdErr.at(-1)!, mcRms: x.mcErr.at(-1)!, lambda, averaged: avg ? 1 : 0, flashes: x.flashes };
  const done = useTask(task, tv[task?.on ?? "episodes"]);
  const W = n * BOX;
  const Hs = 250;
  const base = 190;
  const barH = 130;
  const label = (i: number) => (i === 0 ? "0" : i === n - 1 ? "+1" : String.fromCharCode(64 + i));
  const fl = x.flash;
  const maxE = Math.max(1, ...Array.from(x.td.e));

  return (
    <Frame
      title={title ?? "TD learning: update after every hop, not at the end"}
      desc={`Random walk, ${x.episodes} episodes. TD values ${walk.states.map((s) => `${label(s)} ${fmt(x.td.V[s], 2)}`).join(", ")}; true ${truth.map((t) => fmt(t, 2)).join(", ")}. RMS error TD ${fmt(tv.tdRms, 3)}${compareMC ? `, MC ${fmt(tv.mcRms, 3)}` : ""}.`}
      controls={
        <>
          <span {...aL.props} className="contents">
            <Slider label="α" value={alpha} min={0.01} max={0.5} step={0.01} onChange={setAlpha} format={(v) => fmt(v, 2)} color="var(--link-2)" />
          </span>
          {lambdaSlider && (
            <span {...eL.props} className="contents">
              <Slider label="λ" value={lambda} min={0} max={1} step={0.05} onChange={setLambda} format={(v) => fmt(v, 2)} color="var(--link-3)" />
            </span>
          )}
          <Pills label="Speed" value={speed} options={[{ v: "hop", label: "🐸 hop by hop" }, { v: "fast", label: "⚡ fast" }]} onChange={setSpeed} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (reduced ? episodes(10) : setPlaying((p) => !p))} />
        <Button onClick={() => { const y = get(); hop(y); setTick((t) => t + 1); if (y.flash) announce(`δ ${fmt(y.flash.d, 3)} at ${label(y.flash.s)}.`); }}>Hop</Button>
        <Button onClick={() => episodes(10)}>+10 episodes</Button>
        {compareMC && <Button onClick={average}>📊 average 100 runs</Button>}
        <Button onClick={() => { sim.current = null; setAvg(null); setPlaying(false); setTick((t) => t + 1); }}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">episode {x.episodes + 1}</span>
      </div>
      <div className="overflow-x-auto" role="group" tabIndex={0} aria-label="Random walk states with value bars">
        <svg viewBox={`0 0 ${W} ${Hs}`} className="w-full min-w-[20rem]" aria-hidden>
          <style>{`@keyframes rlFlash{0%{opacity:1;transform:translateY(6px) scale(1.25)}100%{opacity:0;transform:translateY(-14px) scale(1)}}`}</style>
          {Array.from({ length: n }, (_, i) => {
            const x0 = i * BOX;
            const term = i === 0 || i === n - 1;
            const v = x.td.V[i];
            const mv = x.mc.V[i];
            const t = term ? 0 : truth[i - 1];
            return (
              <g key={i}>
                {!term && (
                  <>
                    <rect x={x0 + 8} y={base - barH} width={BOX - 16} height={barH} rx={4} fill="var(--surface-2)" />
                    {lambda > 0 && x.td.e[i] > 0.01 && <rect {...eL.props} x={x0 + 4} y={base - barH - 4} width={BOX - 8} height={barH + 8} rx={6} fill="var(--link-3)" fillOpacity={0.35 * (x.td.e[i] / maxE) + (eL.on ? 0.15 : 0)} />}
                    <rect {...tdL.props} x={x0 + 14} y={base - v * barH} width={BOX - 28} height={Math.max(0, v * barH)} rx={3} fill="var(--accent)" fillOpacity={tdL.on ? 1 : 0.85} />
                    {compareMC && <rect {...mcL.props} x={x0 + 10} y={base - mv * barH} width={BOX - 20} height={Math.max(0, mv * barH)} rx={3} fill="none" stroke="var(--link-4)" strokeWidth={mcL.on ? 3 : 2} strokeDasharray="4 3" />}
                    <line {...trL.props} x1={x0 + 6} x2={x0 + BOX - 6} y1={base - t * barH} y2={base - t * barH} stroke="var(--link-1)" strokeWidth={trL.on ? 4 : 2.5} />
                    <text x={x0 + BOX / 2} y={base - barH - 8} fontSize={15} textAnchor="middle" fill="var(--ink)" className="font-mono">{fmt(v, 2)}</text>
                  </>
                )}
                <rect x={x0 + 4} y={base + 8} width={BOX - 8} height={40} rx={6} fill={term ? (i === 0 ? "var(--link-4)" : "var(--link-2)") : "var(--surface-2)"} fillOpacity={term ? 0.35 : 1} stroke="var(--line)" />
                <text x={x0 + BOX / 2} y={base + 33} fontSize={19} textAnchor="middle" fill="var(--ink)" fontWeight={700}>{label(i)}</text>
              </g>
            );
          })}
          {fl && !reduced && (
            <g key={fl.k} {...dL.props} style={{ animation: "rlFlash 1100ms ease-out forwards", transformBox: "fill-box" }}>
              <text x={fl.s * BOX + BOX / 2} y={base - barH - 28} fontSize={17} fontWeight={700} textAnchor="middle" fill={fl.d > 0 ? "var(--accent)" : "var(--link-1)"} className="font-mono">
                δ {fl.d > 0 ? "+" : ""}{fmt(fl.d, 2)}
              </text>
            </g>
          )}
          <g style={{ transform: `translate(${x.s * BOX + BOX / 2}px, ${base + 4}px)`, transition: reduced || speed === "fast" ? undefined : "transform 160ms ease-out" }}>
            <g transform="translate(0 -26)"><DotFigure s={0.9} /></g>
          </g>
        </svg>
      </div>
      <p className="mt-1 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
        <span style={{ color: "var(--accent)" }}>■ TD guess</span>
        {compareMC && <span style={{ color: "var(--link-4)" }}>┅ Monte Carlo guess</span>}
        <span style={{ color: "var(--link-1)" }}>━ true value</span>
        {lambda > 0 && <span style={{ color: "var(--link-3)" }}>▒ eligibility trace</span>}
      </p>
      <div className="mx-auto mt-3 max-w-xl">
        <LineChart
          label={`RMS error per episode. TD ${fmt(tv.tdRms, 3)}${compareMC ? `, Monte Carlo ${fmt(tv.mcRms, 3)}` : ""}.`}
          xMax={Math.max(avg ? 100 : 20, x.tdErr.length - 1)}
          yMin={0}
          height={150}
          xLabel="episode"
          yLabel="RMS error"
          series={[
            { label: lambda > 0 ? `TD(λ=${fmt(lambda, 2)}) this run` : "TD(0) this run", pts: x.tdErr, color: "var(--accent)", width: tdL.on ? 3 : 2 },
            ...(compareMC ? [{ label: "MC this run", pts: x.mcErr, color: "var(--link-4)", width: mcL.on ? 3 : 2 }] : []),
            ...(avg ? [{ label: "TD avg of 100", pts: avg.td, color: "var(--accent)", dash: "5 3", width: 1.5 }, { label: "MC avg of 100", pts: avg.mc, color: "var(--link-4)", dash: "5 3", width: 1.5 }] : []),
          ]}
        />
      </div>
    </Frame>
  );
}

export const demo: TDErrorFlashProps = { lambdaSlider: true };
