"use client";
// @visual view
// @height 860
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import {
  GRID_PRESETS, MCPredictor, buildMDP, epsilonSoft, evaluatePolicyTable, liveStates, parseGrid, returnsOf, sampleEpisode, uniformPolicy, valueIteration,
  type Episode, type Rewards,
} from "@/lib/ml/rl";
import { Pills } from "../aiKit";
import { DotFigure, GridTiles, LineChart, PolicyArrow, cellXY } from "./parts";

type Pol = "careful" | "random";
export type RolloutAveragerProps = {
  /** map rows or a preset (default "classic") */
  map?: string[] | string;
  rewards?: Partial<Rewards>;
  /** slip (default 0.2), discount γ (default 1) */
  slip?: number;
  gamma?: number;
  /** policy being evaluated: "careful" (optimal for this world) or "random" (default "careful") */
  policy?: Pol;
  /** first-visit (default true) or every-visit */
  firstVisit?: boolean;
  /** cell whose returns are collected in the jar (default start) */
  inspect?: number;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "episodes", "estimate" (MC estimate at the inspected cell), "error" (|estimate − true
   * value| at the inspected cell; NaN before the first sample), "samples" (returns collected at the inspected cell).
   */
  task?: TaskSpec & { on?: "episodes" | "estimate" | "error" | "samples" };
};

const C = 72;

/**
 * RolloutAverager — Monte Carlo prediction: play whole episodes, then average what actually happened. Dot runs
 * episodes of a fixed policy in a slippery world; each finished run leaves a comet trail and drops its return G
 * into the jar of the inspected cell (a dot plot of every return seen there). The running average (orange) wanders,
 * then settles on the true value V^π (dashed, from exact policy evaluation). The heat map is the MC estimate for
 * every cell. First-visit vs every-visit is a switch. Logic: lib/ml/rl.ts (sampleEpisode, MCPredictor,
 * evaluatePolicyTable). Reduced motion: no walking animation; Play adds 50 episodes.
 * Links: "return" (3 yellow, the jar of returns G), "estimate" (5 accent, running average and heat), "truth"
 * (1 blue, true V^π), "episode" (4 pink, the comet trails), "policy" (2 green, arrows).
 */
export function RolloutAverager(props: RolloutAveragerProps) {
  const { map = "classic", rewards = {}, slip = 0.2, gamma = 1, policy: p0 = "careful", firstVisit: fv0 = true, inspect, seed = 6, title, task } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const rows = typeof map === "string" ? GRID_PRESETS[map] ?? GRID_PRESETS.classic : map;
  const rowsKey = rows.join("/");
  const rKey = JSON.stringify(rewards);
  const mdp = useMemo(() => buildMDP(parseGrid(rowsKey.split("/")), JSON.parse(rKey), slip), [rowsKey, rKey, slip]);
  const live = useMemo(() => liveStates(mdp), [mdp]);
  const [pol, setPol] = useState<Pol>(p0);
  const [fv, setFv] = useState(fv0);
  const [sel, setSel] = useState(inspect ?? mdp.start);
  const [speed, setSpeed] = useState<"walk" | "fast">("walk");
  const [playing, setPlaying] = useState(false);
  const piDet = useMemo(() => valueIteration(mdp, Math.min(gamma, 0.999), 1e-10).policy, [mdp, gamma]);
  const P = useMemo(() => (pol === "careful" ? epsilonSoft(mdp, piDet, 0) : uniformPolicy(mdp)), [pol, mdp, piDet]);
  const truth = useMemo(() => evaluatePolicyTable(mdp, P, gamma, 1e-10), [mdp, P, gamma]);
  const rL = useLink("return");
  const eL = useLink("estimate");
  const tL = useLink("truth");
  const epL = useLink("episode");
  const pL = useLink("policy");

  type Sim = { mc: MCPredictor; rng: ReturnType<typeof makeRng>; trails: number[][]; cur: Episode | null; idx: number; acc: number; jar: number[]; means: number[] };
  const make = (): Sim => ({ mc: new MCPredictor(mdp.cells.length, fv), rng: makeRng(seed), trails: [], cur: null, idx: 0, acc: 0, jar: [], means: [] });
  const sim = useRef<Sim | null>(null);
  const get = () => (sim.current ??= make());
  const [tick, setTick] = useState(0);
  const key = `${rowsKey}|${rKey}|${slip}|${gamma}|${pol}|${fv}|${sel}|${seed}`;
  const prevKey = useRef(key);
  useEffect(() => {
    if (prevKey.current === key) return;
    prevKey.current = key;
    sim.current = null;
    setPlaying(false);
    setTick((t) => t + 1);
  }, [key]);

  const finishEpisode = (x: Sim, ep: Episode) => {
    x.mc.update(ep.steps, gamma);
    const G = returnsOf(ep.steps, gamma);
    let seen = false;
    ep.steps.forEach((s, t) => {
      if (s.s !== sel || (fv && seen)) return;
      seen = true;
      x.jar.push(G[t]);
    });
    if (x.jar.length) x.means.push(x.mc.V[sel]);
    x.trails.push([...ep.steps.map((s) => s.s), ep.end]);
    if (x.trails.length > 8) x.trails.shift();
  };
  const runEpisodes = (k: number) => {
    const x = get();
    for (let i = 0; i < k; i++) finishEpisode(x, sampleEpisode(mdp, P, x.rng, mdp.start, 400));
    x.cur = null;
    setTick((t) => t + 1);
    announce(`${x.mc.episodes} episodes. Estimate at the inspected cell ${fmt(x.mc.V[sel], 3)}, true value ${fmt(truth[sel], 3)}.`);
  };
  useRaf(playing, (dt) => {
    const x = get();
    if (speed === "fast") {
      x.acc += dt * 30;
      const n = Math.floor(x.acc);
      x.acc -= n;
      for (let i = 0; i < n; i++) finishEpisode(x, sampleEpisode(mdp, P, x.rng, mdp.start, 400));
      x.cur = null;
    } else {
      if (!x.cur) {
        x.cur = sampleEpisode(mdp, P, x.rng, mdp.start, 400);
        x.idx = 0;
      }
      x.acc += dt * 9;
      const n = Math.floor(x.acc);
      x.acc -= n;
      x.idx += n;
      if (x.idx > x.cur.steps.length + 2) {
        finishEpisode(x, x.cur);
        x.cur = null;
      }
    }
    setTick((t) => t + 1);
  });

  void tick;
  const x = get();
  const dotCell = x.cur ? (x.idx < x.cur.steps.length ? x.cur.steps[x.idx].s : x.cur.end) : mdp.start;
  const curTrail = x.cur ? [...x.cur.steps.slice(0, Math.min(x.idx, x.cur.steps.length)).map((s) => s.s), ...(x.idx >= x.cur.steps.length ? [x.cur.end] : [dotCell])] : [];
  const est = x.mc.V;
  const samples = x.jar.length;
  const tv: Record<string, number> = { episodes: x.mc.episodes, estimate: est[sel], error: samples ? Math.abs(est[sel] - truth[sel]) : NaN, samples };
  const done = useTask(task, tv[task?.on ?? "episodes"]);
  const W = mdp.cols * C;
  const H = mdp.rows * C;
  const path = (cells: number[]) => cells.map((c, i) => `${i ? "L" : "M"}${cellXY(mdp, c, C).join(",")}`).join("");
  const maxAbs = Math.max(1e-9, ...live.map((s) => Math.abs(truth[s])), ...Array.from(est, Math.abs));
  const onKey = (e: React.KeyboardEvent) => {
    const d: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowRight: [0, 1], ArrowDown: [1, 0], ArrowLeft: [0, -1] };
    if (!d[e.key]) return;
    e.preventDefault();
    const r = Math.floor(sel / mdp.cols) + d[e.key][0];
    const c = (sel % mdp.cols) + d[e.key][1];
    if (r >= 0 && c >= 0 && r < mdp.rows && c < mdp.cols && live.includes(r * mdp.cols + c)) setSel(r * mdp.cols + c);
  };

  return (
    <Frame
      title={title ?? "Monte Carlo: play it out, then average"}
      desc={`${x.mc.episodes} episodes of the ${pol} policy. At the inspected cell: ${samples} returns collected, average ${fmt(est[sel], 3)}, true value ${fmt(truth[sel], 3)}.`}
      controls={
        <>
          <Pills label="Policy" value={pol} options={[{ v: "careful", label: "careful Dot" }, { v: "random", label: "random Dot" }]} onChange={setPol} />
          <Pills label="Count" value={fv ? "first" : "every"} options={[{ v: "first", label: "first visit" }, { v: "every", label: "every visit" }]} onChange={(v) => setFv(v === "first")} />
          <Pills label="Speed" value={speed} options={[{ v: "walk", label: "🚶 walk" }, { v: "fast", label: "⚡ fast" }]} onChange={setSpeed} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (reduced ? runEpisodes(50) : setPlaying((p) => !p))} />
        <Button onClick={() => runEpisodes(1)}>+1 episode</Button>
        <Button onClick={() => runEpisodes(100)}>+100</Button>
        <Button onClick={() => { sim.current = null; setPlaying(false); setTick((t) => t + 1); }}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">episodes {x.mc.episodes}</span>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <div role="group" tabIndex={0} onKeyDown={onKey} aria-label="Grid. Click a cell or use arrow keys to choose which cell's returns go in the jar." className="w-full rounded-lg outline-offset-4">
          <svg viewBox={`-2 -2 ${W + 4} ${H + 4}`} className="w-full select-none" aria-hidden>
            <GridTiles m={mdp} C={C} V={x.mc.episodes ? est : null} maxAbs={maxAbs} heatProps={eL.props} heatOn={eL.on} onCell={(i) => live.includes(i) && setSel(i)} />
            <g {...pL.props} pointerEvents="none">
              {pol === "careful" && live.map((i) => <PolicyArrow key={i} x={cellXY(mdp, i, C)[0] + 20} y={cellXY(mdp, i, C)[1] - 20} a={piDet[i]} k={0.5} strong={pL.on} />)}
            </g>
            <g {...epL.props} pointerEvents="none">
              {x.trails.map((t, i) => (
                <path key={`${x.mc.episodes}-${i}`} d={path(t)} fill="none" stroke="var(--link-4)" strokeOpacity={((i + 1) / x.trails.length) * (epL.on ? 0.9 : 0.45)} strokeWidth={3 + (i === x.trails.length - 1 ? 2 : 0)} strokeLinecap="round" strokeLinejoin="round" transform={`translate(${(i % 3) * 3 - 3} ${((i + 1) % 3) * 3 - 3})`} />
              ))}
              {curTrail.length > 1 && <path d={path(curTrail)} fill="none" stroke="var(--accent)" strokeWidth={4} strokeOpacity={0.8} strokeLinecap="round" strokeLinejoin="round" />}
            </g>
            {live.map((i) => (
              <text key={i} x={cellXY(mdp, i, C)[0]} y={cellXY(mdp, i, C)[1] + C / 2 - 8} fontSize={11} textAnchor="middle" fill="var(--ink)" className="font-mono" pointerEvents="none">{x.mc.N[i] ? fmt(est[i], 2) : "?"}</text>
            ))}
            <rect x={(sel % mdp.cols) * C + 2} y={Math.floor(sel / mdp.cols) * C + 2} width={C - 4} height={C - 4} rx={7} fill="none" stroke="var(--link-3)" strokeWidth={3} strokeDasharray="5 4" pointerEvents="none" />
            <g style={{ transform: `translate(${cellXY(mdp, dotCell, C)[0]}px, ${cellXY(mdp, dotCell, C)[1] + 2}px)`, transition: reduced || speed === "fast" ? undefined : "transform 100ms linear" }}>
              <DotFigure s={1.1} />
            </g>
          </svg>
          <p className="mt-1 text-xs text-muted">Numbers = Dot&apos;s average so far (? = never visited). Dashed yellow box = the cell whose returns go in the jar.</p>
        </div>
        <div>
          <Jar values={x.jar} mean={samples ? est[sel] : NaN} truth={truth[sel]} rProps={rL.props} rOn={rL.on} eOn={eL.on} tOn={tL.on} eProps={eL.props} tProps={tL.props} />
          {x.means.length > 1 && (
            <LineChart
              label={`Running average at the inspected cell over ${x.means.length} samples; true value ${fmt(truth[sel], 3)}`}
              xMax={Math.max(20, x.means.length - 1)}
              height={140}
              xLabel="episode with a visit"
              yLabel="estimate"
              series={[
                { label: "running average", pts: x.means, color: "var(--accent)", width: eL.on ? 3 : 2 },
                { label: "true V^π", pts: x.means.map(() => truth[sel]), color: "var(--link-1)", dash: "5 3", width: tL.on ? 2.5 : 1.5 },
              ]}
            />
          )}
        </div>
      </div>
    </Frame>
  );
}

/** Dot plot of every return seen at the inspected cell (binned and stacked), with the mean and the truth. */
function Jar({ values, mean, truth, rProps, rOn, eProps, eOn, tProps, tOn }: { values: number[]; mean: number; truth: number; rProps: object; rOn: boolean; eProps: object; eOn: boolean; tProps: object; tOn: boolean }) {
  const W = 360;
  const H = 150;
  const lo = Math.min(truth - 0.5, ...values.slice(-400)) - 0.05;
  const hi = Math.max(truth + 0.5, ...values.slice(-400)) + 0.05;
  const X = (v: number) => 14 + ((v - lo) / (hi - lo)) * (W - 28);
  const bins = new Map<number, number>();
  const shown = values.slice(-400);
  const bw = (hi - lo) / 60;
  const dots = shown.map((v) => {
    const b = Math.floor((v - lo) / bw);
    const h = bins.get(b) ?? 0;
    bins.set(b, h + 1);
    return { x: X(lo + (b + 0.5) * bw), y: H - 26 - h * 5 };
  });
  return (
    <div>
      <p className="mb-1 text-xs text-muted">the jar: every return G seen from the dashed cell ({values.length}{values.length > 400 ? ", last 400 shown" : ""})</p>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${values.length} returns collected; average ${fmt(mean, 3)}; true value ${fmt(truth, 3)}`}>
        <line x1={10} x2={W - 10} y1={H - 22} y2={H - 22} stroke="var(--line)" />
        {[lo, (lo + hi) / 2, hi].map((t) => <text key={t} x={X(t)} y={H - 8} fontSize={10} textAnchor="middle" fill="var(--muted)" className="font-mono">{fmt(t, 2)}</text>)}
        <g {...rProps}>
          {dots.map((d, i) => d.y > 6 && <circle key={i} cx={d.x} cy={d.y} r={2.2} fill="var(--link-3)" fillOpacity={rOn ? 1 : 0.75} />)}
        </g>
        <g {...tProps}>
          <line x1={X(truth)} x2={X(truth)} y1={8} y2={H - 22} stroke="var(--link-1)" strokeWidth={tOn ? 3 : 2} strokeDasharray="5 3" />
          <text x={X(truth)} y={10} fontSize={10} textAnchor={X(truth) > W - 70 ? "end" : "start"} dx={X(truth) > W - 70 ? -4 : 4} fill="var(--link-1)">true {fmt(truth, 3)}</text>
        </g>
        {Number.isFinite(mean) && (
          <g {...eProps}>
            <line x1={X(mean)} x2={X(mean)} y1={24} y2={H - 22} stroke="var(--accent)" strokeWidth={eOn ? 4 : 2.5} />
            <text x={X(mean)} y={24} fontSize={10} textAnchor={mean < truth ? "end" : "start"} dx={mean < truth ? -4 : 4} fill="var(--accent)">average {fmt(mean, 3)}</text>
          </g>
        )}
      </svg>
    </div>
  );
}

export const demo: RolloutAveragerProps = { map: "classic", slip: 0.2 };
