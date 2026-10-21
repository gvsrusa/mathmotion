"use client";
// @visual view
// @height 900
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { ReinforceAgent, exactPolicyGradient, gradientDarts, policyProbs, policyValue } from "@/lib/ml/deeprl";
import { buildMDP, liveStates, parseGrid } from "@/lib/ml/rl";
import { LineChart } from "../training/parts";
import { DotFigure, starPath } from "./parts";

export type PolicyNudgeProps = {
  /** map rows (legend as GridWorld: . # S G X); default a 3×5 world with a goal and a pit */
  map?: string[];
  /** subtract a learned per-state baseline b(s) from the return (default false) */
  baseline?: boolean;
  /** learning rate α (default 0.5) */
  lr?: number;
  /** show the "gradient darts" panel (default true) */
  darts?: boolean;
  /** offer the baseline toggle (default true) */
  toggle?: boolean;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "episodes", "startValue" (exact expected return J = V^π(start)), "goalProb" (π's chance of
   * taking its favourite move at the start), "varianceRatio" (dart spread without ÷ with baseline; needs a throw).
   */
  task?: TaskSpec & { on?: "episodes" | "startValue" | "goalProb" | "varianceRatio" };
};

const DEFAULT_MAP = ["S..#G", ".#...", "...X."];
const C = 64;
const GAMMA = 0.95;
const REWARDS = { goal: 1, pit: -1, step: -0.02 };
const DIR = [[0, -1], [1, 0], [0, 1], [-1, 0]];

type Darts = { plain: [number, number][]; based: [number, number][]; exact: [number, number]; vPlain: number; vBased: number };

/**
 * PolicyNudge — REINFORCE (Williams 1992), live. Dot's policy is a table of move probabilities (four arrows per cell,
 * thicker = more likely). Each episode Dot wanders by rolling those dice; when it ends, every move Dot made is nudged by
 * the return that followed it: up (green +) if things went better than the baseline, down (pink −) if worse:
 * θ += α γᵗ (G_t − b(s_t)) ∇log π(a_t|s_t). Toggle the baseline (a learned average return per cell). The darts panel
 * throws 80 single-episode gradient estimates for the start cell's "right" and "down" logits, without and with the
 * exact V^π baseline, around the exact gradient (policy-gradient theorem): same centre, far smaller spread with the
 * baseline. Chart: exact J = V^π(start) after each episode. Logic: lib/ml/deeprl.ts. Reduced motion: no walking.
 * Links: "policy" (5 accent, arrows), "return" (3 yellow, G readout / goal), "baseline" (1 blue, toggle / b readout),
 * "nudge" (2 green, the +/− marks), "grad" (4 pink, darts).
 */
export function PolicyNudge({ map = DEFAULT_MAP, baseline: b0 = false, lr: lr0 = 0.5, darts = true, toggle = true, seed = 3, title, task }: PolicyNudgeProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const mapKey = map.join("/");
  const mdp = useMemo(() => buildMDP(parseGrid(mapKey.split("/")), REWARDS, 0), [mapKey]);
  const live = useMemo(() => new Set(liveStates(mdp)), [mdp]);
  const [baseline, setBaseline] = useState(b0);
  const [lr, setLr] = useState(lr0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(3);
  const pL = useLink("policy");
  const rL = useLink("return");
  const bL = useLink("baseline");
  const nL = useLink("nudge");
  const gL = useLink("grad");

  const make = (bl = baseline) => new ReinforceAgent(mdp, { lr, gamma: GAMMA, baseline: bl, seed });
  const agent = useRef<ReinforceAgent | null>(null);
  const get = () => (agent.current ??= make());
  type View = { theta: Float64Array; V: Float64Array; ep: ReinforceAgent["last"]; episodes: number; J: number[]; walk: number };
  const snapOf = (ag: ReinforceAgent, J: number[], walk: number): View => ({ theta: ag.theta.slice(), V: ag.V.slice(), ep: ag.last, episodes: ag.episodes, J, walk });
  const [view, setView] = useState<View>(() => {
    const ag = make();
    return snapOf(ag, [policyValue(mdp, ag.theta, GAMMA)[mdp.start]], 0);
  });
  const [dart, setDart] = useState<Darts | null>(null);
  const acc = useRef(0);
  useEffect(() => {
    if (agent.current) agent.current.o.lr = lr;
  }, [lr]);

  const runEpisodes = (k: number, walkFrom = 0) => {
    const ag = get();
    const Js: number[] = [];
    for (let i = 0; i < k; i++) {
      ag.episode();
      Js.push(policyValue(mdp, ag.theta, GAMMA, 1e-8)[mdp.start]);
    }
    setView((v) => snapOf(ag, [...v.J, ...Js].slice(-300), walkFrom));
    return ag.last!;
  };
  const one = () => {
    const ep = runEpisodes(1, reduced ? 1e9 : 0);
    announce(`Episode ${get().episodes}: ${ep.reached ? "reached the star" : (ep.rewards.at(-1) ?? 0) < -0.5 ? "fell in the pit" : "ran out of time"} after ${ep.states.length} moves, return ${fmt(ep.ret, 2)}. Each move was nudged ${ep.ret >= 0 ? "up" : "down"}.`);
  };
  const len = view.ep?.states.length ?? 0;
  const walkingNow = view.walk < len;
  useRaf(playing || walkingNow, (dt) => {
    if (walkingNow) {
      acc.current += dt;
      if (acc.current > 0.12 / Math.min(speed, 4)) {
        acc.current = 0;
        setView((v) => ({ ...v, walk: v.walk + 1 }));
      }
      return;
    }
    if (!playing) return;
    acc.current += dt * speed;
    const n = Math.floor(acc.current);
    if (n < 1) return;
    acc.current -= n;
    runEpisodes(n, speed <= 4 ? 0 : 1e9);
  });
  const throwDarts = () => {
    const ag = get();
    const comps: [number, number] = [mdp.start * 4 + 1, mdp.start * 4 + 2];
    const Vp = policyValue(mdp, ag.theta, GAMMA);
    const p = gradientDarts(mdp, ag.theta, comps, 80, ag.episodes + 11, GAMMA);
    const b = gradientDarts(mdp, ag.theta, comps, 80, ag.episodes + 11, GAMMA, Vp);
    const ex = exactPolicyGradient(mdp, ag.theta, GAMMA);
    setDart({ plain: p.pts, based: b.pts, exact: [ex[comps[0]], ex[comps[1]]], vPlain: p.variance, vBased: b.variance });
    announce(`Darts thrown. Spread without baseline ${fmt(p.variance, 3)}, with baseline ${fmt(b.variance, 3)}: ${fmt(p.variance / Math.max(b.variance, 1e-9), 1)} times smaller.`);
  };
  const reset = (bl = baseline) => {
    agent.current = make(bl);
    setPlaying(false);
    setDart(null);
    setView(snapOf(agent.current, [policyValue(mdp, agent.current.theta, GAMMA)[mdp.start]], 0));
  };

  const pStart = policyProbs(view.theta, mdp.start);
  const J = view.J.at(-1)!;
  const ratio = dart ? dart.vPlain / Math.max(dart.vBased, 1e-9) : NaN;
  const tv: Record<string, number> = { episodes: view.episodes, startValue: J, goalProb: Math.max(...pStart), varianceRatio: ratio };
  const done = useTask(task, tv[task?.on ?? "startValue"]);

  const ep = view.ep;
  const shown = ep ? Math.min(view.walk, ep.states.length) : 0;
  // nudges per (s, a) from the last episode (only once Dot has walked past them)
  const nudge = new Map<number, number>();
  if (ep) for (let t = 0; t < shown; t++) nudge.set(ep.states[t] * 4 + ep.actions[t], (nudge.get(ep.states[t] * 4 + ep.actions[t]) ?? 0) + ep.weights[t]);
  const walking = !!ep && shown < ep.states.length;
  const dotCell = ep ? (walking ? ep.states[shown] : null) : mdp.start;
  const W = mdp.cols * C;
  const H = mdp.rows * C;
  const cx = (s: number) => (s % mdp.cols) * C + C / 2;
  const cy = (s: number) => Math.floor(s / mdp.cols) * C + C / 2;
  const endCell = ep && !walking ? (() => {
    const s = ep.states.at(-1)!;
    const a = ep.actions.at(-1)!;
    const r = Math.floor(s / mdp.cols) + DIR[a][1];
    const c = (s % mdp.cols) + DIR[a][0];
    const t = r * mdp.cols + c;
    return r >= 0 && c >= 0 && r < mdp.rows && c < mdp.cols && mdp.cells[t] !== "#" ? t : s;
  })() : null;
  const pathD = ep ? ep.states.slice(0, shown + 1).map((s, i) => `${i ? "L" : "M"}${cx(s)},${cy(s)}`).join("") + (endCell !== null ? `L${cx(endCell)},${cy(endCell)}` : "") : "";

  const desc = `REINFORCE on a ${mdp.rows} by ${mdp.cols} grid. ${view.episodes} episodes, expected return from the start ${fmt(J, 3)}. At the start the policy goes ${["up", "right", "down", "left"].map((n, a) => `${n} ${Math.round(pStart[a] * 100)}%`).join(", ")}. Baseline ${baseline ? "on" : "off"}.`;

  return (
    <Frame
      title={title ?? "Policy gradient: moves that led somewhere good get more likely"}
      desc={desc}
      controls={
        <>
          <Slider label="α nudge size" value={lr} min={0.05} max={2} step={0.05} onChange={setLr} format={(v) => fmt(v, 2)} />
          <Slider label="speed" value={speed} min={1} max={40} onChange={setSpeed} format={(v) => `${v}/s`} />
          {toggle && <span {...bL.props}><Button pressed={baseline} onClick={() => { setBaseline(!baseline); reset(!baseline); }}>baseline {baseline ? "on" : "off"}</Button></span>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Button onClick={one}>▶ 1 episode</Button>
        <PlayButton playing={playing} onToggle={() => (reduced ? runEpisodes(100, 1e9) : setPlaying((p) => !p))} />
        <Button onClick={() => runEpisodes(50, 1e9)}>+50 episodes</Button>
        <Button onClick={() => reset()}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">episode {view.episodes}</span>
      </div>
      <div className="mx-auto w-full" style={{ maxWidth: mdp.cols * 92 }}>
        <svg viewBox={`-2 -2 ${W + 4} ${H + 4}`} className="w-full select-none" aria-hidden>
          {mdp.cells.map((cell, i) => {
            const x = (i % mdp.cols) * C;
            const y = Math.floor(i / mdp.cols) * C;
            const p = live.has(i) ? policyProbs(view.theta, i) : null;
            return (
              <g key={i}>
                <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={6} fill={cell === "#" ? "var(--muted)" : "var(--surface-2)"} fillOpacity={cell === "#" ? 0.55 : 1} />
                {cell === "G" && <path {...rL.props} d={starPath(x + C / 2, y + C / 2, 18, 8)} fill="var(--link-2)" stroke={rL.on ? "var(--link-3)" : "none"} strokeWidth={3} />}
                {cell === "X" && <g><circle cx={x + C / 2} cy={y + C / 2} r={17} fill="var(--link-4)" /><path d={`M${x + C / 2 - 7},${y + C / 2 - 7}l14,14m0,-14l-14,14`} stroke="var(--surface)" strokeWidth={4} strokeLinecap="round" /></g>}
                {cell === "S" && <circle cx={x + C / 2} cy={y + C / 2} r={22} fill="none" stroke="var(--muted)" strokeDasharray="4 4" />}
                {p && (
                  <g {...pL.props}>
                    {p.map((pa, a) => {
                      const n = nudge.get(i * 4 + a);
                      const len = 7 + 19 * pa;
                      const ux = DIR[a][0];
                      const uy = DIR[a][1];
                      const tx = x + C / 2 + ux * len;
                      const ty = y + C / 2 + uy * len;
                      const col = n === undefined ? "var(--accent)" : n >= 0 ? "var(--link-2)" : "var(--link-4)";
                      return (
                        <g key={a}>
                          <path d={`M${x + C / 2},${y + C / 2}L${tx},${ty}M${tx - uy * 4 - ux * 5},${ty + ux * 4 - uy * 5}L${tx},${ty}L${tx + uy * 4 - ux * 5},${ty - ux * 4 - uy * 5}`} stroke={col} strokeWidth={1.2 + 4 * pa + (pL.on ? 1 : 0)} strokeOpacity={0.35 + 0.65 * pa} strokeLinecap="round" strokeLinejoin="round" fill="none" />
                          {n !== undefined && (
                            <text {...nL.props} x={x + C / 2 + ux * 25 + uy * 9} y={y + C / 2 + uy * 25 - ux * 9 + 4} fontSize={nL.on ? 15 : 12} fontWeight={700} textAnchor="middle" fill={col}>{n >= 0 ? "+" : "−"}</text>
                          )}
                        </g>
                      );
                    })}
                  </g>
                )}
                {baseline && live.has(i) && <text {...bL.props} x={x + 4} y={y + 12} fontSize={9} fill="var(--link-1)" className="font-mono">{fmt(view.V[i], 2)}</text>}
              </g>
            );
          })}
          {ep && <path d={pathD} fill="none" stroke="var(--ink)" strokeOpacity={0.35} strokeWidth={3} strokeDasharray="2 5" strokeLinecap="round" />}
          {(dotCell !== null || endCell !== null) && (
            <g style={{ transform: `translate(${cx(dotCell ?? endCell!)}px, ${cy(dotCell ?? endCell!) + 4}px)`, transition: reduced ? undefined : "transform 60ms linear" }}>
              <DotFigure scale={0.8} cheer={!walking && !!ep?.reached} />
            </g>
          )}
        </svg>
      </div>
      <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
        <span {...rL.props} style={{ color: "var(--link-3)" }}>last return G {ep ? fmt(ep.ret, 2) : "–"}</span>
        <span style={{ color: "var(--accent)" }}>expected return J {fmt(J, 3)}</span>
        {baseline && <span {...bL.props} style={{ color: "var(--link-1)" }}>baseline b(start) {fmt(view.V[mdp.start], 2)}</span>}
      </p>
      <div className={`mt-3 grid gap-4 ${darts ? "sm:grid-cols-2" : ""}`}>
        <div className={darts ? "min-w-0" : "mx-auto w-full max-w-md"}><LineChart series={[{ label: "expected return J(θ)", pts: view.J, color: "var(--accent)" }]} xMax={Math.max(10, view.J.length - 1)} yMin={-1} yMax={1} xLabel="episode" yLabel="J" label={`Expected return after each episode, now ${fmt(J, 3)}`} /></div>
        {darts && (
          <div {...gL.props}>
            <div className="mb-1 flex flex-wrap items-center gap-2">
              <Button onClick={throwDarts}>🎯 Throw 80 darts</Button>
              {dart && <span className="font-mono text-xs" style={{ color: "var(--link-4)" }}>spread ÷ {fmt(ratio, 1)} with baseline</span>}
            </div>
            <DartBoard d={dart} />
          </div>
        )}
      </div>
    </Frame>
  );
}

/** Scatter of single-episode gradient estimates (two components) around the exact gradient. */
function DartBoard({ d }: { d: Darts | null }) {
  const S = 220;
  if (!d) return <p className="text-xs text-muted">Each dart is one episode&apos;s guess of which way to nudge the start cell&apos;s ‘right’ and ‘down’ arrows. Throw some.</p>;
  const all = [...d.plain, ...d.based];
  const span = Math.max(1e-6, ...all.map(([a, b]) => Math.max(Math.abs(a - d.exact[0]), Math.abs(b - d.exact[1])))) * 1.1;
  const X = (v: number) => S / 2 + ((v - d.exact[0]) / span) * (S / 2 - 8);
  const Y = (v: number) => S / 2 - ((v - d.exact[1]) / span) * (S / 2 - 8);
  return (
    <div>
      <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-[240px]" role="img" aria-label={`Darts: spread ${fmt(d.vPlain, 3)} without baseline, ${fmt(d.vBased, 3)} with baseline, around the true gradient.`}>
        {[1, 0.66, 0.33].map((k) => <circle key={k} cx={S / 2} cy={S / 2} r={(S / 2 - 8) * k} fill="none" stroke="var(--line)" />)}
        {d.plain.map(([a, b], k) => <circle key={k} cx={X(a)} cy={Y(b)} r={2.6} fill="var(--link-4)" fillOpacity={0.55} />)}
        {d.based.map(([a, b], k) => <circle key={`b${k}`} cx={X(a)} cy={Y(b)} r={2.6} fill="var(--link-1)" fillOpacity={0.85} />)}
        <path d={`M${S / 2 - 7},${S / 2}h14M${S / 2},${S / 2 - 7}v14`} stroke="var(--ink)" strokeWidth={2} />
      </svg>
      <ul className="mt-1 flex flex-wrap justify-center gap-x-4 text-xs">
        <li style={{ color: "var(--link-4)" }}>● no baseline (spread {fmt(d.vPlain, 3)})</li>
        <li style={{ color: "var(--link-1)" }}>● baseline (spread {fmt(d.vBased, 3)})</li>
        <li>✚ true gradient</li>
      </ul>
    </div>
  );
}

export const demo: PolicyNudgeProps = {};
