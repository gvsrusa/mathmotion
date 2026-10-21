"use client";
// @visual view
// @height 860
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { ACTIONS, GRID_PRESETS, TabularAgent, buildMDP, liveStates, parseGrid, rollout, type AgentKind } from "@/lib/ml/rl";
import { Pills } from "../aiKit";
import { DotFigure, GridTiles, LineChart, PolicyArrow, cellXY, smooth } from "./parts";

export type CliffWalkDuelProps = {
  /** the two learners, left and right (default ["sarsa", "q-learning"]) */
  kinds?: [AgentKind, AgentKind];
  /** exploration ε (default 0.1), step size α (default 0.5) */
  epsilon?: number;
  alpha?: number;
  /** let the learner pick the right-hand algorithm (default false) */
  pickRight?: boolean;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "episodes", "leftPath"/"rightPath" (moves on each greedy route; NaN if it does not reach
   * the goal), "gap" (left's average return minus right's over the last 50 episodes), "falls" (right's cliff falls),
   * "epsilon".
   */
  task?: TaskSpec & { on?: "episodes" | "leftPath" | "rightPath" | "gap" | "falls" | "epsilon" };
};

const NAME: Record<AgentKind, string> = { sarsa: "SARSA", "q-learning": "Q-learning", "expected-sarsa": "Expected SARSA" };
const COLOR: Record<AgentKind, string> = { sarsa: "var(--link-2)", "q-learning": "var(--accent)", "expected-sarsa": "var(--link-1)" };
const C = 40;
const fmtR = (v: number) => (Number.isFinite(v) ? fmt(v, 1) : "—");

/**
 * CliffWalkDuel — Sutton & Barto's cliff walk (Example 6.6) with two learners side by side, same world, same ε.
 * Every move costs −1; stepping on the cliff costs −100 and sends Dot back to the start. SARSA (on-policy) learns
 * the value of what it actually does, wobbles included, so it takes the safe road along the top. Q-learning
 * (off-policy) learns the value of the best possible moves and hugs the edge: its greedy route is optimal (13
 * moves) but while exploring it keeps falling, so its online return is worse. Set ε to 0 and both behave
 * greedily. Each panel shows Dot, his current try, a dashed greedy route and a 💥 counter; the chart shows the
 * (10-episode smoothed) return per episode. Logic: lib/ml/rl.ts TabularAgent. Reduced motion: Play adds 50 episodes.
 * Links: "sarsa" (2 green), "qlearn" (5 accent), "expected" (1 blue), "cliff" (4 pink, cliff cells and falls),
 * "epsilon" (3 yellow, the ε slider), "return" (the chart).
 */
export function CliffWalkDuel(props: CliffWalkDuelProps) {
  const { kinds = ["sarsa", "q-learning"], epsilon: e0 = 0.1, alpha = 0.5, pickRight = false, seed = 7, title, task } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const mdp = useMemo(() => buildMDP(parseGrid(GRID_PRESETS.cliff), { step: -1, cliff: -100, goal: 0 }), []);
  const live = useMemo(() => liveStates(mdp), [mdp]);
  const [eps, setEps] = useState(e0);
  const [right, setRight] = useState<AgentKind>(kinds[1]);
  const [speed, setSpeed] = useState<"watch" | "fast">("watch");
  const [playing, setPlaying] = useState(false);
  const pair: [AgentKind, AgentKind] = [kinds[0], right];
  const links = { sarsa: useLink("sarsa"), "q-learning": useLink("qlearn"), "expected-sarsa": useLink("expected") };
  const cL = useLink("cliff");
  const eL = useLink("epsilon");
  const rL = useLink("return");

  type Side = { ag: TabularAgent; trail: number[]; falls: number; splash: { at: number; k: number } | null };
  const make = (k: AgentKind): Side => ({ ag: new TabularAgent(mdp, { kind: k, alpha, gamma: 1, epsilon: eps, seed, maxSteps: 500 }), trail: [mdp.start], falls: 0, splash: null });
  const sim = useRef<{ L: Side; R: Side; acc: number } | null>(null);
  const get = () => (sim.current ??= { L: make(pair[0]), R: make(pair[1]), acc: 0 });
  const [tick, setTick] = useState(0);
  const key = `${pair.join()}|${eps}|${alpha}|${seed}`;
  const prevKey = useRef(key);
  useEffect(() => {
    if (prevKey.current === key) return;
    prevKey.current = key;
    sim.current = null;
    setPlaying(false);
    setTick((t) => t + 1);
  }, [key]);

  const stepSide = (s: Side) => {
    const t = s.ag.step();
    if (t.r <= -100) {
      s.falls++;
      const r = Math.floor(t.s / mdp.cols) + ACTIONS[t.a].dr;
      const c = (t.s % mdp.cols) + ACTIONS[t.a].dc;
      s.splash = { at: r * mdp.cols + c, k: s.ag.steps };
      s.trail = [mdp.start];
    } else if (t.episodeEnd) s.trail = [mdp.start];
    else s.trail.push(t.s2);
    if (s.trail.length > 80) s.trail = s.trail.slice(-80);
  };
  const runEpisodes = (k: number) => {
    const x = get();
    for (const s of [x.L, x.R]) {
      const target = s.ag.episodes + k;
      while (s.ag.episodes < target) stepSide(s);
    }
    setTick((t) => t + 1);
    announce(`${x.L.ag.episodes} episodes each. Falls: ${NAME[pair[0]]} ${x.L.falls}, ${NAME[pair[1]]} ${x.R.falls}.`);
  };
  useRaf(playing, (dt) => {
    const x = get();
    x.acc += dt * (speed === "watch" ? 12 : 600);
    const n = Math.floor(x.acc);
    x.acc -= n;
    for (let i = 0; i < Math.min(n, 3000); i++) {
      stepSide(x.L);
      stepSide(x.R);
    }
    setTick((t) => t + 1);
  });

  void tick;
  const x = get();
  const sides = [x.L, x.R];
  const avgLast = (s: Side) => {
    const r = s.ag.returns.slice(-50);
    return r.length ? r.reduce((a, b) => a + b, 0) / r.length : NaN;
  };
  const paths = sides.map((s) => rollout(mdp, s.ag.policy()));
  const reach = paths.map((p) => mdp.cells[p.at(-1)!] === "G");
  const tv: Record<string, number> = {
    episodes: x.L.ag.episodes, leftPath: reach[0] ? paths[0].length - 1 : NaN, rightPath: reach[1] ? paths[1].length - 1 : NaN,
    gap: avgLast(x.L) - avgLast(x.R), falls: x.R.falls, epsilon: eps,
  };
  const done = useTask(task, tv[task?.on ?? "episodes"]);
  const W = mdp.cols * C;
  const H = mdp.rows * C;
  const P = (cells: number[]) => cells.map((c, i) => `${i ? "L" : "M"}${cellXY(mdp, c, C).join(",")}`).join("");

  return (
    <Frame
      title={title ?? `Cliff walk: ${NAME[pair[0]]} vs ${NAME[pair[1]]}`}
      desc={`${x.L.ag.episodes} episodes each, ε ${fmt(eps, 2)}. ${pair.map((k, i) => `${NAME[k]}: ${sides[i].falls} falls, average return of the last 50 episodes ${fmtR(avgLast(sides[i]))}, greedy route ${reach[i] ? `${paths[i].length - 1} moves` : "not reaching the goal yet"}`).join(". ")}.`}
      controls={
        <>
          <span {...eL.props} className="contents">
            <Slider label="ε explore" value={eps} min={0} max={0.4} step={0.01} onChange={setEps} format={(v) => fmt(v, 2)} color="var(--link-3)" />
          </span>
          <Pills label="Speed" value={speed} options={[{ v: "watch", label: "🐢 watch" }, { v: "fast", label: "🚀 fast" }]} onChange={setSpeed} />
          {pickRight && <Pills label="Right" value={right} options={(["q-learning", "expected-sarsa", "sarsa"] as AgentKind[]).map((k) => ({ v: k, label: NAME[k] }))} onChange={setRight} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (reduced ? runEpisodes(50) : setPlaying((p) => !p))} />
        <Button onClick={() => runEpisodes(50)}>+50 episodes</Button>
        <Button onClick={() => { sim.current = null; setPlaying(false); setTick((t) => t + 1); }}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">episode {x.L.ag.episodes}</span>
      </div>
      <style>{`@keyframes rlSplash{0%{transform:scale(.3);opacity:1}100%{transform:scale(1.6);opacity:0}}`}</style>
      <div className="grid gap-3 lg:grid-cols-2">
        {sides.map((s, i) => {
          const k = pair[i];
          const L = links[k];
          const [dx, dy] = cellXY(mdp, s.ag.s, C);
          return (
            <div key={i} {...L.props}>
              <p className="mb-1 flex flex-wrap justify-between gap-x-3 font-mono text-xs">
                <span style={{ color: COLOR[k], fontWeight: L.on ? 700 : 600 }}>{NAME[k]}</span>
                <span {...cL.props} style={{ color: "var(--link-4)" }}>💥 falls {s.falls}</span>
                <span className="text-muted">route {reach[i] ? paths[i].length - 1 : "—"}</span>
              </p>
              <svg viewBox={`-1 -1 ${W + 2} ${H + 2}`} className="w-full select-none" aria-hidden>
                <GridTiles m={mdp} C={C} />
                {cL.on && mdp.cells.map((c, j) => c === "C" && <rect key={j} x={(j % mdp.cols) * C + 1} y={Math.floor(j / mdp.cols) * C + 1} width={C - 2} height={C - 2} fill="none" stroke="var(--link-4)" strokeWidth={2.5} />)}
                {live.map((j) => {
                  const [ax, ay] = cellXY(mdp, j, C);
                  const q = s.ag.Q.subarray(j * 4, j * 4 + 4);
                  if (Math.max(...q) - Math.min(...q) < 1e-9) return null; // untried: no opinion yet
                  return <PolicyArrow key={j} x={ax} y={ay} a={s.ag.greedy(j)} k={0.55} color="var(--muted)" />;
                })}
                {reach[i] && <path d={P(paths[i])} fill="none" stroke={COLOR[k]} strokeWidth={L.on ? 5 : 3.5} strokeDasharray="7 5" strokeLinecap="round" strokeLinejoin="round" />}
                <path d={P(s.trail)} fill="none" stroke={COLOR[k]} strokeOpacity={0.35} strokeWidth={6} strokeLinecap="round" strokeLinejoin="round" />
                {s.splash && !reduced && (
                  <g key={s.splash.k} style={{ animation: "rlSplash 700ms ease-out forwards", transformBox: "fill-box", transformOrigin: "center" }}>
                    <circle cx={cellXY(mdp, s.splash.at, C)[0]} cy={cellXY(mdp, s.splash.at, C)[1]} r={16} fill="none" stroke="var(--link-4)" strokeWidth={4} />
                  </g>
                )}
                <g style={{ transform: `translate(${dx}px, ${dy + 3}px)`, transition: reduced || speed === "fast" ? undefined : "transform 70ms linear" }}>
                  <DotFigure s={0.75} color={COLOR[k]} />
                </g>
              </svg>
            </div>
          );
        })}
      </div>
      <div className="mx-auto mt-3 max-w-xl" {...rL.props}>
        <LineChart
          label={`Return per episode, smoothed over 10. ${pair.map((k, i) => `${NAME[k]} ${fmtR(avgLast(sides[i]))}`).join(", ")}.`}
          xMax={Math.max(50, x.L.ag.returns.length - 1)}
          yMin={-120}
          yMax={0}
          height={160}
          xLabel="episode"
          yLabel="return"
          series={[
            ...pair.map((k, i) => ({ label: `${NAME[k]} (avg of last 50: ${fmtR(avgLast(sides[i]))})`, pts: smooth(sides[i].ag.returns.map((r) => Math.max(-120, r)), 10), color: COLOR[k], width: links[k].on ? 3.5 : 2 })),
            { label: "best possible −13", pts: new Array(Math.max(51, x.L.ag.returns.length)).fill(-13), color: "var(--muted)", dash: "4 3", width: 1 },
          ]}
        />
      </div>
    </Frame>
  );
}

export const demo: CliffWalkDuelProps = { pickRight: true };
