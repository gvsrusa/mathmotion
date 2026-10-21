"use client";
// @visual view
// @height 780
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { GRID_PRESETS, TabularAgent, buildMDP, liveStates, parseGrid, rollout, shortestPathLength, type Rewards } from "@/lib/ml/rl";
import { Pills } from "../aiKit";
import { Confetti, DotFigure, GridTiles, PolicyArrow, cellXY, type Pose } from "./parts";

export type DotGridQuestProps = {
  /** map rows or a preset name from lib/ml/rl.ts GRID_PRESETS (default "quest") */
  map?: string[] | string;
  rewards?: Partial<Rewards>;
  /** exploration ε (default 0.1), step size α (default 0.5), discount γ (default 0.9) */
  epsilon?: number;
  alpha?: number;
  gamma?: number;
  /** give up an episode after this many moves (default 150) */
  maxSteps?: number;
  seed?: number;
  /** show Dot's "brain" (values + arrows) at start (default false) */
  showBrain?: boolean;
  /** show the ε slider (default false) */
  showEpsilon?: boolean;
  /** start speed: "watch" 4 moves/s, "fast" 40/s, "turbo" 400/s (default "fast") */
  speed?: "watch" | "fast" | "turbo";
  title?: string;
  /**
   * Visual exercise. `on`: "episodes" (tries so far), "goals" (times Dot reached ★), "lastSteps" (moves in the last
   * try that reached ★), "perfect" (tries that matched the shortest route), "treats" (treats eaten in the last try).
   */
  task?: TaskSpec & { on?: "episodes" | "goals" | "lastSteps" | "perfect" | "treats" };
};

type Ep = { len: number; end: "goal" | "pit" | "timeout"; treats: number; ret: number };
const SPEEDS = { watch: 4, fast: 40, turbo: 400 } as const;
const C = 60;

/**
 * DotGridQuest — Dot starts knowing nothing and learns a maze by trial and error (tabular Q-learning, live).
 * Every try leaves a fading trail; reaching the green star sets off confetti, and a perfect (shortest) run gets a
 * gold banner. The bar chart under the grid shows how many moves each try took: tall and pink at first, then short
 * and green. "Show Dot's brain" reveals his values (orange = good place) and arrows (what he would do). Treat
 * cells ("*") pay a bonus every time and never end the try: with a big bonus Dot learns to circle the treats and
 * never goes home (reward hacking). Logic: lib/ml/rl.ts (TabularAgent, shortestPathLength). Reduced motion: Play
 * jumps 20 tries at a time.
 * Links: "agent" (5 accent, Dot and his trail), "reward" (3 yellow, the star/treat cells and score), "value"
 * (1 blue/orange heat; slot 5 for good), "policy" (2 green, arrows), "steps" (4 pink, the moves chart).
 */
export function DotGridQuest(props: DotGridQuestProps) {
  const { map = "quest", rewards = {}, epsilon: e0 = 0.1, alpha = 0.5, gamma = 0.9, maxSteps = 150, seed = 2, showBrain = false, showEpsilon = false, speed: sp0 = "fast", title, task } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const rows = typeof map === "string" ? GRID_PRESETS[map] ?? GRID_PRESETS.quest : map;
  const rowsKey = rows.join("/");
  const rewardsKey = JSON.stringify(rewards);
  const mdp = useMemo(() => buildMDP(parseGrid(rowsKey.split("/")), JSON.parse(rewardsKey)), [rowsKey, rewardsKey]);
  const shortest = useMemo(() => shortestPathLength(mdp), [mdp]);
  const [eps, setEps] = useState(e0);
  const [speed, setSpeed] = useState<keyof typeof SPEEDS>(sp0);
  const [brain, setBrain] = useState(showBrain);
  const [playing, setPlaying] = useState(false);
  const aL = useLink("agent");
  const rL = useLink("reward");
  const vL = useLink("value");
  const pL = useLink("policy");
  const sL = useLink("steps");

  type Sim = { agent: TabularAgent; trail: number[]; eps: Ep[]; treats: number; acc: number; hold: number; dot: number; pose: Pose; burst: number; burstAt: number; gold: number };
  const make = (): Sim => ({ agent: new TabularAgent(mdp, { kind: "q-learning", alpha, gamma, epsilon: eps, seed, maxSteps }), trail: [mdp.start], eps: [], treats: 0, acc: 0, hold: 0, dot: mdp.start, pose: "idle", burst: 0, burstAt: mdp.start, gold: 0 });
  const sim = useRef<Sim | null>(null);
  const get = () => (sim.current ??= make());
  const snap = () => {
    const x = get();
    return { trail: x.trail.slice(-60), eps: x.eps.slice(), dot: x.dot, pose: x.pose, burst: x.burst, burstAt: x.burstAt, gold: x.gold, V: x.agent.values(), pi: x.agent.policy(), treats: x.treats };
  };
  const [view, setView] = useState(snap);
  const publish = () => setView(snap());
  const key = `${rowsKey}|${rewardsKey}|${eps}|${alpha}|${gamma}|${seed}|${maxSteps}`;
  const prevKey = useRef(key);
  useEffect(() => {
    if (prevKey.current === key) return;
    prevKey.current = key;
    sim.current = null;
    setPlaying(false);
    setView(snap());
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  /** One move. Returns true when a try just ended. */
  const move = (x: Sim, quiet: boolean) => {
    const t = x.agent.step();
    const cell = mdp.cells[t.s2];
    if (cell === "*") x.treats++;
    if (!t.episodeEnd) {
      x.trail.push(t.s2);
      x.dot = t.s2;
      x.pose = "idle";
      return false;
    }
    const end: Ep["end"] = t.done ? (cell === "G" ? "goal" : "pit") : "timeout";
    // the trail holds the start plus every cell entered so far, so its length = moves including this last one
    const ep: Ep = { len: x.trail.length, end, treats: x.treats, ret: x.agent.returns.at(-1) ?? 0 };
    x.eps.push(ep);
    x.dot = t.s2;
    x.trail.push(t.s2);
    x.pose = end === "goal" ? "cheer" : end === "pit" ? "oops" : "think";
    if (end === "goal") {
      x.burst++;
      x.burstAt = t.s2;
      if (ep.len === shortest) x.gold++;
    }
    if (!quiet) {
      announce(end === "goal" ? `Try ${x.eps.length}: Dot reached the star in ${ep.len} moves${ep.len === shortest ? ", a perfect run!" : "."}` : end === "pit" ? `Try ${x.eps.length}: oops, Dot fell in the pit.` : `Try ${x.eps.length}: Dot ran out of moves.`);
    }
    x.treats = 0;
    return true;
  };
  const startNext = (x: Sim) => {
    x.trail = [mdp.start];
    x.dot = mdp.start;
  };

  useRaf(playing, (dt) => {
    const x = get();
    if (x.hold > 0) {
      x.hold -= dt;
      if (x.hold <= 0) startNext(x);
      publish();
      return;
    }
    x.acc += dt * SPEEDS[speed];
    const n = Math.floor(x.acc);
    x.acc -= n;
    for (let i = 0; i < Math.min(n, 4000); i++) {
      if (move(x, speed === "turbo")) {
        if (speed !== "turbo") {
          x.hold = speed === "watch" ? 1.1 : 0.6;
          x.acc = 0;
          break;
        }
        startNext(x);
      }
    }
    publish();
  });

  const tries = (k: number) => {
    const x = get();
    const target = x.eps.length + k;
    let guard = 0;
    while (x.eps.length < target && guard++ < 200000) if (move(x, true)) startNext(x);
    x.hold = 0;
    const last = x.eps.at(-1);
    announce(`${x.eps.length} tries. ${last?.end === "goal" ? `Last try reached the star in ${last.len} moves.` : "Last try did not reach the star."}`);
    publish();
  };
  const stepOnce = () => {
    const x = get();
    if (x.hold > 0) {
      x.hold = 0;
      startNext(x);
    } else if (move(x, false)) x.hold = 0.01;
    publish();
  };
  const reset = () => {
    sim.current = null;
    setPlaying(false);
    publish();
  };

  const goals = view.eps.filter((e) => e.end === "goal");
  const lastGoal = goals.at(-1);
  const lastEp = view.eps.at(-1);
  const tv: Record<string, number> = { episodes: view.eps.length, goals: goals.length, lastSteps: lastGoal?.len ?? NaN, perfect: view.gold, treats: lastEp?.treats ?? 0 };
  const done = useTask(task, tv[task?.on ?? "goals"]);
  const W = mdp.cols * C;
  const H = mdp.rows * C;
  const greedy = rollout(mdp, view.pi);
  const greedyReaches = mdp.cells[greedy.at(-1)!] === "G";
  const trailD = view.trail.map((c, i) => `${i ? "L" : "M"}${cellXY(mdp, c, C).join(",")}`).join("");
  const [dx, dy] = cellXY(mdp, view.dot, C);
  const [bx, by] = cellXY(mdp, view.burstAt, C);
  const celebrating = view.pose === "cheer";
  const perfectNow = celebrating && lastEp?.len === shortest;
  const live = new Set(liveStates(mdp));

  return (
    <Frame
      title={title ?? "Dot learns the maze by trial and error"}
      desc={`${view.eps.length} tries, ${goals.length} reached the star, ${view.gold} perfect. ${lastEp ? `Last try: ${lastEp.end === "goal" ? `star in ${lastEp.len} moves` : lastEp.end === "pit" ? "fell in the pit" : "ran out of moves"}.` : "No tries yet."} Shortest route: ${shortest} moves.`}
      controls={
        <>
          <Pills label="Speed" value={speed} options={[{ v: "watch", label: "🐢 watch" }, { v: "fast", label: "🐇 fast" }, { v: "turbo", label: "🚀 turbo" }]} onChange={setSpeed} />
          {showEpsilon && <Slider label="ε explore" value={eps} min={0} max={1} step={0.05} onChange={setEps} format={(v) => fmt(v, 2)} />}
          <Button pressed={brain} onClick={() => setBrain((b) => !b)}>🧠 show Dot&apos;s brain</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (reduced ? tries(20) : setPlaying((p) => !p))} />
        <Button onClick={stepOnce}>Step</Button>
        <Button onClick={() => tries(10)}>+10 tries</Button>
        <Button onClick={reset}>↺ Reset</Button>
      </div>
      <div className="mx-auto w-full" style={{ maxWidth: mdp.cols * 84 }}>
        <svg viewBox={`-2 -2 ${W + 4} ${H + 4}`} className="w-full select-none" aria-hidden>
          <GridTiles m={mdp} C={C} V={brain ? view.V : null} heatProps={vL.props} heatOn={vL.on} />
          {rL.on && mdp.cells.map((c, i) => (c === "G" || c === "*" ? <circle key={i} cx={cellXY(mdp, i, C)[0]} cy={cellXY(mdp, i, C)[1]} r={26} fill="none" stroke="var(--link-3)" strokeWidth={3} /> : null))}
          {brain && (
            <g {...pL.props}>
              {mdp.cells.map((_, i) => (live.has(i) && view.pi[i] >= 0 ? <PolicyArrow key={i} x={cellXY(mdp, i, C)[0]} y={cellXY(mdp, i, C)[1]} a={view.pi[i]} strong={pL.on || (greedyReaches && greedy.includes(i))} /> : null))}
            </g>
          )}
          <path d={trailD} fill="none" stroke="var(--accent)" strokeWidth={aL.on ? 6 : 4} strokeOpacity={0.35} strokeLinecap="round" strokeLinejoin="round" />
          <g {...aL.props} style={{ transform: `translate(${dx}px, ${dy + 4}px)`, transition: reduced || speed !== "watch" ? undefined : "transform 200ms ease-out" }}>
            <DotFigure pose={view.pose} s={1.15} on={aL.on} />
          </g>
          <Confetti burst={view.burst} x={bx} y={by} reduced={reduced} n={perfectNow ? 26 : 16} spread={perfectNow ? 110 : 70} />
        </svg>
      </div>
      <div className="mt-2 min-h-7 text-center font-mono text-sm" aria-hidden>
        {celebrating && <span style={{ color: perfectNow ? "var(--link-3)" : "var(--link-2)" }}>{perfectNow ? `★ PERFECT RUN! ${lastEp?.len} moves ★` : `Yay! ★ in ${lastEp?.len} moves`}</span>}
        {view.pose === "oops" && <span style={{ color: "var(--link-4)" }}>Oops! Into the pit. Dot will remember that.</span>}
        {view.pose === "think" && <span className="text-muted">Out of moves… try again!</span>}
      </div>
      <p className="mt-1 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
        <span>tries {view.eps.length}</span>
        <span {...rL.props} style={{ color: "var(--link-3)" }}>★ reached {goals.length}</span>
        <span style={{ color: "var(--link-3)" }}>perfect {view.gold}</span>
        <span className="text-muted">shortest route {shortest}</span>
      </p>
      <MovesChart eps={view.eps} shortest={shortest} maxSteps={maxSteps} linkProps={sL.props} on={sL.on} />
    </Frame>
  );
}

/** Bars: moves per try (last 50). Green = reached ★, pink = pit, grey = gave up. Dashed = shortest route. */
function MovesChart({ eps, shortest, maxSteps, linkProps, on }: { eps: Ep[]; shortest: number; maxSteps: number; linkProps: object; on: boolean }) {
  const last = eps.slice(-50);
  const off = eps.length - last.length;
  const Wc = 360;
  const Hc = 96;
  const top = Math.min(maxSteps, Math.max(shortest * 3, ...last.map((e) => e.len), 10));
  const y = (v: number) => Hc - 14 - (Math.min(v, top) / top) * (Hc - 22);
  const bw = (Wc - 30) / 50;
  return (
    <div className="mx-auto mt-2 max-w-lg" {...linkProps}>
      <p className="mb-1 text-xs text-muted">moves per try {eps.length > 50 ? `(tries ${off + 1}–${eps.length})` : ""}: Dot gets faster</p>
      <svg viewBox={`0 0 ${Wc} ${Hc}`} className="w-full" role="img" aria-label={`Moves per try for the last ${last.length} tries. Latest ${last.at(-1)?.len ?? "none"}. Shortest possible ${shortest}.`}>
        <line x1={28} x2={Wc} y1={Hc - 14} y2={Hc - 14} stroke="var(--line)" />
        <text x={24} y={y(top) + 4} fontSize={10} textAnchor="end" fill="var(--muted)" className="font-mono">{top}</text>
        <text x={24} y={Hc - 10} fontSize={10} textAnchor="end" fill="var(--muted)" className="font-mono">0</text>
        {last.map((e, i) => (
          <rect key={off + i} x={30 + i * bw} width={bw * 0.8} y={y(e.len)} height={Hc - 14 - y(e.len)} rx={1} fill={e.end === "goal" ? "var(--link-2)" : e.end === "pit" ? "var(--link-4)" : "var(--muted)"} fillOpacity={on ? 1 : 0.8} />
        ))}
        {Number.isFinite(shortest) && (
          <>
            <line x1={28} x2={Wc} y1={y(shortest)} y2={y(shortest)} stroke="var(--link-3)" strokeDasharray="4 3" />
            <text x={Wc - 2} y={y(shortest) - 3} fontSize={10} textAnchor="end" fill="var(--link-3)">shortest {shortest}</text>
          </>
        )}
        <text x={(Wc + 28) / 2} y={Hc - 1} fontSize={10} textAnchor="middle" fill="var(--muted)">try →</text>
      </svg>
    </div>
  );
}

export const demo: DotGridQuestProps = { map: "quest", showEpsilon: true };
