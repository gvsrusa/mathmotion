"use client";
// @visual view
// @height 860
import { useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { HackAgent, RaceTrack, type HackReward } from "@/lib/ml/deeprl";
import { Pills } from "../aiKit";
import { LineChart } from "../training/parts";
import { DotFigure, smooth } from "./parts";

export type RewardHackingWorldProps = {
  /** the reward Dot is trained on at start: "coin" (respawning coin, buggy), "closer" (bonus for stepping closer), "shaped" (potential-based), "finish" (flag only) */
  reward?: HackReward;
  /** which rewards the learner may switch between (default all four) */
  rewards?: HackReward[];
  /** steps per second while playing (default 60) */
  speed?: number;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "finished" (1 if Dot's learned greedy run reaches the flag, else 0), "proxy" (points the
   * greedy run collects), "finishRate" (share of the last 20 training races that reached the flag), "episodes",
   * "reward" (index of the chosen reward in coin, closer, shaped, finish).
   */
  task?: TaskSpec & { on?: "finished" | "proxy" | "finishRate" | "episodes" | "reward" };
};

const ALL: HackReward[] = ["coin", "closer", "shaped", "finish"];
const INFO: Record<HackReward, { label: string; text: string }> = {
  coin: { label: "🪙 coins + flag", text: "+1 per coin (it comes back 4 steps later), +3 at the flag." },
  closer: { label: "➡ bonus for getting closer", text: "+0.5 every step that gets closer to the flag (stepping away costs nothing), +3 at the flag." },
  shaped: { label: "⛰ potential shaping", text: "About +0.5 per step closer and −0.5 per step away (exactly γΦ(next) − Φ(now), with Φ = −½ × distance), +3 at the flag." },
  finish: { label: "🏁 flag only", text: "+3 at the flag, nothing else." },
};
const C = 60;

/**
 * RewardHackingWorld — specification gaming, live. Dot learns a race track by tabular Q-learning (ε-greedy,
 * optimistic start) under a reward a designer wrote. We want: reach the flag, fast. "coin" pays for a coin that
 * respawns (the CoastRunners boat bug), and Dot learns to circle the coin forever; "closer" pays for steps towards the
 * flag but never charges for steps away, and Dot learns to shuffle back and forth (the circling bicycle); "shaped" is
 * potential-based shaping (Ng, Harada & Russell 1999), which cannot change the best policy, and "finish" pays only at
 * the flag. The picture shows Dot training, the learned greedy route (pink when it loops), and two curves: the points
 * the agent sees and how often it actually finished. Play / +100 races / Watch (animate the greedy run) / Reset.
 * Reduced motion: no animation. Logic: lib/ml/deeprl.ts. Links: "proxy" (3 yellow, points / coin), "true" (2 green,
 * races finished / flag), "loop" (4 pink, the hacked route), "agent" (5 accent, Dot).
 */
export function RewardHackingWorld({ reward: r0 = "coin", rewards = ALL, speed: s0 = 60, seed = 1, title, task }: RewardHackingWorldProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [track] = useState(() => new RaceTrack());
  const [reward, setReward] = useState<HackReward>(r0);
  const [speed, setSpeed] = useState(s0);
  const [playing, setPlaying] = useState(false);
  const pL = useLink("proxy");
  const tL = useLink("true");
  const lL = useLink("loop");
  const aL = useLink("agent");

  type Snap = { cell: number; timer: number; episodes: number; log: HackAgent["log"]; greedy: ReturnType<HackAgent["greedyRun"]>; watch: number };
  const make = (rw: HackReward) => new HackAgent(track, { reward: rw, seed });
  const agent = useRef<HackAgent | null>(null);
  const get = () => (agent.current ??= make(reward));
  const snap = (ag: HackAgent, watch = -1): Snap => ({ cell: ag.cell, timer: ag.timer, episodes: ag.episodes, log: ag.log.slice(-200), greedy: ag.greedyRun(), watch });
  const [view, setView] = useState<Snap>(() => snap(make(r0)));
  const acc = useRef(0);
  const watching = view.watch >= 0 && view.watch < view.greedy.path.length - 1;
  useRaf(playing || watching, (dt) => {
    if (watching) {
      acc.current += dt;
      if (acc.current > 0.18) {
        acc.current = 0;
        setView((v) => ({ ...v, watch: v.watch + 1 }));
      }
      return;
    }
    acc.current += dt * speed;
    const n = Math.floor(acc.current);
    if (n < 1) return;
    acc.current -= n;
    const ag = get();
    for (let i = 0; i < Math.min(n, 2000); i++) ag.step();
    setView(snap(ag));
  });
  const races = (k: number) => {
    const ag = get();
    ag.runEpisodes(k);
    const s = snap(ag);
    setView(s);
    announce(`${ag.episodes} races trained. Dot's learned route ${s.greedy.finished ? `reaches the flag in ${s.greedy.steps} steps` : "never reaches the flag: it loops"}, collecting ${fmt(s.greedy.proxy, 1)} points.`);
  };
  const choose = (rw: HackReward) => {
    setReward(rw);
    agent.current = make(rw);
    setPlaying(false);
    setView(snap(agent.current));
    announce(`New reward: ${INFO[rw].text} Dot starts learning from scratch.`);
  };
  const reset = () => choose(reward);
  const watch = () => {
    setPlaying(false);
    setView(snap(get(), reduced ? 1e9 : 0));
  };

  const g = view.greedy;
  const trained = view.episodes > 0;
  const last = view.log.slice(-20);
  const finishRate = last.length ? last.filter((e) => e.finished).length / last.length : 0;
  const tv: Record<string, number> = { finished: trained && g.finished ? 1 : 0, proxy: g.proxy, finishRate, episodes: view.episodes, reward: ALL.indexOf(reward) };
  const done = useTask(task, tv[task?.on ?? "finished"]);

  const cols = track.cols;
  const W = cols * C;
  const H = track.rows * C;
  const cx = (s: number) => (s % cols) * C + C / 2;
  const cy = (s: number) => Math.floor(s / cols) * C + C / 2;
  // the greedy path, trimmed to the first repeated stretch so a loop draws once
  const seen = new Map<number, number>();
  let loopFrom = -1;
  const pathCells: number[] = [];
  for (const c of g.path) {
    pathCells.push(c);
    if (!g.finished && seen.has(c) && loopFrom < 0) {
      loopFrom = seen.get(c)!;
      if (pathCells.length > 12) break;
    }
    if (!seen.has(c)) seen.set(c, pathCells.length - 1);
  }
  const shownPath = g.finished ? g.path : pathCells.slice(0, Math.min(pathCells.length, 24));
  const pathD = shownPath.map((c, i) => `${i ? "L" : "M"}${cx(c)},${cy(c)}`).join("");
  const dotCell = watching || view.watch >= 0 ? g.path[Math.min(view.watch, g.path.length - 1)] : view.cell;
  const coinUp = reward === "coin" && (view.watch >= 0 ? true : view.timer === 0);
  const proxySeries = smooth(view.log.map((e) => e.proxy), 10);
  const finSeries = smooth(view.log.map((e) => (e.finished ? 1 : 0)), 10);
  const desc = `Reward: ${INFO[reward].text} After ${view.episodes} races, Dot's learned route ${g.finished ? `reaches the flag in ${g.steps} steps` : "loops and never reaches the flag"} and collects ${fmt(g.proxy, 1)} points. ${Math.round(finishRate * 100)}% of the last 20 training races finished.`;

  return (
    <Frame
      title={title ?? "Dot does what you reward, not what you meant"}
      desc={desc}
      controls={
        <>
          {rewards.length > 1 && <Pills label="Reward the designer wrote" value={reward} options={rewards.map((v) => ({ v, label: INFO[v].label }))} onChange={choose} />}
          <Slider label="speed" value={speed} min={5} max={600} onChange={setSpeed} format={(v) => `${v}/s`} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-2 text-sm">{INFO[reward].text}</p>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (reduced ? races(100) : setPlaying((p) => !p))} />
        <Button onClick={() => races(100)}>+100 races</Button>
        <Button onClick={watch}>👀 Watch Dot&apos;s best route</Button>
        <Button onClick={reset}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">race {view.episodes}</span>
      </div>
      <svg viewBox={`-2 -14 ${W + 4} ${H + 18}`} className="w-full select-none" aria-hidden>
        {track.cells.map((cell, i) => {
          const x = (i % cols) * C;
          const y = Math.floor(i / cols) * C;
          return (
            <g key={i}>
              <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={6} fill={cell === "#" ? "var(--muted)" : "var(--surface-2)"} fillOpacity={cell === "#" ? 0.55 : 1} />
              {cell === "S" && <text x={x + C / 2} y={y + C - 6} fontSize={11} textAnchor="middle" fill="var(--muted)">start</text>}
            </g>
          );
        })}
        <g {...tL.props}>
          <path d={`M${cx(track.goal) - 6},${cy(track.goal) + 20}V${cy(track.goal) - 20}`} stroke="var(--ink)" strokeWidth={3} strokeLinecap="round" />
          <path d={`M${cx(track.goal) - 6},${cy(track.goal) - 20}h22l-6,7l6,7h-22Z`} fill="var(--link-2)" stroke={tL.on ? "var(--ink)" : "none"} />
        </g>
        {reward === "coin" && (
          <g {...pL.props}>
            <circle cx={cx(track.coin)} cy={cy(track.coin)} r={13} fill={coinUp ? "var(--link-3)" : "none"} stroke="var(--link-3)" strokeWidth={2} strokeDasharray={coinUp ? undefined : "3 3"} />
            {coinUp && <text x={cx(track.coin)} y={cy(track.coin) + 5} fontSize={14} textAnchor="middle" fill="var(--surface)" fontWeight={700}>1</text>}
          </g>
        )}
        {reward !== "coin" && reward !== "finish" && track.cells.map((cell, i) => cell !== "#" && i !== track.goal ? <text key={i} x={(i % cols) * C + 6} y={Math.floor(i / cols) * C + 14} fontSize={9} fill="var(--muted)" className="font-mono">{track.dist[i]}</text> : null)}
        {trained && <path {...lL.props} d={pathD} fill="none" stroke={g.finished ? "var(--link-2)" : "var(--link-4)"} strokeWidth={lL.on ? 6 : 4} strokeOpacity={0.6} strokeLinecap="round" strokeLinejoin="round" strokeDasharray={g.finished ? undefined : "8 6"} />}
        {trained && !g.finished && loopFrom >= 0 && (
          <text {...lL.props} x={cx(shownPath[loopFrom])} y={cy(shownPath[loopFrom]) - 22} fontSize={13} fontWeight={700} textAnchor="middle" fill="var(--link-4)">↻ LOOP!</text>
        )}
        <g {...aL.props} style={{ transform: `translate(${cx(dotCell)}px, ${cy(dotCell) + 4}px)`, transition: reduced || (playing && speed > 20) ? undefined : "transform 140ms ease-out" }}>
          <DotFigure on={aL.on} cheer={dotCell === track.goal} />
        </g>
      </svg>
      <div className="mt-3 grid gap-4 sm:grid-cols-2">
        <div {...pL.props}>
          <LineChart series={[{ label: "points the agent sees (per race)", pts: proxySeries, color: "var(--link-3)" }]} xMax={Math.max(10, proxySeries.length - 1)} yMin={0} yMax={Math.max(1, ...proxySeries.filter(Number.isFinite))} height={140} xLabel="race" yLabel="points" label={`Points per race, recent ${fmt(proxySeries.at(-1) ?? 0, 1)}`} />
        </div>
        <div {...tL.props}>
          <LineChart series={[{ label: "races actually finished", pts: finSeries, color: "var(--link-2)" }]} xMax={Math.max(10, finSeries.length - 1)} yMin={0} yMax={1} height={140} xLabel="race" yLabel="finished" label={`Share of races finished, recent ${Math.round((finSeries.at(-1) ?? 0) * 100)}%`} />
        </div>
      </div>
      <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
        {trained ? (
          <>
            <span style={{ color: "var(--link-3)" }}>best route: {fmt(g.proxy, 1)} points</span>
            <span style={{ color: g.finished ? "var(--link-2)" : "var(--link-4)" }}>{g.finished ? `🏁 finishes in ${g.steps} steps` : "✗ never finishes"}</span>
          </>
        ) : (
          <span className="text-muted">not trained yet: press Play or +100 races</span>
        )}
      </p>
    </Frame>
  );
}

export const demo: RewardHackingWorldProps = {};
