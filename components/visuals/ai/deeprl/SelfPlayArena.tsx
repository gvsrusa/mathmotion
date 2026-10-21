"use client";
// @visual view
// @height 900
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { GAMES, playGame, type GameLearner } from "@/lib/ml/deeprl";
import { Pills } from "../aiKit";
import { LineChart } from "../training/parts";
import { starPath } from "./parts";

export type SelfPlayArenaProps = {
  /** "rps" (rock–paper–scissors), "rock2" (rock beats scissors for 2 points), "shapley" (Shapley's 1964 game) */
  game?: "rps" | "rock2" | "shapley";
  games?: ("rps" | "rock2" | "shapley")[];
  /** "pg" (softmax policy gradient), "optimistic" (optimistic hedge), "fictitious" (fictitious play) */
  learner?: GameLearner;
  learners?: GameLearner[];
  /** step size η (default 0.1) */
  eta?: number;
  /** Dot's starting mix [rock, paper, scissors] (default [0.7, 0.2, 0.1]) */
  start?: [number, number, number];
  /** the clone's starting mix (default [0.15, 0.15, 0.7]); ignored when `clone` */
  rival?: [number, number, number];
  /** the clone starts exactly where Dot starts (pure self-play) */
  clone?: boolean;
  /** total rounds simulated (default 1500) */
  steps?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "exploit" (how exploitable Dot+clone are now), "exploitAvg" (… their AVERAGE play),
   * "round", "paper" (share of paper in Dot's average play), "rock" (Dot's start share of rock).
   */
  task?: TaskSpec & { on?: "exploit" | "exploitAvg" | "round" | "paper" | "rock" };
};

const S = 320;
// simplex corners: rock (top), paper (bottom left), scissors (bottom right)
const V = [[S / 2, 26], [26, S - 36], [S - 26, S - 36]];
const P = (p: number[]) => [p[0] * V[0][0] + p[1] * V[1][0] + p[2] * V[2][0], p[0] * V[0][1] + p[1] * V[1][1] + p[2] * V[2][1]];
/** point in the triangle → barycentric mix (clamped inside) */
function toMix(x: number, y: number): [number, number, number] {
  const [[x1, y1], [x2, y2], [x3, y3]] = V;
  const d = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3);
  let a = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / d;
  let b = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / d;
  let c = 1 - a - b;
  [a, b, c] = [a, b, c].map((v) => Math.max(0.02, v));
  const t = a + b + c;
  return [a / t, b / t, c / t];
}
const LEARNER_LABEL: Record<GameLearner, string> = { pg: "policy gradient", optimistic: "optimistic", fictitious: "fictitious play" };
const ICONS = ["✊", "✋", "✌️"];

/**
 * SelfPlayArena — Dot plays a matrix game (rock–paper–scissors and friends) against a clone, and both learn at once.
 * The triangle is the space of mixed strategies (corners = always rock / paper / scissors, centre = uniform); orange =
 * Dot's current mix, blue = the clone's, rings = their running averages, ★ = the Nash equilibrium. Drag Dot's start.
 * Learners: softmax policy gradient (cycles and drifts outward, but the AVERAGE converges in zero-sum games),
 * optimistic hedge (the current play itself converges) and fictitious play (best-respond to the opponent's history;
 * its averages converge in zero-sum games but cycle forever in Shapley's game). Chart: exploitability (NashConv) of the
 * current play vs of the average play, log scale. Play / Step / Reset. Reduced motion: Play shows the final picture.
 * Logic: lib/ml/deeprl.ts. Links: "dot" (5 accent), "clone" (1 blue), "avg" (2 green, the rings / average curve),
 * "nash" (3 yellow, the star), "exploit" (4 pink, the exploitability curve).
 */
export function SelfPlayArena({ game: g0 = "rps", games, learner: l0 = "pg", learners, eta = 0.1, start = [0.7, 0.2, 0.1], rival = [0.15, 0.15, 0.7], clone = false, steps = 1500, title, task }: SelfPlayArenaProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [gk, setGk] = useState(g0);
  const [learner, setLearner] = useState<GameLearner>(l0);
  const [x0, setX0] = useState<[number, number, number]>(start);
  const [eta2, setEta] = useState(eta);
  const [t, setT] = useState(reduced ? steps : 0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(8);
  const dL = useLink("dot");
  const cL = useLink("clone");
  const aL = useLink("avg");
  const nL = useLink("nash");
  const eL = useLink("exploit");
  const game = GAMES[gk];
  const y0Key = JSON.stringify(clone ? x0 : rival);
  const run = useMemo(() => playGame(game, learner, x0, JSON.parse(y0Key), steps, eta2), [game, learner, x0, y0Key, steps, eta2]);
  const acc = useRef(0);
  useRaf(playing, (dt) => {
    acc.current += dt * speed * 10;
    const n = Math.floor(acc.current);
    if (n < 1) return;
    acc.current -= n;
    if (t >= steps) return setPlaying(false);
    setT(Math.min(steps, t + n));
  });
  const restart = () => {
    setT(reduced ? steps : 0);
    setPlaying(false);
  };

  const x = run.xs[t];
  const y = run.ys[t];
  const ax = run.ax[t];
  const ay = run.ay[t];
  const trail = (arr: number[][]) => {
    const k = Math.max(1, Math.ceil(t / 400));
    let d = "";
    for (let i = 0; i <= t; i += k) {
      const [px, py] = P(arr[i]);
      d += `${i ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`;
    }
    const [px, py] = P(arr[t]);
    return d + `L${px.toFixed(1)},${py.toFixed(1)}`;
  };
  const drag = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.type !== "pointerdown" && e.buttons !== 1) return;
    const b = e.currentTarget.getBoundingClientRect();
    const mix = toMix(((e.clientX - b.left) / b.width) * S, ((e.clientY - b.top) / b.height) * S);
    setX0(mix);
    restart();
  };
  const nudgeStart = (k: number) => {
    const m = x0.slice() as [number, number, number];
    m[k] += 0.05;
    const tot = m.reduce((s, v) => s + v, 0);
    setX0(toMix(...(P(m.map((v) => v / tot)) as [number, number])));
    restart();
  };
  const ex = run.expl[t];
  const exA = run.explAvg[t];
  const tv: Record<string, number> = { exploit: ex, exploitAvg: exA, round: t, paper: ax[1], rock: x0[0] };
  const done = useTask(task, tv[task?.on ?? "exploitAvg"]);
  const rpsLike = game.actions[0] === "rock";
  const icon = (k: number) => (rpsLike ? ICONS[k] : game.actions[k].toUpperCase());
  const fav = (p: number[]) => icon(p.indexOf(Math.max(...p)));
  const mixText = (p: number[]) => p.map((v, k) => `${Math.round(v * 100)}% ${game.actions[k]}`).join(", ");
  const names = game.actions;
  const [nx, ny] = P(game.nash[0]);
  const desc = `${game.name}, ${LEARNER_LABEL[learner]}, round ${t}. Dot plays ${mixText(x)}; the clone ${mixText(y)}. Dot's average so far ${mixText(ax)}. Exploitability now ${fmt(ex, 3)}, of the averages ${fmt(exA, 3)}.`;
  const gameList = games ?? [g0];
  const learnerList = learners ?? [l0];

  return (
    <Frame
      title={title ?? "Self-play: Dot vs Dot's clone, both learning"}
      desc={desc}
      controls={
        <>
          {gameList.length > 1 && <Pills label="Game" value={gk} options={gameList.map((v) => ({ v, label: GAMES[v].name }))} onChange={(v) => { setGk(v); restart(); }} />}
          {learnerList.length > 1 && <Pills label="Learner" value={learner} options={learnerList.map((v) => ({ v, label: LEARNER_LABEL[v] }))} onChange={(v) => { setLearner(v); restart(); }} />}
          {learner !== "fictitious" && <Slider label="η step" value={eta2} min={0.02} max={0.5} step={0.02} onChange={(v) => { setEta(v); restart(); }} format={(v) => fmt(v, 2)} />}
          <Slider label="speed" value={speed} min={1} max={40} onChange={setSpeed} format={(v) => `${v * 10}/s`} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (reduced ? setT(steps) : t >= steps ? (setT(0), setPlaying(true)) : setPlaying((p) => !p))} />
        <Button onClick={() => { setT((v) => Math.min(steps, v + 1)); }}>Step</Button>
        <Button onClick={() => { setT(steps); announce(`Jumped to round ${steps}. Exploitability of the averages ${fmt(run.explAvg[steps], 3)}.`); }}>⏭ end</Button>
        <Button onClick={restart}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">round {t}/{steps}</span>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-[360px] touch-none select-none" role="group" aria-label="Strategy triangle. Drag to set Dot's starting mix." onPointerDown={drag} onPointerMove={drag}>
            <path d={`M${V[0]}L${V[1]}L${V[2]}Z`} fill="var(--surface-2)" stroke="var(--line)" strokeWidth={1.5} />
            {[0, 1, 2].map((k) => (
              <text key={k} x={V[k][0] + (k === 0 ? 0 : k === 1 ? -4 : 4)} y={V[k][1] + (k === 0 ? -8 : 24)} fontSize={13} textAnchor={k === 0 ? "middle" : k === 1 ? "start" : "end"} fill="var(--ink)">
                {rpsLike ? `${ICONS[k]} ${names[k]}` : `${names[k]}`}
              </text>
            ))}
            <path {...cL.props} d={trail(run.ys)} fill="none" stroke="var(--link-1)" strokeWidth={cL.on ? 2.5 : 1.3} strokeOpacity={0.7} />
            <path {...dL.props} d={trail(run.xs)} fill="none" stroke="var(--accent)" strokeWidth={dL.on ? 2.8 : 1.6} strokeOpacity={0.85} />
            <path {...nL.props} d={starPath(nx, ny, nL.on ? 13 : 10, nL.on ? 5.5 : 4.4)} fill="var(--link-3)" />
            <g {...aL.props}>
              <circle cx={P(ay)[0]} cy={P(ay)[1]} r={aL.on ? 9 : 7} fill="none" stroke="var(--link-1)" strokeWidth={2.5} />
              <circle cx={P(ax)[0]} cy={P(ax)[1]} r={aL.on ? 9 : 7} fill="none" stroke="var(--link-2)" strokeWidth={2.5} />
            </g>
            <circle cx={P(y)[0]} cy={P(y)[1]} r={6} fill="var(--link-1)" stroke="var(--surface)" strokeWidth={2} />
            <g
              role="slider"
              tabIndex={0}
              aria-label="Dot's starting mix (arrow keys add rock, paper or scissors)"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(x0[0] * 100)}
              aria-valuetext={mixText(x0)}
              onKeyDown={(e) => {
                const k = { ArrowUp: 0, ArrowLeft: 1, ArrowRight: 2 }[e.key];
                if (k !== undefined) {
                  e.preventDefault();
                  nudgeStart(k);
                }
              }}
              className="cursor-grab outline-none focus-visible:[&>circle:last-child]:stroke-[var(--ink)]"
            >
              <circle cx={P(x0)[0]} cy={P(x0)[1]} r={14} fill="transparent" />
              <circle cx={P(x0)[0]} cy={P(x0)[1]} r={5} fill="none" stroke="var(--accent)" strokeWidth={2} strokeDasharray="2 2" />
            </g>
            <circle cx={P(x)[0]} cy={P(x)[1]} r={7} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} pointerEvents="none" />
          </svg>
          <p className="mt-1 text-center text-2xl" aria-hidden>
            <span style={{ color: "var(--accent)" }}>Dot {fav(x)}</span> <span className="text-muted">vs</span> <span style={{ color: "var(--link-1)" }}>{fav(y)} clone</span>
          </p>
        </div>
        <div className="min-w-0">
          <LineChart
            series={[
              { label: "current play", pts: run.expl.slice(0, t + 1), color: "var(--link-4)" },
              { label: "average play", pts: run.explAvg.slice(0, t + 1), color: "var(--link-2)" },
            ]}
            xMax={steps}
            log
            yMin={1e-3}
            yMax={4}
            height={190}
            xLabel="round"
            yLabel="exploitable by"
            label={`Exploitability: current ${fmt(ex, 3)}, average ${fmt(exA, 3)}`}
          />
          <p className="mt-2 flex flex-col gap-1 font-mono text-xs">
            <span {...dL.props} style={{ color: "var(--accent)" }}>Dot now: {mixText(x)}</span>
            <span {...aL.props} style={{ color: "var(--link-2)" }}>Dot on average: {mixText(ax)}</span>
            <span {...eL.props} style={{ color: "var(--link-4)" }}>exploitable now {fmt(ex, 3)} · average {fmt(exA, 3)}</span>
          </p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: SelfPlayArenaProps = { games: ["rps", "rock2", "shapley"], learners: ["pg", "optimistic", "fictitious"] };
