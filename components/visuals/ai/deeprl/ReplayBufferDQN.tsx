"use client";
// @visual view
// @height 900
import { useEffect, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { BEAM_ACTIONS, DQNAgent, beamQGrid } from "@/lib/ml/deeprl";
import { Heatmap } from "../aiKit";
import { LineChart } from "../training/parts";
import { DotFigure, smooth, tailMean } from "./parts";

export type ReplayBufferDQNProps = {
  /** learn from random mini-batches of the replay memory (default true); false = learn from the newest moment only */
  replay?: boolean;
  /** bootstrap from a frozen target network (default true); false = chase its own moving guesses */
  target?: boolean;
  /** offer the replay / target toggles (default true) */
  toggles?: boolean;
  /** environment ticks per animation frame at start (default 4) */
  speed?: number;
  seed?: number;
  autoplay?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "balanced" (mean steps balanced over the last 10 games, max 200), "episodes", "steps",
   * "qCentre" (largest Q-value at the centre state x = 0, v = 0; true values lie in [−1, 0]), "buffer" (memories stored).
   */
  task?: TaskSpec & { on?: "balanced" | "episodes" | "steps" | "qCentre" | "buffer" };
};

const N = 32; // Q-map resolution
const VMAX = 2;
const SHOW_MEM = 160; // replay memories drawn on the map

type Snap = {
  x: number; v: number; a: number; steps: number; episodes: number; eps: number; lengths: number[]; loss: number;
  size: number; updates: number; qc: number; grid: Float32Array | null; act: Uint8Array | null; mem: [number, number, number][]; batch: [number, number][];
};

/**
 * ReplayBufferDQN — Dot balances a ball on a tilting beam and a small neural network (2 → 24 → 24 → 3, ReLU, Adam)
 * learns Q(state, action) for the three moves (tilt left, level, tilt right) by Deep Q-learning, live in the page.
 * Top: the beam, the ball and Dot's tilt. Middle: the learned map of how safe each state (position × velocity) is,
 * V = max_a Q (orange = safe, blue = about to fall), greedy-action arrows, a sample of the replay memory (dots) with
 * the current mini-batch ringed, and the ball's current state. Bottom: steps balanced per game. Toggles break DQN on
 * purpose: replay off (learn only from the newest moment) and target network off (bootstrap from a moving target —
 * the Q-values run away). Play / +2000 steps / Reset; speed = ticks per frame. Reduced motion: Play jumps 3000 steps.
 * Logic: lib/ml/deeprl.ts. Links: "q" (5 accent, the Q-map), "buffer" (1 blue, memories), "target" (2 green, the
 * target-network toggle / Q readout), "td" (4 pink, TD-loss readout), "reward" (3 yellow, the beam ends where −1 is paid).
 */
export function ReplayBufferDQN({ replay: r0 = true, target: t0 = true, toggles = true, speed: s0 = 4, seed = 1, autoplay = false, title, task }: ReplayBufferDQNProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [replay, setReplay] = useState(r0);
  const [target, setTarget] = useState(t0);
  const [speed, setSpeed] = useState(s0);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const qL = useLink("q");
  const bL = useLink("buffer");
  const tL = useLink("target");
  const dL = useLink("td");
  const rL = useLink("reward");

  const make = () => new DQNAgent({ replay, target, seed });
  const snap = (ag: DQNAgent, withGrid: boolean, prev?: Snap, a = 1): Snap => {
    const g = withGrid ? beamQGrid(ag.net, N, VMAX) : null;
    const mem: [number, number, number][] = [];
    const stride = Math.max(1, Math.floor(ag.size / SHOW_MEM));
    for (let i = 0; i < ag.size && mem.length < SHOW_MEM; i += stride) mem.push(ag.stored(i));
    const q = ag.q(0, 0);
    return {
      x: ag.s.x, v: ag.s.v, a, steps: ag.steps, episodes: ag.episodes, eps: ag.epsilon, lengths: ag.lengths.slice(-150), loss: ag.lastLoss,
      size: ag.size, updates: ag.updates, qc: Math.max(q[0], q[1], q[2]), grid: g ? g.V.map((v) => Math.max(-1, Math.min(1, 1 + 2 * v))) : prev?.grid ?? null,
      act: g ? g.act : prev?.act ?? null, mem, batch: ag.lastBatch.slice(0, 32).map((i) => { const s = ag.stored(i); return [s[0], s[1]]; }),
    };
  };
  const agent = useRef<DQNAgent | null>(null);
  const lastA = useRef(1);
  const frames = useRef(0);
  const [view, setView] = useState<Snap>(() => snap(make(), true));
  const get = () => (agent.current ??= make());
  useEffect(() => {
    agent.current = make();
    setView(snap(agent.current, true));
  }, [replay, target, seed]); // eslint-disable-line react-hooks/exhaustive-deps

  const run = (n: number, budgetMs = 7) => {
    const ag = get();
    const t = performance.now();
    for (let i = 0; i < n; i++) {
      lastA.current = ag.step().a;
      if (performance.now() - t > budgetMs) break;
    }
  };
  useRaf(playing, () => {
    run(speed);
    frames.current++;
    const a = lastA.current;
    const g = frames.current % 8 === 0;
    setView((p) => snap(get(), g, p, a));
  });
  const jump = (n: number) => {
    run(n, 4000);
    const ag = get();
    setView(snap(ag, true));
    announce(`${ag.steps} steps, ${ag.episodes} games. Recent games balanced ${Math.round(ag.recentLength())} steps on average.`);
  };
  const reset = () => {
    agent.current = make();
    setPlaying(false);
    setView(snap(agent.current, true));
  };

  const balanced = tailMean(view.lengths, 10);
  const tv: Record<string, number> = { balanced: Number.isFinite(balanced) ? balanced : 0, episodes: view.episodes, steps: view.steps, qCentre: view.qc, buffer: view.size };
  const done = useTask(task, tv[task?.on ?? "balanced"]);
  const crazy = view.qc > 1.5 || view.qc < -3;

  // beam scene
  const BW = 400;
  const tilt = BEAM_ACTIONS[view.a] * 7; // degrees, positive = right end down
  const bx = (x: number) => 200 + x * 160;
  const ballX = bx(Math.max(-1.15, Math.min(1.15, view.x)));
  // map coordinates
  const mx = (x: number) => ((x + 1) / 2) * 300;
  const my = (v: number) => ((VMAX - v) / (2 * VMAX)) * 300;
  const desc = `Deep Q-network balancing a ball. ${view.steps} steps, ${view.episodes} games, ε ${fmt(view.eps, 2)}. Recent games last ${Math.round(tv.balanced)} of 200 steps. Replay ${replay ? "on" : "off"}, target network ${target ? "on" : "off"}. Q at the centre ${fmt(view.qc, 2)}.`;

  return (
    <Frame
      title={title ?? "Dot learns to balance: a neural net guesses Q, a memory replays the past"}
      desc={desc}
      controls={
        <>
          <Slider label="speed" value={speed} min={1} max={60} onChange={setSpeed} format={(v) => `${v}×`} />
          {toggles && (
            <div className="flex flex-wrap gap-2">
              <span {...bL.props}><Button pressed={replay} onClick={() => setReplay((v) => !v)}>replay memory {replay ? "on" : "off"}</Button></span>
              <span {...tL.props}><Button pressed={target} onClick={() => setTarget((v) => !v)}>target network {target ? "on" : "off"}</Button></span>
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (reduced ? jump(3000) : setPlaying((p) => !p))} />
        <Button onClick={() => jump(2000)}>+2000 steps</Button>
        <Button onClick={reset}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">game {view.episodes + 1} · step {view.steps} · ε {fmt(view.eps, 2)}</span>
      </div>
      <svg viewBox={`0 0 ${BW} 150`} className="mx-auto w-full max-w-xl" aria-hidden>
        <defs>
          <linearGradient id="dqn-fade" x1="0" x2="1">
            <stop offset="0" stopColor="var(--link-3)" stopOpacity={0.5} />
            <stop offset="0.12" stopColor="var(--link-3)" stopOpacity={0} />
            <stop offset="0.88" stopColor="var(--link-3)" stopOpacity={0} />
            <stop offset="1" stopColor="var(--link-3)" stopOpacity={0.5} />
          </linearGradient>
        </defs>
        <g style={{ transform: `rotate(${tilt}deg)`, transformOrigin: "200px 100px", transition: reduced ? undefined : "transform 90ms linear" }}>
          <rect {...rL.props} x={bx(-1) - 4} y={98} width={328} height={10} rx={5} fill="url(#dqn-fade)" stroke={rL.on ? "var(--link-3)" : "none"} />
          <path d={`M${bx(-1)},100 Q200,92 ${bx(1)},100`} stroke="var(--ink)" strokeWidth={4} fill="none" strokeLinecap="round" />
          <circle cx={ballX} cy={100 - 11 - (1 - ((view.x) ** 2)) * 4} r={10} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        </g>
        <path d="M188,140 L200,104 L212,140Z" fill="var(--muted)" fillOpacity={0.5} />
        <g transform={`translate(${tilt > 0 ? 330 : tilt < 0 ? 70 : 350} 118)`}>
          <DotFigure scale={0.9} cheer={view.a === 1} />
        </g>
        <text x={200} y={22} textAnchor="middle" fontSize={13} fill="var(--muted)">
          {view.a === 0 ? "◀ tilt left" : view.a === 2 ? "tilt right ▶" : "hold level"}
        </text>
        <text x={14} y={22} fontSize={12} fill="var(--link-3)">fall: −1</text>
        <text x={386} y={22} fontSize={12} textAnchor="end" fill="var(--link-3)">fall: −1</text>
      </svg>
      <div className="mt-2 grid gap-4 sm:grid-cols-2">
        <div>
          <p className="mb-1 text-xs text-muted">How safe each state looks to the network: V = max Q (orange safe, blue doomed)</p>
          <div {...qL.props} className="relative mx-auto aspect-square w-full max-w-[320px] overflow-hidden rounded-lg border border-line" style={{ outline: qL.on ? "2px solid var(--accent)" : undefined }}>
            <Heatmap grid={view.grid} n={N} mode="regression" strength={view.updates ? 0.75 : 0.18} className="absolute inset-0 h-full w-full" />
            {!view.updates && <p className="absolute inset-x-0 top-1/3 text-center text-sm font-semibold text-ink">not trained yet: a random guess</p>}
            <svg viewBox="0 0 300 300" className="absolute inset-0 h-full w-full" aria-hidden>
              <path d="M150,0V300M0,150H300" stroke="var(--ink)" strokeOpacity={0.2} />
              {view.act && Array.from({ length: 64 }, (_, k) => {
                const i = k % 8;
                const j = Math.floor(k / 8);
                const a = view.act![Math.floor((j + 0.5) * (N / 8)) * N + Math.floor((i + 0.5) * (N / 8))];
                const cx = (i + 0.5) * 37.5;
                const cy = (j + 0.5) * 37.5;
                return a === 1 ? <circle key={k} cx={cx} cy={cy} r={2} fill="var(--ink)" fillOpacity={0.45} /> : <path key={k} d={a === 2 ? `M${cx - 6},${cy}h12m-4,-4l4,4l-4,4` : `M${cx + 6},${cy}h-12m4,-4l-4,4l4,4`} stroke="var(--ink)" strokeOpacity={0.5} strokeWidth={1.5} fill="none" />;
              })}
              <g {...bL.props}>
                {view.mem.map(([x, v], k) => <circle key={k} cx={mx(x)} cy={my(Math.max(-VMAX, Math.min(VMAX, v)))} r={bL.on ? 2.6 : 1.8} fill="var(--link-1)" fillOpacity={0.7} />)}
                {view.batch.map(([x, v], k) => <circle key={`b${k}`} cx={mx(x)} cy={my(Math.max(-VMAX, Math.min(VMAX, v)))} r={4} fill="none" stroke="var(--link-1)" strokeWidth={1.4} />)}
              </g>
              <circle cx={mx(Math.max(-1, Math.min(1, view.x)))} cy={my(Math.max(-VMAX, Math.min(VMAX, view.v)))} r={7} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
              <text x={296} y={145} fontSize={11} textAnchor="end" fill="var(--ink)" fillOpacity={0.7}>position →</text>
              <text x={154} y={12} fontSize={11} fill="var(--ink)" fillOpacity={0.7}>↑ speed right</text>
            </svg>
          </div>
        </div>
        <div className="min-w-0">
          <LineChart
            series={[
              { label: "steps balanced per game", pts: view.lengths, color: "var(--muted)", width: 1 },
              { label: "average of 10", pts: smooth(view.lengths, 10), color: "var(--accent)" },
            ]}
            xMax={Math.max(10, view.lengths.length - 1)}
            yMin={0}
            yMax={200}
            xLabel="game"
            yLabel="steps"
            label={`Steps balanced in the last ${view.lengths.length} games; recent average ${Math.round(tv.balanced)}`}
          />
          <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
            <span style={{ color: "var(--accent)" }}>balanced {Math.round(tv.balanced)}/200</span>
            <span {...bL.props} style={{ color: "var(--link-1)" }}>memories {view.size}</span>
            <span {...dL.props} style={{ color: "var(--link-4)" }}>TD loss {fmt(view.loss, 4)}</span>
            <span {...tL.props} style={{ color: crazy ? "var(--bad)" : "var(--link-2)" }}>Q(centre) {Math.abs(view.qc) > 1e4 ? view.qc.toExponential(1) : fmt(view.qc, 2)}</span>
          </p>
          {crazy && <p className="mt-1 text-xs" style={{ color: "var(--bad)" }}>Q should stay between −1 and 0. It is chasing its own guesses and running away.</p>}
        </div>
      </div>
    </Frame>
  );
}

export const demo: ReplayBufferDQNProps = { speed: 6 };
