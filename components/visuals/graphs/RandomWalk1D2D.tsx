"use client";
// @visual view
// @height 600
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../shared";
import { useSim } from "../probability/useSim";
import { rms, ruinDuration, ruinWinProb, step1D, step2D } from "@/lib/math/stochastic";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type RandomWalk1D2DProps = {
  /** "1d": ±1 steps, paths over time with the ±√n envelope · "2d": drunkards in the plane with a √n circle ·
   *  "ruin": gambler's ruin between 0 and N */
  mode?: "1d" | "2d" | "ruin";
  /** number of walkers (default 200 in 1d, 150 in 2d, 300 games in ruin) */
  walkers?: number;
  /** chance of a +1 step (1d and ruin; default 0.5) */
  p?: number;
  /** gambler's ruin: target N and starting money */
  N?: number;
  startMoney?: number;
  /** show sliders for p (and N, start money in ruin) */
  sliders?: boolean;
  seed?: number;
  title?: string;
  /**
   * on: "steps" (time steps simulated) · "rms" (root-mean-square distance now) · "ratio" (rms ÷ √n) ·
   * "winRate" (ruin: share of finished games that reached N) · "finished" (ruin: games finished).
   */
  task?: TaskSpec & { on?: "steps" | "rms" | "ratio" | "winRate" | "finished" };
};

type State = { n: number; x: Int32Array; y: Int32Array; paths: number[][]; trail: [number, number][]; endT: Int32Array; won: number; lost: number; tSum: number };

const W = 400;
const H = 300;
const SHOW = 24; // paths drawn
const MAXN: Record<string, number> = { "1d": 400, "2d": 1000, ruin: 400 };

/**
 * Many independent random walkers. 1d: each walker steps ±1 every tick; faint lines trace a few paths over time,
 * the histogram on the right shows where all walkers are now, and the orange curves ±√n mark the typical spread
 * (root-mean-square distance grows like √n, not n). 2d: drunkards stagger on a grid; the circle of radius √n holds
 * the typical distance; one walker leaves a trail. ruin: each walker is a gambler with `startMoney` who bets 1 until
 * reaching N or 0; the tally compares with the exact chance (1 − rⁱ)/(1 − rᴺ), r = q/p (i/N when fair).
 * Links: "sqrt" the √n envelope / circle (5), "paths" walkers (1), "hist" the histogram / tally (2).
 */
export function RandomWalk1D2D(props: RandomWalk1D2DProps) {
  const { mode = "1d", p: p0 = 0.5, N: N0 = 10, startMoney = 3, sliders = false } = props;
  const [p, setP] = useState(p0);
  const [N, setN] = useState(N0);
  const [i0, setI0] = useState(Math.max(1, Math.min(startMoney, N0 - 1)));
  const extra = (
    <>
      {sliders && mode !== "2d" && <Slider label="p(+1)" value={p} min={0.3} max={0.7} step={0.01} format={(v) => fmt(v, 2)} onChange={setP} />}
      {sliders && mode === "ruin" && (
        <>
          <Slider
            label="goal N"
            value={N}
            min={4}
            max={30}
            onChange={(v) => {
              setN(v);
              setI0((i) => Math.min(i, v - 1));
            }}
          />
          <Slider label="start i" value={i0} min={1} max={N - 1} onChange={setI0} />
        </>
      )}
    </>
  );
  // a parameter change restarts the simulation (fresh walkers)
  return <Walkers key={`${p}|${N}|${i0}`} {...props} p={p} N={N} i0={i0} extra={extra} />;
}

function Walkers({ mode = "1d", walkers, p, N, i0, seed = 5, title, task, extra }: RandomWalk1D2DProps & { p: number; N: number; i0: number; extra: React.ReactNode }) {
  const Wn = walkers ?? (mode === "2d" ? 150 : mode === "ruin" ? 300 : 200);
  const maxN = MAXN[mode];
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lS = useLink("sqrt");
  const lP = useLink("paths");
  const lH = useLink("hist");

  const sim = useSim<State>({
    seed,
    init: () => {
      const x = new Int32Array(Wn).fill(mode === "ruin" ? i0 : 0);
      return { n: 0, x, y: new Int32Array(Wn), paths: Array.from({ length: Math.min(SHOW, Wn) }, () => [x[0]]), trail: [[0, 0]], endT: new Int32Array(Wn).fill(-1), won: 0, lost: 0, tSum: 0 };
    },
    step: (s, rng) => {
      if (s.n >= maxN) return;
      s.n++;
      for (let w = 0; w < Wn; w++) {
        if (mode === "2d") {
          const [dx, dy] = step2D(rng);
          s.x[w] += dx;
          s.y[w] += dy;
        } else if (mode === "ruin") {
          if (s.endT[w] >= 0) continue;
          s.x[w] += step1D(rng, p);
          if (s.x[w] <= 0 || s.x[w] >= N) {
            s.endT[w] = s.n;
            s.tSum += s.n;
            if (s.x[w] >= N) s.won++;
            else s.lost++;
          }
        } else s.x[w] += step1D(rng, p);
      }
      if (mode === "2d") s.trail.push([s.x[0], s.y[0]]);
      else for (let w = 0; w < s.paths.length; w++) s.paths[w].push(s.x[w]);
    },
  });
  const s = sim.state;
  const n = s.n;
  const dists = useMemo(() => {
    if (mode !== "2d") return s.x;
    const d = new Float64Array(Wn);
    for (let w = 0; w < Wn; w++) d[w] = Math.hypot(s.x[w], s.y[w]);
    return d;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s, n, mode, Wn]);
  const r = rms(dists);
  const finished = s.won + s.lost;
  const winRate = finished ? s.won / finished : NaN;
  const theoryWin = ruinWinProb(i0, N, p);
  const value = task?.on === "rms" ? r : task?.on === "ratio" ? (n ? r / Math.sqrt(n) : NaN) : task?.on === "winRate" ? winRate : task?.on === "finished" ? finished : n;
  const done = useTask(task, value);

  const run = (k: number, rate?: number) => {
    sim.run(Math.min(k, maxN - n), rate);
    if (reduced) announce(`${Math.min(maxN, n + k)} steps.`);
  };

  // ---- drawing ----
  let body: React.ReactNode;
  if (mode === "2d") {
    const R = 22; // lattice units shown from the centre to the edge
    const sc = (H / 2 - 6) / R;
    const cx = W / 2;
    const cy = H / 2;
    const trail = s.trail.map(([a, b], k) => `${k ? "L" : "M"}${(cx + a * sc).toFixed(1)},${(cy - b * sc).toFixed(1)}`).join("");
    body = (
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`2D random walk: ${Wn} walkers after ${n} steps; typical distance ${fmt(r, 1)}, √n = ${fmt(Math.sqrt(n), 1)}.`}>
        <line x1={cx} x2={cx} y1={0} y2={H} stroke="var(--line)" />
        <line x1={0} x2={W} y1={cy} y2={cy} stroke="var(--line)" />
        <path d={trail} fill="none" stroke="var(--link-1)" strokeOpacity={0.7} strokeWidth={1.2} />
        <g {...lP.props}>
          {Array.from({ length: Wn }, (_, w) => (
            <circle key={w} cx={cx + s.x[w] * sc} cy={cy - s.y[w] * sc} r={lP.on ? 3 : 2.2} fill="var(--link-1)" fillOpacity={0.75} />
          ))}
        </g>
        <circle cx={cx} cy={cy} r={Math.sqrt(n) * sc} fill="none" stroke="var(--accent)" strokeWidth={lS.on ? 4 : 2} strokeDasharray="5 4" {...lS.props} />
        <circle cx={cx} cy={cy} r={Math.max(0.1, r) * sc} fill="none" stroke="var(--link-2)" strokeWidth={1.5} />
        <circle cx={cx + s.x[0] * sc} cy={cy - s.y[0] * sc} r={4.5} fill="var(--accent)" />
        <text x={8} y={16} fontSize={13} fill="var(--accent)">
          - - radius √n = {fmt(Math.sqrt(n), 1)}
        </text>
        <text x={8} y={31} fontSize={13} fill="var(--link-2)">
          — rms distance = {fmt(r, 1)}
        </text>
      </svg>
    );
  } else {
    const PW = 310; // plot width; histogram on the right
    const lo = mode === "ruin" ? 0 : -Math.max(12, Math.ceil(3 * Math.sqrt(maxN) * 0.75));
    const hi = mode === "ruin" ? N : -lo;
    const sx = (t: number) => 34 + (t / maxN) * (PW - 34);
    const sy = (v: number) => H - 14 - ((v - lo) / (hi - lo)) * (H - 28);
    const env = (sgn: number) => Array.from({ length: 81 }, (_, k) => (k / 80) * maxN).map((t, k) => `${k ? "L" : "M"}${sx(t).toFixed(1)},${sy(sgn * Math.sqrt(4 * p * (1 - p) * t) + (2 * p - 1) * t).toFixed(1)}`).join("");
    // histogram of current positions
    const bins = new Map<number, number>();
    for (let w = 0; w < Wn; w++) bins.set(s.x[w], (bins.get(s.x[w]) ?? 0) + 1);
    const maxBin = Math.max(1, ...bins.values());
    const bh = Math.max(1, (H - 28) / (hi - lo));
    body = (
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${mode === "ruin" ? "Gambler's ruin" : "1D random walk"}: ${Wn} walkers after ${n} steps; rms distance ${fmt(r, 1)}.`}>
        <line x1={34} x2={PW} y1={sy(mode === "ruin" ? i0 : 0)} y2={sy(mode === "ruin" ? i0 : 0)} stroke="var(--line)" />
        <text x={30} y={sy(mode === "ruin" ? i0 : 0) + 4} fontSize={12} textAnchor="end" fill="var(--muted)">
          {mode === "ruin" ? i0 : 0}
        </text>
        {mode === "ruin" && (
          <>
            <line x1={34} x2={PW} y1={sy(N)} y2={sy(N)} stroke="var(--ok)" strokeWidth={2} />
            <line x1={34} x2={PW} y1={sy(0)} y2={sy(0)} stroke="var(--bad)" strokeWidth={2} />
            <text x={30} y={sy(N) + 4} fontSize={12} textAnchor="end" fill="var(--ok)">
              {N}
            </text>
            <text x={30} y={sy(0) + 4} fontSize={12} textAnchor="end" fill="var(--bad)">
              0
            </text>
          </>
        )}
        <text x={PW} y={H - 2} fontSize={12} textAnchor="end" fill="var(--muted)">
          time n →
        </text>
        <g {...lP.props}>
          {s.paths.map((path, w) => (
            <path
              key={w}
              d={path.map((v, t) => `${t ? "L" : "M"}${sx(t).toFixed(1)},${sy(v).toFixed(1)}`).join("")}
              fill="none"
              stroke={w === 0 ? "var(--accent)" : "var(--link-1)"}
              strokeOpacity={w === 0 ? 0.95 : lP.on ? 0.7 : 0.35}
              strokeWidth={w === 0 ? 1.8 : 1}
            />
          ))}
        </g>
        {mode === "1d" && (
          <g {...lS.props}>
            <path d={env(1)} fill="none" stroke="var(--accent)" strokeWidth={lS.on ? 4 : 2} strokeDasharray="6 4" />
            <path d={env(-1)} fill="none" stroke="var(--accent)" strokeWidth={lS.on ? 4 : 2} strokeDasharray="6 4" />
          </g>
        )}
        <line x1={sx(n)} x2={sx(n)} y1={14} y2={H - 14} stroke="var(--ink)" strokeOpacity={0.4} />
        <g {...lH.props}>
          {[...bins].map(([v, c]) => (
            <rect key={v} x={PW + 6} y={sy(v) - bh / 2} width={((W - PW - 10) * c) / maxBin} height={Math.max(1, bh - 0.5)} fill="var(--link-2)" fillOpacity={lH.on ? 1 : 0.75} />
          ))}
        </g>
      </svg>
    );
  }

  const stats =
    mode === "ruin"
      ? `${finished} of ${Wn} games over · reached ${N}: ${finished ? fmt(100 * winRate, 1) : "—"}% (theory ${fmt(100 * theoryWin, 1)}%) · mean length ${finished ? fmt(s.tSum / finished, 1) : "—"} (theory ${fmt(ruinDuration(i0, N, p), 1)})`
      : `n = ${n} · rms distance ${fmt(r, 2)} · √n = ${fmt(Math.sqrt(n), 2)}${n ? ` · ratio ${fmt(r / Math.sqrt(n), 2)}` : ""}`;

  return (
    <Frame
      title={title ?? (mode === "2d" ? "Drunkard's walk" : mode === "ruin" ? "Gambler's ruin" : "Random walk on a line")}
      desc={`${Wn} walkers. ${stats}.`}
      controls={
        <>
          <div className="flex flex-wrap items-center gap-2">
            <PlayButton playing={sim.running} onToggle={() => (sim.running ? sim.stop() : run(maxN, 40))} />
            <Button onClick={() => run(1)}>+1 step</Button>
            <Button onClick={() => run(100)}>+100</Button>
            <Button onClick={() => run(maxN)}>to n = {maxN}</Button>
            <Button onClick={() => sim.reset()}>↺ reset</Button>
            <Button onClick={() => sim.reset(sim.seed + 1)}>new seed</Button>
          </div>
          {extra}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 font-mono text-sm tabular-nums" aria-live="off">
        {stats}
      </p>
      {body}
    </Frame>
  );
}

export const demo: RandomWalk1D2DProps = { mode: "1d", sliders: true };
