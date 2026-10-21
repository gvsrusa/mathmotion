"use client";
// @visual view
// @height 880
import { useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { EXPLORE_MAPS, ExplorerAgent, type ExploreKind } from "@/lib/ml/deeprl";
import { Pills } from "../aiKit";
import { LineChart } from "../training/parts";
import { DotFigure, pct, starPath } from "./parts";

export type CuriosityCoverageProps = {
  /** which explorer's map is shown first (default "curiosity") */
  kind?: ExploreKind;
  /** start with the noisy TV switched on (default false) */
  tv?: boolean;
  /** offer the TV toggle (default true) */
  tvToggle?: boolean;
  /** bonus weight β (default 1) */
  beta?: number;
  /** steps per second at start (default 30) */
  speed?: number;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "coverage" (fraction of floor the SHOWN explorer has visited), "steps", "tvShare" (fraction
   * of the shown explorer's steps spent on the TV), "found" (treasures found by the shown explorer), "kind" (0 random,
   * 1 count, 2 curiosity — the explorer being shown).
   */
  task?: TaskSpec & { on?: "coverage" | "steps" | "tvShare" | "found" | "kind" };
};

const KINDS: { v: ExploreKind; label: string; color: string }[] = [
  { v: "random", label: "🎲 random", color: "var(--muted)" },
  { v: "count", label: "👣 count bonus", color: "var(--link-1)" },
  { v: "curiosity", label: "🔮 curiosity", color: "var(--accent)" },
];
const C = 30;
const MAP = EXPLORE_MAPS.rooms;

/**
 * CuriosityCoverage — three Dots explore the same dark maze at once, with no reward until a far treasure (★):
 * a random walker, a count-bonus explorer (reward 1/√visits for reaching a cell) and a curious one (reward = surprise
 * of its own learned forward model, 1 − p̂(what I see next | where I am, what I do), after Pathak et al. 2017). The map
 * shows the chosen Dot's visits as light (fog = never seen); the chart races all three by coverage. Switch on the noisy
 * TV (📺, a corner that shows a random picture every time you stand on it): its next picture can never be predicted,
 * so the curious Dot gets hooked while the counter, which counts places rather than pictures, moves on.
 * Play / +500 steps / Reset; speed. Reduced motion: Play jumps 1000 steps. Logic: lib/ml/deeprl.ts.
 * Links: "visits" (5 accent, the lit cells), "bonus" (2 green, the bonus readout), "tv" (4 pink, the TV),
 * "coverage" (1 blue, the chart), "treasure" (3 yellow, the star).
 */
export function CuriosityCoverage({ kind: k0 = "curiosity", tv: tv0 = false, tvToggle = true, beta = 1, speed: s0 = 30, seed = 1, title, task }: CuriosityCoverageProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [kind, setKind] = useState<ExploreKind>(k0);
  const [tv, setTv] = useState(tv0);
  const [speed, setSpeed] = useState(s0);
  const [playing, setPlaying] = useState(false);
  const vL = useLink("visits");
  const bL = useLink("bonus");
  const tL = useLink("tv");
  const cL = useLink("coverage");
  const gL = useLink("treasure");

  const make = (withTv: boolean) => Object.fromEntries(KINDS.map(({ v }) => [v, new ExplorerAgent(MAP, { kind: v, tv: withTv, beta, seed })])) as Record<ExploreKind, ExplorerAgent>;
  const agents = useRef<Record<ExploreKind, ExplorerAgent> | null>(null);
  const get = () => (agents.current ??= make(tv));
  type Snap = { N: Uint32Array; s: number; steps: number; found: number; first: number; tvSteps: number; r: number; cov: number; curves: Record<ExploreKind, number[]> };
  const snap = (all: Record<ExploreKind, ExplorerAgent>, k: ExploreKind): Snap => {
    const a = all[k];
    return {
      N: a.N.slice(), s: a.s, steps: a.steps, found: a.found, first: a.firstFound, tvSteps: a.tvSteps, r: a.lastR, cov: a.coverageNow(),
      curves: { random: [0, ...all.random.coverage], count: [0, ...all.count.coverage], curiosity: [0, ...all.curiosity.coverage] },
    };
  };
  const [view, setView] = useState<Snap>(() => snap(make(tv0), k0));
  const acc = useRef(0);
  const advance = (n: number, k = kind) => {
    const all = get();
    for (let i = 0; i < n; i++) for (const { v } of KINDS) all[v].step();
    setView(snap(all, k));
  };
  useRaf(playing, (dt) => {
    acc.current += dt * speed;
    const n = Math.floor(acc.current);
    if (n < 1) return;
    acc.current -= n;
    advance(Math.min(n, 400));
  });
  const reset = (withTv = tv) => {
    agents.current = make(withTv);
    setPlaying(false);
    setView(snap(agents.current, kind));
  };
  const pick = (k: ExploreKind) => {
    setKind(k);
    setView(snap(get(), k));
  };

  const rows = MAP.length;
  const cols = MAP[0].length;
  const tvShare = view.steps ? view.tvSteps / view.steps : 0;
  const tvv: Record<string, number> = { coverage: view.cov, steps: view.steps, tvShare, found: view.found, kind: KINDS.findIndex((k) => k.v === kind) };
  const done = useTask(task, tvv[task?.on ?? "coverage"]);
  const maxN = Math.max(1, ...Array.from(view.N));
  const tvCell = MAP.join("").indexOf("T");
  const label = KINDS.find((k) => k.v === kind)!.label;
  const desc = `${label.slice(3)} explorer, ${view.steps} steps: ${pct(view.cov)} of the maze seen, treasure found ${view.found} times${tv ? `, ${pct(tvShare)} of its time spent at the noisy TV` : ""}. Coverage: random ${pct(view.curves.random.at(-1)!)}, count ${pct(view.curves.count.at(-1)!)}, curiosity ${pct(view.curves.curiosity.at(-1)!)}.`;

  return (
    <Frame
      title={title ?? "Three explorers, one dark maze: who sees the most?"}
      desc={desc}
      controls={
        <>
          <Pills label="Show" value={kind} options={KINDS.map(({ v, label }) => ({ v, label }))} onChange={pick} />
          <Slider label="speed" value={speed} min={2} max={300} onChange={setSpeed} format={(v) => `${v}/s`} />
          {tvToggle && <span {...tL.props}><Button pressed={tv} onClick={() => { setTv(!tv); reset(!tv); announce(`Noisy TV ${!tv ? "on" : "off"}. All explorers restart.`); }}>📺 noisy TV {tv ? "on" : "off"}</Button></span>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (reduced ? advance(1000) : setPlaying((p) => !p))} />
        <Button onClick={() => advance(500)}>+500 steps</Button>
        <Button onClick={() => reset()}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">step {view.steps}</span>
      </div>
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <svg viewBox={`-1 -1 ${cols * C + 2} ${rows * C + 2}`} className="w-full" aria-hidden>
          <rect x={-1} y={-1} width={cols * C + 2} height={rows * C + 2} rx={6} fill="var(--ink)" fillOpacity={0.06} />
          {MAP.join("").split("").map((cell, i) => {
            const x = (i % cols) * C;
            const y = Math.floor(i / cols) * C;
            if (cell === "#") return <rect key={i} x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={3} fill="var(--muted)" fillOpacity={0.6} />;
            const n = view.N[i];
            const light = n ? 0.15 + 0.75 * (Math.log1p(n) / Math.log1p(maxN)) : 0;
            return (
              <g key={i}>
                <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={3} fill="var(--surface-2)" />
                {n > 0 && <rect {...vL.props} x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={3} fill="var(--accent)" fillOpacity={light * (vL.on ? 1 : 0.8)} />}
                {n === 0 && <text x={x + C / 2} y={y + C / 2 + 4} fontSize={10} textAnchor="middle" fill="var(--muted)" fillOpacity={0.6}>?</text>}
              </g>
            );
          })}
          {(() => {
            const g = MAP.join("").indexOf("G");
            return <path {...gL.props} d={starPath((g % cols) * C + C / 2, Math.floor(g / cols) * C + C / 2, 11, 5)} fill="var(--link-3)" stroke={gL.on ? "var(--ink)" : "none"} strokeWidth={2} />;
          })()}
          {tv && tvCell >= 0 && (
            <g {...tL.props} transform={`translate(${(tvCell % cols) * C + 3} ${Math.floor(tvCell / cols) * C + 5})`}>
              <rect width={C - 6} height={C - 12} rx={3} fill="var(--surface)" stroke="var(--link-4)" strokeWidth={tL.on ? 3 : 2} />
              {Array.from({ length: 6 }, (_, k) => (
                <rect key={k} x={2 + (k % 3) * 7} y={2 + Math.floor(k / 3) * 7} width={6} height={6} fill={["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)", "var(--ink)"][(k * 7 + view.steps * 3 + k * view.steps) % 6]} fillOpacity={0.8} />
              ))}
            </g>
          )}
          <g style={{ transform: `translate(${(view.s % cols) * C + C / 2}px, ${Math.floor(view.s / cols) * C + C / 2 + 3}px)` }}>
            <DotFigure scale={0.6} />
          </g>
        </svg>
        <div className="min-w-0">
          <div {...cL.props}>
            <LineChart
              series={KINDS.map(({ v, label, color }) => ({ label: label.slice(3), pts: view.curves[v], color, width: v === kind ? 3 : 1.5 }))}
              xMax={Math.max(10, view.curves.random.length - 1)}
              yMin={0}
              yMax={1}
              height={170}
              xLabel="steps ×10"
              yLabel="maze seen"
              label={`Coverage race: random ${pct(view.curves.random.at(-1)!)}, count ${pct(view.curves.count.at(-1)!)}, curiosity ${pct(view.curves.curiosity.at(-1)!)}`}
            />
          </div>
          <p className="mt-2 flex flex-col gap-1 font-mono text-xs">
            <span style={{ color: "var(--accent)" }}>{label}: seen {pct(view.cov)}</span>
            {kind !== "random" && <span {...bL.props} style={{ color: "var(--link-2)" }}>last reward (bonus) {fmt(view.r, 2)}</span>}
            <span {...gL.props} style={{ color: "var(--link-3)" }}>★ found {view.found}× {view.first > 0 ? `(first at step ${view.first})` : ""}</span>
            {tv && <span {...tL.props} style={{ color: "var(--link-4)" }}>📺 time at the TV {pct(tvShare)}</span>}
          </p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: CuriosityCoverageProps = { tv: true };
