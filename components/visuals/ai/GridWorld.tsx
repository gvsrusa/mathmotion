"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import {
  ACTIONS, GRID_PRESETS, TabularAgent, buildMDP, envStep, greedyPolicy, gridToRows, liveStates, parseGrid, rollout, valueSweep,
  type Cell, type Rewards,
} from "@/lib/ml/rl";
import { Pills } from "./aiKit";

type Algo = "value-iteration" | "q-learning" | "sarsa" | "manual";
type Tool = Cell | "drive";

export type GridWorldProps = {
  /** map rows (see legend) or a preset name: "classic" (Russell & Norvig 4×3), "cliff", "maze", "treats", "open" */
  map?: string[] | string;
  /** "value-iteration" (sweep Bellman updates), "q-learning", "sarsa" (Dot learns by trial), "manual" (drive Dot yourself). Default "value-iteration". */
  algorithm?: Algo;
  /** offer a switcher between these algorithms (default: just `algorithm`) */
  algorithms?: Algo[];
  /** rewards: goal, pit, cliff, bonus (treat), step (cost per move) */
  rewards?: Partial<Rewards>;
  /** discount γ (default 0.9), slip probability (default 0), ε, α (defaults 0.1, 0.5) */
  gamma?: number;
  slip?: number;
  epsilon?: number;
  alpha?: number;
  seed?: number;
  /** show the value heatmap / policy arrows / numbers at start (defaults true, true, false) */
  showValues?: boolean;
  showPolicy?: boolean;
  showNumbers?: boolean;
  /** let learners paint cells (default true) */
  editable?: boolean;
  /** which sliders to show (default depends on the algorithm) */
  sliders?: ("gamma" | "slip" | "epsilon" | "alpha" | "step")[];
  title?: string;
  /**
   * Visual exercise. `on`: "sweeps" (value-iteration sweeps), "episodes", "startValue" (V of the start cell), "return"
   * (last episode's return), "pathLength" (greedy path length to G; NaN if it never gets there), "walls", "reward"
   * (total reward collected while driving), "steps" (moves made while driving / learning).
   */
  task?: TaskSpec & { on?: "sweeps" | "episodes" | "startValue" | "return" | "pathLength" | "walls" | "reward" | "steps" };
};

const C = 60; // cell size in SVG units
const TOOLS: { v: Tool; label: string }[] = [
  { v: "#", label: "▇ wall" }, { v: "X", label: "✕ pit" }, { v: "G", label: "★ goal" }, { v: "*", label: "● treat" }, { v: "C", label: "▤ cliff" }, { v: "S", label: "◎ start" }, { v: ".", label: "□ erase" },
];

/**
 * GridWorld — Dot in a grid of floor, walls, pits, a goal, cliffs and treats: the playground for MDPs, Bellman
 * equations, Q-learning, SARSA and reward hacking. Pits and cliffs are pink, the goal a green star, treats yellow. Overlays: value heatmap (orange = good, blue = bad) and
 * greedy-policy arrows. Algorithms: "value-iteration" (each Sweep applies the Bellman optimality update to every
 * cell, so value ripples out from the goal), "q-learning" / "sarsa" (Dot explores ε-greedily and learns Q(s,a)
 * from the rewards it bumps into; Step = one move, Play = keep going, +100 episodes), "manual" (drive Dot with the
 * arrow keys; with slip > 0 moves sometimes go sideways). Paint cells with the tool palette (click, or arrows + Enter
 * on the focused grid). Logic: lib/ml/rl.ts. Reduced motion: Play jumps to the converged result.
 * Links: "value" (5 accent, the heatmap), "policy" (2 green, arrows), "reward" (3 yellow, the goal/treat cells and
 * reward readout), "gamma" (1 blue, the γ slider), "agent" (4 pink, Dot).
 */
export function GridWorld(props: GridWorldProps) {
  const {
    map = "classic", algorithm = "value-iteration", algorithms, rewards = {}, gamma: g0 = 0.9, slip: slip0 = 0, epsilon: e0 = 0.1, alpha: a0 = 0.5, seed = 1,
    showValues = true, showPolicy = true, showNumbers = false, editable = true, title, task,
  } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [rows, setRows] = useState<string[]>(() => (typeof map === "string" ? GRID_PRESETS[map] ?? GRID_PRESETS.classic : map));
  const [algo, setAlgo] = useState<Algo>(algorithm);
  const [gamma, setGamma] = useState(g0);
  const [slip, setSlip] = useState(slip0);
  const [eps, setEps] = useState(e0);
  const [alpha, setAlpha] = useState(a0);
  const [step, setStep] = useState(rewards.step ?? -0.04);
  const [vals, setVals] = useState(showValues);
  const [pol, setPol] = useState(showPolicy);
  const [nums, setNums] = useState(showNumbers);
  const [tool, setTool] = useState<Tool>(algorithm === "manual" ? "drive" : "#");
  const [cursor, setCursor] = useState(0);
  const [focused, setFocused] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(20);
  const vL = useLink("value");
  const pL = useLink("policy");
  const rL = useLink("reward");
  const gL = useLink("gamma");
  const aL = useLink("agent");

  const rewardsKey = JSON.stringify(rewards);
  const mdp = useMemo(() => buildMDP(parseGrid(rows), { ...JSON.parse(rewardsKey), step }, slip), [rows, rewardsKey, step, slip]);
  // mutable learning state lives in a ref (touched only in handlers/effects); `view` is the rendered snapshot
  type Sim = { V: Float64Array; sweeps: number; delta: number; agent: TabularAgent | null; dot: number; total: number; moves: number; flash: number; acc: number; rng: ReturnType<typeof makeRng> };
  const key = `${rows.join("/")}|${algo}|${gamma}|${slip}|${step}|${eps}|${alpha}|${rewardsKey}`;
  const makeSim = (): Sim => ({
    V: new Float64Array(mdp.cells.length), sweeps: 0, delta: Infinity,
    agent: algo === "q-learning" || algo === "sarsa" ? new TabularAgent(mdp, { kind: algo, alpha, gamma, epsilon: eps, seed }) : null,
    dot: mdp.start, total: 0, moves: 0, flash: -1, acc: 0, rng: makeRng(seed),
  });
  const snap = (x: Sim) => ({
    key,
    V: x.agent ? x.agent.values() : x.V.slice(),
    policy: x.agent ? x.agent.policy() : x.sweeps > 0 ? greedyPolicy(mdp, x.V, gamma) : null,
    dot: x.agent ? x.agent.s : x.dot,
    sweeps: x.sweeps, delta: x.delta, episodes: x.agent?.episodes ?? 0, steps: x.agent?.steps ?? x.moves,
    returns: x.agent ? x.agent.returns.slice(-80) : [], total: x.total, moves: x.moves, flash: x.flash,
  });
  const sim = useRef<Sim | null>(null);
  const [view, setView] = useState(() => snap(makeSim()));
  const get = () => {
    if (!sim.current || view.key !== key) sim.current = makeSim();
    return sim.current;
  };
  const publish = () => setView(snap(get()));
  // the world or the algorithm changed → start over
  useEffect(() => {
    sim.current = null;
    /* eslint-disable react-hooks/set-state-in-effect -- rebuilding the simulation is the effect */
    setPlaying(false);
    setView(snap(get()));
    /* eslint-enable react-hooks/set-state-in-effect */
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  const fresh = view.key === key ? view : snap(makeSimDisplayOnly());
  function makeSimDisplayOnly(): Sim {
    return { V: new Float64Array(mdp.cells.length), sweeps: 0, delta: Infinity, agent: null, dot: mdp.start, total: 0, moves: 0, flash: -1, acc: 0, rng: makeRng(seed) };
  }
  const learning = algo === "q-learning" || algo === "sarsa";
  const V = fresh.V;
  const policy = fresh.policy;
  const dotCell = fresh.dot;
  const live = new Set(liveStates(mdp));
  const maxAbs = Math.max(1e-9, ...Array.from(V).map(Math.abs));
  const path = policy ? rollout(mdp, policy) : [];
  const reaches = path.length > 1 && mdp.cells[path.at(-1)!] === "G";

  const sweep = (x: Sim) => {
    const r = valueSweep(mdp, x.V, gamma);
    x.V = r.V;
    x.sweeps++;
    x.delta = r.delta;
  };
  const doStep = () => {
    const x = get();
    if (algo === "value-iteration") {
      sweep(x);
      announce(`Sweep ${x.sweeps}: largest change ${fmt(x.delta, 4)}. Value at start ${fmt(x.V[mdp.start], 3)}.`);
    } else if (x.agent) {
      const t = x.agent.step();
      x.flash = t.s2;
      if (t.episodeEnd) announce(`Episode ${x.agent.episodes} ended with return ${fmt(x.agent.returns.at(-1)!, 2)}.`);
    }
    publish();
  };
  const finish = () => {
    const x = get();
    if (algo === "value-iteration") {
      for (let i = 0; i < 500 && x.delta > 1e-6; i++) sweep(x);
      announce(`Converged after ${x.sweeps} sweeps. Value at start ${fmt(x.V[mdp.start], 3)}.`);
    } else if (x.agent) {
      x.agent.runEpisodes(200);
      announce(`${x.agent.episodes} episodes. Last return ${fmt(x.agent.returns.at(-1) ?? 0, 2)}.`);
    }
    publish();
  };
  const episodes = (k: number) => {
    const x = get();
    x.agent?.runEpisodes(k);
    publish();
    announce(`${x.agent?.episodes ?? 0} episodes.`);
  };
  const resetSim = () => {
    sim.current = makeSim();
    setPlaying(false);
    publish();
  };

  useRaf(playing, (dt) => {
    const x = get();
    if (algo === "value-iteration") {
      x.acc += dt;
      if (x.acc < 0.35) return;
      x.acc = 0;
      sweep(x);
      if (x.delta < 1e-6) {
        setPlaying(false);
        announce(`Converged after ${x.sweeps} sweeps.`);
      }
    } else if (x.agent) {
      x.acc += dt * speed;
      const n = Math.floor(x.acc);
      x.acc -= n;
      for (let i = 0; i < Math.min(n, 2000); i++) x.agent.step();
      x.flash = x.agent.s;
    }
    publish();
  });

  const paint = (cell: number) => {
    if (!editable || tool === "drive") return;
    const g = parseGrid(rows);
    if (tool === "S") g.cells = g.cells.map((c) => (c === "S" ? "." : c));
    if (g.cells[cell] === "S" && tool !== "S") return announce("Move the start with the start tool.");
    g.cells[cell] = tool;
    setRows(gridToRows(g));
    setPlaying(false);
    announce(`Painted ${TOOLS.find((t) => t.v === tool)?.label.slice(2)} at row ${Math.floor(cell / mdp.cols) + 1}, column ${(cell % mdp.cols) + 1}.`);
  };
  const drive = (a: number) => {
    const x = get();
    if (isEnd(mdp.cells[x.dot])) {
      x.dot = mdp.start;
      return publish();
    }
    const o = envStep(mdp, x.dot, a, x.rng);
    x.dot = o.s;
    x.total += o.r;
    x.moves++;
    announce(`${ACTIONS[a].name}: reward ${fmt(o.r, 2)}, total ${fmt(x.total, 2)}.${o.done ? " Episode over: press an arrow to restart." : ""}`);
    publish();
  };
  const onKey = (e: React.KeyboardEvent) => {
    const dir: Record<string, number> = { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3 };
    if (e.key in dir) {
      e.preventDefault();
      if (tool === "drive") return drive(dir[e.key]);
      const a = ACTIONS[dir[e.key]];
      const r = Math.max(0, Math.min(mdp.rows - 1, Math.floor(cursor / mdp.cols) + a.dr));
      const c = Math.max(0, Math.min(mdp.cols - 1, (cursor % mdp.cols) + a.dc));
      setCursor(r * mdp.cols + c);
    } else if ((e.key === "Enter" || e.key === " ") && tool !== "drive") {
      e.preventDefault();
      paint(cursor);
    }
  };

  const walls = mdp.cells.filter((c) => c === "#").length;
  const tv: Record<string, number> = {
    sweeps: fresh.sweeps, episodes: fresh.episodes, startValue: V[mdp.start], return: fresh.returns.at(-1) ?? NaN,
    pathLength: reaches ? path.length - 1 : NaN, walls, reward: fresh.total, steps: fresh.steps,
  };
  const done = useTask(task, tv[task?.on ?? "sweeps"] ?? NaN);
  const W = mdp.cols * C;
  const H = mdp.rows * C;
  const showV = vals && (algo !== "manual");
  const desc =
    `${mdp.rows} by ${mdp.cols} grid, ${algo.replace("-", " ")}. ` +
    (algo === "value-iteration" ? `${fresh.sweeps} sweeps, value at start ${fmt(V[mdp.start], 3)}. ` : learning ? `${fresh.episodes} episodes, ${fresh.steps} steps, last return ${fmt(tv.return, 2)}. ` : `Total reward ${fmt(fresh.total, 2)} after ${fresh.moves} moves. `) +
    (policy ? (reaches ? `The greedy policy reaches the goal in ${path.length - 1} moves.` : "The greedy policy does not reach the goal yet.") : "");

  const algoList = algorithms ?? [algorithm];
  const sliders = props.sliders ?? (algo === "value-iteration" ? ["gamma", "slip"] : algo === "manual" ? ["slip"] : ["epsilon", "alpha", "gamma"]);

  return (
    <Frame
      title={title ?? (algo === "value-iteration" ? "Value iteration: value ripples out from the goal" : algo === "manual" ? "Drive Dot: arrows move, rewards add up" : `Dot learns by trial and error (${algo === "sarsa" ? "SARSA" : "Q-learning"})`)}
      desc={desc}
      controls={
        <>
          {algoList.length > 1 && <Pills label="Algorithm" value={algo} options={algoList.map((a) => ({ v: a, label: a === "value-iteration" ? "value iteration" : a }))} onChange={(a) => { setAlgo(a); setPlaying(false); if (a === "manual") setTool("drive"); }} />}
          {sliders.includes("gamma") && <span {...gL.props} className="contents"><Slider label="γ" value={gamma} min={0} max={0.99} step={0.01} onChange={setGamma} format={(v) => fmt(v, 2)} color="var(--link-1)" /></span>}
          {sliders.includes("slip") && <Slider label="slip" value={slip} min={0} max={0.6} step={0.05} onChange={setSlip} format={(v) => fmt(v, 2)} />}
          {sliders.includes("epsilon") && <Slider label="ε explore" value={eps} min={0} max={1} step={0.05} onChange={setEps} format={(v) => fmt(v, 2)} />}
          {sliders.includes("alpha") && <Slider label="α learn" value={alpha} min={0.05} max={1} step={0.05} onChange={setAlpha} format={(v) => fmt(v, 2)} />}
          {sliders.includes("step") && <Slider label="step cost" value={step} min={-1} max={0.2} step={0.01} onChange={setStep} format={(v) => fmt(v, 2)} />}
          {learning && <Slider label="speed" value={speed} min={1} max={400} onChange={setSpeed} format={(v) => `${v}/s`} />}
          <div className="flex flex-wrap gap-2">
            {algo !== "manual" && <Button pressed={vals} onClick={() => setVals((v) => !v)}>values</Button>}
            {algo !== "manual" && <Button pressed={pol} onClick={() => setPol((v) => !v)}>arrows</Button>}
            {algo !== "manual" && <Button pressed={nums} onClick={() => setNums((v) => !v)}>numbers</Button>}
          </div>
          {editable && <Pills label="Paint" value={tool} options={[...(algo === "manual" ? [{ v: "drive" as Tool, label: "🕹 drive" }] : []), ...TOOLS]} onChange={setTool} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {algo !== "manual" && (
          <>
            <PlayButton playing={playing} onToggle={() => (reduced ? finish() : setPlaying((p) => !p))} />
            <Button onClick={doStep}>{algo === "value-iteration" ? "Sweep" : "Step"}</Button>
            {learning && <Button onClick={() => episodes(100)}>+100 episodes</Button>}
          </>
        )}
        <Button onClick={resetSim}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">
          {algo === "value-iteration" ? `sweep ${fresh.sweeps}${Number.isFinite(fresh.delta) ? ` · Δ ${fmt(fresh.delta, 4)}` : ""}` : learning ? `episode ${fresh.episodes} · steps ${fresh.steps}` : `moves ${fresh.moves}`}
        </span>
      </div>
      <div
        role="group"
        tabIndex={0}
        onKeyDown={onKey}
        aria-label={tool === "drive" ? "Grid world. Arrow keys drive Dot." : `Grid world. Arrow keys move the paint cursor (row ${Math.floor(cursor / mdp.cols) + 1}, column ${(cursor % mdp.cols) + 1}); Enter paints.`}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        className="mx-auto w-full max-w-2xl rounded-lg outline-offset-4"
        style={{ maxWidth: mdp.cols * 88 }}
      >
        <svg viewBox={`-2 -2 ${W + 4} ${H + 4}`} className="w-full select-none" aria-hidden>
          {mdp.cells.map((cell, i) => {
            const r = Math.floor(i / mdp.cols);
            const c = i % mdp.cols;
            const x = c * C;
            const y = r * C;
            const v = V[i];
            const isLive = live.has(i);
            return (
              <g key={i} onClick={() => { setCursor(i); paint(i); }} className={editable && tool !== "drive" ? "cursor-pointer" : undefined}>
                <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={6} fill="var(--surface-2)" />
                {showV && isLive && v !== 0 && <rect {...vL.props} x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={6} fill={v > 0 ? "var(--accent)" : "var(--link-1)"} fillOpacity={Math.min(0.85, (Math.abs(v) / maxAbs) * (vL.on ? 0.95 : 0.7))} />}
                <CellGlyph cell={cell} x={x} y={y} hot={rL.on} />
                {nums && showV && isLive && (
                  <text x={x + C / 2} y={y + C - 7} fontSize={12} textAnchor="middle" fill="var(--ink)" className="font-mono">{fmt(v, 2)}</text>
                )}
                {pol && policy && isLive && policy[i] >= 0 && algo !== "manual" && (
                  <g {...pL.props}>
                    <Arrow x={x + C / 2} y={y + C / 2} a={policy[i]} on={pL.on || path.includes(i)} />
                  </g>
                )}
                {fresh.flash === i && learning && <rect x={x + 3} y={y + 3} width={C - 6} height={C - 6} rx={5} fill="none" stroke="var(--link-3)" strokeWidth={2} />}
              </g>
            );
          })}
          {editable && focused && tool !== "drive" && (
            <rect x={(cursor % mdp.cols) * C + 2} y={Math.floor(cursor / mdp.cols) * C + 2} width={C - 4} height={C - 4} rx={6} fill="none" stroke="var(--ink)" strokeWidth={2.5} strokeDasharray="6 4" pointerEvents="none" />
          )}
          <g {...aL.props} style={{ transform: `translate(${(dotCell % mdp.cols) * C + C / 2}px, ${Math.floor(dotCell / mdp.cols) * C + C / 2}px)`, transition: reduced || (learning && playing && speed > 15) ? undefined : "transform 140ms ease-out" }}>
            <DotSprite on={aL.on} />
          </g>
        </svg>
      </div>
      <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
        <span style={{ color: "var(--accent)" }}>V(start) {fmt(V[mdp.start], 3)}</span>
        {learning && <span style={{ color: "var(--link-3)" }} {...rL.props}>last return {fmt(tv.return, 2)}</span>}
        {algo === "manual" && <span style={{ color: "var(--link-3)" }} {...rL.props}>total reward {fmt(fresh.total, 2)}</span>}
        {policy && <span style={{ color: "var(--link-2)" }}>{reaches ? `policy reaches ★ in ${path.length - 1}` : "policy: no route yet"}</span>}
      </p>
      {learning && fresh.returns.length > 1 && <ReturnStrip returns={fresh.returns} />}
    </Frame>
  );
}

const isEnd = (c: Cell) => c === "G" || c === "X";

function CellGlyph({ cell, x, y, hot }: { cell: Cell; x: number; y: number; hot: boolean }) {
  const cx = x + C / 2;
  const cy = y + C / 2;
  switch (cell) {
    case "#":
      return <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={6} fill="var(--muted)" fillOpacity={0.55} />;
    case "G":
      return <path d={star(cx, cy, 17, 7.5)} fill="var(--link-2)" stroke={hot ? "var(--link-3)" : "none"} strokeWidth={3} />;
    case "X":
      return (
        <g>
          <circle cx={cx} cy={cy} r={17} fill="var(--link-4)" />
          <path d={`M${cx - 7},${cy - 7}L${cx + 7},${cy + 7}M${cx + 7},${cy - 7}L${cx - 7},${cy + 7}`} stroke="var(--surface)" strokeWidth={4} strokeLinecap="round" />
        </g>
      );
    case "C":
      return (
        <g>
          <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={6} fill="var(--link-4)" fillOpacity={0.3} />
          {[12, 26, 40].map((d) => <path key={d} d={`M${x + d},${y + C - 4}L${x + d + 14},${y + 4}`} stroke="var(--link-4)" strokeWidth={2} />)}
        </g>
      );
    case "*":
      return <circle cx={cx} cy={cy} r={9} fill="var(--link-3)" stroke={hot ? "var(--ink)" : "none"} strokeWidth={2} />;
    case "S":
      return <circle cx={cx} cy={cy} r={20} fill="none" stroke="var(--muted)" strokeWidth={2} strokeDasharray="4 4" />;
    default:
      return null;
  }
}

function star(cx: number, cy: number, R: number, r: number) {
  return Array.from({ length: 10 }, (_, i) => {
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const q = i % 2 ? r : R;
    return `${i ? "L" : "M"}${(cx + q * Math.cos(a)).toFixed(1)},${(cy + q * Math.sin(a)).toFixed(1)}`;
  }).join("") + "Z";
}

function Arrow({ x, y, a, on }: { x: number; y: number; a: number; on: boolean }) {
  const rot = [0, 90, 180, 270][a];
  return (
    <path
      d="M0,-15L0,11M-7,-7L0,-15L7,-7"
      transform={`translate(${x} ${y}) rotate(${rot})`}
      fill="none"
      stroke="var(--link-2)"
      strokeWidth={on ? 3.5 : 2.2}
      strokeOpacity={on ? 1 : 0.65}
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  );
}

/** Dot, the orange stick-figure mascot, at (0, 0). */
function DotSprite({ on }: { on: boolean }) {
  const k = { stroke: "var(--accent)", strokeWidth: on ? 4 : 3, strokeLinecap: "round" as const, fill: "none" };
  return (
    <g>
      <circle cx={0} cy={-15} r={6} fill="var(--accent)" />
      <path d="M0,-9V6M0,-4L-8,2M0,-4L8,-1M0,6L-6,16M0,6L6,16" {...k} />
    </g>
  );
}

/** Tiny bar strip of recent episode returns (newest right). */
function ReturnStrip({ returns }: { returns: number[] }) {
  const r = returns.slice(-80);
  const lo = Math.min(0, ...r);
  const hi = Math.max(1e-9, ...r);
  const H = 40;
  const z = (hi / (hi - lo)) * H;
  return (
    <div className="mt-2">
      <p className="mb-1 text-xs text-muted">return per episode (last {r.length})</p>
      <svg viewBox={`0 0 ${r.length * 4} ${H}`} preserveAspectRatio="none" className="h-10 w-full" role="img" aria-label={`Returns of the last ${r.length} episodes, latest ${fmt(r.at(-1)!, 2)}`}>
        {r.map((v, i) => (
          <rect key={i} x={i * 4} width={3} y={v >= 0 ? z - (v / (hi - lo)) * H : z} height={(Math.abs(v) / (hi - lo)) * H} fill={v >= 0 ? "var(--accent)" : "var(--link-1)"} />
        ))}
      </svg>
    </div>
  );
}

export const demo: GridWorldProps = { map: "classic", algorithm: "value-iteration", algorithms: ["value-iteration", "q-learning", "sarsa", "manual"], slip: 0.2, gamma: 0.95 };
