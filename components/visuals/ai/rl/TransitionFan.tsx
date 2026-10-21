"use client";
// @visual view
// @height 700
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { ACTIONS, GRID_PRESETS, buildMDP, envStep, liveStates, parseGrid, type Rewards } from "@/lib/ml/rl";
import { Pills } from "../aiKit";
import { DotFigure, GridTiles, cellXY } from "./parts";

export type TransitionFanProps = {
  /** map rows or a preset (default "classic", the Russell & Norvig 4×3 world) */
  map?: string[] | string;
  rewards?: Partial<Rewards>;
  /** slip probability (default 0.2: 80% as intended, 10% to each side) */
  slip?: number;
  /** show the slip slider (default true) */
  slipSlider?: boolean;
  /** selected cell index and action at start (defaults: the start cell, ↑) */
  cell?: number;
  action?: number;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "rolls" (dice rolled for the current state and action), "outcomes" (number of different
   * next states), "pStay" (probability of staying put), "pIntended" (probability of the intended cell).
   */
  task?: TaskSpec & { on?: "rolls" | "outcomes" | "pStay" | "pIntended" };
};

const C = 100;

/**
 * TransitionFan — the transition model P(s′, r | s, a) of a slippery gridworld, drawn as a fan of arrows out of
 * the chosen cell: thickness = probability, label = percent and reward. Pick a cell (click, or focus the grid
 * and use the arrow keys) and an action. "Roll" samples the environment and stacks tallies under each outcome;
 * with many rolls the bars settle on the arrow percentages (law of large numbers). The fan depends only on the
 * current cell and action, never on how Dot got there: the Markov property. Logic: lib/ml/rl.ts buildMDP/envStep.
 * Links: "state" (5 accent, the chosen cell and Dot), "action" (1 blue, the action picker), "transition" (2 green,
 * the fan), "reward" (3 yellow, rewards on the arrows).
 */
export function TransitionFan(props: TransitionFanProps) {
  const { map = "classic", rewards = {}, slip: s0 = 0.2, slipSlider = true, cell: c0, action: a0 = 0, seed = 5, title, task } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const rows = typeof map === "string" ? GRID_PRESETS[map] ?? GRID_PRESETS.classic : map;
  const [slip, setSlip] = useState(s0);
  const rKey = JSON.stringify(rewards);
  const rowsKey = rows.join("/");
  const mdp = useMemo(() => buildMDP(parseGrid(rowsKey.split("/")), JSON.parse(rKey), slip), [rowsKey, rKey, slip]);
  const live = useMemo(() => liveStates(mdp), [mdp]);
  const [cell, setCell] = useState(c0 !== undefined && live.includes(c0) ? c0 : mdp.start);
  const [action, setAction] = useState(a0);
  const [tally, setTally] = useState<Record<string, number>>({});
  const [last, setLast] = useState<number | null>(null);
  const rng = useRef(makeRng(seed));
  const sL = useLink("state");
  const aL = useLink("action");
  const tL = useLink("transition");
  const rL = useLink("reward");
  const outs = mdp.T[cell]?.[action] ?? [];
  const tKey = (o: { s: number; r: number }) => `${cell}|${action}|${slip}|${o.s}|${o.r}`;
  const rolls = outs.reduce((s, o) => s + (tally[tKey(o)] ?? 0), 0);

  const pick = (i: number) => {
    if (!live.includes(i)) return announce("Dot cannot stand there: pick a floor cell.");
    setCell(i);
    setLast(null);
    announce(`Cell row ${Math.floor(i / mdp.cols) + 1}, column ${(i % mdp.cols) + 1}.`);
  };
  const roll = (n: number) => {
    const t = { ...tally };
    let o = outs[0];
    for (let i = 0; i < n; i++) {
      o = envStep(mdp, cell, action, rng.current);
      t[tKey(o)] = (t[tKey(o)] ?? 0) + 1;
    }
    setTally(t);
    setLast(o.s);
    if (n === 1) announce(`Dot tried ${ACTIONS[action].name} and landed at row ${Math.floor(o.s / mdp.cols) + 1}, column ${(o.s % mdp.cols) + 1}, reward ${fmt(o.r, 2)}.`);
    else announce(`${n} more rolls.`);
  };
  const onKey = (e: React.KeyboardEvent) => {
    const dir: Record<string, number> = { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3 };
    if (!(e.key in dir)) return;
    e.preventDefault();
    const a = ACTIONS[dir[e.key]];
    let r = Math.floor(cell / mdp.cols);
    let c = cell % mdp.cols;
    for (let k = 0; k < Math.max(mdp.rows, mdp.cols); k++) {
      r += a.dr;
      c += a.dc;
      if (r < 0 || c < 0 || r >= mdp.rows || c >= mdp.cols) return;
      if (live.includes(r * mdp.cols + c)) return pick(r * mdp.cols + c);
    }
  };

  const stay = outs.find((o) => o.s === cell && !o.done);
  const intendedTarget = (() => {
    const r = Math.floor(cell / mdp.cols) + ACTIONS[action].dr;
    const c = (cell % mdp.cols) + ACTIONS[action].dc;
    return r < 0 || c < 0 || r >= mdp.rows || c >= mdp.cols || mdp.cells[r * mdp.cols + c] === "#" ? cell : r * mdp.cols + c;
  })();
  const tv: Record<string, number> = {
    rolls, outcomes: outs.length, pStay: stay?.p ?? 0, pIntended: outs.filter((o) => o.s === intendedTarget || (mdp.cells[intendedTarget] === "C" && o.s === mdp.start)).reduce((s, o) => s + o.p, 0),
  };
  const done = useTask(task, tv[task?.on ?? "rolls"]);
  const W = mdp.cols * C;
  const H = mdp.rows * C;
  const [cx, cy] = cellXY(mdp, cell, C);
  const dotAt = last ?? cell;

  return (
    <Frame
      title={title ?? "Where can one move take Dot? The transition fan"}
      desc={`Cell row ${Math.floor(cell / mdp.cols) + 1}, column ${(cell % mdp.cols) + 1}, action ${ACTIONS[action].name}. Outcomes: ${outs.map((o) => `${Math.round(o.p * 100)}% to row ${Math.floor(o.s / mdp.cols) + 1} column ${(o.s % mdp.cols) + 1} with reward ${fmt(o.r, 2)}`).join("; ")}. ${rolls} rolls.`}
      controls={
        <>
          <span {...aL.props} className="contents">
            <Pills label="Action" value={action} options={ACTIONS.map((a, i) => ({ v: i, label: `${a.arrow} ${a.name}` }))} onChange={(a) => { setAction(a); setLast(null); }} />
          </span>
          {slipSlider && <Slider label="slip" value={slip} min={0} max={0.8} step={0.05} onChange={(v) => { setSlip(v); setLast(null); }} format={(v) => fmt(v, 2)} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Button onClick={() => roll(1)}>🎲 Roll once</Button>
        <Button onClick={() => roll(100)}>🎲 ×100</Button>
        <span className="font-mono text-xs text-muted">{rolls} rolls from this cell with this action</span>
      </div>
      <div role="group" tabIndex={0} onKeyDown={onKey} aria-label="Grid. Arrow keys choose the cell; click a cell to choose it." className="mx-auto w-full rounded-lg outline-offset-4" style={{ maxWidth: mdp.cols * 110 }}>
        <svg viewBox={`-2 -2 ${W + 4} ${H + 4}`} className="w-full select-none" aria-hidden>
          <defs>
            <marker id="tf-head" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="16" markerHeight="16" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
              <path d="M0,0L10,5L0,10z" fill="var(--link-2)" />
            </marker>
          </defs>
          <GridTiles m={mdp} C={C} onCell={pick} />
          <rect {...sL.props} x={(cell % mdp.cols) * C + 3} y={Math.floor(cell / mdp.cols) * C + 3} width={C - 6} height={C - 6} rx={8} fill="none" stroke="var(--accent)" strokeWidth={sL.on ? 5 : 3} pointerEvents="none" />
          <g {...tL.props} pointerEvents="none">
            {outs.map((o, i) => {
              const [tx, ty] = cellXY(mdp, o.s, C);
              const w = 2 + o.p * 8;
              const lbl = `${Math.round(o.p * 100)}%`;
              if (o.s === cell) {
                return (
                  <g key={i}>
                    <circle cx={cx + 28} cy={cy + 22} r={11} fill="none" stroke="var(--link-2)" strokeWidth={Math.max(2, w * 0.5)} strokeOpacity={tL.on ? 1 : 0.8} />
                    <text x={cx + 20} y={cy + 46} fontSize={12} textAnchor="middle" fill="var(--link-2)" className="font-mono" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{lbl} stay</text>
                  </g>
                );
              }
              const dx = tx - cx;
              const dy = ty - cy;
              const L = Math.hypot(dx, dy) || 1;
              const sx = cx + (dx / L) * 14;
              const sy = cy + (dy / L) * 14;
              const ex = tx - (dx / L) * 26;
              const ey = ty - (dy / L) * 26;
              return (
                <g key={i}>
                  <line x1={sx} y1={sy} x2={ex} y2={ey} stroke="var(--link-2)" strokeWidth={w} strokeOpacity={tL.on ? 1 : 0.8} markerEnd="url(#tf-head)" strokeLinecap="round" />
                  <text x={(sx + ex) / 2 + (dy / L) * 22} y={(sy + ey) / 2 - (dx / L) * 22 + 4} fontSize={13} textAnchor="middle" fill="var(--link-2)" className="font-mono" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{lbl}</text>
                  <text {...rL.props} x={tx + (dx / L) * 4} y={ty - 34} fontSize={11} textAnchor="middle" fill="var(--link-3)" className="font-mono" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">r {fmt(o.r, 2)}</text>
                </g>
              );
            })}
          </g>
          <g style={{ transform: `translate(${cellXY(mdp, dotAt, C)[0] - 30}px, ${cellXY(mdp, dotAt, C)[1] + 18}px)`, transition: reduced ? undefined : "transform 220ms ease-out" }}>
            <DotFigure s={0.95} />
          </g>
        </svg>
      </div>
      <ul className="mt-3 space-y-1.5 text-xs" aria-label="Rolled outcomes versus model probabilities">
        {outs.map((o, i) => {
          const n = tally[tKey(o)] ?? 0;
          const f = rolls ? n / rolls : 0;
          return (
            <li key={i} className="flex items-center gap-2">
              <span className="w-28 shrink-0 font-mono">{o.s === cell ? "stay put" : `→ r${Math.floor(o.s / mdp.cols) + 1} c${(o.s % mdp.cols) + 1}`}{o.done ? (mdp.cells[o.s] === "G" ? " ★" : " ✕") : ""}</span>
              <span className="relative h-4 flex-1 overflow-hidden rounded bg-surface-2">
                <span className="absolute inset-y-0 left-0" style={{ width: `${f * 100}%`, background: "var(--link-2)", opacity: 0.7 }} />
                <span className="absolute inset-y-0 w-0.5" style={{ left: `${o.p * 100}%`, background: "var(--ink)" }} />
              </span>
              <span className="w-24 shrink-0 text-right font-mono tabular-nums">{n} · {Math.round(f * 100)}% <span className="text-muted">/ {Math.round(o.p * 100)}%</span></span>
            </li>
          );
        })}
      </ul>
    </Frame>
  );
}

export const demo: TransitionFanProps = { map: "classic", slip: 0.2 };
