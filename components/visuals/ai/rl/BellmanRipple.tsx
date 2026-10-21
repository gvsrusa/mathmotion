"use client";
// @visual view
// @height 900
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { ACTIONS, GRID_PRESETS, buildMDP, greedyPolicy, liveStates, parseGrid, policyEvaluation, qFromV, valueSweep, type Rewards } from "@/lib/ml/rl";
import { Pills } from "../aiKit";
import { GridTiles, LineChart, PolicyArrow, cellXY } from "./parts";

type Mode = "value" | "policy";
export type BellmanRippleProps = {
  /** map rows or a preset (default "maze") */
  map?: string[] | string;
  rewards?: Partial<Rewards>;
  /** discount γ (default 0.9) and slip (default 0) */
  gamma?: number;
  slip?: number;
  /** "value" iteration or "policy" iteration (default "value"); `modes` shows the switch (default true) */
  mode?: Mode;
  modes?: boolean;
  /** show numbers in cells at start (default false) */
  numbers?: boolean;
  /** cell whose Bellman backup is shown at start (default: the start cell) */
  inspect?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "sweeps" (value-iteration sweeps), "startValue" (V of the start cell), "delta" (largest
   * change in the last sweep), "iterations" (policy-iteration improve steps), "changed" (arrows flipped by the last
   * improve), "inspected" (V of the inspected cell), "stable" (1 once converged: no arrow flips / change < 1e-6).
   */
  task?: TaskSpec & { on?: "sweeps" | "startValue" | "delta" | "iterations" | "changed" | "inspected" | "stable" };
};

const C = 64;

/**
 * BellmanRipple — dynamic programming you can watch. **Value iteration**: each sweep applies the Bellman optimality
 * backup V(s) ← max_a Σ p (r + γ V(s′)) to every cell at once, so value spreads out from the goal one ring per
 * sweep; every cell that changed sends out a ripple sized by its change, and the log chart shows the largest change
 * shrinking at least as fast as γ^k (contraction). **Policy iteration**: Evaluate solves V^π for the current arrows,
 * Improve flips every arrow to the greedy one (flipped arrows flash pink); it stops when nothing flips. Click any
 * cell to see its backup written out with numbers. Logic: lib/ml/rl.ts. Reduced motion: no ripples; Play finishes.
 * Links: "value" (5 accent, heat), "gamma" (1 blue), "reward" (3 yellow, rewards in the backup), "policy" (2 green,
 * arrows), "max" (4 pink, the winning action in the backup), "next" (1 blue, the neighbours' values V(s′)).
 */
export function BellmanRipple(props: BellmanRippleProps) {
  const { map = "maze", rewards = { step: -0.04 }, gamma: g0 = 0.9, slip = 0, mode: m0 = "value", modes = true, numbers = false, inspect, title, task } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const rows = typeof map === "string" ? GRID_PRESETS[map] ?? GRID_PRESETS.maze : map;
  const rowsKey = rows.join("/");
  const rKey = JSON.stringify(rewards);
  const mdp = useMemo(() => buildMDP(parseGrid(rowsKey.split("/")), JSON.parse(rKey), slip), [rowsKey, rKey, slip]);
  const live = useMemo(() => liveStates(mdp), [mdp]);
  const [gamma, setGamma] = useState(g0);
  const [mode, setMode] = useState<Mode>(m0);
  const [nums, setNums] = useState(numbers);
  const [sel, setSel] = useState(inspect ?? mdp.start);
  const [playing, setPlaying] = useState(false);
  type St = { V: Float64Array; dV: Float64Array; sweeps: number; deltas: number[]; pi: Int8Array; iters: number; changed: number; flipped: number[]; phase: "eval" | "improve"; stable: boolean };
  const fresh = (): St => {
    const pi = new Int8Array(mdp.cells.length).fill(-1);
    for (const s of live) pi[s] = 0;
    return { V: new Float64Array(mdp.cells.length), dV: new Float64Array(mdp.cells.length), sweeps: 0, deltas: [], pi, iters: 0, changed: 0, flipped: [], phase: "eval", stable: false };
  };
  const [st, setSt] = useState<St>(fresh);
  const key = `${rowsKey}|${rKey}|${slip}|${gamma}|${mode}`;
  const prev = useRef(key);
  useEffect(() => {
    if (prev.current === key) return;
    prev.current = key;
    setSt(fresh());
    setPlaying(false);
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  const vL = useLink("value");
  const gL = useLink("gamma");
  const rL = useLink("reward");
  const pL = useLink("policy");
  const mL = useLink("max");
  const nL = useLink("next");

  const sweep = (s: St): St => {
    const r = valueSweep(mdp, s.V, gamma);
    const dV = new Float64Array(mdp.cells.length);
    for (let i = 0; i < dV.length; i++) dV[i] = r.V[i] - s.V[i];
    return { ...s, V: r.V, dV, sweeps: s.sweeps + 1, deltas: [...s.deltas, r.delta], stable: r.delta < 1e-6 };
  };
  const evaluate = (s: St): St => {
    const V = policyEvaluation(mdp, s.pi, gamma, 1e-9);
    const dV = new Float64Array(mdp.cells.length);
    for (let i = 0; i < dV.length; i++) dV[i] = V[i] - s.V[i];
    return { ...s, V, dV, phase: "improve", flipped: [] };
  };
  const improve = (s: St): St => {
    const next = greedyPolicy(mdp, s.V, gamma);
    // keep the old action on ties so policy iteration terminates cleanly
    const pi = s.pi.slice();
    const flipped: number[] = [];
    for (const c of live) {
      if (qFromV(mdp, s.V, c, next[c], gamma) > qFromV(mdp, s.V, c, s.pi[c], gamma) + 1e-9) {
        pi[c] = next[c];
        flipped.push(c);
      }
    }
    return { ...s, pi, iters: s.iters + 1, changed: flipped.length, flipped, phase: "eval", stable: flipped.length === 0, dV: new Float64Array(mdp.cells.length) };
  };
  const advance = () => {
    setSt((s) => {
      const n = mode === "value" ? sweep(s) : s.phase === "eval" ? evaluate(s) : improve(s);
      if (mode === "value") announce(`Sweep ${n.sweeps}: largest change ${fmt(n.deltas.at(-1)!, 4)}.${n.stable ? " Converged." : ""}`);
      else if (s.phase === "eval") announce(`Evaluated the current arrows. Value at start ${fmt(n.V[mdp.start], 3)}.`);
      else announce(n.stable ? `Improve: no arrow changed. The policy is optimal after ${n.iters} improvements.` : `Improve: ${n.changed} arrows flipped.`);
      return n;
    });
  };
  const finish = () => {
    setSt((s) => {
      let n = s;
      for (let i = 0; i < 600 && !n.stable; i++) n = mode === "value" ? sweep(n) : n.phase === "eval" ? evaluate(n) : improve(n);
      announce(mode === "value" ? `Converged after ${n.sweeps} sweeps.` : `Optimal after ${n.iters} improvements.`);
      return n;
    });
  };
  const acc = useRef(0);
  useRaf(playing, (dt) => {
    acc.current += dt;
    if (acc.current < (mode === "value" ? 0.55 : 0.9)) return;
    acc.current = 0;
    if (st.stable) return setPlaying(false);
    advance();
  });

  const showPi = mode === "policy" ? st.pi : st.sweeps ? greedyPolicy(mdp, st.V, gamma) : null;
  const maxAbs = Math.max(1e-9, ...Array.from(st.V, Math.abs));
  const maxD = Math.max(1e-9, ...Array.from(st.dV, Math.abs));
  const tv: Record<string, number> = { sweeps: st.sweeps, startValue: st.V[mdp.start], delta: st.deltas.at(-1) ?? NaN, iterations: st.iters, changed: st.changed, inspected: st.V[sel], stable: st.stable ? 1 : 0 };
  const done = useTask(task, tv[task?.on ?? "sweeps"]);
  const W = mdp.cols * C;
  const H = mdp.rows * C;
  const chosen = live.includes(sel) ? sel : mdp.start;
  const backups = ACTIONS.map((_, a) => ({ a, q: qFromV(mdp, st.V, chosen, a, gamma), outs: mdp.T[chosen][a] }));
  const bestA = mode === "policy" ? st.pi[chosen] : backups.reduce((b, x) => (x.q > b.q + 1e-12 ? x : b)).a;
  const onKey = (e: React.KeyboardEvent) => {
    const dir: Record<string, number> = { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3 };
    if (!(e.key in dir)) return;
    e.preventDefault();
    const a = ACTIONS[dir[e.key]];
    const r = Math.floor(chosen / mdp.cols) + a.dr;
    const c = (chosen % mdp.cols) + a.dc;
    if (r >= 0 && c >= 0 && r < mdp.rows && c < mdp.cols && live.includes(r * mdp.cols + c)) setSel(r * mdp.cols + c);
  };
  const cellName = (i: number) => `r${Math.floor(i / mdp.cols) + 1}c${(i % mdp.cols) + 1}`;

  return (
    <Frame
      title={title ?? (mode === "value" ? "Value iteration: good news ripples out from the goal" : "Policy iteration: evaluate, improve, repeat")}
      desc={mode === "value" ? `${st.sweeps} sweeps; largest change ${fmt(st.deltas.at(-1) ?? NaN, 4)}; value at start ${fmt(st.V[mdp.start], 3)}.` : `${st.iters} improvements; next step: ${st.phase === "eval" ? "evaluate" : "improve"}; last improve flipped ${st.changed} arrows; value at start ${fmt(st.V[mdp.start], 3)}.`}
      controls={
        <>
          {modes && <Pills label="Method" value={mode} options={[{ v: "value", label: "value iteration" }, { v: "policy", label: "policy iteration" }]} onChange={setMode} />}
          <span {...gL.props} className="contents">
            <Slider label="γ" value={gamma} min={0} max={0.99} step={0.01} onChange={setGamma} format={(v) => fmt(v, 2)} color="var(--link-1)" />
          </span>
          <Button pressed={nums} onClick={() => setNums((n) => !n)}>numbers</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => (reduced ? finish() : setPlaying((p) => !p))} />
        <Button onClick={advance}>{mode === "value" ? "Sweep" : st.phase === "eval" ? "① Evaluate" : "② Improve"}</Button>
        <Button onClick={finish}>⏭ to the end</Button>
        <Button onClick={() => { setSt(fresh()); setPlaying(false); }}>↺ Reset</Button>
        <span className="font-mono text-xs text-muted">{mode === "value" ? `sweep ${st.sweeps}` : `improvements ${st.iters}`}{st.stable ? " · done ✓" : ""}</span>
      </div>
      <div className="grid gap-4 lg:grid-cols-[3fr_2fr]">
        <div role="group" tabIndex={0} onKeyDown={onKey} aria-label={`Grid. Click a cell or use the arrow keys to inspect its Bellman backup. Inspecting ${cellName(chosen)}.`} className="w-full rounded-lg outline-offset-4">
          <svg viewBox={`-2 -2 ${W + 4} ${H + 4}`} className="w-full select-none" aria-hidden>
            <style>{`@keyframes rlRipple{from{transform:scale(.25);opacity:.9}to{transform:scale(1);opacity:0}}`}</style>
            <GridTiles m={mdp} C={C} V={st.V} maxAbs={maxAbs} heatProps={vL.props} heatOn={vL.on} onCell={(i) => live.includes(i) && setSel(i)} />
            {!reduced && (
              <g key={`${st.sweeps}-${st.iters}-${st.phase}`} pointerEvents="none">
                {live.map((i) => {
                  const d = Math.abs(st.dV[i]);
                  if (d < 1e-6) return null;
                  const [x, y] = cellXY(mdp, i, C);
                  return <circle key={i} cx={x} cy={y} r={C * (0.45 + 0.6 * (d / maxD))} fill="none" stroke={st.dV[i] > 0 ? "var(--accent)" : "var(--link-1)"} strokeWidth={3} style={{ animation: "rlRipple 900ms ease-out forwards", transformBox: "fill-box", transformOrigin: "center" }} />;
                })}
              </g>
            )}
            {showPi && (
              <g {...pL.props} pointerEvents="none">
                {live.map((i) => {
                  const [x, y] = cellXY(mdp, i, C);
                  const flip = st.flipped.includes(i);
                  return <PolicyArrow key={i} x={x} y={y - (nums ? 6 : 0)} a={showPi[i]} k={0.85} strong={pL.on || flip} color={flip ? "var(--link-4)" : "var(--link-2)"} />;
                })}
              </g>
            )}
            {nums && live.map((i) => {
              const [x, y] = cellXY(mdp, i, C);
              return <text key={i} x={x} y={y + C / 2 - 6} fontSize={11} textAnchor="middle" fill="var(--ink)" className="font-mono" pointerEvents="none">{fmt(st.V[i], 2)}</text>;
            })}
            <rect x={(chosen % mdp.cols) * C + 2} y={Math.floor(chosen / mdp.cols) * C + 2} width={C - 4} height={C - 4} rx={7} fill="none" stroke="var(--ink)" strokeWidth={2.5} strokeDasharray="5 4" pointerEvents="none" />
          </svg>
        </div>
        <div className="text-xs">
          <p className="mb-1 font-mono text-muted">Bellman backup of {cellName(chosen)} (V = {fmt(st.V[chosen], 3)})</p>
          <ul className="space-y-1 font-mono">
            {backups.map((b) => {
              const win = b.a === bestA;
              return (
                <li key={b.a} {...(win ? mL.props : {})} className="rounded border px-2 py-1" style={{ borderColor: win ? "var(--link-4)" : "var(--line)", background: win && mL.on ? "color-mix(in srgb, var(--link-4) 15%, transparent)" : undefined }}>
                  <span className="mr-1 text-sm">{ACTIONS[b.a].arrow}</span>
                  {b.outs.map((o, k) => (
                    <span key={k}>
                      {k ? " + " : ""}
                      {b.outs.length > 1 || o.p !== 1 ? `${fmt(o.p, 2)}·` : ""}(<span {...rL.props} style={{ color: "var(--link-3)" }}>{fmt(o.r, 2)}</span>
                      {o.done ? "" : (
                        <>
                          {" + "}
                          <span {...gL.props} style={{ color: "var(--link-1)" }}>{fmt(gamma, 2)}</span>·<span {...nL.props} style={{ color: "var(--link-1)", textDecoration: nL.on ? "underline" : undefined }}>{fmt(st.V[o.s], 2)}</span>
                        </>
                      )})
                    </span>
                  ))}
                  {" = "}
                  <b style={{ color: win ? "var(--link-4)" : undefined }}>{fmt(b.q, 3)}</b>
                  {win && <span className="ml-1" style={{ color: "var(--link-4)" }}>{mode === "value" ? "← max" : "← π"}</span>}
                </li>
              );
            })}
          </ul>
          {mode === "value" && st.deltas.length > 1 && (
            <div className="mt-3">
              <LineChart
                label={`Largest change per sweep on a log scale, now ${fmt(st.deltas.at(-1)!, 5)}`}
                xMax={Math.max(10, st.deltas.length - 1)}
                log
                height={140}
                xLabel="sweep"
                yLabel="max |ΔV|"
                series={[
                  { label: "largest change", pts: st.deltas, color: "var(--accent)" },
                  { label: "γᵏ × first change", pts: st.deltas.map((_, k) => st.deltas[0] * gamma ** k), color: "var(--link-1)", dash: "4 3", width: 1.5 },
                ]}
              />
            </div>
          )}
        </div>
      </div>
    </Frame>
  );
}

export const demo: BellmanRippleProps = { map: "maze", modes: true };
