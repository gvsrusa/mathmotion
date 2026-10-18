"use client";
// @visual view
// @height 640
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { makeRng } from "@/lib/math/probability";
import { distAfter, normalizeRows, sampleRow, stationary, tvDistance, type Matrix } from "@/lib/math/stochastic";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type MarkovChainProps = {
  /** state names (2–5) */
  states?: string[];
  /** transition matrix: P[i][j] = chance to hop from state i to state j (rows are normalised) */
  P?: number[][];
  /** starting state index */
  start?: number;
  /** show sliders to change the selected state's outgoing probabilities */
  editable?: boolean;
  /** which panels: the hopping diagram, the matrix (v·P), or both (default) */
  view?: "graph" | "matrix" | "both";
  seed?: number;
  title?: string;
  /**
   * on: "steps" (hops taken) · "pi0" (stationary probability of the first state — change P to hit a target) ·
   * "gap" (total-variation distance between your visit frequencies and π; use atMost) · "dist0" (exact chance of
   * being in the first state after the hops taken).
   */
  task?: TaskSpec & { on?: "steps" | "pi0" | "gap" | "dist0" };
};

const W = 400;
const RN = 26;
const DEFAULT_P = [
  [0.9, 0.1],
  [0.5, 0.5],
];

/**
 * A Markov chain as states joined by arrows (thickness = probability). An orange token hops at random following
 * the arrows; underneath, bars compare the exact distribution after n hops (green, v₀Pⁿ), how often the token has
 * actually visited each state (blue outline) and the stationary distribution π with πP = π (orange ticks). The
 * matrix panel shows P and steps the row vector v ↦ vP by hand. Editable mode adds sliders for the selected
 * state's outgoing probabilities (the self-loop takes the rest).
 * Links: "P" arrows / matrix (1), "v" distribution after n hops (2), "pi" stationary distribution (5).
 */
export function MarkovChain({ states = ["Sunny", "Rainy"], P: P0 = DEFAULT_P, start = 0, editable = false, view = "both", seed = 7, title, task }: MarkovChainProps) {
  const n = Math.max(2, Math.min(5, states.length));
  const fix = (M: number[][]): Matrix => normalizeRows(Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => M[i]?.[j] ?? 0)));
  const [P, setP] = useState<Matrix>(() => fix(P0));
  const [s0, setS0] = useState(Math.max(0, Math.min(n - 1, start)));
  const [cur, setCur] = useState(s0);
  const [steps, setSteps] = useState(0);
  const [visits, setVisits] = useState<number[]>(() => Array.from({ length: n }, (_, i) => (i === s0 ? 1 : 0)));
  const [hop, setHop] = useState<{ from: number; to: number; ph: number } | null>(null);
  const [playing, setPlaying] = useState(false);
  const [sel, setSel] = useState(0);
  const [vSteps, setVSteps] = useState(0); // matrix panel: manual v·P steps
  const rng = useRef(makeRng(seed));
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lP = useLink("P");
  const lv = useLink("v");
  const lpi = useLink("pi");

  const pi = useMemo(() => stationary(P), [P]);
  const e0 = useMemo(() => Array.from({ length: n }, (_, i) => (i === s0 ? 1 : 0)), [n, s0]);
  const exact = useMemo(() => distAfter(P, e0, steps), [P, e0, steps]);
  const total = visits.reduce((a, b) => a + b, 0);
  const freq = visits.map((v) => v / Math.max(1, total));
  const gap = tvDistance(freq, pi);

  const commit = (to: number) => {
    setCur(to);
    setSteps((s) => s + 1);
    setVisits((v) => v.map((c, i) => c + (i === to ? 1 : 0)));
  };
  const hopOnce = () => {
    const to = sampleRow(P[cur], rng.current.next());
    if (reduced) {
      commit(to);
      announce(`Hopped to ${states[to]}.`);
    } else setHop({ from: cur, to, ph: 0 });
  };
  const fast = (k: number) => {
    setHop(null);
    let c = cur;
    const v = visits.slice();
    for (let i = 0; i < k; i++) {
      c = sampleRow(P[c], rng.current.next());
      v[c]++;
    }
    setCur(c);
    setVisits(v);
    setSteps((s) => s + k);
    announce(`${k} more hops. Visit shares: ${states.map((s, i) => `${s} ${fmt((100 * v[i]) / v.reduce((a, b) => a + b, 0), 0)}%`).join(", ")}.`);
  };
  const reset = (st = s0) => {
    setHop(null);
    setPlaying(false);
    setCur(st);
    setSteps(0);
    setVSteps(0);
    setVisits(Array.from({ length: n }, (_, i) => (i === st ? 1 : 0)));
    rng.current = makeRng(seed);
  };

  useRaf(!!hop || playing, (dt) => {
    if (hop) {
      const ph = hop.ph + dt * (playing ? 3 : 2);
      if (ph >= 1) {
        commit(hop.to);
        setHop(null);
      } else setHop({ ...hop, ph });
    } else if (playing) hopOnce();
  });

  const setProb = (i: number, j: number, p: number) => {
    const row = P[i].slice();
    row[j] = p;
    let others = row.reduce((s, x, k) => s + (k === i ? 0 : x), 0);
    if (others > 1) {
      for (let k = 0; k < n; k++) if (k !== i && k !== j) row[k] *= Math.max(0, 1 - p) / Math.max(1e-9, others - p);
      others = 1;
    }
    row[i] = Math.max(0, 1 - others);
    const np = P.map((r, k) => (k === i ? row : r));
    setP(np);
    reset();
  };

  const value = task?.on === "pi0" ? pi[0] : task?.on === "gap" ? (steps >= 50 ? gap : NaN) : task?.on === "dist0" ? exact[0] : steps;
  const done = useTask(task, value);

  // ---- layout ----
  const H = n === 2 ? 160 : n === 3 ? 285 : 340;
  const CY = n === 2 ? 80 : n === 3 ? 172 : 175;
  const pos = Array.from({ length: n }, (_, i) => {
    if (n === 2) return { x: 105 + i * 190, y: CY };
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
    return { x: 200 + 135 * Math.cos(a), y: CY + 92 * Math.sin(a) };
  });
  const arrow = (i: number, j: number) => {
    const A = pos[i];
    const B = pos[j];
    if (i === j) {
      const ang = n === 2 ? (i === 0 ? Math.PI : 0) : Math.atan2(A.y - CY, A.x - 200);
      const cx = A.x + Math.cos(ang) * (RN + 16);
      const cy = A.y + Math.sin(ang) * (RN + 16);
      return { loop: true as const, cx, cy, lx: A.x + Math.cos(ang) * (RN + 42), ly: A.y + Math.sin(ang) * (RN + 42) + 4 };
    }
    const dx = B.x - A.x;
    const dy = B.y - A.y;
    const L = Math.hypot(dx, dy);
    const nx = -dy / L;
    const ny = dx / L;
    const off = 26;
    const c = { x: (A.x + B.x) / 2 + nx * off * 2, y: (A.y + B.y) / 2 + ny * off * 2 };
    const t0 = { x: A.x + ((c.x - A.x) / Math.hypot(c.x - A.x, c.y - A.y)) * RN, y: A.y + ((c.y - A.y) / Math.hypot(c.x - A.x, c.y - A.y)) * RN };
    const t1 = { x: B.x + ((c.x - B.x) / Math.hypot(c.x - B.x, c.y - B.y)) * (RN + 4), y: B.y + ((c.y - B.y) / Math.hypot(c.x - B.x, c.y - B.y)) * (RN + 4) };
    const ang = Math.atan2(t1.y - c.y, t1.x - c.x);
    return { loop: false as const, A: t0, B: t1, c, ang, lx: 0.25 * t0.x + 0.5 * c.x + 0.25 * t1.x, ly: 0.25 * t0.y + 0.5 * c.y + 0.25 * t1.y + 4 };
  };
  const tokenAt = (() => {
    if (!hop) return pos[cur];
    const g = arrow(hop.from, hop.to);
    const t = hop.ph;
    if (g.loop) {
      const ang = 2 * Math.PI * t;
      const A = pos[hop.from];
      const r = Math.hypot(g.cx - A.x, g.cy - A.y);
      const base = Math.atan2(A.y - g.cy, A.x - g.cx);
      return { x: g.cx + r * Math.cos(base + ang), y: g.cy + r * Math.sin(base + ang) };
    }
    const u = 1 - t;
    return { x: u * u * g.A.x + 2 * u * t * g.c.x + t * t * g.B.x, y: u * u * g.A.y + 2 * u * t * g.c.y + t * t * g.B.y };
  })();

  const vRow = distAfter(P, e0, vSteps);
  const pct = (x: number) => `${fmt(100 * x, 1)}%`;
  const editPairs: [number, number][] = [];
  for (const i of n === 2 ? [0, 1] : [sel]) for (let j = 0; j < n; j++) if (j !== i) editPairs.push([i, j]);
  const showGraph = view !== "matrix";
  const showMatrix = view !== "graph";
  const BW = 360;
  const barH = 28;

  return (
    <Frame
      title={title ?? "Hopping between states"}
      desc={`States ${states.join(", ")}. Token at ${states[cur]} after ${steps} hops. Exact distribution: ${states.map((s, i) => `${s} ${pct(exact[i])}`).join(", ")}. Stationary: ${states.map((s, i) => `${s} ${pct(pi[i])}`).join(", ")}.`}
      controls={
        <>
          {showGraph && (
            <div className="flex flex-wrap items-center gap-2">
              <Button onClick={hopOnce}>hop once</Button>
              <PlayButton playing={playing} onToggle={() => (reduced ? fast(20) : setPlaying((p) => !p))} />
              <Button onClick={() => fast(100)}>+100 hops</Button>
              <Button onClick={() => fast(1000)}>+1000</Button>
              <Button onClick={() => reset()}>↺ reset</Button>
            </div>
          )}
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Start state">
            <span className="text-sm text-muted">start in</span>
            {states.slice(0, n).map((s, i) => (
              <Button
                key={s}
                pressed={s0 === i}
                onClick={() => {
                  setS0(i);
                  reset(i);
                }}
              >
                {s}
              </Button>
            ))}
          </div>
          {editable && (
            <div className="flex w-full flex-wrap items-center gap-x-5 gap-y-2">
              {n > 2 && (
                <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Edit state">
                  <span className="text-sm text-muted">edit arrows out of</span>
                  {states.slice(0, n).map((s, i) => (
                    <Button key={s} pressed={sel === i} onClick={() => setSel(i)}>
                      {s}
                    </Button>
                  ))}
                </div>
              )}
              {editPairs.map(([i, j]) => (
                <Slider key={`${i}-${j}`} label={`${states[i]}→${states[j]}`} value={P[i][j]} min={0} max={1} step={0.05} format={(v) => fmt(v, 2)} color="var(--link-1)" onChange={(v) => setProb(i, j, v)} />
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {showGraph && (
        <>
          <p className="mb-1 font-mono text-sm tabular-nums" aria-live="off">
            {steps} hop{steps === 1 ? "" : "s"} · now: <span style={{ color: "var(--accent)" }}>{states[cur]}</span> · gap to π {fmt(gap, 3)}
          </p>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`State diagram with ${n} states; the token is at ${states[cur]}.`}>
            <defs />
            {pos.map((_, i) =>
              pos.map((__, j) => {
                const p = P[i][j];
                if (p < 1e-6) return null;
                const g = arrow(i, j);
                const sw = 1 + 6 * p + (lP.on ? 1.5 : 0);
                const active = hop && hop.from === i && hop.to === j;
                const col = active ? "var(--accent)" : "var(--link-1)";
                return (
                  <g key={`${i}-${j}`} {...lP.props}>
                    {g.loop ? (
                      <circle cx={g.cx} cy={g.cy} r={16} fill="none" stroke={col} strokeWidth={sw} strokeOpacity={0.85} />
                    ) : (
                      <>
                        <path d={`M${g.A.x},${g.A.y} Q${g.c.x},${g.c.y} ${g.B.x},${g.B.y}`} fill="none" stroke={col} strokeWidth={sw} strokeOpacity={0.85} />
                        <path
                          d={`M${g.B.x},${g.B.y} l${-11 * Math.cos(g.ang - 0.4)},${-11 * Math.sin(g.ang - 0.4)} M${g.B.x},${g.B.y} l${-11 * Math.cos(g.ang + 0.4)},${-11 * Math.sin(g.ang + 0.4)}`}
                          stroke={col}
                          strokeWidth={2.5}
                          strokeLinecap="round"
                        />
                      </>
                    )}
                    <text x={g.lx} y={g.ly} fontSize={14} textAnchor="middle" fill="var(--ink)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" className="font-mono">
                      {fmt(p, 2)}
                    </text>
                  </g>
                );
              }),
            )}
            {pos.map((q, i) => (
              <g key={i}>
                <circle cx={q.x} cy={q.y} r={RN} fill="var(--surface)" stroke={cur === i ? "var(--accent)" : "var(--ink)"} strokeWidth={cur === i ? 3 : 2} />
                <text x={q.x} y={q.y + 4} fontSize={states[i].length > 6 ? 11 : 13} textAnchor="middle" fill="var(--ink)">
                  {states[i]}
                </text>
              </g>
            ))}
            <circle cx={tokenAt.x + (hop ? 0 : RN * 0.72)} cy={tokenAt.y - (hop ? 0 : RN * 0.72)} r={7} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
          </svg>
          <svg viewBox={`0 0 ${W} ${n * (barH + 8) + 24}`} className="w-full" role="img" aria-label="Distribution bars">
            <text x={4} y={12} fontSize={12} fill="var(--link-2)">
              ■ exact after {steps} hops
            </text>
            <text x={165} y={12} fontSize={12} fill="var(--link-1)">
              □ visit share
            </text>
            <text x={268} y={12} fontSize={12} fill="var(--accent)">
              | stationary π
            </text>
            {states.slice(0, n).map((s, i) => {
              const y = 22 + i * (barH + 8);
              const x0 = 70;
              const bw = BW - x0 + 20;
              return (
                <g key={s}>
                  <text x={4} y={y + 19} fontSize={13} fill="var(--ink)">
                    {s}
                  </text>
                  <rect x={x0} y={y} width={bw} height={barH} fill="none" stroke="var(--line)" />
                  <rect x={x0} y={y + 3} width={bw * exact[i]} height={barH - 6} fill="var(--link-2)" fillOpacity={lv.on ? 0.95 : 0.6} {...lv.props} />
                  <rect x={x0} y={y + 1} width={bw * freq[i]} height={barH - 2} fill="none" stroke="var(--link-1)" strokeWidth={2} />
                  <line x1={x0 + bw * pi[i]} x2={x0 + bw * pi[i]} y1={y - 3} y2={y + barH + 3} stroke="var(--accent)" strokeWidth={lpi.on ? 5 : 3} {...lpi.props} />
                  <text x={x0 + 4} y={y + 19} fontSize={13} fill="var(--ink)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" className="font-mono">
                    {pct(exact[i])} · π {pct(pi[i])}
                  </text>
                </g>
              );
            })}
          </svg>
        </>
      )}
      {showMatrix && (
        <div className="mt-2 overflow-x-auto" tabIndex={0} aria-label="Matrix view">
          <div className="flex min-w-max flex-wrap items-center gap-3 font-mono text-sm tabular-nums">
            <table className="border-collapse" {...lv.props}>
              <caption className="text-left text-xs text-muted">v after {vSteps} step{vSteps === 1 ? "" : "s"}</caption>
              <tbody>
                <tr>
                  {vRow.map((x, i) => (
                    <td key={i} className="border border-line px-2 py-1" style={{ color: "var(--link-2)" }}>
                      {fmt(x, 3)}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
            <span aria-hidden>×</span>
            <table className="border-collapse" {...lP.props}>
              <caption className="text-left text-xs text-muted">P (row = from, column = to)</caption>
              <thead>
                <tr>
                  <th scope="col" className="px-1 text-xs font-normal text-muted">
                    <span className="sr-only">from / to</span>
                  </th>
                  {states.slice(0, n).map((s) => (
                    <th key={s} scope="col" className="px-2 text-xs font-normal text-muted">
                      {s.slice(0, 5)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {P.map((row, i) => (
                  <tr key={i}>
                    <th scope="row" className="px-1 text-right text-xs font-normal text-muted">
                      {states[i].slice(0, 5)}
                    </th>
                    {row.map((x, j) => (
                      <td key={j} className="border border-line px-2 py-1" style={{ color: "var(--link-1)" }}>
                        {fmt(x, 2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            <span aria-hidden>→ π =</span>
            <span style={{ color: "var(--accent)" }} {...lpi.props}>
              ({pi.map((x) => fmt(x, 3)).join(", ")})
            </span>
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            <Button onClick={() => setVSteps((v) => v + 1)}>v ← v·P</Button>
            <Button onClick={() => setVSteps((v) => v + 10)}>×10</Button>
            <Button onClick={() => setVSteps(0)}>↺</Button>
          </div>
        </div>
      )}
    </Frame>
  );
}

export const demo: MarkovChainProps = {
  states: ["Sunny", "Cloudy", "Rainy"],
  P: [
    [0.6, 0.3, 0.1],
    [0.3, 0.4, 0.3],
    [0.2, 0.4, 0.4],
  ],
  editable: true,
};
