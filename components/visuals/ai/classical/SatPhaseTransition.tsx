"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { Stat, useStepper, useWidth } from "./kit";
import {
  clauseStatus,
  dpll,
  phasePoint,
  randomKSat,
  type Cnf,
  type DpllNode,
  type PhasePoint,
} from "@/lib/ml/classical";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type SatPhaseTransitionProps = {
  /** "party" = the 5-friend puzzle with switches and the DPLL tree · "tree" = DPLL tree for a
   *  random 3-SAT formula · "curve" = the random 3-SAT experiment · "both" = curve + tree */
  mode?: "party" | "tree" | "curve" | "both";
  /** clause/variable ratio α for the random formula (tree / both) */
  ratio?: number;
  /** variables in the random formula (tree / both; 6–40) */
  vars?: number;
  /** start the experiment running (curve / both) */
  autoplay?: boolean;
  title?: string;
  /**
   * on: "happy" (party: wishes satisfied by your switches) · "decisions" (guesses in the DPLL tree
   * on screen) · "points" (experiment ratios finished) · "ratio" (the α slider) · "unitOff"
   * (1 while unit propagation is switched off).
   */
  task?: TaskSpec & {
    on?: "happy" | "decisions" | "points" | "ratio" | "unitOff";
  };
};

/* ─── the party puzzle: 5 friends, 8 wishes ─── */
const FRIENDS = ["Ava", "Ben", "Cleo", "Dev", "Eli"];
const PARTY: Cnf = {
  n: 5,
  clauses: [
    [1, 2],
    [-1, -2],
    [-1, 3],
    [-3, -4],
    [-2, 4],
    [3, 4, 5],
    [-5, -1],
    [4, 5],
  ],
};
const WISH: string[] = [
  "Ava or Ben must come",
  "Ava and Ben won't both come",
  "if Ava comes, Cleo comes",
  "Cleo and Dev won't both come",
  "Ben comes only if Dev does",
  "at least one of Cleo, Dev, Eli",
  "Eli and Ava won't both come",
  "Dev or Eli must come",
];
const litName = (l: number, party: boolean) =>
  party
    ? `${l < 0 ? "¬" : ""}${FRIENDS[Math.abs(l) - 1][0]}`
    : `${l < 0 ? "¬" : ""}x${Math.abs(l)}`;

/* ─── the experiment ─── */
const SIZES = [20, 30, 40];
const RATIOS = Array.from({ length: 25 }, (_, i) => 2 + i * 0.25);
const TRIALS = 30;
const SIZE_COLOR = ["var(--link-1)", "var(--link-3)", "var(--accent)"];

/** Tree layout: leaves get consecutive x, parents sit over their children. */
function layout(nodes: DpllNode[]) {
  const kids = new Map<number, number[]>();
  nodes.forEach(
    (nd) =>
      nd.parent >= 0 &&
      kids.set(nd.parent, [...(kids.get(nd.parent) ?? []), nd.id]),
  );
  const x = new Map<number, number>();
  let leaf = 0;
  const go = (id: number): number => {
    const ch = kids.get(id) ?? [];
    const v = ch.length
      ? ch.map(go).reduce((s, a) => s + a, 0) / ch.length
      : leaf++;
    x.set(id, v);
    return v;
  };
  if (nodes.length) go(0);
  const depth = Math.max(1, ...nodes.map((nd) => nd.depth));
  return { x, leaves: Math.max(1, leaf), depth };
}

/**
 * Boolean satisfiability, live. "party": flip five friends in or out and try to satisfy eight
 * wishes (clauses); then press DPLL and watch the Davis–Putnam–Logemann–Loveland search tree grow —
 * green T / pink F branches, forced moves from unit propagation listed under each node, ✗ for a
 * clash, ✓ for a solution. Turn unit propagation off to watch the tree balloon. "curve": random
 * 3-SAT formulas at clause/variable ratio α from 2 to 8 are generated and solved in your browser
 * (30 per point, for 20, 30, 40 variables): the chance of being satisfiable (top) drops from 1 to 0
 * around α ≈ 4.3 — and the work DPLL needs (bottom, log scale) peaks right there.
 * Props: mode, ratio, vars, autoplay, title, task (see TaskOn).
 * Links: "clause" (1 — wishes / clauses), "unit" (2 — forced literals), "psat" (5 — P(satisfiable) curve),
 * "cost" (3 — decisions curve), "alpha" (4 — the ratio cursor).
 */
export function SatPhaseTransition({
  mode = "party",
  ratio: ratio0 = 4.3,
  vars: vars0 = 12,
  autoplay = false,
  title,
  task,
}: SatPhaseTransitionProps) {
  const party = mode === "party";
  const showTree = mode !== "curve";
  const showCurve = mode === "curve" || mode === "both";
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lClause = useLink("clause");
  const lUnit = useLink("unit");
  const lP = useLink("psat");
  const lCost = useLink("cost");
  const lA = useLink("alpha");

  const [alpha, setAlpha] = useState(ratio0);
  const [nv, setNv] = useState(Math.max(6, Math.min(40, vars0)));
  const [seed, setSeed] = useState(1);
  const [unit, setUnit] = useState(true);
  const [sw, setSw] = useState<number[]>([0, -1, -1, -1, -1, -1]);

  const cnf = useMemo(
    () =>
      party ? PARTY : randomKSat(nv, Math.round(alpha * nv), seed * 977 + nv),
    [party, nv, alpha, seed],
  );
  const res = useMemo(
    () => dpll(cnf, { unit, maxTree: 255, maxDecisions: 200000 }),
    [cnf, unit],
  );
  const st = useStepper(res.nodes.length, party ? 1.5 : 12);
  const [treeOn, setTreeOn] = useState(!party);
  useEffect(() => {
    st.reset();
    if (!party) st.setI(reduced ? res.nodes.length - 1 : 0);
    if (!party && !reduced) st.setPlaying(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [res]);

  const happy = PARTY.clauses.filter(
    (c) => clauseStatus(c, sw) === "sat",
  ).length;

  // ── experiment, computed in small slices so the curve grows while you watch ──
  const [pts, setPts] = useState<(PhasePoint | null)[][]>(() =>
    SIZES.map(() => RATIOS.map(() => null)),
  );
  const [running, setRunning] = useState(() => showCurve && autoplay);
  const cursor = useRef(0);
  const finished = pts.reduce((s, row) => s + row.filter(Boolean).length, 0);
  useEffect(() => {
    if (!running) return;
    let alive = true;
    let h = 0;
    const tick = () => {
      if (!alive) return;
      const t0 = performance.now();
      const total = SIZES.length * RATIOS.length;
      while (cursor.current < total && performance.now() - t0 < 12) {
        // interleave sizes so all three curves grow together
        const k = cursor.current++;
        const si = k % SIZES.length;
        const ri = Math.floor(k / SIZES.length);
        const p = phasePoint(SIZES[si], RATIOS[ri], TRIALS, 1);
        setPts((old) => {
          const nx = old.map((r) => r.slice());
          nx[si][ri] = p;
          return nx;
        });
      }
      if (cursor.current >= total) {
        setRunning(false);
        announce(
          "Experiment finished: satisfiable almost always below α 4, almost never above 5; hardest near 4.3 to 5.",
        );
        return;
      }
      h = window.setTimeout(tick, 16);
    };
    tick();
    return () => {
      alive = false;
      clearTimeout(h);
    };
  }, [running, announce]);
  const restart = () => {
    cursor.current = 0;
    setPts(SIZES.map(() => RATIOS.map(() => null)));
    setRunning(true);
  };

  const shown = res.nodes.slice(0, (treeOn ? st.i : -1) + 1);
  const decisionsShown = Math.max(0, shown.length - 1);
  const value =
    task?.on === "happy"
      ? happy
      : task?.on === "decisions"
        ? decisionsShown
        : task?.on === "points"
          ? finished
          : task?.on === "ratio"
            ? alpha
            : task?.on === "unitOff"
              ? unit
                ? 0
                : 1
              : happy;
  const done = useTask(task, value);

  const flip = (v: number) => {
    const nx = sw.slice();
    nx[v] = nx[v] > 0 ? -1 : 1;
    setSw(nx);
    const h = PARTY.clauses.filter((c) => clauseStatus(c, nx) === "sat").length;
    announce(
      `${FRIENDS[v - 1]} ${nx[v] > 0 ? "comes" : "stays home"}. ${h} of 8 wishes kept.`,
    );
  };
  const runDpll = () => {
    setTreeOn(true);
    st.reset();
    if (reduced) st.setI(res.nodes.length - 1);
    else st.setPlaying(true);
    announce(
      `DPLL ${res.sat ? "found an answer" : "proved there is no answer"} with ${res.decisions} guesses and ${res.propagations} forced moves.`,
    );
  };

  /* ─── tree drawing ─── */
  const [boxRef, cw] = useWidth<HTMLDivElement>(640);
  const TW = Math.max(300, Math.min(760, cw));
  const narrow = TW < 520;
  const TH = party ? 250 : narrow ? 260 : 230;
  const lay = useMemo(() => layout(res.nodes), [res.nodes]);
  const tx = (id: number) =>
    24 +
    ((lay.x.get(id) ?? 0) / Math.max(1, lay.leaves - 1 || 1)) * (TW - 48) +
    (lay.leaves === 1 ? (TW - 48) / 2 : 0);
  const ty = (d: number) =>
    24 + (d / Math.max(1, lay.depth)) * (TH - (party ? 70 : 40));
  const big = res.nodes.length > 60;
  const cur = shown[shown.length - 1];

  /* ─── curve drawing ─── */
  const CW = TW;
  const CH = narrow ? 330 : 300;
  const L = narrow ? 30 : 46;
  const R = 12;
  const top0 = 14;
  const top1 = narrow ? 140 : 130;
  const bot0 = narrow ? 178 : 160;
  const bot1 = narrow ? 296 : 270;
  const ax = (r: number) => L + ((r - 2) / 6) * (CW - L - R);
  const maxD = Math.max(10, ...pts.flat().map((p) => p?.medianDecisions ?? 1));
  const ly = (d: number) =>
    bot1 - (Math.log10(Math.max(1, d)) / Math.log10(maxD)) * (bot1 - bot0);
  const py = (p: number) => top1 - p * (top1 - top0);
  const path = (row: (PhasePoint | null)[], f: (p: PhasePoint) => number) =>
    row
      .map((p, i) => (p ? `${ax(RATIOS[i])},${f(p)}` : null))
      .filter(Boolean)
      .map((s, i) => `${i ? "L" : "M"}${s}`)
      .join(" ");

  const heading =
    title ??
    (party
      ? "Party planner: keep every wish"
      : showCurve
        ? "Random 3-SAT: the cliff and the mountain"
        : "DPLL search tree");

  return (
    <Frame
      title={heading}
      desc={
        party
          ? `${FRIENDS.map((f, i) => `${f} ${sw[i + 1] > 0 ? "in" : "out"}`).join(", ")}. ${happy} of 8 wishes kept.${treeOn ? ` DPLL tree: ${shown.length} nodes shown of ${res.nodes.length}.` : ""}`
          : `Random 3-SAT with ${nv} variables and ${cnf.clauses.length} clauses (ratio ${fmt(alpha)}): ${res.sat ? "satisfiable" : "unsatisfiable"}, ${res.decisions} guesses. ${showCurve ? `Experiment: ${finished} of ${SIZES.length * RATIOS.length} points done.` : ""}`
      }
      controls={
        <>
          {party && <Button onClick={runDpll}>Let DPLL solve it</Button>}
          {showTree && (treeOn || !party) && (
            <>
              <PlayButton
                playing={st.playing}
                onToggle={() => st.setPlaying(!st.playing)}
              />
              <Button onClick={() => st.step(1)}>Step</Button>
              <Button onClick={st.toEnd}>Whole tree</Button>
            </>
          )}
          {showTree && (
            <Button pressed={!unit} onClick={() => setUnit(!unit)}>
              {unit ? "Unit propagation: on" : "Unit propagation: OFF"}
            </Button>
          )}
          {!party && (
            <>
              <div className="flex w-full">
                <Slider
                  label="α = clauses / variables"
                  value={alpha}
                  min={1}
                  max={8}
                  step={0.1}
                  onChange={setAlpha}
                  format={(v) => fmt(v, 1)}
                  color="var(--link-4)"
                />
              </div>
              {showTree && (
                <div className="flex w-full">
                  <Slider
                    label="variables n"
                    value={nv}
                    min={6}
                    max={40}
                    onChange={setNv}
                  />
                </div>
              )}
              {showTree && (
                <Button onClick={() => setSeed(seed + 1)}>
                  New random formula
                </Button>
              )}
            </>
          )}
          {showCurve && (
            <>
              <Button onClick={finished ? restart : () => setRunning(!running)}>
                {running
                  ? "❚❚ running…"
                  : finished
                    ? "↻ Run again"
                    : "▶ Run experiment"}
              </Button>
              {running && (
                <Button onClick={() => setRunning(false)}>Pause</Button>
              )}
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={boxRef} className="w-full" />
      {party && (
        <div className="mb-3">
          <div
            className="flex flex-wrap justify-center gap-2"
            role="group"
            aria-label="Who comes to the party?"
          >
            {FRIENDS.map((f, i) => {
              const inn = sw[i + 1] > 0;
              return (
                <button
                  key={f}
                  type="button"
                  aria-pressed={inn}
                  onClick={() => flip(i + 1)}
                  className="flex min-h-11 flex-col items-center rounded-xl border px-3 py-1 text-sm"
                  style={{
                    borderColor: inn ? "var(--accent)" : "var(--line)",
                    background: inn
                      ? "color-mix(in srgb, var(--accent) 14%, transparent)"
                      : undefined,
                  }}
                >
                  <svg
                    viewBox="-12 -30 24 44"
                    width={22}
                    height={40}
                    aria-hidden
                  >
                    <circle
                      cx={0}
                      cy={-22}
                      r={6}
                      fill={inn ? "var(--accent)" : "var(--muted)"}
                    />
                    <path
                      d={
                        inn
                          ? "M0,-16 L0,0 M0,0 L-6,12 M0,0 L6,12 M0,-13 L-9,-24 M0,-13 L9,-24"
                          : "M0,-16 L0,0 M0,0 L-5,12 M0,0 L5,12 M0,-13 L-6,-3 M0,-13 L6,-3"
                      }
                      stroke={inn ? "var(--accent)" : "var(--muted)"}
                      strokeWidth={2.4}
                      strokeLinecap="round"
                      fill="none"
                    />
                  </svg>
                  <span className={inn ? "text-accent" : "text-muted"}>
                    {f} {inn ? "in" : "out"}
                  </span>
                </button>
              );
            })}
          </div>
          <ul
            className="mt-3 grid gap-1 text-sm sm:grid-cols-2"
            {...lClause.props}
          >
            {PARTY.clauses.map((c, i) => {
              const s = clauseStatus(c, sw);
              const ok = s === "sat";
              return (
                <li
                  key={i}
                  className={`flex items-center gap-2 rounded-lg border px-2 py-1 ${ok ? "border-ok" : "border-line"}`}
                  style={{
                    outline: lClause.on ? "2px solid var(--link-1)" : undefined,
                  }}
                >
                  <span className={ok ? "text-ok" : "text-bad"} aria-hidden>
                    {ok ? "✓" : "✗"}
                  </span>
                  <span className="flex-1">{WISH[i]}</span>
                  <span
                    className="font-mono text-xs"
                    style={{ color: "var(--link-1)" }}
                  >
                    ({c.map((l) => litName(l, true)).join(" ∨ ")})
                  </span>
                  <span className="sr-only">{ok ? "kept" : "broken"}</span>
                </li>
              );
            })}
          </ul>
          <p
            className={`mt-2 text-center text-sm ${happy === 8 ? "font-bold text-ok" : "text-muted"}`}
          >
            {happy === 8
              ? "Every wish kept — the formula is satisfied!"
              : `${happy} of 8 wishes kept`}
          </p>
        </div>
      )}

      {showTree && (treeOn || !party) && (
        <div>
          <div className="mb-1 flex flex-wrap items-center justify-center gap-1.5">
            <Stat
              label="guesses shown"
              value={decisionsShown}
              color="var(--ink)"
            />
            <Stat
              label="total guesses"
              value={res.decisions.toLocaleString()}
            />
            <Stat
              label="forced moves"
              value={res.propagations.toLocaleString()}
              color="var(--link-2)"
            />
            <Stat
              label="answer"
              value={res.sat ? "SAT ✓" : "UNSAT ✗"}
              color={res.sat ? "var(--ok)" : "var(--bad)"}
            />
          </div>
          <svg
            viewBox={`0 0 ${TW} ${TH}`}
            className="w-full"
            role="img"
            aria-label={`DPLL search tree, ${shown.length} of ${res.nodes.length} nodes shown${res.nodes.length >= 255 ? " (tree cut at 255 nodes)" : ""}.`}
          >
            {shown.map((nd) =>
              nd.parent >= 0 ? (
                <g key={`e${nd.id}`}>
                  <line
                    x1={tx(nd.parent)}
                    y1={ty(nd.depth - 1)}
                    x2={tx(nd.id)}
                    y2={ty(nd.depth)}
                    stroke={nd.val ? "var(--link-2)" : "var(--link-4)"}
                    strokeWidth={big ? 1 : 2}
                  />
                  {!big && (
                    <text
                      x={(tx(nd.parent) + tx(nd.id)) / 2 + (nd.val ? -8 : 8)}
                      y={(ty(nd.depth - 1) + ty(nd.depth)) / 2}
                      fontSize={12}
                      textAnchor="middle"
                      fill={nd.val ? "var(--link-2)" : "var(--link-4)"}
                      className="font-mono"
                    >
                      {litName(nd.val ? nd.v : -nd.v, party)}
                    </text>
                  )}
                </g>
              ) : null,
            )}
            {shown.map((nd) => {
              const x = tx(nd.id);
              const y = ty(nd.depth);
              const isCur = cur && nd.id === cur.id;
              const col =
                nd.status === "conflict"
                  ? "var(--bad)"
                  : nd.status === "sat"
                    ? "var(--ok)"
                    : "var(--ink)";
              return (
                <g key={nd.id}>
                  <circle
                    cx={x}
                    cy={y}
                    r={big ? 2.6 : isCur ? 9 : 7}
                    fill={nd.status === "open" ? "var(--surface)" : col}
                    stroke={col}
                    strokeWidth={2}
                  />
                  {!big && nd.status !== "open" && (
                    <text
                      x={x}
                      y={y + 4}
                      fontSize={10}
                      textAnchor="middle"
                      fill="var(--surface)"
                      fontWeight={700}
                    >
                      {nd.status === "sat" ? "✓" : "✗"}
                    </text>
                  )}
                  {party && (nd.units.length > 0 || nd.pures.length > 0) && (
                    <text
                      x={x}
                      y={y + 22}
                      fontSize={11}
                      textAnchor="middle"
                      fill="var(--link-2)"
                      className="font-mono"
                      {...lUnit.props}
                      fontWeight={lUnit.on ? 700 : 400}
                    >
                      ⇒{" "}
                      {[...nd.units, ...nd.pures]
                        .slice(0, 5)
                        .map((l) => litName(l, party))
                        .join(" ")}
                      {nd.units.length + nd.pures.length > 5 ? " …" : ""}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
          {cur && !big && (
            <p className="text-center text-sm text-muted" aria-live="polite">
              {cur.parent < 0
                ? cur.units.length
                  ? `Before any guess, forced: ${cur.units.map((l) => litName(l, party)).join(", ")}.`
                  : "Start: nothing is forced yet, so DPLL must guess."
                : `Guess ${litName(cur.val ? cur.v : -cur.v, party)}${cur.units.length ? `, which forces ${cur.units.map((l) => litName(l, party)).join(", ")}` : ""}${cur.status === "conflict" ? (party ? " — a wish breaks: back up!" : " — a clause is broken: back up!") : cur.status === "sat" ? (party ? " — every wish kept!" : " — every clause satisfied!") : "."}`}
            </p>
          )}
        </div>
      )}

      {showCurve && (
        <div className="mt-3">
          <svg
            viewBox={`0 0 ${CW} ${CH}`}
            className="w-full"
            role="img"
            aria-label={`Random 3-SAT experiment: ${finished} of ${SIZES.length * RATIOS.length} points. Top: probability satisfiable against α. Bottom: median DPLL guesses, log scale.`}
          >
            {/* axes */}
            {[top1, bot1].map((y) => (
              <line
                key={y}
                x1={L}
                x2={CW - R}
                y1={y}
                y2={y}
                stroke="var(--line)"
              />
            ))}
            {[2, 3, 4, 5, 6, 7, 8].map((r) => (
              <g key={r}>
                <line
                  x1={ax(r)}
                  x2={ax(r)}
                  y1={top0}
                  y2={bot1}
                  stroke="var(--line)"
                  strokeDasharray="2 4"
                />
                <text
                  x={ax(r)}
                  y={bot1 + 16}
                  fontSize={12}
                  textAnchor="middle"
                  fill="var(--muted)"
                >
                  {r}
                </text>
              </g>
            ))}
            <text
              x={CW - R}
              y={bot1 + 30}
              fontSize={12}
              textAnchor="end"
              fill="var(--link-4)"
            >
              α = clauses ÷ variables
            </text>
            <text
              x={L - 6}
              y={py(1) + 4}
              fontSize={11}
              textAnchor="end"
              fill="var(--muted)"
            >
              1
            </text>
            <text
              x={L - 6}
              y={py(0) + 4}
              fontSize={11}
              textAnchor="end"
              fill="var(--muted)"
            >
              0
            </text>
            <text
              x={L + 6}
              y={top0 + 12}
              fontSize={12}
              fill="var(--accent)"
              {...lP.props}
            >
              chance it can be satisfied
            </text>
            <text
              x={L + 6}
              y={bot0 + 2}
              fontSize={12}
              fill="var(--link-3)"
              {...lCost.props}
            >
              work for DPLL (median guesses, log)
            </text>
            {/* 4.27 marker */}
            <line
              x1={ax(4.27)}
              x2={ax(4.27)}
              y1={top0}
              y2={bot1}
              stroke="var(--muted)"
              strokeWidth={1.2}
              strokeDasharray="6 3"
            />
            <text
              x={ax(4.27) + 4}
              y={top1 + 16}
              fontSize={11}
              fill="var(--muted)"
            >
              4.27
            </text>
            {/* curves */}
            {SIZES.map((s, si) => (
              <g key={s}>
                <path
                  d={path(pts[si], (p) => py(p.pSat))}
                  fill="none"
                  stroke={SIZE_COLOR[si]}
                  strokeWidth={lP.on ? 4 : 2.5}
                  {...lP.props}
                />
                <path
                  d={path(pts[si], (p) => ly(p.medianDecisions))}
                  fill="none"
                  stroke={SIZE_COLOR[si]}
                  strokeWidth={lCost.on ? 4 : 2.5}
                  strokeDasharray="5 3"
                  {...lCost.props}
                />
                {pts[si].map(
                  (p, i) =>
                    p && (
                      <circle
                        key={i}
                        cx={ax(RATIOS[i])}
                        cy={py(p.pSat)}
                        r={2.4}
                        fill={SIZE_COLOR[si]}
                      />
                    ),
                )}
              </g>
            ))}
            {/* α cursor */}
            <g {...lA.props}>
              <line
                x1={ax(Math.max(2, Math.min(8, alpha)))}
                x2={ax(Math.max(2, Math.min(8, alpha)))}
                y1={top0}
                y2={bot1}
                stroke="var(--link-4)"
                strokeWidth={lA.on ? 4 : 2}
              />
            </g>
            {/* legend */}
            {!narrow &&
              SIZES.map((s, si) => (
                <g
                  key={`lg${s}`}
                  transform={`translate(${CW - R - 222 + si * 74} ${top0 + 26})`}
                >
                  <line
                    x1={0}
                    x2={18}
                    y1={0}
                    y2={0}
                    stroke={SIZE_COLOR[si]}
                    strokeWidth={3}
                  />
                  <text x={22} y={4} fontSize={11} fill="var(--ink)">
                    n = {s}
                  </text>
                </g>
              ))}
          </svg>
          {narrow && (
            <p className="mb-1 flex justify-center gap-3 text-xs">
              {SIZES.map((sz, si) => (
                <span key={sz} style={{ color: SIZE_COLOR[si] }}>
                  ━ n = {sz}
                </span>
              ))}
            </p>
          )}
          <div className="flex flex-wrap justify-center gap-1.5">
            <Stat
              label="points done"
              value={`${finished}/${SIZES.length * RATIOS.length}`}
            />
            <Stat
              label="formulas solved"
              value={(finished * TRIALS).toLocaleString()}
              color="var(--accent)"
            />
          </div>
        </div>
      )}
    </Frame>
  );
}

export const demo: SatPhaseTransitionProps = {
  mode: "both",
  vars: 14,
  ratio: 4.3,
};
