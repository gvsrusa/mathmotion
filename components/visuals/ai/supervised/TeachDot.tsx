"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { Mascot, type Pose } from "../../Mascot";
import { gridPoint, makeRng, type Pt } from "@/lib/ml/nn";
import { NUMBER_RULES, SORT_RULES, curveAgreement, gridAgreement, quizPoints, type NumberRule, type SortRule } from "@/lib/ml/supervised";
import { useTrainer } from "../useTrainer";
import { Heatmap, PX, PY, PlaneGrid, PlanePoints, contourPath, classColor } from "../aiKit";

type RuleName = SortRule | NumberRule | "mine";

export type TeachDotProps = {
  /** "sort": examples are coloured dots and Dot learns which colour goes where; "number": examples are (input, output)
   *  pairs and Dot learns a curve. Default "sort". */
  kind?: "sort" | "number";
  /** The rule you teach. Secret rules colour (sort) or place (number) each example for you, so Dot's guess can be
   *  scored against the truth. sort: sky | island | checker | wave; number: ramp | hill | wave; "mine" = you decide
   *  every example yourself (no score). Default "island" / "hill". */
  rule?: RuleName;
  /** Rules offered as buttons (default: all for the kind, plus "mine"); [] hides the row. */
  rules?: RuleName[];
  /** Examples Dot is given at the start (default 0), drawn from the rule at seeded random places. */
  start?: number;
  /** Where the starting examples come from: the whole board or only its left half (a biased sample). */
  startRegion?: "all" | "left";
  /** Dot's brain: hidden layer widths of the network (default [8, 8] for sort, [16] for number). */
  brain?: number[];
  /** Show the true rule from the start (default false; there is always a "Peek" button for secret rules). */
  showRule?: boolean;
  seed?: number;
  title?: string;
  /** on: "examples" (count), "score" (fraction of the board, or of inputs, where Dot agrees with the secret rule, 0–1),
   *  "quiz" (fraction of the latest quiz Dot got right, 0–1; −1 before any quiz) */
  task?: TaskSpec & { on?: "examples" | "score" | "quiz" };
};

const SORT_NAMES = Object.keys(SORT_RULES) as SortRule[];
const NUM_NAMES = Object.keys(NUMBER_RULES) as NumberRule[];
const G = 40; // Dot's guess grid
const LIMIT = 900; // epochs of thinking after each new example
const TOL = 0.15; // number mode: "right" means within 0.15

/**
 * TeachDot — the first machine-learning moment: you teach Dot a rule only by showing examples, and watch Dot's
 * guess form live. A small neural network (lib/ml/nn.ts, trained in a Web Worker) fits your examples; the shaded
 * board (sort) or orange curve (number) is what Dot now believes about every place it has never seen. With a
 * secret rule your clicks are coloured or answered by the rule, so a score shows how much of the whole board Dot
 * gets right; "Quiz Dot" tests it on brand-new points. "Fib" flips the colour of new examples (label noise) and
 * the left-half start shows a biased sample. Keyboard: the board is one Tab stop: arrows move a cursor, Enter adds an
 * example, G grabs the nearest, Delete removes it (1/2 pick the colour in "mine" mode).
 * Links: "examples" (2 green, the example dots), "guess" (5 accent, Dot's guess), "rule" (1 blue, the true rule),
 * "score" (3 yellow, the score meter).
 */
export function TeachDot({ kind = "sort", rule: rule0, rules, start = 0, startRegion = "all", brain, showRule = false, seed = 1, title, task }: TeachDotProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const sort = kind === "sort";
  const [rule, setRule] = useState<RuleName>(rule0 ?? (sort ? "island" : "hill"));
  const secret = rule !== "mine";
  const sortF = sort && secret ? SORT_RULES[rule as SortRule].f : null;
  const numF = !sort && secret ? NUMBER_RULES[rule as NumberRule].f : null;
  const seedPts = (r: RuleName, m: number): Pt[] => {
    if (r === "mine" || !m) return [];
    const rng = makeRng(seed * 31 + 7);
    return Array.from({ length: m }, () => {
      const x = startRegion === "left" ? -0.95 + rng() * 0.85 : rng() * 1.9 - 0.95;
      const y = rng() * 1.9 - 0.95;
      return sort ? { x, y, label: SORT_RULES[r as SortRule].f(x, y) } : { x, y: NUMBER_RULES[r as NumberRule].f(x), label: 1 };
    });
  };
  const [pts, setPts] = useState<Pt[]>(() => seedPts(rule, start));
  const [paint, setPaint] = useState(1);
  const [fib, setFib] = useState(false);
  const [peek, setPeek] = useState(showRule);
  const [quiz, setQuiz] = useState<{ pts: [number, number][]; n: number } | null>(null);
  const quizSeed = useRef(seed * 101);
  const exL = useLink("examples");
  const gL = useLink("guess");
  const rL = useLink("rule");
  const sL = useLink("score");

  const cfg = useMemo(
    () =>
      sort
        ? { hidden: brain ?? [8, 8], activation: "tanh" as const, optimizer: "adam" as const, lr: 0.03, batch: 8, speed: 4, grid: G, maxEpochs: 1e9, features: ["x", "y"] as ("x" | "y")[], seed }
        : { hidden: brain ?? [16], activation: "tanh" as const, optimizer: "adam" as const, lr: 0.03, batch: 8, speed: 4, grid: G, maxEpochs: 1e9, features: ["x"] as ("x" | "y")[], problem: "regression" as const, seed },
    [sort, brain, seed],
  );
  const data = useMemo(() => ({ train: sort ? pts : pts.map((p) => ({ x: p.x, y: 0, label: p.y })), test: [] }), [pts, sort]);
  const tr = useTrainer(cfg, data, { reducedEpochs: 400 });
  const snap = tr.snap;
  const since = useRef(0);
  const { play, pause } = tr;
  // a new example (or a moved one) wakes Dot up; Dot thinks for LIMIT epochs, then rests
  useEffect(() => {
    if (!pts.length) return;
    since.current = -1;
    play();
  }, [data, pts.length, play]);
  useEffect(() => {
    if (!snap) return;
    if (since.current < 0) since.current = snap.epoch;
    if (tr.playing && snap.epoch - since.current > LIMIT) pause();
  }, [snap, tr.playing, pause]);

  const has = pts.length > 0 && !!snap && snap.grid.length === G * G;
  const curve = useMemo(() => (has && !sort ? Array.from(snap!.grid.slice(0, G)) : []), [has, sort, snap]);
  const score = !has || !secret ? 0 : sort ? gridAgreement(snap!.grid, G, sortF!) : curveAgreement(curve, numF!, TOL);
  const dotAt = (x: number, y: number) => {
    if (!has) return sort ? 0.5 : 0;
    const i = Math.max(0, Math.min(G - 1, Math.floor(((x + 1) / 2) * G)));
    const j = Math.max(0, Math.min(G - 1, Math.floor(((1 - y) / 2) * G)));
    return snap!.grid[(sort ? j : 0) * G + i];
  };
  const quizRes = quiz
    ? quiz.pts.map(([x, y]) => {
        const guess = dotAt(x, y);
        const right = sort ? (guess >= 0.5 ? 1 : 0) === sortF?.(x, y) : Math.abs(guess - (numF?.(x) ?? 0)) <= TOL;
        return { x, y, guess, right };
      })
    : [];
  const quizScore = quizRes.length ? quizRes.filter((q) => q.right).length / quizRes.length : -1;
  const value = task?.on === "score" ? score : task?.on === "quiz" ? quizScore : pts.length;
  const done = useTask(task, value);

  const edit = (next: Pt[]) => {
    const added = next.length > pts.length;
    // untouched examples keep their colour; new or moved ones are answered by the rule (or by you)
    const out = next.map((p) => {
      if (pts.includes(p)) return p;
      if (sort) {
        if (!secret) return p;
        const truth = SORT_RULES[rule as SortRule].f(p.x, p.y);
        return { ...p, label: fib ? 1 - truth : truth };
      }
      return { ...p, y: secret ? NUMBER_RULES[rule as NumberRule].f(p.x) : p.y, label: 1 };
    });
    setPts(out);
    setQuiz(null);
    if (added) {
      const p = out[out.length - 1];
      announce(sort ? `Example ${out.length}: ${p.label ? "orange" : "blue"}. Dot is thinking.` : `Example ${out.length}: input ${fmt(p.x)}, output ${fmt(p.y)}. Dot is thinking.`);
    }
  };
  const pickRule = (r: RuleName) => {
    setRule(r);
    setPts([]);
    setQuiz(null);
    setFib(false);
    tr.reset();
    announce(r === "mine" ? "Your own rule: you choose every example." : `Secret rule chosen. Dot has not seen any examples yet.`);
  };
  const forget = () => {
    setPts([]);
    setQuiz(null);
    tr.reset();
    announce("Dot forgot everything.");
  };
  const runQuiz = () => {
    quizSeed.current += 1;
    const q = quizPoints(sort ? 12 : 8, quizSeed.current);
    setQuiz({ pts: q, n: quizSeed.current });
    const res = q.filter(([x, y]) => (sort ? (dotAt(x, y) >= 0.5 ? 1 : 0) === sortF?.(x, y) : Math.abs(dotAt(x, y) - (numF?.(x) ?? 0)) <= TOL)).length;
    announce(`Quiz: Dot got ${res} of ${q.length} brand-new points right.`);
  };

  // Dot's mood
  const thinking = tr.playing && pts.length > 0;
  const trainAcc = snap && sort ? snap.trainAcc : NaN;
  const fitAll = sort ? trainAcc >= 0.999 : (snap?.trainLoss ?? 1) < 0.004;
  let pose: Pose = "wave";
  let say = sort ? "Tap the board to show me an example!" : "Tap the board to give me an input. Show me what comes out!";
  if (pts.length === 1) {
    pose = "think";
    say = "Just one example? Everything must be like that one!";
  } else if (pts.length > 1) {
    if (thinking) {
      pose = "think";
      say = "Hmm… let me look for the pattern…";
    } else if (secret && score >= 0.92) {
      pose = "cheer";
      say = `I think I've got your rule! I match it on ${Math.round(score * 100)}% of the board.`;
    } else if (secret) {
      pose = "point";
      say = fitAll ? "I fit every example you showed me… but am I right everywhere? Show me more!" : "Some examples don't fit my idea yet. Keep teaching!";
    } else {
      pose = fitAll ? "cheer" : "point";
      say = fitAll ? "My guess fits all your examples!" : "Still working on it. Show me more?";
    }
  }
  if (fib && secret && pts.length > 1 && !thinking) {
    pose = "oops";
    say = "Wait, some examples disagree with each other. I'll try to memorise them all anyway…";
  }
  if (quiz && quizRes.length) {
    pose = quizScore >= 0.9 ? "cheer" : quizScore >= 0.6 ? "point" : "oops";
    say = `Quiz: I got ${quizRes.filter((q) => q.right).length} of ${quizRes.length} new points right${quizScore >= 0.9 ? "!" : "."}`;
  }

  // drawings
  const ruleGrid = useMemo(() => {
    if (!sortF) return null;
    const n = 60;
    const g = new Float32Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) g[j * n + i] = sortF(...gridPoint(i, j, n));
    return g;
  }, [sortF]);
  const rulePath = ruleGrid ? contourPath(ruleGrid, 60, 0.5) : numF ? Array.from({ length: 81 }, (_, i) => -1 + i / 40).map((x, i) => `${i ? "L" : "M"}${PX(x).toFixed(1)},${PY(numF(x)).toFixed(1)}`).join("") : "";
  const guessPath = has ? (sort ? contourPath(snap!.grid, G, 0.5) : curve.map((v, i) => `${i ? "L" : "M"}${PX(-1 + (2 * (i + 0.5)) / G).toFixed(1)},${PY(Math.max(-1.2, Math.min(1.2, v))).toFixed(1)}`).join("")) : "";
  const names = rules ?? [...(sort ? SORT_NAMES : NUM_NAMES), "mine" as const];
  const ruleLabel = (r: RuleName) => (r === "mine" ? "My own rule" : sort ? SORT_RULES[r as SortRule].label : NUMBER_RULES[r as NumberRule].label);

  return (
    <Frame
      title={title ?? (sort ? "Teach Dot a rule" : "Teach Dot a number machine")}
      desc={`${pts.length} examples. ${secret ? `Secret rule ${ruleLabel(rule)}. Dot agrees with it on ${Math.round(score * 100)}% of the ${sort ? "board" : "inputs"}.` : "Your own rule."} ${thinking ? "Dot is learning." : ""}${quizScore >= 0 ? ` Last quiz ${Math.round(quizScore * 100)}% right.` : ""}`}
      controls={
        <>
          {names.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Rule to teach">
              <span className="mr-1 text-xs text-muted">Secret rule</span>
              {names.map((r) => (
                <button key={r} type="button" aria-pressed={rule === r} onClick={() => pickRule(r)} className="min-h-9 rounded-md border border-line px-2 py-1 text-xs hover:border-accent aria-pressed:border-accent aria-pressed:text-accent">
                  {r === "mine" ? "✎ " : ""}
                  {ruleLabel(r)}
                </button>
              ))}
            </div>
          )}
          {sort && !secret && (
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Colour of the next example">
              <span className="mr-1 text-xs text-muted">Paint</span>
              {[1, 0].map((c) => (
                <button key={c} type="button" aria-pressed={paint === c} onClick={() => setPaint(c)} className="flex min-h-9 items-center gap-1.5 rounded-md border border-line px-2 py-1 text-xs aria-pressed:border-accent">
                  <span className="inline-block h-3 w-3 rounded-full" style={{ background: classColor(c) }} aria-hidden />
                  {c ? "orange" : "blue"}
                </button>
              ))}
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            {secret && (
              <Button onClick={runQuiz}>
                ? Quiz Dot
              </Button>
            )}
            {secret && (
              <Button pressed={peek} onClick={() => setPeek(!peek)}>
                {peek ? "Hide the rule" : "Peek at the rule"}
              </Button>
            )}
            {sort && secret && (
              <Button pressed={fib} onClick={() => { setFib(!fib); announce(fib ? "Honest examples again." : "Fib mode: your next examples get the wrong colour."); }}>
                Fib to Dot
              </Button>
            )}
            <Button onClick={forget}>Forget all</Button>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-col items-center gap-3 sm:flex-row sm:items-start">
        <div className="w-full max-w-[26rem] shrink-0">
          <div className="relative aspect-square w-full overflow-hidden rounded-xl border border-line bg-surface-2">
            {sort && <Heatmap grid={has ? snap!.grid : null} n={G} mode="binary" strength={0.55} className="absolute inset-0 h-full w-full" />}
            <PlanePoints points={pts} editable activeClass={sort && !secret ? paint : 1} classes={sort && !secret ? 2 : 1} onChange={edit} onClass={(k) => setPaint(k)} label={sort ? "Teaching board" : "Number board: left to right is the input, up and down the output"} r={8}>
              <PlaneGrid />
              {!sort && (
                <g aria-hidden fontSize={13} fill="var(--muted)">
                  <text x={392} y={194} textAnchor="end">input →</text>
                  <text x={206} y={16}>↑ output</text>
                </g>
              )}
              {peek && rulePath && <path d={rulePath} fill="none" stroke="var(--link-1)" strokeWidth={rL.on ? 5 : 3} strokeDasharray="7 6" {...rL.props} />}
              {guessPath && <path d={guessPath} fill="none" stroke={sort ? "var(--ink)" : "var(--accent)"} strokeOpacity={sort ? 0.75 : 1} strokeWidth={gL.on ? 6 : sort ? 2.5 : 4} strokeLinecap="round" strokeLinejoin="round" {...gL.props} />}
              {exL.on && pts.map((p, i) => <circle key={`h${i}`} cx={PX(p.x)} cy={PY(p.y)} r={13} fill="none" stroke="var(--link-2)" strokeWidth={2.5} />)}
              {quizRes.map((q, i) => {
                const y = sort ? q.y : q.guess;
                return (
                  <g key={`q${quiz!.n}-${i}`} pointerEvents="none">
                    {!sort && numF && <line x1={PX(q.x)} x2={PX(q.x)} y1={PY(numF(q.x))} y2={PY(Math.max(-1.1, Math.min(1.1, y)))} stroke={q.right ? "var(--ok)" : "var(--bad)"} strokeWidth={2} strokeDasharray="3 3" />}
                    <circle cx={PX(q.x)} cy={PY(y)} r={11} fill={sort ? classColor(q.guess >= 0.5 ? 1 : 0) : "var(--surface)"} fillOpacity={sort ? 0.35 : 1} stroke={q.right ? "var(--ok)" : "var(--bad)"} strokeWidth={3} />
                    <text x={PX(q.x)} y={PY(y) + 5} textAnchor="middle" fontSize={14} fontWeight={700} fill={q.right ? "var(--ok)" : "var(--bad)"}>
                      {q.right ? "✓" : "✗"}
                    </text>
                  </g>
                );
              })}
            </PlanePoints>
            {!pts.length && (
              <div className="pointer-events-none absolute inset-x-0 bottom-3 text-center text-sm text-muted motion-safe:animate-pulse">tap anywhere to teach</div>
            )}
          </div>
        </div>
        <div className="flex w-full min-w-0 flex-col items-center gap-3 sm:items-stretch">
          <div className="flex justify-center" aria-live="polite">
            <Mascot pose={pose} say={say} size={reduced ? 84 : 96} />
          </div>
          <div className="w-full rounded-lg border border-line p-3" {...sL.props} style={{ borderColor: sL.on ? "var(--link-3)" : undefined }}>
            {secret ? (
              <>
                <div className="flex items-baseline justify-between gap-2 text-xs uppercase tracking-wider text-muted">
                  <span>Dot matches the secret rule</span>
                  <span className="font-mono text-lg normal-case tracking-normal tabular-nums" style={{ color: "var(--link-3)" }}>
                    {has ? `${Math.round(score * 100)}%` : "—"}
                  </span>
                </div>
                <div className="mt-2 h-3 w-full overflow-hidden rounded-full bg-surface-2" aria-hidden>
                  <div className="h-full rounded-full transition-[width] duration-300" style={{ width: `${has ? score * 100 : 0}%`, background: "var(--link-3)" }} />
                </div>
                <p className="mt-2 text-xs text-muted">{sort ? "of the whole board, including every place Dot has never been shown." : `of all inputs (within ${TOL} of the true output).`}</p>
              </>
            ) : (
              <p className="text-sm text-muted">Your own rule: only you know it, so only you can judge Dot. Does the {sort ? "shading" : "curve"} match what you had in mind?</p>
            )}
          </div>
          <dl className="grid w-full grid-cols-2 gap-2 font-mono text-xs tabular-nums">
            <div className="rounded-lg border border-line px-2 py-1.5" {...exL.props}>
              <dt className="text-muted">examples</dt>
              <dd className="text-base" style={{ color: "var(--link-2)" }}>{pts.length}</dd>
            </div>
            <div className="rounded-lg border border-line px-2 py-1.5">
              <dt className="text-muted">practice rounds</dt>
              <dd className="text-base">{snap?.epoch ?? 0}</dd>
            </div>
          </dl>
        </div>
      </div>
    </Frame>
  );
}

export const demo: TeachDotProps = { start: 6 };
