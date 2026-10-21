"use client";
// @visual view
// @height 760
import { useMemo, useState } from "react";
import { Button, Frame, Slider, useRaf } from "../../shared";
import { DotFigure, Stat } from "./kit";
import {
  TABLE,
  blocksKey,
  goalFromBlocks,
  holds,
  planBlocks,
  planOneGoalAtATime,
  strips,
  type Blocks,
  type Move,
} from "@/lib/ml/classical";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Preset = { id: string; label: string; start: string; goal: string };
const PRESETS: Preset[] = [
  { id: "sussman", label: "Tricky three", start: "AC|B", goal: "CBA" },
  { id: "flip", label: "Flip the tower", start: "ABCD", goal: "DCBA" },
  { id: "five", label: "Five blocks", start: "EB|AD|C", goal: "ABCDE" },
];

export type BlocksWorldPlannerProps = {
  /** starting world: stacks bottom→top split by "|", e.g. "AC|B" (C sits on A) */
  start?: string;
  /** goal picture in the same format, e.g. "CBA" (A on B on C) */
  goal?: string;
  /** preset ids for the picker: sussman, flip, five (default all) */
  presets?: string[];
  /** offer the "one goal at a time" planner (the Break-it button) */
  naive?: boolean;
  title?: string;
  /**
   * on: "yourMoves" (moves you made by hand, NaN until the goal is reached) · "planLength"
   * (moves in the planner's plan) · "expanded" (states A* expanded) · "goal" (1 when the world
   * matches the goal) · "naiveBroken" (1 after the one-goal-at-a-time planner ends with a goal undone).
   */
  task?: TaskSpec & {
    on?: "yourMoves" | "planLength" | "expanded" | "goal" | "naiveBroken";
  };
};

const parse = (s: string): Blocks =>
  s
    .split("|")
    .filter(Boolean)
    .map((x) => [...x]);
const COLORS: Record<string, string> = {
  A: "var(--link-1)",
  B: "var(--link-2)",
  C: "var(--link-3)",
  D: "var(--link-4)",
  E: "var(--accent)",
};

/** Fixed table slots (some empty) so blocks don't jump around between moves. */
type Slots = string[][];
function toSlots(b: Blocks, n: number): Slots {
  const s: Slots = Array.from({ length: n }, () => []);
  b.forEach((st, i) => (s[i] = st.slice()));
  return s;
}
function moveSlots(
  s: Slots,
  m: Move,
): { next: Slots; from: number; to: number } {
  const next = s.map((x) => x.slice());
  const from = next.findIndex((x) => x[x.length - 1] === m.block);
  next[from].pop();
  let to: number;
  if (m.to === TABLE) {
    // nearest empty slot to the right, else to the left
    const empties = next
      .map((x, i) => (x.length ? -1 : i))
      .filter((i) => i >= 0);
    to = empties.sort(
      (a, b) => Math.abs(a - from - 0.4) - Math.abs(b - from - 0.4),
    )[0];
  } else to = next.findIndex((x) => x[x.length - 1] === m.to);
  next[to].push(m.block);
  return { next, from, to };
}
const fromSlots = (s: Slots): Blocks => s.filter((x) => x.length);

/**
 * STRIPS blocks world with Dot as the crane operator. Tap a top block, then tap where it should
 * go (another block or an empty spot on the table) — in the "Now" world to solve it yourself, or
 * in the small "Goal" picture to change the goal. "Plan it!" runs A* (heuristic: goal facts not
 * yet true) and BFS, shows how many states each expanded, and the crane carries out the plan with
 * each action's STRIPS precondition / add / delete lists. "One goal at a time" chases the goals in
 * order and never looks back — on the tricky three (the Sussman anomaly) it always wrecks a goal
 * it already reached.
 * Props: start, goal, presets, naive, title, task (see TaskOn).
 * Links: "pre" (1 — preconditions), "add" (2 — add list), "del" (4 — delete list), "goal" (5 — goal picture).
 */
export function BlocksWorldPlanner({
  start = PRESETS[0].start,
  goal = PRESETS[0].goal,
  presets = PRESETS.map((p) => p.id),
  naive = true,
  title = "Blocks world: Dot's crane",
  task,
}: BlocksWorldPlannerProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lPre = useLink("pre");
  const lAdd = useLink("add");
  const lDel = useLink("del");
  const lGoal = useLink("goal");
  const [startS, setStartS] = useState(start);
  const [goalS, setGoalS] = useState(goal);
  const nBlocks = useMemo(
    () => Math.max(parse(startS).flat().length, 3),
    [startS],
  );
  const [now, setNow] = useState<Slots>(() =>
    toSlots(parse(start), parse(start).flat().length),
  );
  const [goalW, setGoalW] = useState<Slots>(() =>
    toSlots(parse(goal), parse(goal).flat().length),
  );
  const [held, setHeld] = useState<{
    where: "now" | "goal";
    block: string;
  } | null>(null);
  const [mine, setMine] = useState(0);
  const [queue, setQueue] = useState<Move[]>([]);
  const [planInfo, setPlanInfo] = useState<{
    kind: "astar" | "naive";
    plan: Move[];
    astar?: number;
    bfs?: number;
    holding?: boolean[];
  } | null>(null);
  const [anim, setAnim] = useState<{
    m: Move;
    from: number;
    to: number;
    t: number;
    next: Slots;
  } | null>(null);
  const [speed, setSpeed] = useState(1);
  const [stepIdx, setStepIdx] = useState(-1);
  const [naiveBroken, setNaiveBroken] = useState(false);
  const goalFacts = useMemo(() => goalFromBlocks(fromSlots(goalW)), [goalW]);
  const goalOrder = useMemo(() => {
    // bottom-up order: the natural "build it from the floor" order a person tries first
    const out: string[] = [];
    for (const st of fromSlots(goalW))
      st.forEach((b, i) => i > 0 && out.push(`On(${b}, ${st[i - 1]})`));
    return out;
  }, [goalW]);
  const nowB = fromSlots(now);
  const atGoal = holds(nowB, goalFacts);

  const loadPreset = (p: Preset) => {
    setStartS(p.start);
    setGoalS(p.goal);
    const nb = parse(p.start).flat().length;
    setNow(toSlots(parse(p.start), nb));
    setGoalW(toSlots(parse(p.goal), nb));
    setHeld(null);
    setMine(0);
    setQueue([]);
    setAnim(null);
    setPlanInfo(null);
    setStepIdx(-1);
    setNaiveBroken(false);
  };
  /** Start the next crane move of `q` from world `w` (all at once under reduced motion). */
  const runQueue = (
    q: Move[],
    w: Slots,
    info: NonNullable<typeof planInfo>,
  ) => {
    if (!q.length) {
      if (info.kind === "naive") {
        const broken = info.holding?.some((h) => !h) ?? false;
        setNaiveBroken(broken);
        announce(
          broken
            ? "One goal at a time finished, but an earlier goal was knocked down."
            : "One goal at a time reached every goal.",
        );
      } else announce(`Plan done in ${info.plan.length} moves.`);
      setQueue([]);
      return;
    }
    if (reduced) {
      let cur = w;
      for (const m of q) cur = moveSlots(cur, m).next;
      setNow(cur);
      setStepIdx(info.plan.length - 1);
      setQueue([]);
      runQueue([], cur, info);
      return;
    }
    const [m, ...rest] = q;
    const r = moveSlots(w, m);
    setQueue(rest);
    setStepIdx(info.plan.length - q.length);
    setAnim({ m, from: r.from, to: r.to, t: 0, next: r.next });
  };
  useRaf(!!anim, (dt) => {
    if (!anim || !planInfo) return;
    const t = anim.t + dt * 1.1 * speed;
    if (t >= 1) {
      setNow(anim.next);
      setAnim(null);
      runQueue(queue, anim.next, planInfo);
    } else setAnim({ ...anim, t });
  });

  const resetNow = () => {
    setNow(toSlots(parse(startS), nBlocks));
    setMine(0);
    setQueue([]);
    setAnim(null);
    setPlanInfo(null);
    setStepIdx(-1);
    setHeld(null);
  };
  const plan = (kind: "astar" | "naive") => {
    const s = fromSlots(now);
    if (kind === "astar") {
      const a = planBlocks(s, goalFacts, "astar");
      const b = planBlocks(s, goalFacts, "bfs");
      if (!a.plan) return;
      const info = { kind, plan: a.plan, astar: a.expanded, bfs: b.expanded };
      setPlanInfo(info);
      setNaiveBroken(false);
      runQueue(a.plan, now, info);
      announce(
        `A* found a ${a.plan.length}-move plan after expanding ${a.expanded} states; breadth-first search expanded ${b.expanded}.`,
      );
    } else {
      const r = planOneGoalAtATime(s, goalOrder);
      const info = { kind, plan: r.plan, holding: r.holding };
      setPlanInfo(info);
      setNaiveBroken(false);
      runQueue(r.plan, now, info);
      announce(
        `One goal at a time: ${r.plan.length} moves, chasing ${goalOrder.join(", then ")}.`,
      );
    }
  };

  const tapBlock = (where: "now" | "goal", b: string) => {
    if (anim || queue.length) return;
    const w = where === "now" ? now : goalW;
    const isTop = w.some((x) => x[x.length - 1] === b);
    if (held && held.where === where && held.block !== b && isTop)
      return drop(where, b);
    if (!isTop) return;
    setHeld(
      held?.block === b && held.where === where ? null : { where, block: b },
    );
    announce(`Picked up ${b}. Now choose where it goes.`);
  };
  const drop = (where: "now" | "goal", target: string) => {
    if (!held || held.where !== where) return;
    const w = where === "now" ? now : goalW;
    const from = w.findIndex((x) => x[x.length - 1] === held.block);
    const st = w[from];
    const m: Move = {
      block: held.block,
      from: st.length > 1 ? st[st.length - 2] : TABLE,
      to: target,
    };
    if (m.to === TABLE && st.length === 1) {
      setHeld(null);
      return;
    }
    const r = moveSlots(w, m);
    if (where === "now") {
      setNow(r.next);
      setMine((k) => k + 1);
      setPlanInfo(null);
      const ok = holds(fromSlots(r.next), goalFacts);
      announce(
        `${m.block} onto ${target === TABLE ? "the table" : target}.${ok ? " Goal reached!" : ""}`,
      );
    } else {
      setGoalW(r.next);
      setGoalS(
        fromSlots(r.next)
          .map((x) => x.join(""))
          .join("|"),
      );
      announce(
        `Goal changed: ${m.block} on ${target === TABLE ? "the table" : target}.`,
      );
    }
    setHeld(null);
  };

  const value =
    task?.on === "yourMoves"
      ? atGoal && !planInfo
        ? mine
        : Number.NaN
      : task?.on === "planLength"
        ? planInfo?.kind === "astar"
          ? planInfo.plan.length
          : Number.NaN
        : task?.on === "expanded"
          ? (planInfo?.astar ?? Number.NaN)
          : task?.on === "naiveBroken"
            ? naiveBroken
              ? 1
              : 0
            : atGoal
              ? 1
              : 0;
  const done = useTask(task, value);

  /* ─── drawing ─── */
  const BS = 50;
  const SW = 80;
  const W = Math.max(5, nBlocks) * SW + 20;
  const RAIL = 22;
  const H = RAIL + 60 + nBlocks * BS + 18;
  const floor = H - 14;
  const sx = (slot: number) => 10 + slot * SW + SW / 2;
  const by = (level: number) => floor - (level + 1) * BS;
  const ease = (u: number) => u * u * (3 - 2 * u);
  // position of the block being carried
  let carry: { b: string; x: number; y: number } | null = null;
  let hookX = sx(Math.floor(nBlocks / 2));
  let hookY = RAIL + 20;
  if (anim) {
    const fromLevel = now[anim.from].length - 1;
    const toLevel = anim.from === anim.to ? fromLevel : now[anim.to].length;
    const liftY = RAIL + 34;
    const x0 = sx(anim.from);
    const x1 = sx(anim.to);
    const y0 = by(fromLevel);
    const y1 = by(toLevel);
    const t = anim.t;
    let x = x0;
    let y = y0;
    if (t < 0.3) y = y0 + (liftY - y0) * ease(t / 0.3);
    else if (t < 0.7) {
      y = liftY;
      x = x0 + (x1 - x0) * ease((t - 0.3) / 0.4);
    } else {
      x = x1;
      y = liftY + (y1 - liftY) * ease((t - 0.7) / 0.3);
    }
    carry = { b: anim.m.block, x, y };
    hookX = x;
    hookY = y;
  } else if (held?.where === "now") {
    const s = now.findIndex((x) => x[x.length - 1] === held.block);
    hookX = sx(s);
    hookY = by(now[s].length - 1);
  }

  const blockEl = (
    b: string,
    x: number,
    y: number,
    size: number,
    where: "now" | "goal",
    top: boolean,
    key: string,
  ) => {
    const isHeld = held?.where === where && held.block === b;
    const canDropOn = held && held.where === where && held.block !== b && top;
    return (
      <g
        key={key}
        role="button"
        tabIndex={top && !anim ? 0 : -1}
        aria-label={`Block ${b}${top ? (canDropOn ? `: put ${held!.block} on ${b}` : isHeld ? ", picked up" : ", tap to pick up") : ", under another block"}`}
        onClick={() => tapBlock(where, b)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            tapBlock(where, b);
          }
        }}
        className={top ? "cursor-pointer outline-none" : "outline-none"}
      >
        <rect
          x={x - size / 2 + 2}
          y={y + 2}
          width={size - 4}
          height={size - 4}
          rx={size * 0.12}
          fill={COLORS[b]}
          fillOpacity={0.28}
          stroke={COLORS[b]}
          strokeWidth={isHeld ? 4 : canDropOn ? 3 : 2}
          strokeDasharray={canDropOn ? "5 3" : undefined}
        />
        <text
          x={x}
          y={y + size / 2 + size * 0.15}
          fontSize={size * 0.42}
          textAnchor="middle"
          fill="var(--ink)"
          fontWeight={700}
          className="font-mono"
        >
          {b}
        </text>
      </g>
    );
  };
  const world = (
    w: Slots,
    where: "now" | "goal",
    size: number,
    sxf: (s: number) => number,
    floorY: number,
    hide?: { slot: number; level: number },
  ) => {
    const out: React.ReactNode[] = [];
    w.forEach((st, si) =>
      st.forEach((b, li) => {
        if (hide && hide.slot === si && hide.level === li) return;
        out.push(
          blockEl(
            b,
            sxf(si),
            floorY - (li + 1) * size,
            size,
            where,
            li === st.length - 1,
            `${where}-${b}`,
          ),
        );
      }),
    );
    // empty table spots as drop targets
    if (held && held.where === where)
      w.forEach((st, si) => {
        if (st.length) return;
        out.push(
          <g
            key={`${where}-slot${si}`}
            role="button"
            tabIndex={0}
            aria-label={`Put ${held.block} on the table, spot ${si + 1}`}
            onClick={() => drop(where, TABLE)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                drop(where, TABLE);
              }
            }}
            className="cursor-pointer outline-none"
          >
            <rect
              x={sxf(si) - size / 2 + 2}
              y={floorY - size + 2}
              width={size - 4}
              height={size - 4}
              rx={6}
              fill="none"
              stroke="var(--muted)"
              strokeDasharray="4 4"
            />
          </g>,
        );
      });
    return out;
  };

  const curMove =
    planInfo && stepIdx >= 0
      ? planInfo.plan[Math.min(stepIdx, planInfo.plan.length - 1)]
      : null;
  const S = curMove ? strips(curMove) : null;
  const gW = Math.max(3, goalW.length) * 34 + 10;
  const gH = goalW.flat().length * 28 + 24;

  const dotPose = anim
    ? "carry"
    : atGoal
      ? "cheer"
      : naiveBroken
        ? "oops"
        : held
          ? "point"
          : "idle";

  return (
    <Frame
      title={title}
      desc={`Now: ${nowB.map((s) => s.slice().reverse().join(" on ")).join("; ")}. Goal: ${goalFacts.join(", ")}. ${atGoal ? "Goal reached." : "Goal not reached."}${planInfo ? ` Plan: ${planInfo.plan.length} moves.` : ""}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => plan("astar")}>Plan it! (A*)</Button>
            {naive && (
              <Button onClick={() => plan("naive")}>One goal at a time</Button>
            )}
            <Button onClick={resetNow}>Reset</Button>
          </div>
          <div className="flex w-full">
            <Slider
              label="Crane speed"
              value={speed}
              min={0.25}
              max={4}
              step={0.25}
              onChange={setSpeed}
              format={(v) => `${v}×`}
            />
          </div>
          {presets.length > 1 && (
            <div
              className="flex flex-wrap gap-2"
              role="group"
              aria-label="Puzzles"
            >
              {PRESETS.filter((p) => presets.includes(p.id)).map((p) => (
                <Button
                  key={p.id}
                  pressed={
                    startS === p.start &&
                    blocksKey(parse(goalS)) === blocksKey(parse(p.goal))
                  }
                  onClick={() => loadPreset(p)}
                >
                  {p.label}
                </Button>
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start">
        <div className="min-w-0 flex-1">
          <p className="mb-1 font-mono text-xs text-muted">
            NOW — tap a top block, then where it goes
          </p>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full touch-manipulation"
            role="group"
            aria-label="The world now"
          >
            {/* crane rail + trolley with Dot */}
            <line
              x1={6}
              x2={W - 6}
              y1={RAIL}
              y2={RAIL}
              stroke="var(--muted)"
              strokeWidth={3}
            />
            <rect
              x={hookX - 16}
              y={RAIL - 7}
              width={32}
              height={14}
              rx={3}
              fill="var(--surface)"
              stroke="var(--muted)"
              strokeWidth={2}
            />
            <DotFigure x={hookX} y={RAIL - 8} s={0.55} pose={dotPose} />
            <line
              x1={hookX}
              x2={hookX}
              y1={RAIL + 7}
              y2={Math.max(RAIL + 16, hookY - 2)}
              stroke="var(--muted)"
              strokeWidth={1.6}
            />
            <path
              d={`M${hookX - 8} ${Math.max(RAIL + 16, hookY - 2)} h16`}
              stroke="var(--muted)"
              strokeWidth={3}
            />
            {/* floor */}
            <line
              x1={4}
              x2={W - 4}
              y1={floor}
              y2={floor}
              stroke="var(--ink)"
              strokeWidth={2}
            />
            {world(
              now,
              "now",
              BS,
              sx,
              floor,
              anim
                ? { slot: anim.from, level: now[anim.from].length - 1 }
                : undefined,
            )}
            {carry &&
              blockEl(carry.b, carry.x, carry.y, BS, "now", false, "carry")}
            {atGoal && !anim && (
              <text
                x={W / 2}
                y={RAIL + 48}
                fontSize={20}
                textAnchor="middle"
                fill="var(--ok)"
                fontWeight={700}
              >
                ✓ goal reached
                {planInfo ? "" : ` in ${mine} move${mine === 1 ? "" : "s"}`}
              </text>
            )}
          </svg>
        </div>
        <div
          className="flex shrink-0 flex-col items-center sm:w-52"
          {...lGoal.props}
        >
          <p className="mb-1 font-mono text-xs text-accent">
            GOAL — tap to change
          </p>
          <svg
            viewBox={`0 0 ${gW} ${gH}`}
            className="w-40 touch-manipulation sm:w-full"
            role="group"
            aria-label="The goal picture"
            style={{
              outline: lGoal.on ? "2px solid var(--accent)" : undefined,
              borderRadius: 8,
            }}
          >
            <line
              x1={2}
              x2={gW - 2}
              y1={gH - 8}
              y2={gH - 8}
              stroke="var(--accent)"
              strokeWidth={2}
            />
            {world(goalW, "goal", 28, (s) => 5 + s * 34 + 17, gH - 8)}
          </svg>
          <ul className="mt-1 text-center font-mono text-xs">
            {goalFacts
              .filter((f) => !f.endsWith("Table)"))
              .map((f) => {
                const ok = holds(nowB, [f]);
                return (
                  <li key={f} className={ok ? "text-ok" : "text-muted"}>
                    {ok ? "✓" : "○"} {f}
                  </li>
                );
              })}
          </ul>
        </div>
      </div>
      <div className="mt-2 flex flex-wrap justify-center gap-1.5">
        <Stat label="your moves" value={mine} />
        {planInfo?.kind === "astar" && (
          <>
            <Stat
              label="plan"
              value={`${planInfo.plan.length} moves`}
              color="var(--accent)"
            />
            <Stat
              label="A* expanded"
              value={planInfo.astar ?? 0}
              color="var(--link-2)"
            />
            <Stat
              label="BFS expanded"
              value={planInfo.bfs ?? 0}
              color="var(--link-1)"
            />
          </>
        )}
        {planInfo?.kind === "naive" && (
          <Stat
            label="one-goal plan"
            value={`${planInfo.plan.length} moves`}
            color="var(--link-4)"
          />
        )}
      </div>
      {planInfo && (
        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          <ol
            className="flex flex-wrap gap-1 font-mono text-xs"
            aria-label="Plan"
          >
            {planInfo.plan.map((m, i) => (
              <li
                key={i}
                className="rounded border px-1.5 py-0.5"
                style={{
                  borderColor: i === stepIdx ? "var(--accent)" : "var(--line)",
                  color:
                    i < stepIdx || (i === stepIdx && !anim)
                      ? "var(--ink)"
                      : "var(--muted)",
                }}
              >
                {i + 1}. {strips(m).name}
              </li>
            ))}
          </ol>
          {S && (
            <div
              className="rounded-lg border border-line p-2 font-mono text-xs"
              aria-live="polite"
            >
              <p className="mb-1 text-sm text-ink">{S.name}</p>
              <p
                {...lPre.props}
                style={{
                  color: "var(--link-1)",
                  fontWeight: lPre.on ? 700 : 400,
                }}
              >
                PRE: {S.pre.join(", ")}
              </p>
              <p
                {...lAdd.props}
                style={{
                  color: "var(--link-2)",
                  fontWeight: lAdd.on ? 700 : 400,
                }}
              >
                ADD: {S.add.join(", ")}
              </p>
              <p
                {...lDel.props}
                style={{
                  color: "var(--link-4)",
                  fontWeight: lDel.on ? 700 : 400,
                }}
              >
                DEL: {S.del.join(", ")}
              </p>
            </div>
          )}
        </div>
      )}
      {planInfo?.kind === "naive" &&
        !queue.length &&
        !anim &&
        stepIdx >= planInfo.plan.length - 1 && (
          <p
            className={`mt-2 text-center text-sm ${naiveBroken ? "text-bad" : "text-ok"}`}
          >
            {naiveBroken
              ? `Chased ${goalOrder.join(" then ")} — and knocked an earlier goal down on the way. Every order fails here.`
              : "Every goal held this time."}
          </p>
        )}
    </Frame>
  );
}

export const demo: BlocksWorldPlannerProps = {};
