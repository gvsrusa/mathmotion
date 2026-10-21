"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Stat, useStepper, useWidth } from "./kit";
import {
  forecastTree,
  gambleTree,
  inverseUtility,
  lemonadeTree,
  rng,
  rollback,
  sampleOutcome,
  utility,
  valueOfInformation,
  type Attitude,
  type DTree,
  type Rolled,
} from "@/lib/ml/classical";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type ExpectedUtilityTreeProps = {
  /** lemonade (park or hall?), forecast (look at a forecast first), gamble (sure coins or a coin flip) */
  scenario?: "lemonade" | "forecast" | "gamble";
  /** chance of rain (lemonade / forecast) */
  pRain?: number;
  /** how often the forecast is right (forecast) */
  accuracy?: number;
  /** coins the forecast costs (forecast) */
  cost?: number;
  /** the sure amount (gamble) */
  sure?: number;
  /** risk attitude at start: neutral (u = x), averse (u = 10√x), seeking (u = x²/100) */
  attitude?: Attitude;
  /** show the attitude buttons */
  showAttitude?: boolean;
  title?: string;
  /**
   * on: "eu" (expected utility at the root) · "choice" (0/1 = which first option is best) ·
   * "voi" (value of the forecast, forecast scenario) · "pRain" · "sure" · "ce" (certainty
   * equivalent of the best choice, in coins) · "runs" (simulated days so far).
   */
  task?: TaskSpec & {
    on?: "eu" | "choice" | "voi" | "pRain" | "sure" | "ce" | "runs";
  };
};

type Laid = {
  id: string;
  t: DTree;
  r: Rolled;
  x: number;
  y: number;
  d: number;
  edge?: { label: string; p?: number; best?: boolean; pruned?: boolean };
  kids: Laid[];
};

function lay(
  t: DTree,
  r: Rolled,
): { root: Laid; leaves: number; depth: number } {
  let leaf = 0;
  let depth = 0;
  const go = (
    u: DTree,
    ru: Rolled,
    d: number,
    id: string,
    edge?: Laid["edge"],
  ): Laid => {
    depth = Math.max(depth, d);
    if (u.kind === "leaf")
      return { id, t: u, r: ru, x: d, y: leaf++, d, edge, kids: [] };
    const kids =
      u.kind === "chance"
        ? u.branches.map((b, i) =>
            go(b.node, ru.children![i], d + 1, `${id}.${i}`, {
              label: b.label,
              p: b.p,
            }),
          )
        : u.options.map((o, i) =>
            go(o.node, ru.children![i], d + 1, `${id}.${i}`, {
              label: o.label,
              best: ru.best === i,
              pruned: ru.best !== i,
            }),
          );
    return {
      id,
      t: u,
      r: ru,
      x: d,
      y: kids.reduce((s, k) => s + k.y, 0) / kids.length,
      d,
      edge,
      kids,
    };
  };
  const root = go(t, r, 0, "r");
  return { root, leaves: leaf, depth };
}

const DAYS = 400;

/**
 * Decision trees with expected utility. Squares are choices you make, circles are chances the
 * world takes, and the numbers on the right are what you end up with. Drag the sliders and the
 * tree "folds back" live: each circle becomes the probability-weighted average of its branches,
 * each square keeps its best branch (orange) and prunes the rest (∥). "Live it 400 times" plays
 * the best plan over and over with real random draws: the running average homes in on the expected
 * value. Forecast scenario: look before you leap — the gap between deciding with and without the
 * forecast is the value of information. Gamble scenario: switch risk attitude and watch a cautious
 * chooser take the sure thing although the flip pays more on average.
 * Props: scenario, pRain, accuracy, cost, sure, attitude, showAttitude, title, task (see TaskOn).
 * Links: "p" (1 — probabilities), "u" (2 — outcomes / utilities), "eu" (5 — expected values), "best" (3 — the chosen branch).
 */
export function ExpectedUtilityTree({
  scenario = "lemonade",
  pRain: p0 = 0.3,
  accuracy: a0 = 0.8,
  cost: c0 = 0,
  sure: s0 = 40,
  attitude: att0 = "neutral",
  showAttitude,
  title,
  task,
}: ExpectedUtilityTreeProps) {
  const announce = useAnnounce();
  const lP = useLink("p");
  const lU = useLink("u");
  const lEU = useLink("eu");
  const lBest = useLink("best");
  const [pRain, setPRain] = useState(p0);
  const [acc, setAcc] = useState(a0);
  const [cost, setCost] = useState(c0);
  const [sure, setSure] = useState(s0);
  const [pHi, setPHi] = useState(0.5);
  const [att, setAtt] = useState<Attitude>(att0);
  const showAtt = showAttitude ?? scenario === "gamble";

  const tree = useMemo(
    () =>
      scenario === "forecast"
        ? forecastTree(pRain, acc, cost)
        : scenario === "gamble"
          ? gambleTree(sure, 0, 100, pHi)
          : lemonadeTree(pRain),
    [scenario, pRain, acc, cost, sure, pHi],
  );
  const rolled = useMemo(() => rollback(tree, att), [tree, att]);
  const { root, leaves, depth } = useMemo(
    () => lay(tree, rolled),
    [tree, rolled],
  );
  const decideNow = useMemo(
    () => rollback(lemonadeTree(pRain), att).value,
    [pRain, att],
  );
  const voi =
    scenario === "forecast" ? valueOfInformation(pRain, acc) : Number.NaN;
  const ce = inverseUtility(rolled.value, att);

  // fold-back animation: level k reveals values at depth ≥ depth − k
  const fold = useStepper(depth + 1, 1.1);
  const [folding, setFolding] = useState(false);
  const shownFrom = folding ? depth - fold.i : 0;

  // Monte Carlo: live the best plan many times
  // simulated days belong to one set of settings; changing a slider starts a fresh run
  const simKey = `${scenario}|${pRain}|${acc}|${cost}|${sure}|${pHi}|${att}`;
  const [sim, setSim] = useState<{ key: string; vals: number[]; on: boolean }>({
    key: simKey,
    vals: [],
    on: false,
  });
  const live = sim.key === simKey;
  const runs = live ? sim.vals : [];
  const simOn = live && sim.on;
  const r = useRef(rng(11));
  useRaf(simOn, () => {
    if (sim.vals.length >= DAYS) {
      setSim({ ...sim, on: false });
      return;
    }
    const add = Array.from({ length: 4 }, () =>
      sampleOutcome(tree, r.current, att),
    );
    setSim({ ...sim, vals: [...sim.vals, ...add].slice(0, DAYS) });
  });
  const toggleSim = () => {
    if (!live || runs.length >= DAYS) {
      r.current = rng(11);
      setSim({ key: simKey, vals: [], on: true });
    } else setSim({ ...sim, on: !sim.on });
  };
  const avg = runs.length
    ? runs.reduce((s, x) => s + x, 0) / runs.length
    : Number.NaN;
  const avgU = runs.length
    ? runs.reduce((s, x) => s + utility(x, att), 0) / runs.length
    : Number.NaN;

  const firstChoice = (() => {
    const t = tree.kind === "decision" ? rolled.best : undefined;
    return t ?? 0;
  })();
  const value =
    task?.on === "choice"
      ? firstChoice
      : task?.on === "voi"
        ? voi
        : task?.on === "pRain"
          ? pRain
          : task?.on === "sure"
            ? sure
            : task?.on === "ce"
              ? ce
              : task?.on === "runs"
                ? runs.length
                : rolled.value;
  const done = useTask(task, value);

  const bestLabel =
    tree.kind === "decision" ? tree.options[rolled.best ?? 0].label : "";
  useEffect(() => {
    if (tree.kind === "decision")
      announce(
        `Best choice: ${bestLabel}, expected ${att === "neutral" ? "value" : "utility"} ${fmt(rolled.value, 1)}.`,
      );
  }, [bestLabel, rolled.value, att, tree.kind, announce]);

  /* ─── drawing ─── */
  const [boxRef, cw] = useWidth<HTMLDivElement>(640);
  const W = Math.max(330, Math.min(720, cw));
  const narrow = W < 520;
  const RH = scenario === "forecast" ? 40 : 62;
  const H = Math.max(180, leaves * RH + 30);
  const colX = (d: number) =>
    (narrow ? 22 : 40) + (d / Math.max(1, depth)) * (W - (narrow ? 112 : 160));
  const rowY = (y: number) => 26 + y * RH + RH / 2 - 10;
  const els: React.ReactNode[] = [];
  const edgesEl: React.ReactNode[] = [];
  const unitLabel = att === "neutral" ? "" : "u";
  const walk = (n: Laid, onBest: boolean) => {
    const x = colX(n.d);
    const y = rowY(n.y);
    n.kids.forEach((k) => {
      const kx = colX(k.d);
      const ky = rowY(k.y);
      const best = k.edge?.best;
      const pruned = k.edge?.pruned;
      const hot = onBest && (n.t.kind === "chance" || best);
      edgesEl.push(
        <g key={`e${k.id}`} {...(best ? lBest.props : {})}>
          <path
            d={`M${x + 14},${y} C${x + 50},${y} ${kx - 60},${ky} ${kx - 14},${ky}`}
            fill="none"
            stroke={hot ? "var(--accent)" : "var(--line)"}
            strokeWidth={hot ? (lBest.on && best ? 6 : 3.5) : 1.6}
            opacity={pruned ? 0.55 : 1}
          />
          {pruned && (
            <path
              d={`M${(x + kx) / 2 - 6},${(y + ky) / 2 + 6} l6,-12 M${(x + kx) / 2},${(y + ky) / 2 + 6} l6,-12`}
              stroke="var(--bad)"
              strokeWidth={2}
            />
          )}
          <text
            x={kx - 20}
            y={ky - 8}
            fontSize={narrow ? 11 : 12}
            textAnchor="end"
            fill={hot ? "var(--ink)" : "var(--muted)"}
          >
            {k.edge?.label}
            {k.edge?.p !== undefined && (
              <tspan
                fill="var(--link-1)"
                fontWeight={lP.on ? 700 : 400}
                {...lP.props}
              >
                {" "}
                {fmt(k.edge.p, 2)}
              </tspan>
            )}
          </text>
        </g>,
      );
      walk(k, onBest && (n.t.kind === "chance" || !!best));
    });
    const showVal = n.d >= shownFrom;
    const isLeaf = n.t.kind === "leaf";
    const coins = isLeaf ? (n.t as { value: number }).value : 0;
    els.push(
      <g key={n.id}>
        {n.t.kind === "decision" && (
          <rect
            x={x - 12}
            y={y - 12}
            width={24}
            height={24}
            fill="var(--surface)"
            stroke="var(--ink)"
            strokeWidth={2}
          />
        )}
        {n.t.kind === "chance" && (
          <circle
            cx={x}
            cy={y}
            r={12}
            fill="var(--surface)"
            stroke="var(--link-1)"
            strokeWidth={2}
          />
        )}
        {isLeaf && (
          <path
            d={`M${x - 12},${y} L${x + 2},${y - 9} L${x + 2},${y + 9} Z`}
            fill="var(--link-2)"
          />
        )}
        {isLeaf ? (
          <text
            x={x + 8}
            y={y + 5}
            fontSize={14}
            fill="var(--link-2)"
            fontWeight={lU.on ? 700 : 500}
            className="font-mono"
            {...lU.props}
          >
            {fmt(coins, 1)}
            {narrow ? "" : " coins"}
            {att !== "neutral" ? ` → u ${fmt(n.r.value, 1)}` : ""}
          </text>
        ) : (
          showVal && (
            <g {...lEU.props}>
              <rect
                x={x - 26}
                y={y + 15}
                width={52}
                height={20}
                rx={5}
                fill="color-mix(in srgb, var(--accent) 18%, var(--surface))"
                stroke="var(--accent)"
                strokeWidth={lEU.on ? 2.5 : 1}
              />
              <text
                x={x}
                y={y + 30}
                fontSize={12}
                textAnchor="middle"
                fill="var(--ink)"
                className="font-mono"
              >
                {unitLabel}
                {fmt(n.r.value, 1)}
              </text>
            </g>
          )
        )}
        {!isLeaf && (
          <text
            x={x}
            y={y - 18}
            fontSize={11}
            textAnchor="middle"
            fill="var(--muted)"
          >
            {n.t.label}
          </text>
        )}
      </g>,
    );
  };
  walk(root, true);

  // running-average sparkline
  const SW = W;
  const SH = 110;
  const vals = runs.map((x) => x);
  const lo = 0;
  const hi = 100;
  let total = 0;
  const avgPts: string[] = [];
  for (let i = 0; i < vals.length; i++) {
    total += att === "neutral" ? vals[i] : utility(vals[i], att);
    avgPts.push(
      `${i ? "L" : "M"}${10 + (i / (DAYS - 1)) * (SW - 20)},${SH - 10 - ((total / (i + 1) - lo) / (hi - lo)) * (SH - 20)}`,
    );
  }
  const avgPath = avgPts.join(" ");
  const euY = SH - 10 - ((rolled.value - lo) / (hi - lo)) * (SH - 20);

  const heading =
    title ??
    (scenario === "gamble"
      ? "Sure thing or coin flip?"
      : scenario === "forecast"
        ? "Is the forecast worth it?"
        : "Dot's lemonade stand: park or hall?");

  return (
    <Frame
      title={heading}
      desc={`${scenario === "gamble" ? `Sure ${fmt(sure)} coins or a flip for 100.` : `Chance of rain ${fmt(pRain)}.`} Best: ${bestLabel || "depends on the forecast"}, expected ${att === "neutral" ? "value" : "utility"} ${fmt(rolled.value, 1)}.${scenario === "forecast" ? ` Deciding now: ${fmt(decideNow, 1)}. Value of the forecast ${fmt(voi, 1)} coins.` : ""}${runs.length ? ` Simulated ${runs.length} days, average ${fmt(avg, 1)} coins.` : ""}`}
      controls={
        <>
          {scenario !== "gamble" && (
            <div className="flex w-full">
              <Slider
                label="chance of rain"
                value={pRain}
                min={0}
                max={1}
                step={0.01}
                onChange={setPRain}
                format={(v) => fmt(v, 2)}
                color="var(--link-1)"
              />
            </div>
          )}
          {scenario === "forecast" && (
            <>
              <div className="flex w-full">
                <Slider
                  label="forecast is right"
                  value={acc}
                  min={0.5}
                  max={1}
                  step={0.01}
                  onChange={setAcc}
                  format={(v) => `${Math.round(v * 100)}%`}
                  color="var(--link-1)"
                />
              </div>
              <div className="flex w-full">
                <Slider
                  label="forecast costs"
                  value={cost}
                  min={0}
                  max={30}
                  step={1}
                  onChange={setCost}
                  format={(v) => `${v} coins`}
                />
              </div>
            </>
          )}
          {scenario === "gamble" && (
            <>
              <div className="flex w-full">
                <Slider
                  label="sure coins"
                  value={sure}
                  min={0}
                  max={100}
                  step={1}
                  onChange={setSure}
                  color="var(--link-2)"
                />
              </div>
              <div className="flex w-full">
                <Slider
                  label="chance of heads (100 coins)"
                  value={pHi}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={setPHi}
                  format={(v) => fmt(v, 2)}
                  color="var(--link-1)"
                />
              </div>
            </>
          )}
          {showAtt && (
            <div
              className="flex flex-wrap gap-2"
              role="group"
              aria-label="Attitude to risk"
            >
              {(["neutral", "averse", "seeking"] as Attitude[]).map((a) => (
                <Button key={a} pressed={att === a} onClick={() => setAtt(a)}>
                  {a === "neutral"
                    ? "Counts coins (u = x)"
                    : a === "averse"
                      ? "Careful (u = 10√x)"
                      : "Thrill-seeker (u = x²/100)"}
                </Button>
              ))}
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            <Button
              onClick={() => {
                setFolding(true);
                fold.reset();
                if (fold.reduced) fold.toEnd();
                else fold.setPlaying(true);
              }}
            >
              Fold back step by step
            </Button>
            <PlayButton playing={simOn} onToggle={toggleSim} />
            <span className="self-center text-sm text-muted">
              live it {DAYS} times
            </span>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-2 flex flex-wrap justify-center gap-1.5">
        <Stat
          label={att === "neutral" ? "expected coins" : "expected utility"}
          value={fmt(rolled.value, 1)}
          color="var(--accent)"
        />
        {tree.kind === "decision" && (
          <Stat label="best" value={bestLabel} color="var(--accent)" />
        )}
        {att !== "neutral" && (
          <Stat label="worth for sure" value={`${fmt(ce, 1)} coins`} />
        )}
        {scenario === "forecast" && (
          <>
            <Stat label="decide now" value={fmt(decideNow, 1)} />
            <Stat
              label="forecast is worth"
              value={`${fmt(voi, 1)} coins`}
              color="var(--link-2)"
            />
          </>
        )}
      </div>
      <div ref={boxRef} className="w-full">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full"
          role="img"
          aria-label={`Decision tree with ${leaves} outcomes. Best path in orange.`}
        >
          {edgesEl}
          {els}
        </svg>
      </div>
      {runs.length > 0 && (
        <div className="mt-2">
          <svg
            viewBox={`0 0 ${SW} ${SH}`}
            className="w-full"
            role="img"
            aria-label={`Running average after ${runs.length} days: ${fmt(att === "neutral" ? avg : avgU, 1)}; expected ${fmt(rolled.value, 1)}.`}
          >
            <line
              x1={10}
              x2={SW - 10}
              y1={euY}
              y2={euY}
              stroke="var(--accent)"
              strokeDasharray="6 4"
            />
            <text
              x={SW - 12}
              y={euY - 5}
              fontSize={12}
              textAnchor="end"
              fill="var(--accent)"
            >
              expected {fmt(rolled.value, 1)}
            </text>
            <path
              d={avgPath}
              fill="none"
              stroke="var(--link-2)"
              strokeWidth={2.5}
            />
            {runs.slice(-40).map((v, i) => (
              <circle
                key={i}
                cx={
                  10 +
                  ((runs.length - Math.min(40, runs.length) + i) / (DAYS - 1)) *
                    (SW - 20)
                }
                cy={
                  SH -
                  10 -
                  (((att === "neutral" ? v : utility(v, att)) - lo) /
                    (hi - lo)) *
                    (SH - 20)
                }
                r={2}
                fill="var(--muted)"
              />
            ))}
          </svg>
          <p className="text-center text-xs text-muted">
            day {runs.length}: average{" "}
            {att === "neutral"
              ? `${fmt(avg, 1)} coins`
              : `utility ${fmt(avgU, 1)} (coins ${fmt(avg, 1)})`}{" "}
            — grey dots are single days
          </p>
        </div>
      )}
    </Frame>
  );
}

export const demo: ExpectedUtilityTreeProps = {
  scenario: "forecast",
  pRain: 0.5,
};
