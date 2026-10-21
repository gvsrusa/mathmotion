"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import {
  CRITERIA,
  beeswarm,
  criterionValue,
  fairnessGaps,
  groupRates,
  makeGroup,
  matchThreshold,
  type Applicant,
  type Criterion,
  type Rates,
} from "@/lib/ml/trust";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type FairThresholdsProps = {
  /** share of group A who are truly qualified (default 0.5) */
  baseA?: number;
  /** share of group B who are truly qualified (default 0.3); a slider lets the learner change it */
  baseB?: number;
  /** how well the score separates qualified from not, in group B (log-odds gap; default 2.4, same as A) */
  sepB?: number;
  /** starting thresholds (default 0.5 each) */
  tA?: number;
  tB?: number;
  /** show the "match a rule" buttons (default true) */
  fixers?: boolean;
  title?: string;
  /**
   * on: "parityGap" | "opportunityGap" | "precisionGap" (|A − B| of selection rate, TPR, precision; precision with
   * nobody picked counts as 1), "green" (how many of the three rules hold, gap ≤ 0.04), "tA" | "tB", "baseB".
   */
  task?: TaskSpec & {
    on?:
      | "parityGap"
      | "opportunityGap"
      | "precisionGap"
      | "green"
      | "tA"
      | "tB"
      | "baseB";
  };
};

const TOL = 0.04;
const RULES: Record<
  Criterion,
  { name: string; kid: string; link: string; c: number }
> = {
  parity: {
    name: "Demographic parity",
    kid: "Same share of each group picked",
    link: "sel",
    c: 3,
  },
  opportunity: {
    name: "Equal opportunity",
    kid: "Same share of the qualified picked",
    link: "tpr",
    c: 2,
  },
  precision: {
    name: "Predictive parity",
    kid: "Same share of the picked who are qualified",
    link: "ppv",
    c: 5,
  },
};
const pct = (v: number) =>
  Number.isFinite(v) ? `${Math.round(v * 100)}%` : "—";

/**
 * FairThresholds — one test score, two groups, one threshold each. 100 people per group sit on a score line (filled =
 * truly qualified, hollow = not); everyone right of their group's threshold is picked. Three fairness rules are tracked
 * live: demographic parity (selection rates), equal opportunity (true-positive rates) and predictive parity
 * (precision). "Match" buttons solve for group B's threshold under one rule; whenever the base rates differ, fixing one
 * rule breaks another (Chouldechova 2017; Kleinberg, Mullainathan & Raghavan 2016). Drag/click a strip or use the
 * sliders. Links: "sel" (3 yellow, selection-rate meter), "tpr" (2 green, TPR meter), "ppv" (5 accent, precision
 * meter), "thr" (4 pink, the threshold lines). Group A is blue (link-1), group B pink (link-4).
 */
export function FairThresholds({
  baseA = 0.5,
  baseB: b0 = 0.3,
  sepB = 2.4,
  tA: tA0 = 0.5,
  tB: tB0 = 0.5,
  fixers = true,
  title = "Picking with one score, two groups",
  task,
}: FairThresholdsProps) {
  const announce = useAnnounce();
  const [tA, setTA] = useState(tA0);
  const [tB, setTB] = useState(tB0);
  const [baseB, setBaseB] = useState(b0);
  const A = useMemo(() => makeGroup({ base: baseA }), [baseA]);
  const B = useMemo(() => makeGroup({ base: baseB, sep: sepB }), [baseB, sepB]);
  const rA = groupRates(A, tA);
  const rB = groupRates(B, tB);
  const gaps = fairnessGaps(rA, rB);
  const green = CRITERIA.filter((c) => gaps[c] <= TOL).length;
  const thr = useLink("thr");

  const value = (() => {
    switch (task?.on) {
      case "parityGap":
        return gaps.parity;
      case "opportunityGap":
        return gaps.opportunity;
      case "precisionGap":
        return Number.isFinite(gaps.precision) ? gaps.precision : 1;
      case "green":
        return green;
      case "tA":
        return tA;
      case "tB":
        return tB;
      case "baseB":
        return baseB;
      default:
        return NaN;
    }
  })();
  const done = useTask(task, value);

  const fix = (c: Criterion) => {
    const t = matchThreshold(A, tA, B, c);
    setTB(t);
    const g = fairnessGaps(rA, groupRates(B, t));
    announce(
      `Matched ${RULES[c].name}: group B threshold ${fmt(t)}. Rules holding: ${
        CRITERIA.filter((k) => g[k] <= TOL)
          .map((k) => RULES[k].name)
          .join(", ") || "none"
      }.`,
    );
  };

  const desc = `Group A threshold ${fmt(tA)}: picks ${rA.tp + rA.fp} of 100 (${rA.tp} qualified). Group B threshold ${fmt(tB)}: picks ${rB.tp + rB.fp} of 100 (${rB.tp} qualified). ${green} of 3 fairness rules hold.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Slider
            label="A threshold"
            value={tA}
            min={0}
            max={1}
            step={0.01}
            onChange={setTA}
            format={(v) => fmt(v)}
            color="var(--link-1)"
          />
          <Slider
            label="B threshold"
            value={tB}
            min={0}
            max={1}
            step={0.01}
            onChange={setTB}
            format={(v) => fmt(v)}
            color="var(--link-4)"
          />
          <Slider
            label="B qualified"
            value={baseB}
            min={0.1}
            max={0.9}
            step={0.05}
            onChange={setBaseB}
            format={pct}
          />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Strip
        label="Group A"
        color="var(--link-1)"
        g={A}
        t={tA}
        r={rA}
        onT={setTA}
        thrOn={thr.on}
        thrProps={thr.props}
      />
      <Strip
        label="Group B"
        color="var(--link-4)"
        g={B}
        t={tB}
        r={rB}
        onT={setTB}
        thrOn={thr.on}
        thrProps={thr.props}
      />
      <p className="mb-3 flex flex-wrap gap-x-4 text-xs text-muted">
        <span>● qualified (would do well)</span>
        <span>○ not qualified</span>
        <span>shaded = picked</span>
      </p>
      <div className="grid gap-2">
        {CRITERIA.map((c) => (
          <Meter key={c} c={c} a={rA} b={rB} gap={gaps[c]} />
        ))}
      </div>
      <p className="mt-3 text-sm" aria-live="polite">
        <span className={green === 3 ? "text-ok" : "text-ink"}>
          Rules holding: <strong>{green} of 3</strong>
        </span>
        {baseA !== baseB && green < 3 ? (
          <span className="text-muted">
            {" "}
            — with different qualified shares, all three can never hold
            together.
          </span>
        ) : null}
        {baseA !== baseB && green === 3 ? (
          <span className="text-muted">
            {" "}
            — a loophole! You are picking almost nobody, and only people the
            test is sure about. Exactly equal is still impossible.
          </span>
        ) : null}
      </p>
      {fixers && (
        <div
          className="mt-2 flex flex-wrap gap-2"
          role="group"
          aria-label="Set group B's threshold"
        >
          <Button
            onClick={() => {
              setTB(tA);
              announce(`One threshold for everyone: ${fmt(tA)}.`);
            }}
          >
            Same threshold
          </Button>
          {CRITERIA.map((c) => (
            <Button key={c} onClick={() => fix(c)}>
              Match {RULES[c].name.toLowerCase()}
            </Button>
          ))}
        </div>
      )}
    </Frame>
  );
}

const W = 400;
const PAD = 14;
const D = 9; // dot diameter

function Strip({
  label,
  color,
  g,
  t,
  r,
  onT,
  thrOn,
  thrProps,
}: {
  label: string;
  color: string;
  g: Applicant[];
  t: number;
  r: Rates;
  onT: (t: number) => void;
  thrOn: boolean;
  thrProps: object;
}) {
  const ref = useRef<SVGSVGElement>(null);
  const X = (s: number) => PAD + s * (W - 2 * PAD);
  const levels = useMemo(
    () =>
      beeswarm(
        g.map((a) => X(a.score)),
        D + 0.5,
      ),
    [g],
  );
  const top = Math.max(4, ...levels) + 1;
  const H = 22 + top * (D * 0.92) + 18;
  const base = H - 18;
  const fromEvent = (e: React.PointerEvent) => {
    const rect = ref.current!.getBoundingClientRect();
    const s =
      (((e.clientX - rect.left) / rect.width) * W - PAD) / (W - 2 * PAD);
    onT(Math.round(Math.min(1, Math.max(0, s)) * 100) / 100);
  };
  return (
    <>
      <p className="flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
        <strong style={{ color }}>{label}</strong>
        <span className="font-mono text-xs tabular-nums text-muted">
          picks {r.tp + r.fp} · {r.tp} qualified · {r.fp} not
        </span>
      </p>
      <svg
        ref={ref}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="img"
        aria-label={`${label}: threshold ${fmt(t)}, ${r.tp + r.fp} picked, ${r.tp} of them qualified; ${Math.round(r.base * 100)} of 100 are qualified.`}
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          fromEvent(e);
        }}
        onPointerMove={(e) => {
          if (e.buttons) fromEvent(e);
        }}
        style={{ cursor: "ew-resize" }}
      >
        <rect
          x={X(t)}
          y={8}
          width={Math.max(0, X(1) - X(t) + PAD)}
          height={base - 8}
          fill={color}
          fillOpacity={0.12}
        />
        <line x1={PAD} x2={W - PAD} y1={base} y2={base} stroke="var(--line)" />
        {[0, 0.25, 0.5, 0.75, 1].map((s) => (
          <text
            key={s}
            x={X(s)}
            y={H - 2}
            fontSize={12}
            textAnchor="middle"
            fill="var(--muted)"
          >
            {s}
          </text>
        ))}
        {g.map((a, i) => {
          const cx = X(a.score);
          const cy = base - D / 2 - 1 - levels[i] * (D * 0.92);
          const picked = a.score >= t;
          return a.y ? (
            <circle
              key={i}
              cx={cx}
              cy={cy}
              r={D / 2 - 0.4}
              fill={color}
              fillOpacity={picked ? 1 : 0.35}
            />
          ) : (
            <circle
              key={i}
              cx={cx}
              cy={cy}
              r={D / 2 - 1}
              fill="none"
              stroke={color}
              strokeWidth={1.4}
              strokeOpacity={picked ? 1 : 0.4}
            />
          );
        })}
        <g {...thrProps}>
          <line
            x1={X(t)}
            x2={X(t)}
            y1={6}
            y2={base + 4}
            stroke="var(--link-4)"
            strokeWidth={thrOn ? 4 : 2.5}
          />
          <circle cx={X(t)} cy={8} r={5} fill="var(--link-4)" />
        </g>
      </svg>
    </>
  );
}

function Meter({
  c,
  a,
  b,
  gap,
}: {
  c: Criterion;
  a: Rates;
  b: Rates;
  gap: number;
}) {
  const R = RULES[c];
  const l = useLink(R.link);
  const ok = gap <= TOL;
  const va = criterionValue(a, c);
  const vb = criterionValue(b, c);
  const bar = (v: number, color: string) => (
    <span className="relative block h-2.5 flex-1 overflow-hidden rounded-full bg-line/60">
      <span
        className="absolute inset-y-0 left-0 rounded-full transition-[width] duration-300 motion-reduce:transition-none"
        style={{
          width: `${Number.isFinite(v) ? v * 100 : 0}%`,
          background: color,
        }}
      />
    </span>
  );
  return (
    <div
      {...l.props}
      className="rounded-lg border px-3 py-2 text-sm"
      style={{
        borderColor: l.on
          ? `var(--link-${R.c})`
          : ok
            ? "var(--ok)"
            : "var(--line)",
        borderWidth: l.on ? 2 : 1,
      }}
    >
      <div className="flex flex-wrap items-baseline justify-between gap-x-2">
        <span>
          <span style={{ color: `var(--link-${R.c})` }}>■</span>{" "}
          <strong>{R.kid}</strong>{" "}
          <span className="text-muted">({R.name})</span>
        </span>
        <span className={ok ? "text-ok" : "text-bad"}>
          {ok
            ? "✓ holds"
            : `✗ off by ${Number.isFinite(gap) ? Math.round(gap * 100) : "—"} pts`}
        </span>
      </div>
      <div className="mt-1 flex items-center gap-2 font-mono text-xs tabular-nums">
        <span className="w-4" style={{ color: "var(--link-1)" }}>
          A
        </span>
        {bar(va, "var(--link-1)")}
        <span className="w-10 text-right">{pct(va)}</span>
      </div>
      <div className="mt-1 flex items-center gap-2 font-mono text-xs tabular-nums">
        <span className="w-4" style={{ color: "var(--link-4)" }}>
          B
        </span>
        {bar(vb, "var(--link-4)")}
        <span className="w-10 text-right">{pct(vb)}</span>
      </div>
    </div>
  );
}

export const demo: FairThresholdsProps = { baseA: 0.5, baseB: 0.3 };
