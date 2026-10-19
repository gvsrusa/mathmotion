"use client";
// @visual ssr
// @height 520
import { useState } from "react";
import { Button, Frame, Slider, useRaf } from "../shared";
import { sumOdd, triangular } from "@/lib/math/discrete";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type DominoInductionProps = {
  /** number of dominoes drawn (4–16); the row stands for infinitely many */
  n?: number;
  /** start with the base case done (the first domino gets pushed) */
  base?: boolean;
  /** index (1-based) of a domino that is too far from the next one — the inductive step fails there */
  broken?: number;
  /** let the learner break / mend links by tapping dominoes and toggle the base case */
  editable?: boolean;
  /** show a formula proved by induction under the dominoes: "sum" 1+2+…+k, "odd" 1+3+…+(2k−1), or none */
  formula?: "sum" | "odd" | "none";
  title?: string;
  /** on: "fallen" = dominoes knocked down, "k" = the formula slider value, "pushes" = times you pushed */
  task?: TaskSpec & { on?: "fallen" | "k" | "pushes" };
};

const STEP = 0.22; // seconds between one domino starting to fall and the next

/**
 * Mathematical induction as falling dominoes. The base case pushes domino 1; the inductive step
 * "if domino k falls, it knocks over domino k+1" is each domino standing close enough to the next.
 * Tap a domino (when `editable`) to move its neighbour away — the chain stops there, showing that a
 * single failed step breaks the proof; switch the base case off and nothing falls at all. Each
 * fallen domino k is labelled P(k) ✓. With `formula`, a staircase picture proves
 * 1+2+…+k = k(k+1)/2 (or 1+3+…+(2k−1) = k²) and shows the step from k to k+1.
 * Props: n, base, broken, editable, formula, task { on: "fallen" | "k" | "pushes" }.
 * Links: "base" (1, first domino), "step" (2, the gap/next domino), "pk" (5, the formula's P(k)).
 */
export function DominoInduction({ n: n0 = 10, base: base0 = true, broken: broken0, editable = true, formula = "none", title = "Falling dominoes", task }: DominoInductionProps) {
  const n = Math.max(4, Math.min(16, n0));
  const [base, setBase] = useState(base0);
  const [broken, setBroken] = useState<number | null>(broken0 ?? null);
  const [t, setT] = useState(-1); // seconds since the push; −1 = standing
  const [pushes, setPushes] = useState(0);
  const [k, setK] = useState(4);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lBase = useLink("base");
  const lStep = useLink("step");
  const lPk = useLink("pk");

  // how many dominoes fall: none without a base case; up to the broken one otherwise
  const reach = !base ? 0 : broken ? broken : n;
  const running = t >= 0 && t < reach * STEP + 0.6;
  useRaf(running, (dt) => setT((x) => x + dt));
  const fallen = t < 0 ? 0 : reduced ? reach : Math.min(reach, Math.floor(t / STEP) + 1);
  const value = task?.on === "k" ? k : task?.on === "pushes" ? pushes : fallen;
  const done = useTask(task, value);

  const push = () => {
    setPushes((p) => p + 1);
    setT(reduced ? reach * STEP + 1 : 0);
    announce(
      !base
        ? "No base case: nobody pushed domino 1, so nothing falls."
        : broken
          ? `Dominoes 1 to ${broken} fall, then domino ${broken} misses domino ${broken + 1}. The step failed there.`
          : `All ${n} dominoes fall — and the pattern would carry on forever.`,
    );
  };
  const reset = () => setT(-1);
  const toggleBreak = (i: number) => {
    if (!editable || i >= n) return;
    setT(-1);
    setBroken((b) => (b === i ? null : i));
    announce(broken === i ? `Domino ${i + 1} moved back: the step from ${i} to ${i + 1} works again.` : `Domino ${i + 1} moved away: domino ${i} can no longer knock it over.`);
  };

  // geometry
  const DH = 70;
  const DW = 12;
  const gap = 40;
  const shift = DH + 10 - gap + DW; // a moved-away domino is out of reach
  const W = 60 + n * gap + shift;
  const ground = 120;
  // labels scale with the row so they stay ≥ ~11 px when the SVG shrinks to a phone's width
  const fs = Math.max(14, Math.round(W * 0.036));
  const VH = ground + 2 * fs + 14;
  const angleOf = (i: number) => {
    if (t < 0 || i >= reach) return 0;
    const lean = i === n - 1 || i === reach - 1 ? 80 : (Math.asin(Math.min(1, (gap - DW) / DH)) * 180) / Math.PI;
    if (reduced) return lean;
    const local = (t - i * STEP) / STEP;
    return Math.max(0, Math.min(1, local)) * lean;
  };
  const xOf = (i: number) => 30 + i * gap + (broken !== null && i >= broken ? shift : 0);

  return (
    <Frame
      title={title}
      desc={`${n} dominoes. Base case ${base ? "on" : "off"}.${broken ? ` Domino ${broken} is too far from domino ${broken + 1}.` : " Every domino can knock over the next."} ${fallen} fallen.`}
      controls={
        <>
          <Button onClick={push}>👉 Push domino 1</Button>
          <Button onClick={reset}>↺ stand up</Button>
          {editable && (
            <>
              <Button pressed={base} onClick={() => { setBase(!base); setT(-1); }}>
                Base case {base ? "on" : "off"}
              </Button>
              <Slider label="break step after" value={broken ?? 0} min={0} max={n - 1} onChange={(v) => { setT(-1); setBroken(v || null); }} format={(v) => (v ? `#${v}` : "none")} />
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${VH}`} className="mx-auto w-full max-w-lg" role="group" aria-label="Row of dominoes">
        <line x1={10} x2={W - 10} y1={ground} y2={ground} stroke="var(--line)" strokeWidth={2} />
        <text x={W - 14} y={ground - 6} textAnchor="end" fontSize={fs} fill="var(--muted)">…</text>
        {Array.from({ length: n }, (_, i) => {
          const a = angleOf(i);
          const x = xOf(i);
          const isFallen = i < fallen;
          const first = i === 0;
          const stepHere = broken !== null && i === broken; // the domino that is out of reach
          const link = first ? lBase : stepHere ? lStep : null;
          const glow = link?.on;
          return (
            <g
              key={i}
              role={editable && i > 0 ? "button" : undefined}
              tabIndex={editable && i > 0 ? 0 : undefined}
              aria-label={editable && i > 0 ? `Domino ${i + 1}${stepHere ? " (moved away)" : ""}. Press to ${stepHere ? "move back" : "move away"}.` : undefined}
              onClick={() => i > 0 && toggleBreak(i)}
              onKeyDown={(e) => {
                if (i > 0 && (e.key === "Enter" || e.key === " ")) {
                  e.preventDefault();
                  toggleBreak(i);
                }
              }}
              className={editable && i > 0 ? "cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--accent)]" : ""}
              {...(link?.props ?? {})}
            >
              <rect x={x - 4} y={ground - DH - 6} width={gap} height={DH + 30} fill="transparent" />
              <rect
                x={x}
                y={ground - DH}
                width={DW}
                height={DH}
                rx={2}
                transform={`rotate(${a} ${x + DW} ${ground})`}
                fill={isFallen ? "var(--accent)" : first ? "var(--link-1)" : stepHere ? "var(--link-2)" : "var(--surface)"}
                fillOpacity={isFallen ? 0.9 : first || stepHere ? 0.5 : 1}
                stroke={glow ? "var(--ink)" : first ? "var(--link-1)" : stepHere ? "var(--link-2)" : "var(--ink)"}
                strokeWidth={glow ? 3 : 1.5}
              />
              <text x={x + DW / 2} y={ground + fs + 4} textAnchor="middle" fontSize={fs} fill="var(--muted)" className="font-mono">{i + 1}</text>
              {isFallen && (!running || reduced) && (
                <text x={x + DW / 2} y={ground + 2 * fs + 8} textAnchor="middle" fontSize={fs} fill="var(--accent)">✓</text>
              )}
            </g>
          );
        })}
        {!base && <text x={30} y={fs + 6} fontSize={fs} fill="var(--bad)">No base case: nobody pushes domino 1.</text>}
        {base && broken && fallen === reach && t >= 0 && (
          <text x={Math.min(W - fs * 11, xOf(broken) - 20)} y={fs + 6} fontSize={fs} fill="var(--bad)">step {broken} → {broken + 1} fails</text>
        )}
      </svg>
      <p className="mt-1 text-center text-sm">
        <span style={{ color: "var(--link-1)" }}>base case: P(1)</span> &nbsp;+&nbsp; <span style={{ color: "var(--link-2)" }}>step: P(k) ⇒ P(k+1)</span> &nbsp;⇒&nbsp;{" "}
        <span className="text-accent">every P(n)</span>
      </p>
      {formula !== "none" && <Staircase k={k} setK={setK} kind={formula} on={lPk.on} linkProps={lPk.props} />}
    </Frame>
  );
}

function Staircase({ k, setK, kind, on, linkProps }: { k: number; setK: (k: number) => void; kind: "sum" | "odd"; on: boolean; linkProps: object }) {
  const s = 18;
  const W = 380;
  const total = kind === "sum" ? triangular(k) : sumOdd(k);
  const ox = (W - k * s) / 2;
  const H = (kind === "sum" ? k + 1 : k) * s + 20;
  const cells: React.ReactNode[] = [];
  if (kind === "sum") {
    // column j (1..k) has j blue cells; the green copy fills the rest of a k × (k+1) rectangle
    for (let j = 1; j <= k; j++)
      for (let r = 0; r <= k; r++) {
        const blue = r < j;
        const newest = j === k && blue;
        cells.push(
          <rect key={`${j}-${r}`} x={ox + (j - 1) * s} y={H - 10 - (r + 1) * s} width={s - 2} height={s - 2} rx={2}
            fill={blue ? (newest ? "var(--accent)" : "var(--link-1)") : "var(--link-2)"} fillOpacity={blue ? 0.85 : 0.25} />,
        );
      }
  } else {
    // L-shaped layers: layer j adds 2j − 1 cells to a (j−1)² square
    for (let x = 0; x < k; x++)
      for (let y = 0; y < k; y++) {
        const layer = Math.max(x, y) + 1;
        cells.push(
          <rect key={`${x}-${y}`} x={ox + x * s} y={H - 10 - (y + 1) * s} width={s - 2} height={s - 2} rx={2}
            fill={layer === k ? "var(--accent)" : layer % 2 ? "var(--link-1)" : "var(--link-2)"} fillOpacity={0.8} />,
        );
      }
  }
  const lhs = kind === "sum" ? (k <= 4 ? Array.from({ length: k }, (_, i) => i + 1).join(" + ") : `1 + 2 + … + ${k}`) : k <= 4 ? Array.from({ length: k }, (_, i) => 2 * i + 1).join(" + ") : `1 + 3 + … + ${2 * k - 1}`;
  const rhs = kind === "sum" ? `${k}·${k + 1}/2` : `${k}²`;
  return (
    <div className="mt-3 border-t border-line pt-3">
      <p className="mb-1 text-center font-mono text-sm" {...linkProps} style={{ outline: on ? "2px solid var(--accent)" : undefined }}>
        P({k}): {lhs} = {rhs} = <span className="font-bold text-accent">{total}</span>
      </p>
      <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto w-full max-w-sm" role="img" aria-label={kind === "sum" ? `Staircase of ${k} columns: two copies make a ${k} by ${k + 1} rectangle, so the sum is ${total}.` : `${k} L-shaped layers make a ${k} by ${k} square: ${total}.`}>
        {cells}
      </svg>
      <p className="mb-2 text-center text-xs text-muted">
        {kind === "sum" ? "blue staircase + green copy = a k × (k+1) rectangle · orange = the column added in the step k−1 → k" : "each orange L adds the next odd number and keeps it a square"}
      </p>
      <Slider label="k" value={k} min={1} max={12} onChange={setK} />
    </div>
  );
}

export const demo: DominoInductionProps = { n: 10, editable: true, formula: "sum" };
