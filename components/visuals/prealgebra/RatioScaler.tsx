"use client";
// @visual ssr
// @height 520
import { useState } from "react";
import { motion } from "motion/react";
import { Button, Frame, Slider, fmt } from "../shared";
import { simplestRatio } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type RatioScalerProps = {
  /** First quantity of the base ratio (width of the rectangle). */
  a?: number;
  /** Second quantity (height). */
  b?: number;
  /** Starting scale factor. */
  k?: number;
  /** Largest scale factor on the slider. */
  maxK?: number;
  /** Slider step for k (use 0.5 or 0.25 to allow halves). */
  step?: number;
  /** Names of the two quantities, e.g. ["cups of flour", "cups of milk"]. */
  names?: [string, string];
  /** Let the learner change a and b too. */
  editable?: boolean;
  title?: string;
  /** on "k": scale factor; "A": k·a; "B": k·b. */
  task?: TaskSpec & { on: "k" | "A" | "B" };
};

/**
 * A ratio a : b drawn as an a-by-b rectangle. Scaling by k multiplies both sides, so every scaled
 * rectangle has the same shape and its corner rides the same diagonal line (slope b/a). Below, a
 * double number line pairs the multiples of a with the multiples of b. "Add instead" shows the
 * common mistake (adding the same amount to both) as a squashed, wrong-shaped rectangle.
 * Links: "a" (1, blue — first quantity), "b" (2, green — second quantity), "k" (5, accent — scale factor).
 */
export function RatioScaler({
  a: a0 = 2,
  b: b0 = 3,
  k: k0 = 1,
  maxK = 4,
  step = 1,
  names = ["A", "B"],
  editable = false,
  title = "Scaling a ratio",
  task,
}: RatioScalerProps) {
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const [k, setK] = useState(k0);
  const [wrong, setWrong] = useState(false);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const A = k * a;
  const B = k * b;
  const done = useTask(task, task?.on === "A" ? A : task?.on === "B" ? B : k);
  const la = useLink("a");
  const lb = useLink("b");
  const lk = useLink("k");
  const [sa, sb] = simplestRatio(a, b);

  // left: rectangle with bottom-left corner at (ox, oy); right: a vertical double number line
  const ox = 64;
  const oy = 300;
  const u = Math.min(286 / (maxK * a), 270 / (maxK * b));
  const spring = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 300, damping: 30 };
  const wrongH = Math.min(oy - 4, (b + (A - a)) * u); // added the same amount to b as was added to a
  const ghosts = Array.from({ length: Math.floor(maxK) }, (_, i) => i + 1).filter((g) => g !== k);
  const nl = { xA: 430, xB: 540, y0: oy, y1: 48 };
  const Y = (kk: number) => nl.y0 - (kk / maxK) * (nl.y0 - nl.y1);
  const ticks = Array.from({ length: Math.round(maxK / step) + 1 }, (_, i) => i * step);
  const showEvery = ticks.length > 9 ? 2 : 1;
  const short = (s: string) => s.split(" ").slice(-1)[0];

  const setScale = (v: number) => {
    setK(v);
    announce(`Scale ${fmt(v)}: ${fmt(v * a)} ${names[0]} to ${fmt(v * b)} ${names[1]}. Same ratio ${sa} to ${sb}.`);
  };

  return (
    <Frame
      title={title}
      desc={`Ratio ${a} to ${b} scaled by ${fmt(k)} gives ${fmt(A)} to ${fmt(B)}.`}
      controls={
        <>
          <Slider label="scale k" value={k} min={step} max={maxK} step={step} onChange={setScale} format={(v) => `×${fmt(v)}`} color="var(--link-5)" />
          {editable && (
            <>
              <Slider label={`a (${names[0]})`} value={a} min={1} max={6} onChange={(v) => { setA(v); announce(`Ratio ${v} to ${b}`); }} color="var(--link-1)" />
              <Slider label={`b (${names[1]})`} value={b} min={1} max={6} onChange={(v) => { setB(v); announce(`Ratio ${a} to ${v}`); }} color="var(--link-2)" />
            </>
          )}
          <Button pressed={wrong} onClick={() => setWrong((w) => !w)}>
            {wrong ? "Hide" : "Show"} “add instead”
          </Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-base sm:text-lg">
        <span style={{ color: "var(--link-1)" }}>{fmt(A)}</span> : <span style={{ color: "var(--link-2)" }}>{fmt(B)}</span>
        <span className="mx-2 text-muted">=</span>
        <span style={{ color: "var(--link-5)" }}>{fmt(k)}</span>×<span style={{ color: "var(--link-1)" }}>{a}</span> :{" "}
        <span style={{ color: "var(--link-5)" }}>{fmt(k)}</span>×<span style={{ color: "var(--link-2)" }}>{b}</span>
        <span className="mx-2 text-muted">=</span>
        {sa} : {sb}
      </p>
      <svg viewBox="0 0 620 340" className="w-full select-none" role="img" aria-label={`Rectangle ${fmt(A)} by ${fmt(B)} and a double number line`}>
        {/* diagonal: every scaled corner lies on it */}
        <line x1={ox} y1={oy} x2={ox + maxK * a * u} y2={oy - maxK * b * u} stroke="var(--accent)" strokeDasharray="6 6" strokeOpacity={0.7} strokeWidth={lk.on ? 3 : 1.5} />
        {ghosts.map((g) => (
          <rect key={g} x={ox} y={oy - g * b * u} width={g * a * u} height={g * b * u} fill="none" stroke="var(--line)" strokeWidth={1.5} />
        ))}
        <motion.rect initial={false} animate={{ y: oy - B * u, width: A * u, height: B * u }} transition={spring} x={ox} fill="var(--accent)" fillOpacity={0.12} stroke="var(--accent)" strokeWidth={lk.on ? 4 : 2.5} {...lk.props} />
        {Array.from({ length: Math.max(0, Math.ceil(A) - 1) }, (_, i) => (
          <line key={`v${i}`} x1={ox + (i + 1) * u} x2={ox + (i + 1) * u} y1={oy} y2={oy - B * u} stroke="var(--accent)" strokeOpacity={0.25} />
        ))}
        {Array.from({ length: Math.max(0, Math.ceil(B) - 1) }, (_, i) => (
          <line key={`h${i}`} x1={ox} x2={ox + A * u} y1={oy - (i + 1) * u} y2={oy - (i + 1) * u} stroke="var(--accent)" strokeOpacity={0.25} />
        ))}
        {wrong && <rect x={ox} y={oy - wrongH} width={A * u} height={wrongH} fill="none" stroke="var(--bad)" strokeWidth={2.5} strokeDasharray="5 4" />}
        <g {...la.props}>
          <line x1={ox} x2={ox + a * u} y1={oy + 7} y2={oy + 7} stroke="var(--link-1)" strokeWidth={la.on ? 8 : 5} />
        </g>
        <g {...lb.props}>
          <line x1={ox - 7} x2={ox - 7} y1={oy} y2={oy - b * u} stroke="var(--link-2)" strokeWidth={lb.on ? 8 : 5} />
        </g>
        <text x={ox + (A * u) / 2} y={oy + 34} textAnchor="middle" fontSize={26} fill="var(--link-1)" className="font-mono font-bold">
          {fmt(A)}
        </text>
        <text x={ox - 16} y={oy - (B * u) / 2 + 7} textAnchor="end" fontSize={fmt(B).length > 3 ? 20 : 26} fill="var(--link-2)" className="font-mono font-bold">
          {fmt(B)}
        </text>
        {/* vertical double number line */}
        <text x={nl.xA} y={nl.y1 - 16} textAnchor="middle" fontSize={22} fill="var(--link-1)">
          {short(names[0])}
        </text>
        <text x={nl.xB} y={nl.y1 - 16} textAnchor="middle" fontSize={22} fill="var(--link-2)">
          {short(names[1])}
        </text>
        {[nl.xA, nl.xB].map((x, col) => (
          <g key={x}>
            <line x1={x} x2={x} y1={nl.y0} y2={nl.y1} stroke="var(--muted)" strokeWidth={2} />
            {ticks.map((t, i) => (
              <g key={t}>
                <line x1={x - 6} x2={x + 6} y1={Y(t)} y2={Y(t)} stroke="var(--muted)" />
                {i % showEvery === 0 && (
                  <text x={col ? x + 12 : x - 12} y={Y(t) + 6} textAnchor={col ? "start" : "end"} fontSize={24} fill={col ? "var(--link-2)" : "var(--link-1)"} className="font-mono">
                    {fmt(t * (col ? b : a))}
                  </text>
                )}
              </g>
            ))}
          </g>
        ))}
        <motion.g initial={false} animate={{ y: Y(k) }} transition={spring}>
          <line x1={nl.xA} x2={nl.xB} y1={0} y2={0} stroke="var(--accent)" strokeWidth={3} />
          <circle cx={nl.xA} r={7} fill="var(--accent)" />
          <circle cx={nl.xB} r={7} fill="var(--accent)" />
        </motion.g>
      </svg>
      <p className="mt-1 text-center text-sm text-muted">
        {fmt(A)} {names[0]} with {fmt(B)} {names[1]}
        {wrong && (
          <span className="block text-bad">
            Dashed red: adding {fmt(A - a)} to both gives {fmt(A)} : {fmt(b + A - a)} — a different shape, so a different ratio.
          </span>
        )}
      </p>
    </Frame>
  );
}

export const demo: RatioScalerProps = { a: 2, b: 3, k: 2, names: ["cups flour", "cups milk"], editable: true };
