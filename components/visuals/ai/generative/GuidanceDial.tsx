"use client";
// @visual view
// @height 700
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Frame, Slider, fmt, useRaf } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/math/probability";
import { classProb, coverage, ddimStep, makeMixture, offShape, type Guidance, type ShapeName } from "@/lib/ml/generative";
import { Meter, Readout, SHAPE_LABELS, drawCloud, drawDots, drawGrid, readPalette, shape, useThemeTick, useWorldCanvas, type View } from "./genKit";

export type GuidanceDialProps = {
  /** Class 0's shape (default "heart"). */
  classA?: ShapeName;
  /** Class 1's shape (default "ring"). */
  classB?: ShapeName;
  /** Starting guidance scale γ (default 1: plain conditional sampling). */
  scale?: number;
  /** Largest γ on the dial (default 10). */
  max?: number;
  /** Show the fidelity / variety curve under the dial (default true). */
  curve?: boolean;
  title?: string;
  /**
   * on: "scale" (γ), "looks" (mean classifier probability that a sample belongs to the asked-for class),
   * "variety" (share of that class's training points with a sample within 0.08), "offShape" (mean distance
   * from samples to the nearest data point), "class" (0 = class A asked for, 1 = class B).
   */
  task?: TaskSpec & { on?: "scale" | "looks" | "variety" | "offShape" | "class" };
};

const VIEW: View = { x0: -2.6, x1: 2.6, y0: -2.05, y1: 2.05 };
const STEPS = 30;
const SWEEP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

/**
 * GuidanceDial — classifier-free guidance, exact. The data has two classes (a heart and a ring by
 * default). Pick which one to ask for and turn the guidance dial γ; the swarm is re-generated live from
 * the same starting noise by deterministic DDIM with the guided denoiser D̃ = D_uncond + γ(D_cond −
 * D_uncond) (equivalently ε̃ = ε_u + γ(ε_c − ε_u), Ho & Salimans 2022, whose w = γ − 1). γ = 0 ignores
 * the request, γ = 1 is plain conditional sampling, γ > 1 over-steers: samples look more like the
 * class but crowd onto its most "unlike the other class" parts, so variety drops and some overshoot
 * the shape. Meters: "looks like" (mean p(class | x)), "variety" (coverage of the class's points).
 * The curve plots both against γ (computed in the background with fewer particles).
 * Links: "cond" (5 accent, the asked-for class), "uncond" (1 blue, the other class), "gamma" (3 yellow,
 * the dial), "looks" (2 green, fidelity meter), "variety" (4 pink, variety meter).
 */
export function GuidanceDial({ classA = "heart", classB = "ring", scale = 1, max = 10, curve = true, title, task }: GuidanceDialProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const themeTick = useThemeTick();
  const { wrap, canvas, w: cw, h: ch, toPx, ctx, inView } = useWorldCanvas(VIEW, 0.72);
  const [gamma, setGamma] = useState(scale);
  const [cls, setCls] = useState(0);
  const [stats, setStats] = useState({ looks: 0, variety: 0, off: 0 });
  const [sweep, setSweep] = useState<{ g: number; looks: number; variety: number }[]>([]);
  const lC = useLink("cond");
  const lU = useLink("uncond");
  const lG = useLink("gamma");
  const lL = useLink("looks");
  const lV = useLink("variety");

  const P = cw < 520 ? 380 : 560;
  const A = useMemo(() => shape(classA, 110), [classA]);
  const B = useMemo(() => shape(classB, 110), [classB]);
  const mix = useMemo(() => makeMixture([...A, ...B], 0.0025, undefined, [...A.map(() => 0), ...B.map(() => 1)]), [A, B]);

  const sim = useRef({ xs: new Float64Array(0) as Float64Array, k: 0, rng: makeRng(1), sweepIdx: 0, sweepCls: -1, frame: 0 });
  const noise0 = useMemo(() => {
    const r = makeRng(42);
    return Float64Array.from({ length: 2 * P }, () => r.normal());
  }, [P]);

  const guide = useCallback((gm: number, c: number): Guidance | null => (gm === 0 ? null : { cls: c, w: gm }), []);

  const step = useCallback(() => {
    const s = sim.current;
    if (s.k <= 0) return true;
    ddimStep(mix, s.xs, s.k / STEPS, (s.k - 1) / STEPS, 0, s.rng, guide(gamma, cls));
    s.k--;
    return s.k <= 0;
  }, [mix, gamma, cls, guide]);

  const finish = useCallback(() => {
    const s = sim.current;
    const looks = classProb(mix, s.xs, cls);
    const variety = coverage(mix, s.xs, 0.08, cls);
    const off = offShape(mix, s.xs);
    setStats({ looks, variety, off });
    announce(`Guidance ${fmt(gamma, 1)}: looks like the ${cls ? "second" : "first"} class ${Math.round(looks * 100)}%, variety ${Math.round(variety * 100)}%.`);
  }, [mix, cls, gamma, announce]);

  // restart from the same noise whenever the request or dial changes
  useEffect(() => {
    const s = sim.current;
    s.xs = Float64Array.from(noise0);
    s.k = STEPS;
    if (reduced) {
      while (!step());
      finish();
    }
  }, [noise0, step, finish, reduced]);

  // fidelity / variety sweep, recomputed when the class or data changes
  useEffect(() => {
    sim.current.sweepIdx = 0;
    sim.current.sweepCls = cls;
  }, [cls, mix]);
  const [prevKey, setPrevKey] = useState(`${cls}|${classA}|${classB}`);
  if (prevKey !== `${cls}|${classA}|${classB}`) {
    setPrevKey(`${cls}|${classA}|${classB}`);
    setSweep([]);
  }

  const render = useCallback(() => {
    const c = ctx();
    const el = canvas.current;
    if (!c || !el) return;
    const pal = readPalette(el);
    c.clearRect(0, 0, cw, ch);
    drawGrid(c, VIEW, toPx, pal, 1);
    const asked = cls === 0 ? A : B;
    const other = cls === 0 ? B : A;
    drawDots(c, other, toPx, pal.l1, lU.on ? 3 : 2.2, lU.on ? 0.9 : 0.45);
    drawDots(c, asked, toPx, pal.accent, lC.on ? 3 : 2.2, lC.on ? 0.95 : 0.5);
    drawCloud(c, sim.current.xs, toPx, pal.ink, cw < 520 ? 2.4 : 2.8, 0.9);
  }, [ctx, canvas, cw, ch, toPx, A, B, cls, lC.on, lU.on]);

  useEffect(() => render(), [render, themeTick, stats]);

  useRaf(inView, () => {
    const s = sim.current;
    s.frame++;
    if (s.k > 0) {
      const fin = step();
      render();
      if (fin) finish();
      return;
    }
    // background sweep: one γ value every few frames
    if (curve && s.sweepIdx < SWEEP.length && s.frame % 3 === 0) {
      const gm = SWEEP[s.sweepIdx];
      const r = makeRng(7);
      const xs = Float64Array.from({ length: 2 * 220 }, () => r.normal());
      for (let k = 16; k >= 1; k--) ddimStep(mix, xs, k / 16, (k - 1) / 16, 0, r, guide(gm, s.sweepCls));
      const pt = { g: gm, looks: classProb(mix, xs, s.sweepCls), variety: coverage(mix, xs, 0.08, s.sweepCls) };
      s.sweepIdx++;
      setSweep((sw) => [...sw.filter((q) => q.g !== gm), pt].sort((a, b) => a.g - b.g));
    }
  });

  const value = task?.on === "scale" ? gamma : task?.on === "looks" ? stats.looks : task?.on === "variety" ? stats.variety : task?.on === "offShape" ? stats.off : task?.on === "class" ? cls : NaN;
  const done = useTask(task, value);

  // curve geometry
  const CW = 320, CH = 120, pad = 26;
  const cx = (gm: number) => pad + (gm / 10) * (CW - pad - 8);
  const cy = (v: number) => CH - 18 - v * (CH - 30);
  const line = (key: "looks" | "variety") => sweep.map((q, i) => `${i ? "L" : "M"}${cx(q.g).toFixed(1)},${cy(q[key]).toFixed(1)}`).join("");

  return (
    <Frame
      title={title ?? "Classifier-free guidance: turn the dial"}
      desc={`Asking for the ${SHAPE_LABELS[cls === 0 ? classA : classB]}. Guidance γ = ${fmt(gamma, 1)}. Looks like it: ${Math.round(stats.looks * 100)}%. Variety: ${Math.round(stats.variety * 100)}%.`}
      controls={
        <>
          <Choice
            label="Ask for"
            value={String(cls)}
            options={[
              { id: "0", label: `${SHAPE_LABELS[classA]} (orange)` },
              { id: "1", label: `${SHAPE_LABELS[classB]} (blue)` },
            ]}
            onChange={(v) => setCls(Number(v))}
          />
          <span {...lG.props} className="contents">
            <Slider label="Guidance γ" value={gamma} min={0} max={max} step={0.5} format={(v) => fmt(v, 1)} onChange={setGamma} color="var(--link-3)" />
          </span>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={wrap} className="relative w-full select-none">
        <canvas ref={canvas} aria-hidden className="block w-full rounded-lg" style={{ height: ch }} />
        <span className="pointer-events-none absolute left-2 top-2 rounded bg-surface/80 px-2 py-0.5 font-mono text-xs text-muted">
          γ = {fmt(gamma, 1)} {gamma === 0 ? "· ignores the request" : gamma === 1 ? "· plain conditional" : gamma > 1 ? "· extra push" : "· weak request"}
        </span>
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-2">
        <span {...lL.props} className={`flex min-w-0 flex-1 basis-56 ${lL.on ? "font-semibold" : ""}`}>
          <Meter label="looks like it" value={stats.looks} color="var(--link-2)" />
        </span>
        <span {...lV.props} className={`flex min-w-0 flex-1 basis-56 ${lV.on ? "font-semibold" : ""}`}>
          <Meter label="variety" value={stats.variety} color="var(--link-4)" />
        </span>
      </div>
      <div className="mt-2 flex flex-wrap items-start gap-3">
        {curve && (
          <svg viewBox={`0 0 ${CW} ${CH}`} className="w-full max-w-md" role="img" aria-label={`Looks-like and variety against guidance γ from 0 to 10 (${sweep.length} of ${SWEEP.length} points computed).`}>
            <line x1={pad} y1={CH - 18} x2={CW - 8} y2={CH - 18} stroke="var(--line)" />
            <line x1={pad} y1={12} x2={pad} y2={CH - 18} stroke="var(--line)" />
            {[0, 2, 4, 6, 8, 10].map((v) => (
              <text key={v} x={cx(v)} y={CH - 5} fontSize={10} textAnchor="middle" fill="var(--muted)">
                {v}
              </text>
            ))}
            <text x={4} y={cy(1) + 4} fontSize={10} fill="var(--muted)">
              1
            </text>
            <text x={4} y={cy(0) + 4} fontSize={10} fill="var(--muted)">
              0
            </text>
            <path d={line("looks")} fill="none" stroke="var(--link-2)" strokeWidth={lL.on ? 3 : 2} />
            <path d={line("variety")} fill="none" stroke="var(--link-4)" strokeWidth={lV.on ? 3 : 2} />
            <line x1={cx(Math.min(10, gamma))} x2={cx(Math.min(10, gamma))} y1={12} y2={CH - 18} stroke="var(--link-3)" strokeDasharray="3 3" />
            <text x={CW - 10} y={cy(0.86)} fontSize={10} textAnchor="end" fill="var(--link-2)">
              looks like it
            </text>
            <text x={CW - 10} y={cy(0.06)} fontSize={10} textAnchor="end" fill="var(--link-4)">
              variety
            </text>
          </svg>
        )}
        <div className="flex flex-wrap gap-2">
          <Readout label="guidance γ" value={fmt(gamma, 1)} color="var(--link-3)" />
          <Readout label="off the shape" value={fmt(stats.off, 3)} />
        </div>
      </div>
    </Frame>
  );
}

export const demo: GuidanceDialProps = { scale: 1 };
