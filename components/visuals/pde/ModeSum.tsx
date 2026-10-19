"use client";
// @visual view
// @height 700
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Choice, polyD } from "../fourier/kit";
import { modeSum, modeTime, pluckShape, sineCoefficients } from "@/lib/math/pde";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type ModeSumProps = {
  /** "heat": u = Σ bₙ sin(nx)·e^{−n²t}. "wave": u = Σ bₙ sin(nx)·cos(nt). Default "heat". */
  kind?: "heat" | "wave";
  /** Starting coefficients b₁, b₂, … (default [1, 0, 0.5, 0, 0]). Its length sets the number of sliders (max 8). */
  coeffs?: number[];
  /** Show the kind switch (default true). */
  kindToggle?: boolean;
  /** Draw this target (the starting shape the coefficients try to match): "box" (a flat-topped box: bₙ = 4/(nπ) for odd n), "tent" (a centred pluck), or "none" (default). */
  target?: "box" | "tent" | "none";
  /** Show the "Fit a box" / "Fit a tent" buttons (hide them when a task asks for coefficients by hand). Default true. */
  fit?: boolean;
  title?: string;
  /** on: "b1"…"b8" (a coefficient), "t" (time), "mid" (u(π/2, t)), "terms" (number of nonzero coefficients). */
  task?: TaskSpec & { on?: string };
};

const COLORS = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--muted)", "var(--muted)", "var(--muted)", "var(--muted)"];

function targetCoeffs(target: "box" | "tent", n: number) {
  if (target === "box") return Array.from({ length: n }, (_, i) => ((i + 1) % 2 ? 4 / ((i + 1) * Math.PI) : 0));
  const b = sineCoefficients(pluckShape(0.5, 1, 801, Math.PI), n, Math.PI);
  return Array.from({ length: n }, (_, i) => b[i + 1]);
}
const targetFn = (target: "box" | "tent", x: number) => (target === "box" ? (x > 0 && x < Math.PI ? 1 : 0) : x <= Math.PI / 2 ? (2 * x) / Math.PI : (2 * (Math.PI - x)) / Math.PI);

/**
 * ModeSum — separation of variables, hands on. Each mode is a shape times a clock:
 * sin(nx) · e^{−n²t} (heat: high modes die fast) or sin(nx) · cos(nt) (wave: every mode keeps
 * swinging at its own rate). Coefficient sliders set bₙ; the coloured curves are the single modes,
 * the thick orange curve their sum u(x, t) on [0, π]. Scrub or play time; the bars show each mode's
 * clock T_n(t). "Fit" loads the sine-series coefficients of a box or tent. Links: "modes" (1 blue,
 * the separate sin(nx) terms), "clock" (2 green, time factors T_n(t)), "sum" (5 accent, u(x, t)),
 * "target" (3 yellow, the shape being matched).
 */
export function ModeSum({ kind: kind0 = "heat", coeffs = [1, 0, 0.5, 0, 0], kindToggle = true, target = "none", fit = true, title = "Build a solution from modes", task }: ModeSumProps) {
  const announce = useAnnounce();
  const K = Math.max(1, Math.min(8, coeffs.length));
  const [kind, setKind] = useState(kind0);
  const [b, setB] = useState<number[]>(coeffs.slice(0, K));
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [tgt, setTgt] = useState(target);
  const lModes = useLink("modes");
  const lClock = useLink("clock");
  const lSum = useLink("sum");
  const lT = useLink("target");
  const tMax = kind === "heat" ? 1.5 : 2 * Math.PI;

  useRaf(playing, (dt) =>
    setT((v) => {
      const nv = v + dt * (kind === "heat" ? 0.15 : 1);
      if (kind === "heat" && nv > tMax) {
        setPlaying(false);
        return tMax;
      }
      return nv % (kind === "heat" ? Infinity : tMax);
    }),
  );

  const W = 800;
  const H = 300;
  const X = (x: number) => 30 + (x / Math.PI) * (W - 60);
  const Y = (v: number) => H / 2 - v * 85;
  const xs = useMemo(() => Array.from({ length: 241 }, (_, i) => (i / 240) * Math.PI), []);
  const sumD = polyD(xs.map((x) => [X(x), Y(Math.max(-1.7, Math.min(1.7, modeSum(kind, b, x, t))))] as const));
  const modeD = b.map((bn, i) => (Math.abs(bn) < 1e-6 ? "" : polyD(xs.map((x) => [X(x), Y(bn * Math.sin((i + 1) * x) * modeTime(kind, i + 1, t))] as const))));
  const tgtD = tgt !== "none" ? polyD(xs.map((x) => [X(x), Y(targetFn(tgt, x))] as const)) : "";
  const mid = modeSum(kind, b, Math.PI / 2, t);

  const value = (() => {
    if (!task) return NaN;
    const on = task.on ?? "t";
    if (/^b\d$/.test(on)) return b[Number(on.slice(1)) - 1] ?? NaN;
    if (on === "mid") return mid;
    if (on === "terms") return b.filter((v) => Math.abs(v) > 1e-3).length;
    return t;
  })();
  const done = useTask(task, value);
  const status = `${kind === "heat" ? "Heat" : "Wave"} modes at t = ${fmt(t, 2)}: ${b.map((v, i) => `b${i + 1} = ${fmt(v)}`).join(", ")}. Middle height ${fmt(mid)}.`;

  return (
    <Frame
      title={title}
      desc={status}
      controls={
        <>
          {kindToggle && (
            <Choice
              label="Equation"
              value={kind}
              options={[
                { id: "heat", label: "Heat: e^(−n²t)" },
                { id: "wave", label: "Wave: cos(nt)" },
              ]}
              onChange={(k) => {
                setKind(k);
                setT(0);
              }}
            />
          )}
          <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
            {b.map((v, i) => (
              <Slider
                key={i}
                label={`b${"₁₂₃₄₅₆₇₈"[i]}`}
                value={v}
                min={-1.5}
                max={1.5}
                step={0.01}
                onChange={(nv) => setB((old) => old.map((o, j) => (j === i ? nv : o)))}
                format={(x) => fmt(x)}
                color={COLORS[i]}
              />
            ))}
          </div>
          <Slider label="Time t" value={Number(t.toFixed(2))} min={0} max={Number(tMax.toFixed(2))} step={0.01} onChange={setT} format={(v) => fmt(v)} color="var(--link-2)" />
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && kind === "heat" && t >= tMax - 0.01) setT(0);
              setPlaying(!playing);
            }}
          />
          {fit && <Button
            onClick={() => {
              setTgt("box");
              setB(targetCoeffs("box", K));
              setT(0);
              announce("Loaded the box's sine coefficients: 4 over n pi for odd n, zero for even n.");
            }}
          >
            Fit a box
          </Button>}
          {fit && <Button
            onClick={() => {
              setTgt("tent");
              setB(targetCoeffs("tent", K));
              setT(0);
              announce("Loaded the tent's sine coefficients.");
            }}
          >
            Fit a tent
          </Button>}
          <Button onClick={() => setB(b.map(() => 0))}>Clear</Button>
          <p className="w-full font-mono text-sm tabular-nums" aria-live="off">
            <span style={{ color: "var(--accent)" }}>u(π/2, t) = {fmt(mid, 3)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="relative">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={status}>
        <line x1={X(0)} x2={X(Math.PI)} y1={Y(0)} y2={Y(0)} stroke="var(--line)" />
        <line x1={X(0)} x2={X(0)} y1={12} y2={H - 12} stroke="var(--line)" />
        <line x1={X(Math.PI)} x2={X(Math.PI)} y1={12} y2={H - 12} stroke="var(--line)" />
        {tgtD && <path d={tgtD} fill="none" stroke="var(--link-3)" strokeDasharray="6 5" strokeWidth={lT.on ? 3.5 : 1.6} {...lT.props} />}
        <g {...lModes.props}>
          {modeD.map((d, i) => (d ? <path key={i} d={d} fill="none" stroke={COLORS[i]} strokeWidth={lModes.on ? 2.6 : 1.4} opacity={0.85} /> : null))}
        </g>
        <path d={sumD} fill="none" stroke="var(--accent)" strokeWidth={lSum.on ? 6 : 3.5} strokeLinecap="round" {...lSum.props} />
      </svg>
      {/* axis labels in CSS px so they stay readable on phones */}
      <span aria-hidden className="pointer-events-none absolute -translate-y-1/2 font-mono text-xs text-muted" style={{ right: `${100 - (X(0) / W) * 100 + 0.8}%`, top: `${(Y(1) / H) * 100}%` }}>1</span>
      <span aria-hidden className="pointer-events-none absolute -translate-y-1/2 font-mono text-xs text-muted" style={{ right: `${100 - (X(0) / W) * 100 + 0.8}%`, top: `${(Y(-1) / H) * 100}%` }}>−1</span>
      <span aria-hidden className="pointer-events-none absolute bottom-0 -translate-x-1/2 font-mono text-xs text-muted" style={{ left: `${(X(0) / W) * 100}%` }}>0</span>
      <span aria-hidden className="pointer-events-none absolute bottom-0 -translate-x-1/2 font-mono text-xs text-muted" style={{ left: `${(X(Math.PI) / W) * 100}%` }}>π</span>
      <span aria-hidden className="pointer-events-none absolute top-0 right-[4%] font-mono text-xs text-muted">t = {fmt(t, 2)}</span>
      </div>
      <p className="mt-1 text-xs text-muted">clock of each mode: {kind === "heat" ? "e^(−n²t)" : "cos(nt)"}</p>
      <svg viewBox="0 20 800 80" className="w-full" role="img" aria-label={`Time factors: ${b.map((_, i) => `mode ${i + 1} ${fmt(modeTime(kind, i + 1, t), 2)}`).join(", ")}.`} {...lClock.props}>
        <line x1={30} x2={770} y1={60} y2={60} stroke="var(--line)" />
        {b.map((_, i) => {
          const bw = 740 / b.length;
          const v = modeTime(kind, i + 1, t);
          const hh = v * 36;
          return (
            <g key={i}>
              <rect x={30 + i * bw + bw * 0.3} y={Math.min(60, 60 - hh)} width={bw * 0.4} height={Math.max(0.5, Math.abs(hh))} fill={COLORS[i]} opacity={lClock.on ? 1 : 0.85} />
            </g>
          );
        })}
      </svg>
      <div aria-hidden className="grid text-center font-mono text-xs text-muted" style={{ gridTemplateColumns: `repeat(${b.length}, 1fr)`, paddingLeft: `${(30 / 800) * 100}%`, paddingRight: `${(30 / 800) * 100}%` }}>
        {b.map((_, i) => (
          <span key={i}>n={i + 1}</span>
        ))}
      </div>
    </Frame>
  );
}

export const demo: ModeSumProps = { kind: "heat", coeffs: [1, 0, 0.5, 0, 0] };
