"use client";
// @visual view
// @height 760
import { useCallback, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Choice, polyD, svgXY, useSvgUnits } from "./kit";
import {
  epicycleError,
  epicycleTrace,
  epicycles,
  gibbsPeak,
  resampleClosed,
  shapePath,
  waveCosCoef,
  wavePartial,
  waveSinCoef,
  wave as waveFn,
  type Epicycle,
  type Pt,
  type ShapeId,
  type WaveKind,
} from "@/lib/math/fourier";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Preset = "square-wave" | "sawtooth" | "triangle" | ShapeId | "draw";
const WAVES: Record<string, WaveKind> = { "square-wave": "square", sawtooth: "sawtooth", triangle: "triangle" };
const PRESETS: { id: Preset; label: string }[] = [
  { id: "square-wave", label: "Square wave" },
  { id: "sawtooth", label: "Sawtooth" },
  { id: "heart", label: "Heart" },
  { id: "star", label: "Star" },
  { id: "pi", label: "π" },
  { id: "draw", label: "✎ Draw" },
];
const LABELS: Record<Preset, string> = { "square-wave": "Square wave", sawtooth: "Sawtooth", triangle: "Triangle", heart: "Heart", star: "Star", pi: "π", square: "Square", circle: "Circle", draw: "✎ Draw" };
const SAMPLES = 256;
const TAU = 2 * Math.PI;

export type EpicyclesProps = {
  /** Starting picture: "square-wave" | "sawtooth" | "triangle" (1D waves: circles draw y(t) on a graph) or "heart" | "star" | "pi" | "square" | "circle" | "draw" (closed paths: the circles' tip traces the shape). */
  preset?: Preset;
  /** Number of circles (default 12). */
  n?: number;
  /** Which preset buttons to show (default: square wave, sawtooth, heart, star, π, draw). Empty array hides the row. */
  presets?: Preset[];
  /** Start spinning (default true; reduced motion keeps it still). */
  autoplay?: boolean;
  /** Show the coefficient bar chart (default true). */
  spectrum?: boolean;
  title?: string;
  /**
   * Visual exercise. on: "n" (circles), "error" (RMS distance between the circles' curve and the
   * target, as % of the frame half-width — the shape fits in [−1, 1]), "gibbs" (wave presets: peak overshoot as
   * % of the jump), "drawn" (1 once a custom drawing has been turned into circles).
   */
  task?: TaskSpec & { on?: "n" | "error" | "gibbs" | "drawn" };
};

/**
 * Epicycles — a Fourier series as a chain of rotating circles. Each circle spins at a whole-number
 * speed k with radius |c_k|; their arrows add tip-to-tail and the last tip draws the curve.
 * Wave presets (square, sawtooth) plot the tip's height as a graph and report the Gibbs overshoot;
 * path presets (heart, star, π) trace a closed shape; "Draw" lets the learner sketch any loop
 * (pointer, or keyboard: arrows move the pen, Enter drops a point, Escape finishes), which is
 * resampled to 256 points, sent through the FFT and replayed by N circles. A slider sets N, a
 * time slider scrubs, and the bar chart shows every coefficient (used ones lit).
 * Links: "circles" (1 blue, the circles/arrows), "target" (2 green, the target shape/wave),
 * "sum" (5 accent, the traced partial sum), "coef" (3 yellow, the coefficient bars).
 */
export function Epicycles({ preset = "heart", n: n0 = 12, presets, autoplay = true, spectrum = true, title = "Circles that draw", task }: EpicyclesProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [p, setP] = useState<Preset>(preset);
  const [n, setN] = useState(n0);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(autoplay);
  const [drawn, setDrawn] = useState<Pt[] | null>(null);
  const [stroke, setStroke] = useState<Pt[] | null>(null);
  const [pen, setPen] = useState<Pt>([0, 0]);
  const [everDrawn, setEverDrawn] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const fs = Math.max(16, 12 * useSvgUnits(svgRef)); // labels stay ≥ 12 px on phones
  const lCirc = useLink("circles");
  const lTarget = useLink("target");
  const lSum = useLink("sum");
  const lCoef = useLink("coef");

  const waveKind = WAVES[p] as WaveKind | undefined;
  const isWave = !!waveKind;
  const drawing = p === "draw" && !drawn;

  // ---- path data ----
  const target: Pt[] | null = useMemo(() => {
    if (isWave) return null;
    if (p === "draw") return drawn;
    return shapePath(p as ShapeId, SAMPLES);
  }, [p, drawn, isWave]);
  const cs: Epicycle[] = useMemo(() => (target ? epicycles(target) : []), [target]);
  // ---- wave terms (nonzero harmonics as circles) ----
  const waveTerms = useMemo(() => {
    if (!waveKind) return [];
    const out: { k: number; A: number; phase: number }[] = [];
    for (let k = 1; out.length < 80; k++) {
      const b = waveSinCoef(waveKind, k);
      const a = waveCosCoef(waveKind, k);
      if (b) out.push({ k, A: b, phase: 0 });
      if (a) out.push({ k, A: a, phase: Math.PI / 2 });
    }
    return out;
  }, [waveKind]);
  const maxN = isWave ? 50 : Math.max(1, cs.length - 1);
  const N = Math.min(n, maxN);
  const topK = isWave ? (waveTerms[N - 1]?.k ?? 1) : 0;

  const trace = useMemo(() => (cs.length ? epicycleTrace(cs, N, 480) : []), [cs, N]);
  const error = useMemo(() => (target && cs.length ? epicycleError(target, cs, N) : NaN), [target, cs, N]);
  const gibbs = useMemo(() => {
    if (!waveKind || waveKind === "triangle") return 0;
    return ((gibbsPeak(waveKind, topK, 3000) - 1) / 2) * 100;
  }, [waveKind, topK]);

  useRaf(playing && !drawing, (dt) => setT((v) => (v + dt * (isWave ? 0.9 : 0.55)) % TAU));
  const shownT = t;

  // ---- geometry ----
  const W = isWave ? 760 : 400;
  const H = isWave ? 360 : 400;
  const S = isWave ? 105 : 165;
  const cx = isWave ? 180 : 200;
  const cy = H / 2;
  const X = (x: number) => cx + x * S;
  const Y = (y: number) => cy - y * S;

  // chain of arrows at time t
  const chain: { x: number; y: number; r: number }[] = [];
  {
    let x = 0;
    let y = 0;
    if (isWave)
      for (let i = 0; i < N; i++) {
        const w = waveTerms[i];
        const th = w.k * shownT + w.phase;
        chain.push({ x, y, r: Math.abs(w.A) });
        x += w.A * Math.cos(th);
        y += w.A * Math.sin(th);
      }
    else
      for (let i = 0; i < Math.min(N, cs.length); i++) {
        const c = cs[i];
        const th = c.freq * shownT + c.phase;
        chain.push({ x, y, r: c.amp });
        x += c.amp * Math.cos(th);
        y += c.amp * Math.sin(th);
      }
    chain.push({ x, y, r: 0 });
  }
  const tip = chain[chain.length - 1];

  // wave graph (right panel): x ∈ [0, 2π] → [380, 740]
  const GX = (x: number) => 380 + (x / TAU) * 360;
  const wavePaths = useMemo(() => {
    if (!waveKind) return null;
    const tg: Pt[] = [];
    const ps: Pt[] = [];
    for (let i = 0; i <= 600; i++) {
      const x = (i / 600) * TAU;
      tg.push([GX(x), Y(waveFn(waveKind, x))]);
      ps.push([GX(x), Y(wavePartial(waveKind, x, topK))]);
    }
    return { tg: polyD(tg), ps: polyD(ps) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [waveKind, topK]);

  // trail: the trace up to the current time
  const trailIdx = Math.floor((shownT / TAU) * trace.length);
  const trailD = polyD(trace.slice(0, trailIdx + 1).map(([x, y]) => [X(x), Y(y)] as const));
  const fullD = polyD(trace.map(([x, y]) => [X(x), Y(y)] as const), true);
  const targetD = target ? polyD(target.map(([x, y]) => [X(x), Y(y)] as const), true) : "";

  // ---- drawing ----
  const finish = useCallback(
    (pts: Pt[] | null) => {
      setStroke(null);
      if (!pts || pts.length < 6) return;
      const r = resampleClosed(pts, SAMPLES);
      setDrawn(r);
      setEverDrawn(true);
      setT(0);
      setPlaying(true);
      announce(`Your drawing became ${SAMPLES} Fourier coefficients. Now ${Math.min(n, SAMPLES - 1)} circles are tracing it.`);
    },
    [announce, n],
  );
  const toMath = (e: React.PointerEvent): Pt => {
    const [px, py] = svgXY(svgRef.current!, e);
    return [Math.max(-1.18, Math.min(1.18, (px - cx) / S)), Math.max(-1.18, Math.min(1.18, (cy - py) / S))];
  };
  const onDown = (e: React.PointerEvent) => {
    if (!drawing) return;
    (e.target as Element).setPointerCapture?.(e.pointerId);
    setStroke([toMath(e)]);
  };
  const onMove = (e: React.PointerEvent) => {
    if (!drawing || !stroke) return;
    const q = toMath(e);
    const last = stroke[stroke.length - 1];
    if (Math.hypot(q[0] - last[0], q[1] - last[1]) > 0.012) setStroke([...stroke, q]);
  };
  const onUp = () => {
    if (drawing && stroke) finish(stroke);
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (!drawing) return;
    const s = e.shiftKey ? 0.2 : 0.05;
    const mv: Record<string, Pt> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
    if (mv[e.key]) {
      e.preventDefault();
      const q: Pt = [Math.max(-1.1, Math.min(1.1, pen[0] + mv[e.key][0])), Math.max(-1.1, Math.min(1.1, pen[1] + mv[e.key][1]))];
      setPen(q);
      if (stroke) setStroke([...stroke, q]);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      setStroke([...(stroke ?? []), pen]);
      announce(`Point ${(stroke?.length ?? 0) + 1} at ${fmt(pen[0])}, ${fmt(pen[1])}`);
    } else if (e.key === "Escape") {
      e.preventDefault();
      finish(stroke);
    }
  };

  const choose = (id: Preset) => {
    setP(id);
    setT(0);
    if (id === "draw") {
      setDrawn(null);
      setStroke(null);
      setPlaying(false);
      announce("Drawing pad ready. Draw one closed loop with your finger or mouse, or use the arrow keys and Enter, then Escape.");
    } else {
      setPlaying(!reduced);
      announce(`${LABELS[id]}: ${Math.min(n, WAVES[id] ? 50 : SAMPLES - 1)} circles.`);
    }
  };

  // ---- spectrum bars: coefficients by frequency ----
  const bars = useMemo(() => {
    if (isWave) return waveTerms.slice(0, 50).map((w, i) => ({ k: w.k, amp: Math.abs(w.A), used: i < N }));
    const byF = [...cs].filter((c) => Math.abs(c.freq) <= 32).sort((a, b) => a.freq - b.freq);
    const rank = new Map(cs.map((c, i) => [c.freq, i]));
    return byF.map((c) => ({ k: c.freq, amp: c.amp, used: (rank.get(c.freq) ?? 1e9) < N }));
  }, [isWave, waveTerms, cs, N]);
  const maxAmp = Math.max(1e-9, ...bars.map((b) => b.amp));

  const value = !task
    ? NaN
    : task.on === "error"
      ? error * 100
      : task.on === "gibbs"
        ? gibbs
        : task.on === "drawn"
          ? everDrawn
            ? 1
            : 0
          : N;
  const done = useTask(task, value);

  const status = drawing
    ? "Drawing pad: draw one closed loop."
    : isWave
      ? `${N} circles (harmonics up to ${topK}). Peak overshoot ${fmt(gibbs, 1)}% of the jump.`
      : `${N} circles trace the ${p === "draw" ? "drawing" : p}. Average miss ${fmt(error * 100, 2)} percent of the frame.`;

  const shownPresets = presets ? presets.map((id) => ({ id, label: LABELS[id] })) : PRESETS;

  return (
    <Frame
      title={title}
      desc={status}
      controls={
        <>
          {shownPresets.length > 0 && <Choice label="Shape" value={p} options={shownPresets} onChange={choose} />}
          {!drawing && <Slider label="Circles N" value={N} min={1} max={isWave ? 50 : Math.min(128, maxN)} onChange={(v) => setN(v)} color="var(--link-1)" />}
          {!drawing && <Slider label="Time t" value={Number(shownT.toFixed(2))} min={0} max={6.28} step={0.01} onChange={(v) => setT(v)} format={(v) => `${fmt(v / Math.PI, 2)}π`} />}
          {!drawing && <PlayButton playing={playing} onToggle={() => setPlaying((v) => !v)} />}
          {drawing && (
            <>
              <Button onClick={() => finish(stroke)}>Done drawing</Button>
              <Button onClick={() => setStroke(null)}>Clear</Button>
            </>
          )}
          {p === "draw" && drawn && <Button onClick={() => choose("draw")}>✎ Draw again</Button>}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            {drawing ? <span className="text-muted">Draw one closed loop, then lift your finger.</span> : <span style={{ color: "var(--link-1)" }}>N = {N}</span>}
            {isWave ? (
              <>
                {"  "}harmonics ≤ {topK}
                {waveKind !== "triangle" && (
                  <span style={{ color: "var(--accent)" }}>
                    {"  "}Gibbs overshoot {fmt(gibbs, 1)}% of the jump
                  </span>
                )}
              </>
            ) : (
              !drawing && (
                <span style={{ color: "var(--accent)" }}>
                  {"  "}miss (RMS) {fmt(error * 100, 2)}% of frame
                </span>
              )
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full select-none"
        style={{ touchAction: drawing ? "none" : "auto", maxHeight: isWave ? 380 : 460, cursor: drawing ? "crosshair" : undefined }}
        role={drawing ? "application" : "img"}
        tabIndex={drawing ? 0 : undefined}
        aria-label={drawing ? "Drawing pad. Arrow keys move the pen, Enter drops a point, Escape turns the loop into circles." : status}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
        onKeyDown={onKey}
      >
        {/* axes */}
        <line x1={cx - S * 1.3} x2={cx + S * 1.3} y1={cy} y2={cy} stroke="var(--line)" />
        <line x1={cx} x2={cx} y1={cy - S * 1.3} y2={cy + S * 1.3} stroke="var(--line)" />
        {isWave && wavePaths && (
          <g>
            <line x1={GX(0)} x2={GX(TAU)} y1={cy} y2={cy} stroke="var(--line)" />
            <line x1={GX(0)} x2={GX(0)} y1={cy - S * 1.4} y2={cy + S * 1.4} stroke="var(--line)" />
            {[1, -1].map((v) => (
              <text key={v} x={GX(0) - 6} y={Y(v) + 4} textAnchor="end" fontSize={fs} fill="var(--muted)">
                {v === 1 ? "1" : "−1"}
              </text>
            ))}
            <text x={GX(TAU)} y={cy + fs} textAnchor="end" fontSize={fs} fill="var(--muted)">
              2π
            </text>
            <text x={GX(Math.PI)} y={cy + fs} textAnchor="middle" fontSize={fs} fill="var(--muted)">
              π
            </text>
            <path d={wavePaths.tg} fill="none" stroke="var(--link-2)" strokeWidth={lTarget.on ? 4 : 2} strokeDasharray="6 5" {...lTarget.props} />
            <path d={wavePaths.ps} fill="none" stroke="var(--accent)" strokeWidth={lSum.on ? 4.5 : 2.5} {...lSum.props} />
            {/* the moving reading point */}
            <line x1={X(tip.x)} y1={Y(tip.y)} x2={GX(shownT)} y2={Y(tip.y)} stroke="var(--muted)" strokeDasharray="3 4" />
            <circle cx={GX(shownT)} cy={Y(tip.y)} r={5} fill="var(--accent)" />
          </g>
        )}
        {!isWave && targetD && <path d={targetD} fill="none" stroke="var(--link-2)" strokeWidth={lTarget.on ? 4 : 1.6} strokeDasharray="5 5" opacity={0.85} {...lTarget.props} />}
        {!isWave && fullD && <path d={fullD} fill="none" stroke="var(--accent)" strokeWidth={1.2} opacity={0.25} />}
        {!isWave && trailD && <path d={trailD} fill="none" stroke="var(--accent)" strokeWidth={lSum.on ? 5 : 3} strokeLinecap="round" strokeLinejoin="round" {...lSum.props} />}
        {/* circles + arrows */}
        {!drawing && (
          <g {...lCirc.props}>
            {chain.slice(0, -1).map((c, i) =>
              c.r * S < 0.4 ? null : (
                <g key={i}>
                  <circle cx={X(c.x)} cy={Y(c.y)} r={c.r * S} fill="none" stroke="var(--link-1)" strokeWidth={lCirc.on ? 1.6 : 0.8} opacity={i === 0 ? 0.6 : 0.4} />
                  <line x1={X(c.x)} y1={Y(c.y)} x2={X(chain[i + 1].x)} y2={Y(chain[i + 1].y)} stroke="var(--ink)" strokeWidth={lCirc.on ? 2.4 : 1.3} opacity={0.85} />
                </g>
              ),
            )}
            <circle cx={X(tip.x)} cy={Y(tip.y)} r={5} fill="var(--accent)" />
          </g>
        )}
        {/* drawing pad */}
        {p === "draw" && !drawn && (
          <g>
            <rect x={cx - S * 1.18} y={cy - S * 1.18} width={S * 2.36} height={S * 2.36} rx={12} fill="transparent" stroke="var(--line)" strokeDasharray="4 6" />
            {!stroke && (
              <text x={cx} y={cy - 8} textAnchor="middle" fontSize={Math.max(15, fs * 0.94)} fill="var(--muted)">
                Draw one closed loop here ✎
              </text>
            )}
            {stroke && <path d={polyD(stroke.map(([x, y]) => [X(x), Y(y)] as const))} fill="none" stroke="var(--link-2)" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" />}
            <g transform={`translate(${X(pen[0])},${Y(pen[1])})`} opacity={0.8}>
              <line x1={-8} x2={8} stroke="var(--accent)" strokeWidth={1.5} />
              <line y1={-8} y2={8} stroke="var(--accent)" strokeWidth={1.5} />
            </g>
          </g>
        )}
      </svg>
      {spectrum && bars.length > 0 && !drawing && <p className="mt-1 text-xs text-muted">{isWave ? "|bₙ| by harmonic n" : "|cₖ| by speed k (−32…32)"}</p>}
      {spectrum && bars.length > 0 && !drawing && (
        <svg viewBox="0 18 800 66" className="w-full" style={{ maxHeight: 90 }} role="img" aria-label={`Coefficient sizes by frequency; the ${N} largest are in use.`} {...lCoef.props}>
          {bars.map((b, i) => {
            const bw = 792 / bars.length;
            const h = Math.max(0.5, (b.amp / maxAmp) * 58);
            return <rect key={i} x={4 + i * bw + bw * 0.15} y={80 - h} width={bw * 0.7} height={h} fill={b.used ? (lCoef.on ? "var(--link-3)" : "var(--accent)") : "var(--muted)"} opacity={b.used ? 1 : 0.35} />;
          })}
          <line x1={4} x2={796} y1={80.5} y2={80.5} stroke="var(--line)" />
        </svg>
      )}
    </Frame>
  );
}

export const demo: EpicyclesProps = { preset: "heart", n: 12 };
