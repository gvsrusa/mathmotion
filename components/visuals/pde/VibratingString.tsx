"use client";
// @visual view
// @height 640
import { useMemo, useRef, useState } from "react";
import { Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Choice, polyD, svgXY } from "../fourier/kit";
import { dAlembert, modeEnergy, pluckShape, sineCoefficients, stringModes } from "@/lib/math/pde";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Shape = "pluck" | "m1" | "m2" | "m3" | "m12";
type View = "sum" | "modes" | "travel";

export type VibratingStringProps = {
  /** Starting shape: "pluck" (triangle you drag), "m1" | "m2" | "m3" (a single standing wave), "m12" (modes 1 + 2). Default "pluck". */
  shape?: Shape;
  /** Pluck position p ∈ (0, 1) along the string (default 0.3) and height (default 0.6). */
  pluck?: [number, number];
  /** Number of modes in the sum (default 20). */
  modes?: number;
  /** What to draw on top: "sum" (just the string), "modes" (each standing wave faintly), "travel" (d'Alembert's two travelling halves). Default "sum". */
  view?: View;
  /** Show the view buttons (default true). */
  viewToggle?: boolean;
  /** Starting slow-motion factor (default 0.5; 1 = real time where the fundamental's period is 2). */
  speed?: number;
  /** Start vibrating (default false: the string waits in its plucked shape). */
  autoplay?: boolean;
  title?: string;
  /** on: "pos" (pluck position), "modes" (number of modes used), "energy1" (% of energy in mode 1), "b2" (|b₂|, the 2nd mode's size). */
  task?: TaskSpec & { on?: "pos" | "modes" | "energy1" | "b2" };
};

const M = 401;
const NMAX = 40;

/**
 * VibratingString — the 1D wave equation u_tt = c²u_xx on a string with fixed ends (L = 1, c = 1).
 * Drag anywhere on the string to pluck it (keyboard: focus the handle, ←/→ move the pluck point,
 * ↑/↓ change its height, Enter releases). The shape is split into sine modes bₙ sin(nπx), each of
 * which just stands and breathes as cos(nπt); the bars show every bₙ cos(nπt) live. Views: "modes"
 * overlays each standing wave, "travel" shows d'Alembert's two half-size copies sliding left and
 * right that add up to the same string. Links: "string" (5 accent, u(x, t)), "modes" (1 blue,
 * standing waves / bars), "right" (2 green, right-moving half), "left" (4 pink, left-moving half),
 * "ends" (3 yellow, the fixed ends).
 */
export function VibratingString({ shape: shape0 = "pluck", pluck = [0.3, 0.6], modes: modes0 = 20, view: view0 = "sum", viewToggle = true, speed: speed0 = 0.5, autoplay = false, title = "Pluck the string", task }: VibratingStringProps) {
  const announce = useAnnounce();
  const [shape, setShape] = useState<Shape>(shape0);
  const [p, setP] = useState(pluck[0]);
  const [a, setA] = useState(pluck[1]);
  const [nUse, setNUse] = useState(modes0);
  const [view, setView] = useState<View>(view0);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(autoplay);
  const [speed, setSpeed] = useState(speed0);
  const dragging = useRef(false);
  const svg = useRef<SVGSVGElement>(null);
  const lStr = useLink("string");
  const lModes = useLink("modes");
  const lR = useLink("right");
  const lL = useLink("left");
  const lEnds = useLink("ends");

  const samples = useMemo(() => {
    if (shape === "pluck") return pluckShape(p, a, M);
    const f = new Float64Array(M);
    for (let j = 0; j < M; j++) {
      const x = j / (M - 1);
      const s = (n: number) => Math.sin(n * Math.PI * x);
      f[j] = shape === "m1" ? 0.6 * s(1) : shape === "m2" ? 0.6 * s(2) : shape === "m3" ? 0.6 * s(3) : 0.45 * s(1) + 0.3 * s(2);
    }
    return f;
  }, [shape, p, a]);
  const b = useMemo(() => sineCoefficients(samples, NMAX), [samples]);
  const bUse = useMemo(() => Array.from(b, (v, n) => (n <= nUse ? v : 0)), [b, nUse]);
  const energy = useMemo(() => modeEnergy(b), [b]);

  useRaf(playing, (dt) => setT((v) => (v + dt * speed) % 2));

  // geometry
  const W = 800;
  const H = 330;
  const X = (x: number) => 40 + x * (W - 80);
  const Y = (v: number) => H / 2 - v * 190;
  const N = 300;
  const xs = Array.from({ length: N + 1 }, (_, i) => i / N);
  const curve = polyD(xs.map((x) => [X(x), Y(stringModes(bUse, x, t))] as const));
  const right = view === "travel" ? polyD(xs.map((x) => [X(x), Y(dAlembert(samples, x, t)[0])] as const)) : "";
  const left = view === "travel" ? polyD(xs.map((x) => [X(x), Y(dAlembert(samples, x, t)[1])] as const)) : "";
  // travelling halves continued beyond the ends (faint), to show where they come from
  const ghostR = view === "travel" ? polyD(Array.from({ length: 2 * N + 1 }, (_, i) => -0.5 + (2 * i) / (2 * N)).map((x) => [X(x), Y(dAlembert(samples, x, t)[0])] as const)) : "";
  const ghostL = view === "travel" ? polyD(Array.from({ length: 2 * N + 1 }, (_, i) => -0.5 + (2 * i) / (2 * N)).map((x) => [X(x), Y(dAlembert(samples, x, t)[1])] as const)) : "";
  const modeCurves =
    view === "modes"
      ? Array.from({ length: Math.min(nUse, 6) }, (_, k) => {
          const n = k + 1;
          return { n, d: polyD(xs.map((x) => [X(x), Y(b[n] * Math.sin(n * Math.PI * x) * Math.cos(n * Math.PI * t))] as const)), on: Math.abs(b[n]) > 1e-3 };
        })
      : [];

  const pluckAt = (e: React.PointerEvent) => {
    const [px, py] = svgXY(svg.current!, e);
    const x = Math.max(0.05, Math.min(0.95, (px - 40) / (W - 80)));
    const h = Math.max(-0.75, Math.min(0.75, (H / 2 - py) / 190));
    setShape("pluck");
    setP(Math.round(x * 100) / 100);
    setA(Math.round(h * 100) / 100);
    setT(0);
    setPlaying(false);
  };
  const release = () => {
    setT(0);
    setPlaying(true);
    announce(`Released at ${fmt(p)} of the way along. Mode 1 carries ${fmt(energy[1] * 100, 0)} percent of the energy.`);
  };
  const key = (e: React.KeyboardEvent) => {
    const big = e.shiftKey ? 5 : 1;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      setShape("pluck");
      setPlaying(false);
      setT(0);
      setP((v) => Math.max(0.05, Math.min(0.95, Math.round((v + (e.key === "ArrowLeft" ? -0.01 : 0.01) * big) * 100) / 100)));
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      setShape("pluck");
      setPlaying(false);
      setT(0);
      setA((v) => Math.max(-0.75, Math.min(0.75, Math.round((v + (e.key === "ArrowDown" ? -0.05 : 0.05) * big) * 100) / 100)));
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      release();
    }
  };

  const status = `${shape === "pluck" ? `Plucked at ${fmt(p)} with height ${fmt(a)}` : `Shape ${shape}`}. ${nUse} modes. Fundamental holds ${fmt(energy[1] * 100, 0)}% of the energy.${playing ? "" : " Paused."}`;
  // "b2" only counts a real pluck (a preset standing wave or a flat string would silence mode 2 without plucking)
  const value = !task ? NaN : task.on === "modes" ? nUse : task.on === "energy1" ? energy[1] * 100 : task.on === "b2" ? (shape === "pluck" && Math.abs(a) >= 0.1 ? Math.abs(b[2]) : NaN) : p;
  const done = useTask(task, value);

  // mode bars
  const BW = 800;
  const BH = 120;
  const showN = 16;
  const bmax = Math.max(0.05, ...Array.from(b).slice(1, showN + 1).map(Math.abs));

  return (
    <Frame
      title={title}
      desc={status}
      controls={
        <>
          <Choice
            label="Shape"
            value={shape}
            options={[
              { id: "pluck", label: "Pluck" },
              { id: "m1", label: "Mode 1" },
              { id: "m2", label: "Mode 2" },
              { id: "m3", label: "Mode 3" },
              { id: "m12", label: "1 + 2" },
            ]}
            onChange={(s) => {
              setShape(s);
              setT(0);
              setPlaying(s !== "pluck");
            }}
          />
          {viewToggle && (
            <Choice
              label="Show"
              value={view}
              options={[
                { id: "sum", label: "String" },
                { id: "modes", label: "Modes" },
                { id: "travel", label: "Two travelling waves" },
              ]}
              onChange={setView}
            />
          )}
          <PlayButton playing={playing} onToggle={() => (playing ? setPlaying(false) : release())} />
          <Slider label="Modes used" value={nUse} min={1} max={NMAX} onChange={setNUse} color="var(--link-1)" />
          <Slider label="Slow-mo" value={speed} min={0.05} max={1} step={0.05} onChange={setSpeed} format={(v) => `×${fmt(v)}`} />
          <p className="w-full font-mono text-sm tabular-nums" aria-live="off">
            t = {fmt(t, 2)}
            <span style={{ color: "var(--link-1)" }}>
              {"  "}b₁ = {fmt(b[1], 3)}, b₂ = {fmt(b[2], 3)}, b₃ = {fmt(b[3], 3)}
            </span>
            <span className="text-muted">{"  "}mode 1 energy {fmt(energy[1] * 100, 1)}%</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="relative">
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="group"
        aria-label="String: drag to pluck it, release to let go"
        onPointerDown={(e) => {
          dragging.current = true;
          (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
          pluckAt(e);
        }}
        onPointerMove={(e) => dragging.current && pluckAt(e)}
        onPointerUp={() => {
          if (dragging.current) release();
          dragging.current = false;
        }}
      >
        <line x1={X(0)} x2={X(1)} y1={H / 2} y2={H / 2} stroke="var(--line)" strokeDasharray="3 6" />
        {view === "travel" && (
          <>
            <path d={ghostR} fill="none" stroke="var(--link-2)" strokeWidth={1} opacity={0.3} />
            <path d={ghostL} fill="none" stroke="var(--link-4)" strokeWidth={1} opacity={0.3} />
            <path d={right} fill="none" stroke="var(--link-2)" strokeWidth={lR.on ? 4 : 2} {...lR.props} />
            <path d={left} fill="none" stroke="var(--link-4)" strokeWidth={lL.on ? 4 : 2} {...lL.props} />
          </>
        )}
        {modeCurves.map((m) =>
          m.on ? <path key={m.n} d={m.d} fill="none" stroke="var(--link-1)" strokeWidth={lModes.on ? 2.5 : 1.3} opacity={0.75 - m.n * 0.08} {...lModes.props} /> : null,
        )}
        <path d={curve} fill="none" stroke="var(--accent)" strokeWidth={lStr.on ? 6 : 3.5} strokeLinecap="round" {...lStr.props} />
        <g {...lEnds.props}>
          {[0, 1].map((x) => (
            <rect key={x} x={X(x) - 6} y={H / 2 - 30} width={12} height={60} rx={3} fill={lEnds.on ? "var(--link-3)" : "var(--muted)"} />
          ))}
        </g>
        {!playing && shape === "pluck" && (
          <g
            role="slider"
            tabIndex={0}
            aria-label="Pluck point (left/right: position, up/down: height, Enter: release)"
            aria-valuemin={0.05}
            aria-valuemax={0.95}
            aria-valuenow={p}
            aria-valuetext={`position ${fmt(p)}, height ${fmt(a)}`}
            onKeyDown={key}
            className="cursor-grab outline-none [&:focus-visible>circle]:stroke-[var(--ink)]"
          >
            <circle cx={X(p)} cy={Y(a)} r={11} fill="var(--accent)" stroke="var(--surface)" strokeWidth={3} />
          </g>
        )}
      </svg>
      {/* labels in CSS px so they stay readable on phones */}
      {view === "travel" && (
        <>
          <span aria-hidden className="pointer-events-none absolute bottom-6 right-[5%] text-xs" style={{ color: "var(--link-2)" }}>
            → right-moving half
          </span>
          <span aria-hidden className="pointer-events-none absolute bottom-6 left-[5%] text-xs" style={{ color: "var(--link-4)" }}>
            left-moving half ←
          </span>
        </>
      )}
      {!playing && shape === "pluck" && (
        <span aria-hidden className="pointer-events-none absolute inset-x-0 bottom-1 text-center text-xs text-muted">
          drag to pluck · release to play
        </span>
      )}
      </div>
      <p className="mt-1 text-xs text-muted">
        bₙ·cos(nπt) for modes n = 1…{showN} (faint = full size bₙ)
      </p>
      <svg viewBox={`0 0 ${BW} ${BH - 20}`} className="w-full" role="img" aria-label={`Mode sizes: b1 ${fmt(b[1], 2)}, b2 ${fmt(b[2], 2)}, b3 ${fmt(b[3], 2)}.`} {...lModes.props}>
        <line x1={20} x2={BW - 10} y1={BH / 2} y2={BH / 2} stroke="var(--line)" />
        {Array.from({ length: showN }, (_, k) => {
          const n = k + 1;
          const bw = (BW - 40) / showN;
          const full = (b[n] / bmax) * (BH / 2 - 20);
          const now = ((b[n] * Math.cos(n * Math.PI * t)) / bmax) * (BH / 2 - 20);
          const used = n <= nUse;
          return (
            <g key={n}>
              <rect x={22 + k * bw + bw * 0.2} y={Math.min(BH / 2, BH / 2 - full)} width={bw * 0.6} height={Math.abs(full)} fill="var(--link-1)" opacity={used ? 0.18 : 0.06} />
              <rect x={22 + k * bw + bw * 0.2} y={Math.min(BH / 2, BH / 2 - now)} width={bw * 0.6} height={Math.max(0.5, Math.abs(now))} fill="var(--link-1)" opacity={used ? 0.95 : 0.15} />
            </g>
          );
        })}
      </svg>
      <div aria-hidden className="grid text-center font-mono text-xs text-muted" style={{ gridTemplateColumns: `repeat(${showN}, 1fr)`, paddingLeft: `${(22 / BW) * 100}%`, paddingRight: `${(18 / BW) * 100}%` }}>
        {Array.from({ length: showN }, (_, k) => (
          <span key={k}>{k + 1}</span>
        ))}
      </div>
    </Frame>
  );
}

export const demo: VibratingStringProps = { shape: "pluck", pluck: [0.3, 0.6], view: "modes" };
