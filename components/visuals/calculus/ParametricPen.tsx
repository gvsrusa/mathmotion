"use client";
// @visual view
// @height 560
import { useEffect, useMemo, useRef, useState } from "react";
import { Circle, Line, Plot, Point, Polyline, Vector } from "mafs";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { type View } from "../Plane";
import { CalcPlane as Plane } from "./CalcPlane";
import { useExprFn } from "@/lib/math/useExpr";
import { interp, presetCurve, traceCurve, velocity, type CurvePreset } from "@/lib/math/calctech";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const NAN = () => NaN;
type Preset = CurvePreset | "custom";
const VIEWS: Record<Preset, View> = {
  circle: { x: [-1.6, 1.6], y: [-1.4, 1.4] },
  lissajous: { x: [-1.6, 1.6], y: [-1.4, 1.4] },
  heart: { x: [-1.6, 1.6], y: [-1.4, 1.2] },
  spiral: { x: [-3.4, 3.4], y: [-3, 3] },
  cycloid: { x: [-0.5, 13], y: [-1, 3.2] },
  custom: { x: [-4, 4], y: [-3, 3] },
};
const NAMES: Record<Preset, string> = { circle: "circle", lissajous: "Lissajous", cycloid: "cycloid", spiral: "spiral", heart: "heart", custom: "custom" };
const toX = (e: string) => e.replace(/(?<![A-Za-z])t(?![A-Za-z])/g, "x");

export type ParametricPenProps = {
  /** starting curve */
  preset?: Preset;
  /** which preset buttons to offer (default: circle, lissajous, cycloid, spiral, heart; plus custom if x and y are given) */
  presets?: Preset[];
  /** custom curve: x(t) and y(t) as expressions in t, traced for 0 ≤ t ≤ tMax */
  x?: string;
  y?: string;
  tMax?: number;
  /** Lissajous frequencies x = sin(a t), y = sin(b t) */
  a?: number;
  b?: number;
  /** starting time */
  t?: number;
  view?: View;
  title?: string;
  /** task on: "t"; "length" (arc length drawn so far); "speed" (|velocity| now; only counts for t > 0, so the start doesn't solve it); "a" (Lissajous a) */
  task?: TaskSpec & { on: "t" | "length" | "speed" | "a" };
};

/**
 * A pen drawing (x(t), y(t)) in time. The ink so far (accent, link "curve") is the path; the
 * arrow (link "v", slot 2) is the velocity (x′(t), y′(t)); the arc-length counter (link "s",
 * slot 3) adds up speed × time. x(t) and y(t) can be linked separately as "x" (slot 1) and
 * "y" (slot 4) — their shadows ride on the axes. Presets: circle, Lissajous (a, b sliders),
 * cycloid (with its rolling wheel), spiral, heart, or a custom pair of expressions.
 */
export function ParametricPen({
  preset: p0 = "circle",
  presets,
  x: xE,
  y: yE,
  tMax = 2 * Math.PI,
  a: a0 = 3,
  b: b0 = 2,
  t: t0,
  view,
  title = "A pen moving in time",
  task,
}: ParametricPenProps) {
  const hasCustom = !!(xE && yE);
  const list: Preset[] = presets ?? ["circle", "lissajous", "cycloid", "spiral", "heart", ...(hasCustom ? (["custom"] as const) : [])];
  const [preset, setPreset] = useState<Preset>(p0);
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const cx = useExprFn(toX(xE ?? "cos(t)"), {}, NAN) ?? NAN;
  const cy = useExprFn(toX(yE ?? "sin(t)"), {}, NAN) ?? NAN;
  const curve = useMemo(() => (preset === "custom" ? { x: cx, y: cy, t1: tMax } : presetCurve(preset, a, b)), [preset, a, b, cx, cy, tMax]);
  const [t, setT] = useState(t0 ?? curve.t1 / 3);
  const [playing, setPlaying] = useState(false);
  const announce = useAnnounce();
  const tt = Math.min(t, curve.t1);
  useRaf(playing, (dt) => setT((v) => (v + dt * curve.t1 * 0.12 > curve.t1 ? 0 : v + dt * curve.t1 * 0.12)));

  const tr = useMemo(() => traceCurve(curve.x, curve.y, 0, curve.t1, 1500), [curve]);
  const s = interp(tr.ts, tr.len, tt);
  const total = tr.len[tr.len.length - 1];
  const pos: [number, number] = [curve.x(tt), curve.y(tt)];
  const vel = velocity(curve.x, curve.y, tt);
  const done = useTask(task, task?.on === "length" ? s : task?.on === "speed" ? (tt > 0.01 ? vel.speed : NaN) : task?.on === "a" ? a : tt);
  const L = { curve: useLink("curve"), v: useLink("v"), s: useLink("s"), x: useLink("x"), y: useLink("y") };
  const vw = view ?? VIEWS[preset];
  const maxSpeed = useMemo(() => {
    let m = 0;
    for (let i = 1; i < tr.len.length; i++) m = Math.max(m, (tr.len[i] - tr.len[i - 1]) / (tr.ts[i] - tr.ts[i - 1]));
    return m || 1;
  }, [tr]);
  // the fastest moment draws an arrow 1/4 of the view wide (so arrows compare honestly)
  const k = ((vw.x[1] - vw.x[0]) * 0.25) / maxSpeed;
  const drawn = tr.pts.filter((_, i) => tr.ts[i] <= tt);
  // Height follows the view's aspect ratio (1 unit = 1 unit), so wide curves like the cycloid
  // fill a phone-width plane instead of floating in empty space.
  const box = useRef<HTMLDivElement>(null);
  const [boxW, setBoxW] = useState(0);
  useEffect(() => {
    const el = box.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => setBoxW(e.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const plotH = boxW ? Math.round(Math.min(340, Math.max(200, (boxW * (vw.y[1] - vw.y[0])) / (vw.x[1] - vw.x[0])))) : 340;

  return (
    <Frame
      title={title}
      desc={`${NAMES[preset]} at t = ${fmt(tt)}: pen at (${fmt(pos[0])}, ${fmt(pos[1])}), speed ${fmt(vel.speed)}, ink used ${fmt(s, 3)} of ${fmt(total, 3)}.`}
      controls={
        <>
          {list.length > 1 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Curve">
              {list.map((n) => (
                <Button
                  key={n}
                  pressed={preset === n}
                  onClick={() => {
                    setPreset(n);
                    setT(0);
                    announce(`${NAMES[n]} curve`);
                  }}
                >
                  {NAMES[n]}
                </Button>
              ))}
            </div>
          )}
          <PlayButton playing={playing} onToggle={() => setPlaying((v) => !v)} />
          <Slider
            label="t"
            value={Math.round(tt * 100) / 100}
            min={0}
            max={Math.round(curve.t1 * 100) / 100}
            step={0.02}
            format={(v) => fmt(v)}
            onChange={(v) => {
              setT(v);
              announce(`t ${fmt(v)}: ink so far ${fmt(interp(tr.ts, tr.len, v), 3)}`);
            }}
          />
          {preset === "lissajous" && (
            <>
              <Slider label="a" value={a} min={1} max={6} onChange={setA} />
              <Slider label="b" value={b} min={1} max={6} onChange={setB} />
            </>
          )}
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>x = {fmt(pos[0])}</span>
            {"  "}
            <span style={{ color: "var(--link-4)" }}>y = {fmt(pos[1])}</span>
            {"  "}
            <span style={{ color: "var(--link-2)" }}>
              v = ({fmt(vel.vx)}, {fmt(vel.vy)}) · speed {fmt(vel.speed)}
            </span>
            <br />
            <span style={{ color: "var(--link-3)" }}>arc length so far s = {fmt(s, 3)}</span>
            <span className="text-muted"> · whole curve {fmt(total, 3)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={box}>
      <Plane view={vw} square height={plotH}>
        <Plot.Parametric xy={(u) => [curve.x(u), curve.y(u)]} domain={[0, curve.t1]} color="var(--muted)" opacity={0.35} weight={1.5} />
        {drawn.length > 1 && (
          <g {...(L.curve.props as React.SVGProps<SVGGElement>)}>
            <Polyline points={drawn} color="var(--accent)" weight={L.curve.on || L.s.on ? 5 : 3} />
          </g>
        )}
        {preset === "cycloid" && (
          <>
            <Circle center={[tt, 1]} radius={1} color="var(--muted)" fillOpacity={0} />
            <Line.Segment point1={[tt, 1]} point2={pos} color="var(--muted)" />
          </>
        )}
        <g {...(L.x.props as React.SVGProps<SVGGElement>)}>
          <Line.Segment point1={[0, 0]} point2={[pos[0], 0]} color="var(--link-1)" weight={L.x.on ? 6 : 3} />
        </g>
        <g {...(L.y.props as React.SVGProps<SVGGElement>)}>
          <Line.Segment point1={[0, 0]} point2={[0, pos[1]]} color="var(--link-4)" weight={L.y.on ? 6 : 3} />
        </g>
        <Line.Segment point1={[pos[0], 0]} point2={pos} color="var(--link-1)" opacity={0.4} style="dashed" />
        <Line.Segment point1={[0, pos[1]]} point2={pos} color="var(--link-4)" opacity={0.4} style="dashed" />
        <g {...(L.v.props as React.SVGProps<SVGGElement>)}>
          {vel.speed > 1e-6 && <Vector tail={pos} tip={[pos[0] + vel.vx * k, pos[1] + vel.vy * k]} color="var(--link-2)" weight={L.v.on ? 5 : 3} />}
        </g>
        <Point x={pos[0]} y={pos[1]} color="var(--accent)" />
      </Plane>
      </div>
    </Frame>
  );
}

export const demo: ParametricPenProps = { preset: "lissajous" };
