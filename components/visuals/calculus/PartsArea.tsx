"use client";
// @visual view
// @height 560
import { useMemo, useState } from "react";
import { Line, Plot, Point, Polygon } from "mafs";
import { Frame, Slider, fmt } from "../shared";
import { type View } from "../Plane";
import { CalcPlane as Plane } from "./CalcPlane";
import { useExprFn } from "@/lib/math/useExpr";
import { derivative } from "@/lib/math/calculus";
import { partsAreas, substitution } from "@/lib/math/calctech";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const ZERO = () => 0;
type P = [number, number];

export type PartsAreaProps = {
  /** "parts": ∫u dv + ∫v du = Δ(uv) as two areas; "sub": substitution as a stretched axis */
  mode?: "parts" | "sub";
  /** parts: u(x) and v(x), expressions in x; the curve (u, v) is traced from x = a to x = b */
  u?: string;
  v?: string;
  /** sub: outer f(u) and inner u = g(x), both written as expressions in x */
  f?: string;
  g?: string;
  /** lower limit a; starting upper limit b; slider range for b */
  a?: number;
  b?: number;
  bMin?: number;
  bMax?: number;
  view?: View;
  title?: string;
  /** task on — parts: "b", "udv" (∫u dv), "vdu" (∫v du). sub: "b", "area" (the shared value of both integrals). */
  task?: TaskSpec & { on: "b" | "udv" | "vdu" | "area" };
};

/**
 * Integration techniques as area pictures. Parts mode: the curve (u, v) (accent, link "curve")
 * splits the rectangle u·v into ∫v du (below the curve, link "vdu", slot 1) and ∫u dv (left
 * of the curve, link "udv", slot 2); together they fill u₁v₁ − u₀v₀ (link "uv", slot 5).
 * Sub mode: the area under f(g(x))·g′(x) on [a, b] (link "xside", slot 1) equals the area
 * under f(u) on [g(a), g(b)] (link "uside", slot 2); evenly spaced x ticks land unevenly on the
 * u axis (link "ticks", slot 3) — the axis is stretched by g′.
 */
export function PartsArea(props: PartsAreaProps) {
  return (props.mode ?? "parts") === "parts" ? <Parts {...props} /> : <Sub {...props} />;
}

function Parts({ u: uE = "ln(x)", v: vE = "x", a = 1, b: b0 = Math.E, bMin, bMax = 4, view, title = "Integration by parts: two areas, one rectangle", task }: PartsAreaProps) {
  const fu = useExprFn(uE, {}, ZERO) ?? ZERO;
  const fv = useExprFn(vE, {}, ZERO) ?? ZERO;
  const [b, setB] = useState(b0);
  const announce = useAnnounce();
  const r = useMemo(() => partsAreas(fu, fv, a, b), [fu, fv, a, b]);
  const done = useTask(task, task?.on === "udv" ? r.udv : task?.on === "vdu" ? r.vdu : b);
  const L = { vdu: useLink("vdu"), udv: useLink("udv"), uv: useLink("uv"), curve: useLink("curve") };

  const pts = useMemo(() => {
    const out: P[] = [];
    for (let i = 0; i <= 120; i++) {
      const t = a + ((b - a) * i) / 120;
      out.push([fu(t), fv(t)]);
    }
    return out;
  }, [fu, fv, a, b]);
  const [u0, v0] = pts[0];
  const [u1, v1] = pts[pts.length - 1];
  const auto: View = useMemo(() => {
    const U = Math.max(1, fu(bMax), u1);
    const V = Math.max(1, fv(bMax), v1);
    return { x: [-0.15 * U, U * 1.15], y: [-0.12 * V, V * 1.12] };
  }, [fu, fv, bMax, u1, v1]);
  const vw = view ?? auto;

  return (
    <Frame
      title={title}
      desc={`From x = ${a} to ${fmt(b)}: area under the curve ${fmt(r.vdu, 3)} plus area beside it ${fmt(r.udv, 3)} equals ${fmt(r.boundary, 3)}.`}
      controls={
        <>
          <Slider
            label="b"
            value={Math.round(b * 100) / 100}
            min={bMin ?? a + 0.05}
            max={bMax}
            step={0.01}
            format={(t) => fmt(t)}
            onChange={(t) => {
              setB(t);
              const k = partsAreas(fu, fv, a, t);
              announce(`b ${fmt(t)}: ∫u dv ${fmt(k.udv, 3)}, ∫v du ${fmt(k.vdu, 3)}`);
            }}
          />
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-2)" }}>∫u dv = {fmt(r.udv, 3)}</span> +{" "}
            <span style={{ color: "var(--link-1)" }}>∫v du = {fmt(r.vdu, 3)}</span> ={" "}
            <span style={{ color: "var(--accent)" }}>u₁v₁ − u₀v₀ = {fmt(r.boundary, 3)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plane view={vw} height={320}>
        <Polygon
          points={[...pts, [u1, 0], [u0, 0]]}
          color="var(--link-1)"
          fillOpacity={L.vdu.on ? 0.65 : 0.35}
          weight={0}
          svgPolygonProps={L.vdu.props as React.SVGProps<SVGPolygonElement>}
        />
        <Polygon
          points={[...pts, [0, v1], [0, v0]]}
          color="var(--link-2)"
          fillOpacity={L.udv.on ? 0.65 : 0.35}
          weight={0}
          svgPolygonProps={L.udv.props as React.SVGProps<SVGPolygonElement>}
        />
        <g {...(L.uv.props as React.SVGProps<SVGGElement>)}>
          <Polygon points={[[0, 0], [u1, 0], [u1, v1], [0, v1]]} color="var(--accent)" fillOpacity={0} weight={L.uv.on ? 4 : 2} strokeStyle="dashed" />
        </g>
        {Math.abs(u0 * v0) > 1e-9 && (
          <Polygon points={[[0, 0], [u0, 0], [u0, v0], [0, v0]]} color="var(--muted)" fillOpacity={0.25} weight={1.5} strokeStyle="dashed" />
        )}
        <Plot.Parametric
          xy={(t) => [fu(t), fv(t)]}
          domain={[a, b]}
          color="var(--accent)"
          weight={L.curve.on ? 5 : 3}
          svgPathProps={L.curve.props as React.SVGProps<SVGPathElement>}
        />
        <Point x={u1} y={v1} color="var(--accent)" />
      </Plane>
      <p className="mt-1 font-mono text-xs text-muted">horizontal axis: u = {uE} · vertical axis: v = {vE}</p>
    </Frame>
  );
}

function Sub({ f: fE = "cos(x)", g: gE = "x^2", a = 0, b: b0 = 1.2, bMin, bMax = 2, view, title = "Substitution: stretch the axis", task }: PartsAreaProps) {
  const f = useExprFn(fE, {}, ZERO) ?? ZERO;
  const g = useExprFn(gE, {}, ZERO) ?? ZERO;
  const [b, setB] = useState(b0);
  const announce = useAnnounce();
  const s = useMemo(() => substitution(f, g, a, b), [f, g, a, b]);
  const done = useTask(task, task?.on === "area" ? s.xSide : b);
  const L = { x: useLink("xside"), u: useLink("uside"), ticks: useLink("ticks") };
  const h = useMemo(() => (x: number) => f(g(x)) * derivative(g, x), [f, g]);

  const region = (fn: (t: number) => number, lo: number, hi: number): P[] => {
    const out: P[] = [[lo, 0]];
    for (let i = 0; i <= 100; i++) {
      const t = lo + ((hi - lo) * i) / 100;
      out.push([t, fn(t)]);
    }
    out.push([hi, 0]);
    return out;
  };
  const views = useMemo(() => {
    let lo = 0;
    let hi = 0;
    let ulo = 0;
    let uhi = 0;
    let flo = 0;
    let fhi = 0;
    for (let i = 0; i <= 100; i++) {
      const x = a + ((bMax - a) * i) / 100;
      const y = h(x);
      lo = Math.min(lo, y);
      hi = Math.max(hi, y);
      const u = g(x);
      ulo = Math.min(ulo, u);
      uhi = Math.max(uhi, u);
      fhi = Math.max(fhi, f(u));
      flo = Math.min(flo, f(u));
    }
    if (uhi - ulo < 1e-6) uhi = ulo + 1; // parser still loading: avoid an empty window
    const pad = (p: number, q: number) => (q - p) * 0.12 + 0.2;
    return {
      top: { x: [a - (bMax - a) * 0.06, bMax * 1.04], y: [lo - pad(lo, hi), hi + pad(lo, hi)] } as View,
      bot: { x: [ulo - (uhi - ulo) * 0.06, uhi * 1.04], y: [flo - pad(flo, fhi), fhi + pad(flo, fhi)] } as View,
    };
  }, [f, g, h, a, bMax]);
  const ticks = Array.from({ length: Math.floor((b - a) / 0.2 + 1e-9) + 1 }, (_, i) => a + i * 0.2);
  const ht = (views.top.y[1] - views.top.y[0]) * 0.05;
  const hb = (views.bot.y[1] - views.bot.y[0]) * 0.05;

  return (
    <Frame
      title={title}
      desc={`Area under f(g(x))·g′(x) from ${a} to ${fmt(b)} is ${fmt(s.xSide, 3)}; area under f(u) from ${fmt(s.ua)} to ${fmt(s.ub)} is ${fmt(s.uSide, 3)}.`}
      controls={
        <>
          <Slider
            label="b"
            value={b}
            min={bMin ?? a + 0.05}
            max={bMax}
            step={0.01}
            format={(t) => fmt(t)}
            onChange={(t) => {
              setB(t);
              announce(`b ${fmt(t)}: both areas ${fmt(substitution(f, g, a, t).xSide, 3)}`);
            }}
          />
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>∫ f(g(x))·g′(x) dx = {fmt(s.xSide, 3)}</span>
            {"   "}
            <span style={{ color: "var(--link-2)" }}>
              ∫ f(u) du = {fmt(s.uSide, 3)}
            </span>
            <span className="text-muted">
              {"  "}u from {fmt(s.ua)} to {fmt(s.ub)}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 font-mono text-xs text-muted">x world: y = f(g(x))·g′(x)</p>
      <Plane view={view ?? views.top} height={210}>
        <Polygon points={region(h, a, b)} color="var(--link-1)" fillOpacity={L.x.on ? 0.65 : 0.35} weight={0} svgPolygonProps={L.x.props as React.SVGProps<SVGPolygonElement>} />
        <Plot.OfX y={h} domain={[a, bMax]} color="var(--link-1)" weight={2} />
        <g {...(L.ticks.props as React.SVGProps<SVGGElement>)}>
          {ticks.map((t) => (
            <Line.Segment key={t} point1={[t, -ht]} point2={[t, ht]} color="var(--link-3)" weight={L.ticks.on ? 4 : 2} />
          ))}
        </g>
      </Plane>
      <p className="mb-1 mt-3 font-mono text-xs text-muted">u world (u = {gE}): y = f(u)</p>
      <Plane view={views.bot} height={210}>
        <Polygon points={region(f, s.ua, s.ub)} color="var(--link-2)" fillOpacity={L.u.on ? 0.65 : 0.35} weight={0} svgPolygonProps={L.u.props as React.SVGProps<SVGPolygonElement>} />
        <Plot.OfX y={f} domain={[views.bot.x[0], views.bot.x[1]]} color="var(--link-2)" weight={2} />
        <g {...(L.ticks.props as React.SVGProps<SVGGElement>)}>
          {ticks.map((t) => (
            <Line.Segment key={t} point1={[g(t), -hb]} point2={[g(t), hb]} color="var(--link-3)" weight={L.ticks.on ? 4 : 2} />
          ))}
        </g>
      </Plane>
    </Frame>
  );
}

export const demo: PartsAreaProps = { mode: "parts" };
