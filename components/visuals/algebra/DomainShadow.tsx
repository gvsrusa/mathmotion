"use client";
// @visual view
// @height 520
import { useMemo, useState } from "react";
import { Line, MovablePoint, Plot, Point } from "mafs";
import { Frame, Slider, fmt } from "../shared";
import { Plane, type View } from "../Plane";
import { useExprFn } from "@/lib/math/useExpr";
import { sampleShadow, tailShadow } from "@/lib/math/algebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type DomainShadowProps = {
  /** f(x) as a mathjs expression, e.g. "sqrt(x)", "1/x", "x^2-2". */
  expr?: string;
  /** Optional domain restriction [a, b]; when given, sliders let the learner move both ends. */
  a?: number;
  b?: number;
  view?: View;
  /** Pretty label for the function, e.g. "√x". */
  label?: string;
  title?: string;
  /** on: "a" | "b" | "min" (lowest y in the range) | "max" (highest y) | "width" (b − a). */
  task?: TaskSpec & { on: "a" | "b" | "min" | "max" | "width" };
};

const EPS = 1e-6;
type Iv = { lo: number; hi: number; loOpen: boolean; hiOpen: boolean };

/**
 * Domain & range as shadows: shine a light from above and the graph casts a shadow on the x-axis
 * (the domain, blue); shine it from the side and the shadow on the y-axis is the range (green).
 * Gaps (1/x at 0, √x for x < 0) leave holes in the shadow. Optional sliders cut the domain to
 * [a, b]; the range shadow updates instantly. A probe point on the curve drops dashed "light rays"
 * to both axes. Ranges that run off-screen are marked with an arrow ("keeps going").
 * Links: "domain" (slot 1), "range" (slot 2), "f" (slot 5, the curve), "probe" (slot 3).
 */
export function DomainShadow({ expr = "x^2-2", a: a0, b: b0, view = { x: [-6, 6], y: [-4, 6] }, label, title = "Domain & range: shadows", task }: DomainShadowProps) {
  const restrict = a0 !== undefined && b0 !== undefined;
  const [lo, setLo] = useState(a0 ?? view.x[0]);
  const [hi, setHi] = useState(b0 ?? view.x[1]);
  const f = useExprFn(expr);
  const [px, setPx] = useState(() => (lo + hi) / 2 + 0.7);
  const announce = useAnnounce();
  const sh = useMemo(() => (f ? sampleShadow(f, lo, hi, 900) : null), [f, lo, hi]);
  const ld = useLink("domain");
  const lr = useLink("range");
  const lf = useLink("f");
  const lp = useLink("probe");
  const has = !!sh && sh.pieces.length > 0;
  // Range = what the graph reaches. Without sliders the graph runs on past the view, so add the
  // outputs of the two off-screen tails too (1/x creeps toward 0 there but never gets it: open end).
  const ranges = useMemo<Iv[]>(() => {
    if (!sh || !sh.pieces.length || !f) return [];
    const ivs: Iv[] = sh.range.map(([p, q]) => ({ lo: p, hi: q, loOpen: false, hiOpen: false }));
    if (!restrict) for (const t of [tailShadow(f, view.x[1], 1), tailShadow(f, view.x[0], -1)]) if (t) ivs.push(t);
    ivs.sort((p, q) => p.lo - q.lo || Number(p.loOpen) - Number(q.loOpen));
    const out: Iv[] = [];
    for (const iv of ivs) {
      const last = out[out.length - 1];
      const touches = last && (iv.lo < last.hi - 1e-12 || (Math.abs(iv.lo - last.hi) <= 1e-9 && !(iv.loOpen && last.hiOpen)));
      if (!touches) out.push({ ...iv });
      else if (iv.hi > last.hi || (iv.hi === last.hi && !iv.hiOpen)) [last.hi, last.hiOpen] = [iv.hi, iv.hiOpen];
    }
    return out;
  }, [sh, f, restrict, view.x]);
  const ymin = ranges.length ? ranges[0].lo : NaN;
  const ymax = ranges.length ? ranges[ranges.length - 1].hi : NaN;
  const value = task ? { a: lo, b: hi, min: ymin, max: ymax, width: hi - lo }[task.on] : 0;
  const done = useTask(task, value);
  const name = label ?? expr;
  const offLow = has && ymin < view.y[0] - EPS;
  const offHigh = has && ymax > view.y[1] + EPS;
  const py = f ? f(px) : NaN;
  const probeOk = Number.isFinite(py) && px >= lo - EPS && px <= hi + EPS;
  // without sliders the curve runs on past the view: show those ends as ±∞
  const xEnd = (v: number) => (!restrict && Math.abs(v - view.x[0]) < 1e-6 ? "−∞" : !restrict && Math.abs(v - view.x[1]) < 1e-6 ? "∞" : fmt(v));
  const yEnd = (v: number) => (v < view.y[0] - EPS ? "−∞" : v > view.y[1] + EPS ? "∞" : fmt(v));
  // an x-end is included if f is defined at the (rounded) end itself — √x at 0 yes, 1/x at 0 no
  const inX = (v: number) => {
    const y = f ? f(Math.round(v * 100) / 100) : NaN;
    return Number.isFinite(y) && Math.abs(y) < 1e6;
  };
  const interval = (p: number, q: number, end: (v: number) => string, v: string, incl: (t: number) => boolean) => {
    const [u, w] = [end(p), end(q)];
    const [lt, gt] = [incl(q) ? "≤" : "<", incl(p) ? "≤" : "<"];
    if (u === "−∞" && w === "∞") return `all ${v}`;
    if (u === "−∞") return `${v} ${lt} ${w}`;
    if (w === "∞") return `${v} ${gt === "≤" ? "≥" : ">"} ${u}`;
    return u === w ? `${v} = ${u}` : `${u} ${gt} ${v} ${lt} ${w}`;
  };
  const rangeText = ranges.length ? ranges.map((iv) => interval(iv.lo, iv.hi, yEnd, "y", (t) => (t === iv.lo ? !iv.loOpen : !iv.hiOpen))).join(" or ") : "empty";
  const holes = ranges.flatMap((iv) => [...(iv.loOpen ? [iv.lo] : []), ...(iv.hiOpen ? [iv.hi] : [])]).filter((v) => v > view.y[0] && v < view.y[1]);
  const xHoles = has
    ? [...new Set(sh.pieces.flat().filter((v) => v > lo + EPS && v < hi - EPS && !inX(v)).map((v) => Math.round(v * 100) / 100))]
    : [];
  const domText = has ? sh.pieces.map(([p, q]) => interval(p, q, xEnd, "x", inX)).join(" or ") : "empty";

  const setEnds = (nl: number, nh: number) => {
    if (nh - nl < 0.5) return;
    setLo(nl);
    setHi(nh);
    if (f) {
      const s = sampleShadow(f, nl, nh, 900);
      announce(s.pieces.length ? `Domain ${fmt(nl)} to ${fmt(nh)}. Range from ${fmt(s.min)} to ${fmt(s.max)}.` : "No outputs on that domain.");
    }
    setPx((x) => Math.max(nl, Math.min(nh, x)));
  };

  return (
    <Frame
      title={title}
      desc={`Graph of y = ${name}. Domain shadow on the x-axis: ${domText}. Range shadow on the y-axis: ${rangeText}.`}
      controls={
        <>
          {restrict && (
            <>
              <Slider label="from a" value={lo} min={view.x[0]} max={view.x[1]} step={0.5} onChange={(v) => setEnds(v, hi)} color="var(--link-1)" format={(v) => fmt(v)} />
              <Slider label="to b" value={hi} min={view.x[0]} max={view.x[1]} step={0.5} onChange={(v) => setEnds(lo, v)} color="var(--link-1)" format={(v) => fmt(v)} />
            </>
          )}
          <p className="w-full font-mono text-sm tabular-nums sm:text-base">
            <span style={{ color: "var(--link-1)" }} className={ld.on ? "underline" : ""}>domain: {domText}</span>
            <span className="text-muted"> · </span>
            <span style={{ color: "var(--link-2)" }} className={lr.on ? "underline" : ""}>range: {rangeText}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plane view={view} height={340}>
        {/* light bands */}
        {has && (
          <>
            <g {...ld.props}>
              {sh.pieces.map(([p, q]) => (
                <Line.Segment key={`${p}-${q}`} point1={[p, 0]} point2={[q, 0]} color="var(--link-1)" weight={ld.on ? 12 : 8} opacity={0.75} />
              ))}
              {xHoles.map((v) => (
                <Point key={`xhole${v}`} x={v} y={0} color="var(--surface)" opacity={1} svgCircleProps={{ stroke: "var(--link-1)", strokeWidth: 2.5 }} />
              ))}
            </g>
            <g {...lr.props}>
              {ranges.map(({ lo: p, hi: q }) => (
                <Line.Segment key={`${p}-${q}`} point1={[0, Math.max(p, view.y[0])]} point2={[0, Math.min(q, view.y[1])]} color="var(--link-2)" weight={lr.on ? 12 : 8} opacity={0.75} />
              ))}
              {/* an output the graph only creeps toward (never reaches): a hollow hole in the shadow */}
              {holes.map((v) => (
                <Point key={`hole${v}`} x={0} y={v} color="var(--surface)" opacity={1} svgCircleProps={{ stroke: "var(--link-2)", strokeWidth: 2.5 }} />
              ))}
              {offHigh && <Point x={0} y={view.y[1] - 0.15} color="var(--link-2)" />}
              {offLow && <Point x={0} y={view.y[0] + 0.15} color="var(--link-2)" />}
            </g>
          </>
        )}
        <g {...lf.props}>
          {f && (
            <Plot.OfX
              y={(x) => (x < lo - EPS || x > hi + EPS ? NaN : f(x))}
              color="var(--link-5)"
              weight={lf.on ? 5 : 3}
              domain={[lo, hi]}
            />
          )}
          {restrict && f && [lo, hi].map((x) => (Number.isFinite(f(x)) ? <Point key={x} x={x} y={f(x)} color="var(--link-5)" /> : null))}
        </g>
        {probeOk && (
          <g {...lp.props}>
            <Line.Segment point1={[px, py]} point2={[px, 0]} color="var(--link-3)" weight={lp.on ? 3 : 1.5} style="dashed" />
            <Line.Segment point1={[px, py]} point2={[0, py]} color="var(--link-3)" weight={lp.on ? 3 : 1.5} style="dashed" />
          </g>
        )}
        {f && (
          <MovablePoint
            point={[px, probeOk ? py : 0]}
            color="var(--link-3)"
            constrain={([x]) => {
              const cx = Math.max(lo, Math.min(hi, x));
              const y = f(cx);
              return Number.isFinite(y) ? [cx, y] : [px, probeOk ? py : 0];
            }}
            onMove={([x]) => setPx(x)}
          />
        )}
      </Plane>
    </Frame>
  );
}

export const demo: DomainShadowProps = { expr: "sqrt(x)", label: "√x", a: -2, b: 5, view: { x: [-4, 6], y: [-2, 4] } };
