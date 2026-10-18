"use client";
// @visual view
// @height 560
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../shared";
import { Grid, pathOf, scale, type Box, type Scale } from "./plot";
import { limitAt, sampleSegments } from "@/lib/math/limits";
import { useExprFn } from "@/lib/math/useExpr";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const NAN = () => NaN;
const W = 300;
const H = 240;

export type LimitZoomProps = {
  /** y = f(x) in mathjs syntax; ternaries allowed, e.g. "x < 1 ? x + 1 : x - 1". */
  expr?: string;
  /** The point x = a we zoom in on. */
  a?: number;
  /** Optional value f(a), drawn as a filled dot (omit when f(a) is undefined). */
  fa?: number;
  /** Overview window. */
  view?: Box;
  /** Initial magnification 1–1000. */
  zoom?: number;
  /** Initial probe position x. */
  x?: number;
  title?: string;
  task?: TaskSpec & { on?: "zoom" | "x" | "gap" };
};

/**
 * Microscope for limits. Left: the whole graph with the microscope's box around (a, L).
 * Right: the inside of the box, magnified up to ×1000. A probe x slides towards a (buttons
 * animate it from the left or right; the microscope follows) and reads off f(x). Open circles
 * mark the one-sided limits; a filled dot marks f(a) when `fa` is given. Graph pieces are not
 * joined across jumps. Task `on`: "zoom" (magnification), "x" (probe position), "gap" (|x − a|).
 * Links: x(1) probe, fx(2) height f(x), a(3) the line x = a, L(5) the limit (open circles).
 */
export function LimitZoom({
  expr = "(x^2 - 1)/(x - 1)",
  a = 1,
  fa,
  view = { x: [a - 3, a + 3], y: [-1, 4] },
  zoom: zoom0 = 1,
  x: x0 = a + 0.8,
  title = "Limit microscope",
  task,
}: LimitZoomProps) {
  const f = useExprFn(expr, {}, NAN)!;
  const ready = f !== NAN;
  const [zoom, setZoom] = useState(zoom0);
  const [x, setX] = useState(x0);
  const [dir, setDir] = useState<0 | -1 | 1>(0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lk = { x: useLink("x"), fx: useLink("fx"), a: useLink("a"), L: useLink("L") };

  const lim = useMemo(() => limitAt(f, a), [f, a]);
  const finite = [lim.left, lim.right].filter(Number.isFinite);
  const yc = lim.exists ? lim.value : finite.length ? finite.reduce((s, v) => s + v, 0) / finite.length : (view.y[0] + view.y[1]) / 2;
  const hw = (view.x[1] - view.x[0]) / 2 / zoom;
  const hh = (view.y[1] - view.y[0]) / 2 / zoom;
  const zbox: Box = { x: [a - hw, a + hw], y: [yc - hh, yc + hh] };
  const S = scale(view, W, H);
  const Z = scale(zbox, W, H);

  const [vx0, vx1] = view.x;
  const [vy0, vy1] = view.y;
  const big = useMemo(() => sampleSegments(f, vx0, vx1, 900, (vy1 - vy0) / 4, vy0, vy1), [f, vx0, vx1, vy0, vy1]);
  const small = useMemo(() => sampleSegments(f, a - hw, a + hw, 400, hh / 2, yc - hh, yc + hh), [f, a, hw, yc, hh]);

  const gap = Math.abs(x - a);
  const fx = x === a ? (fa ?? NaN) : f(x);
  const done = useTask(task, task?.on === "zoom" ? zoom : task?.on === "x" ? x : gap);
  const halfSpan = (view.x[1] - view.x[0]) / 2;

  useRaf(dir !== 0, (dt) => {
    const g = Math.max(1e-4, gap * Math.pow(0.15, dt));
    setX(a + dir * g);
    setZoom((z) => Math.min(1000, Math.max(z, halfSpan / (5 * g))));
    if (g <= 1e-4) {
      setDir(0);
      announce(`x is within 0.0001 of ${fmt(a)}. f(x) ≈ ${fmt(f(a + dir * g), 4)}.`);
    }
  });

  const approach = (d: -1 | 1) => {
    const start = a + d * Math.min(halfSpan * 0.8, 1);
    if (reduced) {
      setX(a + d * 1e-3);
      setZoom(Math.min(1000, halfSpan / 5e-3));
      announce(`x = ${fmt(a + d * 1e-3, 4)}, f(x) ≈ ${fmt(f(a + d * 1e-3), 4)}.`);
      return;
    }
    setX(start);
    setZoom(1);
    setDir(d);
  };

  const limText = lim.exists
    ? `both sides → ${fmt(lim.value, 4)}, so the limit is ${fmt(lim.value, 4)}`
    : `left → ${showLim(lim.left)}, right → ${showLim(lim.right)}: no single limit`;

  const panel = (s: Scale, segs: string, zoomed: boolean) => {
    const vis = (px: number, py: number) => px > -20 && px < W + 20 && py > -20 && py < H + 20;
    const r = zoomed ? 6 : 4.5;
    const px = s.sx(x);
    const py = s.sy(fx);
    return (
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl border border-line" role="img" aria-label={zoomed ? `Zoomed ×${Math.round(zoom)} around x = ${fmt(a)}` : "Whole graph"}>
        <Grid s={s} />
        <line x1={s.sx(a)} x2={s.sx(a)} y1={0} y2={H} stroke="var(--link-3)" strokeDasharray="5 4" strokeWidth={lk.a.on ? 4 : 1.5} {...lk.a.props} />
        {zoomed && lim.exists && <line x1={0} x2={W} y1={s.sy(lim.value)} y2={s.sy(lim.value)} stroke="var(--accent)" strokeDasharray="5 4" strokeOpacity={0.6} strokeWidth={lk.L.on ? 3 : 1} />}
        <path d={segs} fill="none" stroke="var(--ink)" strokeWidth={zoomed ? 3 : 2.5} strokeLinejoin="round" />
        {!zoomed && zoom > 1.05 && (
          <rect x={S.sx(zbox.x[0])} y={S.sy(zbox.y[1])} width={Math.max(2, S.sx(zbox.x[1]) - S.sx(zbox.x[0]))} height={Math.max(2, S.sy(zbox.y[0]) - S.sy(zbox.y[1]))} fill="none" stroke="var(--accent)" strokeWidth={1.5} />
        )}
        {/* probe */}
        {Number.isFinite(fx) && vis(px, py) && (
          <g {...lk.fx.props}>
            <line x1={0} x2={px} y1={py} y2={py} stroke="var(--link-2)" strokeDasharray="3 3" strokeWidth={lk.fx.on ? 3.5 : 1.5} />
          </g>
        )}
        {vis(px, H / 2) && (
          <g {...lk.x.props}>
            <line x1={px} x2={px} y1={H} y2={Number.isFinite(py) ? Math.max(0, py) : H} stroke="var(--link-1)" strokeDasharray="3 3" strokeWidth={lk.x.on ? 3.5 : 1.5} />
            {Number.isFinite(fx) && vis(px, py) && <circle cx={px} cy={py} r={r} fill="var(--link-1)" />}
          </g>
        )}
        {/* one-sided limits: open circles; f(a): filled dot */}
        <g {...lk.L.props}>
          {[lim.left, lim.right]
            .filter((v, i, arr) => Number.isFinite(v) && (i === 0 || Math.abs(v - arr[0]) > 1e-9 || !Number.isFinite(arr[0])))
            .map((v) => (
              <circle key={v} cx={s.sx(a)} cy={s.sy(v)} r={lk.L.on ? r + 2 : r} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2.5} />
            ))}
        </g>
        {fa !== undefined && <circle cx={s.sx(a)} cy={s.sy(fa)} r={r} fill="var(--link-2)" />}
        <text x={W - 6} y={16} textAnchor="end" fontSize={12} fill={zoomed ? "var(--accent)" : "var(--muted)"} className="font-mono">
          {zoomed ? `×${Math.round(zoom)}` : "whole graph"}
        </text>
      </svg>
    );
  };

  return (
    <Frame
      title={title}
      desc={`Graph of y = ${expr} near x = ${fmt(a)}, magnified ${Math.round(zoom)} times. Probe at x = ${fmt(x, 4)} where f(x) = ${showLim(fx)}. One-sided limits: ${limText}.`}
      controls={
        <>
          <Button onClick={() => approach(-1)} pressed={dir === -1}>
            → from the left
          </Button>
          <Button onClick={() => approach(1)} pressed={dir === 1}>
            from the right ←
          </Button>
          <Slider label="zoom" value={Number(Math.log10(zoom).toFixed(2))} min={0} max={3} step={0.01} onChange={(v) => { setDir(0); setZoom(10 ** v); }} format={(v) => `×${Math.round(10 ** v)}`} color="var(--accent)" />
          <Slider label="x" value={Number(x.toFixed(4))} min={Number((a - halfSpan).toFixed(4))} max={Number((a + halfSpan).toFixed(4))} step={0.0005} onChange={(v) => { setDir(0); setX(v); }} format={(v) => fmt(v, 4)} color="var(--link-1)" />
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>x = {fmt(x, 4)}</span>
            <span className="text-muted"> · |x − a| = {fmt(gap, 4)} · </span>
            <span style={{ color: "var(--link-2)" }}>f(x) = {x === a && fa === undefined ? "undefined" : showLim(fx)}</span>
          </p>
          <p className="w-full text-sm" style={{ color: "var(--accent)" }}>
            {ready ? limText : "…"}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-3 sm:grid-cols-2">
        {panel(S, pathOf(big, S), false)}
        {panel(Z, pathOf(small, Z), true)}
      </div>
    </Frame>
  );
}

const showLim = (v: number) => (v === Infinity ? "+∞" : v === -Infinity ? "−∞" : Number.isNaN(v) ? "undefined" : fmt(v, 4));

export const demo: LimitZoomProps = { expr: "(x^2 - 1)/(x - 1)", a: 1 };
