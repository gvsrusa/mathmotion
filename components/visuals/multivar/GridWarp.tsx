"use client";
// @visual view
// @height 620
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow, ParamSliders, arrowKeys, clamp, svgPoint, svgScale, type Param } from "./common";
import { useExprFns2 } from "@/lib/math/useExpr2";
import { jacobian, polygonArea, type Map2, type Range, type Vec2 } from "@/lib/math/multivar";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Preset = "polar" | "linear" | "shear" | "swirl" | "custom";
const PRESETS: Record<Exclude<Preset, "custom">, { x: string; y: string; u: Range; v: Range; probe: Vec2; uName: string; vName: string }> = {
  polar: { x: "u*cos(v)", y: "u*sin(v)", u: [0, 2], v: [0, 2 * Math.PI], probe: [1.2, 0.8], uName: "r", vName: "θ" },
  linear: { x: "2*u + v", y: "0.5*u + v", u: [-1, 1], v: [-1, 1], probe: [0, 0], uName: "u", vName: "v" },
  shear: { x: "u + 0.8*v", y: "v", u: [-1, 1], v: [-1, 1], probe: [0.2, 0.2], uName: "u", vName: "v" },
  swirl: { x: "u + 0.3*sin(2*v)", y: "v + 0.3*sin(2*u)", u: [-1.5, 1.5], v: [-1.5, 1.5], probe: [0.3, 0.2], uName: "u", vName: "v" },
};
const NO_PARAMS: Param[] = [];
const PW = 300;

export type GridWarpProps = {
  /** Built-in map: "polar" (r, θ) → (r cos θ, r sin θ), "linear" (matrix [[2,1],[0.5,1]]), "shear", "swirl", or "custom" (use x/y). */
  preset?: Preset;
  /** x(u, v) and y(u, v) in mathjs syntax (override the preset). May use `params`. */
  x?: string;
  y?: string;
  params?: Param[];
  /** Parameter rectangle (defaults from the preset). */
  u?: Range;
  v?: Range;
  /** Display names of the two parameters (polar: "r", "θ"). */
  names?: [string, string];
  /** Grid lines per side (default 10). */
  lines?: number;
  /** Lower-left corner (u₀, v₀) of the tiny square. */
  probe?: Vec2;
  /** Side h of the tiny square (default 0.3; slider 0.02 … 0.6). */
  size?: number;
  /** Morph amount 0 = identity, 1 = the full map (default 1). A ▶ button animates it. */
  morph?: number;
  title?: string;
  /** `on`: "det" (|det J| at the square), "ratio" (image area ÷ h²), "area" (image area), "u" | "v" | "h" | "t", or a param name. */
  task?: TaskSpec & { on?: string };
};

/**
 * GridWarp — the Jacobian as local area scaling. Left: the (u, v) parameter grid with a tiny h×h
 * square. Right: the same grid pushed through (u, v) → (x, y), morphing from the (u, v) grid fitted
 * into view (t = 0) to the map (t = 1); the numbers always describe the full map. The square's image, its area, the ratio image/h² and |det J| (at the square's centre) are shown; as
 * h → 0 the ratio → |det J|. Dashed parallelogram = the linear approximation J·(h, 0), J·(0, h).
 * Links: "du" (1 blue, constant-v grid lines & J·(h,0)), "dv" (2 green, constant-u lines & J·(0,h)),
 * "dA" (4 pink, the square and its image), "J" (5 accent, |det J| and the parallelogram).
 */
export function GridWarp({
  preset = "polar",
  x: xExpr,
  y: yExpr,
  params = NO_PARAMS,
  u: uR,
  v: vR,
  names,
  lines = 10,
  probe,
  size = 0.3,
  morph = 1,
  title = "A grid, warped",
  task,
}: GridWarpProps) {
  const base = preset === "custom" ? PRESETS.linear : PRESETS[preset];
  const ur = uR ?? base.u;
  const vr = vR ?? base.v;
  const [un, vn] = names ?? (preset === "custom" ? ["u", "v"] : [base.uName, base.vName]);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [vals, setVals] = useState<Record<string, number>>(() => Object.fromEntries(params.map((p) => [p.name, p.value])));
  const fns = useExprFns2([xExpr ?? base.x, yExpr ?? base.y], ["u", "v"], vals);
  const bad = fns !== undefined && fns.some((f) => !f);
  const m: Map2 | null = useMemo(() => {
    if (!fns || bad) return null;
    const [fx, fy] = fns as [(a: number, b: number) => number, (a: number, b: number) => number];
    return (a, b) => [fx(a, b), fy(a, b)];
  }, [fns, bad]);

  const [t, setT] = useState(morph);
  const [playing, setPlaying] = useState(false);
  const [h, setH] = useState(size);
  const [p, setP] = useState<Vec2>(probe ?? base.probe);
  useRaf(playing, (dt) => setT((v) => (v >= 1 ? 0 : Math.min(1, v + dt * 0.4))));


  // views
  const uvH = Math.round(Math.min(PW, Math.max(PW * 0.5, (PW * (vr[1] - vr[0])) / (ur[1] - ur[0]))));
  const SU = svgScale(ur, vr, PW, uvH, 14);
  const xyBox = useMemo(() => {
    if (!m) return { x: [-1, 1] as Range, y: [-1, 1] as Range };
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let j = 0; j <= 20; j++)
      for (let i = 0; i <= 20; i++) {
        const a = ur[0] + ((ur[1] - ur[0]) * i) / 20;
        const b = vr[0] + ((vr[1] - vr[0]) * j) / 20;
        for (const [X, Y] of [m(a, b)]) {
          if (!Number.isFinite(X + Y)) continue;
          x0 = Math.min(x0, X); x1 = Math.max(x1, X); y0 = Math.min(y0, Y); y1 = Math.max(y1, Y);
        }
      }
    // equal scale on both axes so areas are honest; the t = 0 identity grid may poke out of view
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, half = Math.max(x1 - x0, y1 - y0) / 2 + 0.15;
    return { x: [cx - half, cx + half] as Range, y: [cy - half, cy + half] as Range };
  }, [m, ur, vr]);
  const SX = svgScale(xyBox.x, xyBox.y, PW, PW, 10);
  // Display morph: start from the (u, v) grid fitted into the (x, y) view, so every stage stays visible.
  // All numbers (area, ratio, det J) always use the true map m.
  const mt = useMemo(() => {
    if (!m) return null;
    const k = (0.9 * (xyBox.x[1] - xyBox.x[0])) / Math.max(ur[1] - ur[0], vr[1] - vr[0]);
    const cx = (xyBox.x[0] + xyBox.x[1]) / 2, cy = (xyBox.y[0] + xyBox.y[1]) / 2;
    const uc = (ur[0] + ur[1]) / 2, vc = (vr[0] + vr[1]) / 2;
    const fit: Map2 = (a, b) => [cx + k * (a - uc), cy + k * (b - vc)];
    if (t >= 1) return m;
    return (a: number, b: number): Vec2 => {
      const [x0, y0] = fit(a, b);
      const [x1, y1] = m(a, b);
      return [(1 - t) * x0 + t * x1, (1 - t) * y0 + t * y1];
    };
  }, [m, t, xyBox, ur, vr]);

  // grid curves
  const curves = useMemo(() => {
    if (!mt) return { cu: [] as string[], cv: [] as string[] };
    const N = 48;
    const cu: string[] = []; // constant v (u varies) — "du" direction
    const cv: string[] = []; // constant u
    for (let k = 0; k <= lines; k++) {
      const vv = vr[0] + ((vr[1] - vr[0]) * k) / lines;
      const uu = ur[0] + ((ur[1] - ur[0]) * k) / lines;
      const a: string[] = [];
      const b: string[] = [];
      for (let i = 0; i <= N; i++) {
        const s = i / N;
        const [x1, y1] = mt(ur[0] + (ur[1] - ur[0]) * s, vv);
        const [x2, y2] = mt(uu, vr[0] + (vr[1] - vr[0]) * s);
        a.push(`${SX.X(x1).toFixed(1)},${SX.Y(y1).toFixed(1)}`);
        b.push(`${SX.X(x2).toFixed(1)},${SX.Y(y2).toFixed(1)}`);
      }
      cu.push(a.join(" "));
      cv.push(b.join(" "));
    }
    return { cu, cv };
  }, [mt, lines, ur, vr, SX]);

  // tiny square and its image
  const sq: Vec2[] = [];
  const E = 12;
  for (let i = 0; i < E; i++) sq.push([p[0] + (h * i) / E, p[1]]);
  for (let i = 0; i < E; i++) sq.push([p[0] + h, p[1] + (h * i) / E]);
  for (let i = 0; i < E; i++) sq.push([p[0] + h - (h * i) / E, p[1] + h]);
  for (let i = 0; i < E; i++) sq.push([p[0], p[1] + h - (h * i) / E]);
  const img = m ? sq.map(([a, b]) => m(a, b)) : [];
  const shown = mt ? sq.map(([a, b]) => mt(a, b)) : [];
  const area = Math.abs(polygonArea(img));
  const ratio = area / (h * h);
  const jac = m ? jacobian(m, p[0] + h / 2, p[1] + h / 2) : null;
  const det = jac ? Math.abs(jac.det) : NaN;

  const tv: Record<string, number> = { det, ratio, area, u: p[0], v: p[1], h, t, ...vals };
  const done = useTask(task, tv[task?.on ?? "det"] ?? NaN);

  const lU = useLink("du");
  const lV = useLink("dv");
  const lA = useLink("dA");
  const lJ = useLink("J");

  const svgU = useRef<SVGSVGElement>(null);
  const drag = useRef(false);
  const moveP = (q: Vec2) => {
    const np: Vec2 = [clamp(Math.round(q[0] * 50) / 50, [ur[0], ur[1] - h]), clamp(Math.round(q[1] * 50) / 50, [vr[0], vr[1] - h])];
    setP(np);
  };
  const atU = (e: React.PointerEvent): Vec2 => {
    const [px, py] = svgPoint(svgU.current!, e);
    return [SU.invX(px) - h / 2, SU.invY(py) - h / 2];
  };

  const P0 = m ? m(p[0], p[1]) : ([0, 0] as Vec2);
  const J = jac?.J ?? [[0, 0], [0, 0]];
  const eu: Vec2 = [J[0][0] * h, J[1][0] * h];
  const ev: Vec2 = [J[0][1] * h, J[1][1] * h];

  const desc = bad
    ? "Could not read the map."
    : `Map (${un}, ${vn}) → (x, y) = (${xExpr ?? base.x}, ${yExpr ?? base.y}) at morph ${fmt(t)}. A ${fmt(h)}×${fmt(h)} square at (${fmt(p[0])}, ${fmt(p[1])}) becomes a patch of area ${fmt(area, 4)}: ${fmt(ratio, 3)} times bigger. |det J| there is ${fmt(det, 3)}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <ParamSliders params={params} values={vals} onChange={(n, v) => setVals((o) => ({ ...o, [n]: v }))} />
          <Slider label="morph t" value={t} min={0} max={1} step={0.01} onChange={(v) => { setPlaying(false); setT(v); }} format={(v) => fmt(v)} />
          {!reduced && <PlayButton playing={playing} onToggle={() => setPlaying((v) => !v)} />}
          <Slider label="square h" value={h} min={0.02} max={0.6} step={0.01} onChange={(v) => { setH(v); setP((q) => [Math.min(q[0], ur[1] - v), Math.min(q[1], vr[1] - v)]); }} format={(v) => fmt(v)} color="var(--link-4)" />
          <Slider label={un} value={p[0]} min={ur[0]} max={ur[1] - h} step={0.02} onChange={(v) => moveP([v, p[1]])} format={(v) => fmt(v)} />
          <Slider label={vn} value={p[1]} min={vr[0]} max={vr[1] - h} step={0.02} onChange={(v) => moveP([p[0], v])} format={(v) => fmt(v)} />
          <Button onClick={() => { setH(0.02); announce(`Tiny square: ratio ${fmt(ratio, 3)}, determinant ${fmt(det, 3)}`); }}>Shrink square</Button>
          <p className="flex w-full flex-wrap gap-x-4 gap-y-1 font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-4)" }} className={lA.on ? "underline" : ""}>area h² = {fmt(h * h, 4)} → {fmt(area, 4)}</span>
            <span className="text-ink">ratio = {fmt(ratio, 3)}</span>
            <span style={{ color: "var(--accent)" }} className={lJ.on ? "underline" : ""}>|det J| = {fmt(det, 3)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {bad && <p className="mb-2 text-sm text-bad">Could not read: {xExpr}, {yExpr}</p>}
      <div className="grid items-start gap-3 sm:grid-cols-2">
        <figure className="m-0">
          <svg
            ref={svgU}
            viewBox={`0 0 ${PW} ${uvH}`}
            className="w-full touch-none select-none rounded-xl border border-line"
            onPointerDown={(e) => { drag.current = true; (e.currentTarget as Element).setPointerCapture?.(e.pointerId); moveP(atU(e)); }}
            onPointerMove={(e) => drag.current && moveP(atU(e))}
            onPointerUp={() => (drag.current = false)}
            role="group"
            aria-label={`The (${un}, ${vn}) grid`}
          >
            {Array.from({ length: lines + 1 }, (_, k) => {
              const vv = vr[0] + ((vr[1] - vr[0]) * k) / lines;
              const uu = ur[0] + ((ur[1] - ur[0]) * k) / lines;
              return (
                <g key={k}>
                  <line x1={SU.X(ur[0])} x2={SU.X(ur[1])} y1={SU.Y(vv)} y2={SU.Y(vv)} stroke="var(--link-1)" strokeOpacity={lU.on ? 0.9 : 0.45} strokeWidth={lU.on ? 2 : 1} {...lU.props} />
                  <line y1={SU.Y(vr[0])} y2={SU.Y(vr[1])} x1={SU.X(uu)} x2={SU.X(uu)} stroke="var(--link-2)" strokeOpacity={lV.on ? 0.9 : 0.45} strokeWidth={lV.on ? 2 : 1} {...lV.props} />
                </g>
              );
            })}
            <rect
              x={SU.X(p[0])}
              y={SU.Y(p[1] + h)}
              width={h * SU.sx}
              height={h * SU.sy}
              fill="var(--link-4)"
              fillOpacity={0.55}
              stroke="var(--link-4)"
              strokeWidth={lA.on ? 3 : 1.5}
              tabIndex={0}
              role="slider"
              aria-label={`Tiny square at (${un}, ${vn}) — arrow keys move it`}
              aria-valuemin={ur[0]}
              aria-valuemax={ur[1]}
              aria-valuenow={p[0]}
              aria-valuetext={`${un} ${fmt(p[0])}, ${vn} ${fmt(p[1])}`}
              onKeyDown={arrowKeys(0.05, (dx, dy) => moveP([p[0] + dx, p[1] + dy]))}
              className="outline-none focus-visible:stroke-[var(--ink)]"
              {...lA.props}
            />
            <text x={PW - 6} y={uvH - 4} textAnchor="end" fontSize={12} fill="var(--muted)" fontStyle="italic">{un} →</text>
            <text x={4} y={12} fontSize={12} fill="var(--muted)" fontStyle="italic">↑ {vn}</text>
          </svg>
          <figcaption className="mt-1 text-center font-mono text-xs text-muted">({un}, {vn}) plane</figcaption>
        </figure>
        <figure className="m-0">
          <svg viewBox={`0 0 ${PW} ${PW}`} className="w-full rounded-xl border border-line" role="group" aria-label="The warped grid in the (x, y) plane">
            {xyBox.y[0] < 0 && xyBox.y[1] > 0 && <line x1={0} x2={PW} y1={SX.Y(0)} y2={SX.Y(0)} stroke="var(--line)" />}
            {xyBox.x[0] < 0 && xyBox.x[1] > 0 && <line y1={0} y2={PW} x1={SX.X(0)} x2={SX.X(0)} stroke="var(--line)" />}
            {curves.cu.map((d, i) => <polyline key={`u${i}`} points={d} fill="none" stroke="var(--link-1)" strokeOpacity={lU.on ? 0.9 : 0.45} strokeWidth={lU.on ? 2 : 1} />)}
            {curves.cv.map((d, i) => <polyline key={`v${i}`} points={d} fill="none" stroke="var(--link-2)" strokeOpacity={lV.on ? 0.9 : 0.45} strokeWidth={lV.on ? 2 : 1} />)}
            {shown.length > 0 && (
              <polygon points={shown.map(([a, b]) => `${SX.X(a).toFixed(1)},${SX.Y(b).toFixed(1)}`).join(" ")} fill="var(--link-4)" fillOpacity={0.55} stroke="var(--link-4)" strokeWidth={lA.on ? 3 : 1.5} {...lA.props} />
            )}
            {jac && t >= 1 && (
              <g {...lJ.props}>
                <polygon
                  points={[P0, [P0[0] + eu[0], P0[1] + eu[1]], [P0[0] + eu[0] + ev[0], P0[1] + eu[1] + ev[1]], [P0[0] + ev[0], P0[1] + ev[1]]].map(([a, b]) => `${SX.X(a)},${SX.Y(b)}`).join(" ")}
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth={lJ.on ? 3 : 1.5}
                  strokeDasharray="4 3"
                />
                <Arrow x1={SX.X(P0[0])} y1={SX.Y(P0[1])} x2={SX.X(P0[0] + eu[0])} y2={SX.Y(P0[1] + eu[1])} color="var(--link-1)" width={2.5} head={6} />
                <Arrow x1={SX.X(P0[0])} y1={SX.Y(P0[1])} x2={SX.X(P0[0] + ev[0])} y2={SX.Y(P0[1] + ev[1])} color="var(--link-2)" width={2.5} head={6} />
              </g>
            )}
            <text x={PW - 6} y={PW - 4} textAnchor="end" fontSize={12} fill="var(--muted)" fontStyle="italic">x →</text>
            <text x={4} y={12} fontSize={12} fill="var(--muted)" fontStyle="italic">↑ y</text>
          </svg>
          <figcaption className="mt-1 text-center font-mono text-xs text-muted">(x, y) plane · t = {fmt(t)}</figcaption>
        </figure>
      </div>
    </Frame>
  );
}

export const demo: GridWarpProps = { preset: "polar" };
