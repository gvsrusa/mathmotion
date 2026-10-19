"use client";
// @visual view
// @height 640
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow, ParamSliders, arrowKeys, clamp, svgPoint, svgScale, type Param } from "./common";
import { useExprFns2 } from "@/lib/math/useExpr2";
import {
  cellCirculations,
  curl as curlAt,
  divergence as divAt,
  isClosed,
  lineIntegral,
  pathPoints,
  regionIntegrals,
  rk4,
  trajectory,
  type Field,
  type PathSpec,
  type Range,
  type Vec2,
} from "@/lib/math/multivar";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type View = { x: Range; y: Range };
const VIEW: View = { x: [-3, 3], y: [-3, 3] };
const NO_PARAMS: Param[] = [];
const NO_SEEDS: Vec2[] = [];
const W = 480;
const MAX_SEEDS = 16;

export type VectorFieldProps = {
  /** x-component P(x, y) of F (mathjs syntax; may use `params`). Default "-y". */
  P?: string;
  /** y-component Q(x, y) of F. Default "x". */
  Q?: string;
  /** Slope-field mode for dy/dx = slope(x, y): draws short slope marks, F = (1, slope). Overrides P/Q. */
  slope?: string;
  /** Sliders bound to symbols in P, Q or slope. */
  params?: Param[];
  /** Visible window. Default [−3, 3]². */
  view?: View;
  /** Arrows (or slope marks) per side; 0 hides them. Default 15. */
  arrows?: number;
  /** Number of flowing particles (0 = none). Default 140, or 0 in slope mode. Hidden under reduced motion. */
  particles?: number;
  /** Particle / probe animation speed multiplier (default 1). */
  speed?: number;
  /** Start position of the draggable probe. Shows div & curl as an expanding/shrinking ring and a spinning paddle wheel. */
  probe?: Vec2;
  /** What the probe reports: "both" (default), "div", "curl", or "none" (just a cursor for seeding). */
  probeShow?: "both" | "div" | "curl" | "none";
  /** Initial trajectory seeds (RK4 solution curves of p' = F(p)). */
  seeds?: Vec2[];
  /** Tap/click the plane (or press "Seed here" at the probe) to add trajectories — a phase portrait. */
  seedOnClick?: boolean;
  /** Also integrate trajectories backward in time (default true). */
  backward?: boolean;
  /** RK4 step and step count for trajectories (default 0.02, 600). */
  dt?: number;
  steps?: number;
  /**
   * A path for line integrals: {kind:"line",a,b} | {kind:"arc",c,r,from,to} | {kind:"circle",c,r} | {kind:"rect",c,w,h}.
   * Closed paths run counter-clockwise. Shows F·T ticks (yellow helps, red fights; green = normal part with `flux`) and ∫F·dr.
   */
  path?: PathSpec;
  /** Let the learner drag the path (line ends; circle/rect centre; circle radius slider). Default true. */
  pathHandles?: boolean;
  /** A bead that travels along the path with a "work so far" readout. */
  bead?: boolean;
  /** Also show the normal component and the flux ∮F·n ds. */
  flux?: boolean;
  /** Green's theorem: also show ∬ curl F dA (and ∬ div F dA with `flux`) over the enclosed region. */
  green?: boolean;
  /** Rect paths only: split the region into k×k cells, each with its own small circulation (slider 1–8). */
  cells?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "div" | "curl" | "px" | "py" (at the probe), "work" (∫F·dr / circulation),
   * "flux", "r" (circle radius), "cells" (k), "seeds" (number of trajectories), or a param name.
   */
  task?: TaskSpec & { on?: string };
};

/**
 * VectorField — F(x, y) = (P, Q) as arrows with flowing particles. Optional layers: a draggable
 * probe that shows divergence (a ring of fluid that grows or shrinks) and curl (a paddle wheel
 * that spins at curl/2); click-to-seed RK4 trajectories (phase portraits); a slope-field mode for
 * dy/dx = f(x, y); a path with F·T ticks, a travelling bead and ∫F·dr (work / circulation), the
 * flux ∮F·n ds, Green's-theorem double integrals, and k×k circulation cells that add up.
 * Links: "F" (1 blue, arrows), "div" (2 green, ring & value), "flux" (2 green), "curl" (5 accent,
 * paddle wheel & value), "cells" (5 accent), "path" (4 pink), "work" (3 yellow, ∫F·dr).
 */
export function VectorField({
  P = "-y",
  Q = "x",
  slope,
  params = NO_PARAMS,
  view = VIEW,
  arrows = 15,
  particles,
  speed = 1,
  probe: probe0,
  probeShow = "both",
  seeds: seeds0 = NO_SEEDS,
  seedOnClick = false,
  backward = true,
  dt = 0.02,
  steps = 600,
  path: path0,
  pathHandles = true,
  bead = false,
  flux = false,
  green = false,
  cells: cells0,
  title = "A vector field",
  task,
}: VectorFieldProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [vals, setVals] = useState<Record<string, number>>(() => Object.fromEntries(params.map((p) => [p.name, p.value])));
  const fns = useExprFns2(slope ? [slope] : [P, Q], ["x", "y"], vals);
  const bad = fns !== undefined && fns.some((g) => !g);
  const F: Field | null = useMemo(() => {
    if (!fns || bad) return null;
    if (slope) {
      const s = fns[0]!;
      return (x, y) => [1, s(x, y)];
    }
    const [p, q] = fns as [(a: number, b: number) => number, (a: number, b: number) => number];
    return (x, y) => [p(x, y), q(x, y)];
  }, [fns, bad, slope]);

  const H = Math.round((W * (view.y[1] - view.y[0])) / (view.x[1] - view.x[0]));
  const S = useMemo(() => svgScale(view.x, view.y, W, H), [view, H]);

  const hasProbe = probe0 !== undefined || seedOnClick;
  const [probe, setProbe] = useState<Vec2>(probe0 ?? [0.5 * (view.x[0] + view.x[1]), 0.5 * (view.y[0] + view.y[1])]);
  const [seeds, setSeeds] = useState<Vec2[]>(seeds0);
  const [path, setPath] = useState<PathSpec | undefined>(path0);
  const [k, setK] = useState(cells0 ?? 1);
  const [s, setS] = useState(0); // bead position 0..1
  const [beadPlay, setBeadPlay] = useState(false);
  const [flowing, setFlowing] = useState(true);

  // ---------- numerics ----------
  const maxMag = useMemo(() => {
    if (!F) return 1;
    let m = 0;
    for (let j = 0; j <= 12; j++)
      for (let i = 0; i <= 12; i++) {
        const [a, b] = F(view.x[0] + ((view.x[1] - view.x[0]) * i) / 12, view.y[0] + ((view.y[1] - view.y[0]) * j) / 12);
        const v = Math.hypot(a, b);
        if (Number.isFinite(v)) m = Math.max(m, v);
      }
    return m || 1;
  }, [F, view]);
  const timeScale = ((view.x[1] - view.x[0]) / (5 * maxMag)) * speed; // math time per real second

  const div = F && hasProbe ? divAt(F, probe[0], probe[1]) : NaN;
  const cur = F && hasProbe ? curlAt(F, probe[0], probe[1]) : NaN;
  const Fp = F && hasProbe ? F(probe[0], probe[1]) : ([NaN, NaN] as Vec2);

  const trajs = useMemo(() => {
    if (!F) return [];
    return seeds.map((p0) => {
      const fwd = trajectory(F, p0, { dt, steps, bounds: view });
      const back = backward ? trajectory(F, p0, { dt: -dt, steps, bounds: view }).reverse() : [];
      return { p0, pts: [...back, ...fwd.slice(backward ? 1 : 0)] };
    });
  }, [F, seeds, dt, steps, view, backward]);

  const pts = useMemo(() => (path ? pathPoints(path, 240) : null), [path]);
  const li = useMemo(() => (F && pts ? lineIntegral(F, pts) : null), [F, pts]);
  const reg = useMemo(() => (F && path && green && isClosed(path) ? regionIntegrals(F, path) : null), [F, path, green]);
  const cellList = useMemo(() => (F && path?.kind === "rect" && cells0 !== undefined ? cellCirculations(F, path, k) : null), [F, path, cells0, k]);
  const cellSum = cellList?.reduce((a, c) => a + c.circ, 0) ?? NaN;
  const beadIdx = pts ? Math.round(s * (pts.length - 1)) : 0;
  const beadWork = li ? li.running[beadIdx] : NaN;

  // ---------- task ----------
  const on = task?.on ?? "work";
  const tv: Record<string, number> = {
    div,
    curl: cur,
    px: probe[0],
    py: probe[1],
    work: li?.work ?? NaN,
    flux: li?.flux ?? NaN,
    r: path?.kind === "circle" || path?.kind === "arc" ? path.r : NaN,
    cells: k,
    seeds: seeds.length,
    ...vals,
  };
  const done = useTask(task, tv[on] ?? NaN);

  // ---------- links ----------
  const lF = useLink("F");
  const lDiv = useLink("div");
  const lCurl = useLink("curl");
  const lPath = useLink("path");
  const lWork = useLink("work");
  const lFlux = useLink("flux");
  const lCells = useLink("cells");

  // ---------- static layers (memoised so animation frames do not re-render them) ----------
  const arrowLayer = useMemo(() => {
    if (!F || !arrows) return null;
    const out: React.ReactNode[] = [];
    const cell = W / arrows;
    for (let j = 0; j < Math.round((arrows * H) / W); j++)
      for (let i = 0; i < arrows; i++) {
        const px = (i + 0.5) * cell;
        const py = H - (j + 0.5) * cell;
        const x = S.invX(px);
        const y = S.invY(py);
        const [a, b] = F(x, y);
        const m = Math.hypot(a, b);
        if (!Number.isFinite(m) || m < 1e-9) continue;
        if (slope) {
          const L = cell * 0.36;
          const ux = (a / m) * L;
          const uy = (b / m) * L * (S.sy / S.sx);
          const n2 = Math.hypot(ux, uy) / L;
          out.push(<line key={`${i}-${j}`} x1={px - ux / n2} y1={py + uy / n2} x2={px + ux / n2} y2={py - uy / n2} stroke="var(--muted)" strokeWidth={1.5} strokeLinecap="round" />);
        } else {
          const L = cell * 0.85 * Math.pow(m / maxMag, 0.6);
          out.push(<Arrow key={`${i}-${j}`} x1={px - ((a / m) * L) / 2} y1={py + ((b / m) * L) / 2} x2={px + ((a / m) * L) / 2} y2={py - ((b / m) * L) / 2} color="var(--link-1)" width={1.4} head={5} opacity={0.35 + 0.55 * Math.min(1, m / maxMag)} />);
        }
      }
    return out;
  }, [F, arrows, H, S, slope, maxMag]);

  const trajLayer = useMemo(
    () =>
      trajs.map((t, i) => (
        <g key={i}>
          <polyline points={t.pts.map(([x, y]) => `${S.X(x).toFixed(1)},${S.Y(y).toFixed(1)}`).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={2} strokeLinejoin="round" />
          {(() => {
            const fw = t.pts.findIndex((p) => p === t.p0);
            const a = t.pts[Math.min(t.pts.length - 2, Math.max(0, fw) + 12)];
            const b = t.pts[Math.min(t.pts.length - 1, Math.max(0, fw) + 13)];
            return a && b ? <Arrow x1={S.X(a[0])} y1={S.Y(a[1])} x2={S.X(b[0])} y2={S.Y(b[1])} color="var(--accent)" width={2} head={8} /> : null;
          })()}
          <circle cx={S.X(t.p0[0])} cy={S.Y(t.p0[1])} r={3.5} fill="var(--accent)" />
        </g>
      )),
    [trajs, S],
  );

  const pathLayer = useMemo(() => {
    if (!F || !pts || !path) return null;
    const ticks: React.ReactNode[] = [];
    const m = 28;
    // scale ticks by the strongest field on the path itself so they stay readable
    let pm = 0;
    for (let i = 0; i < pts.length; i += 4) {
      const [a, b] = F(pts[i][0], pts[i][1]);
      if (Number.isFinite(a + b)) pm = Math.max(pm, Math.hypot(a, b));
    }
    pm = pm || 1;
    for (let q = 0; q < m; q++) {
      const i = Math.round(((q + 0.5) / m) * (pts.length - 1));
      const [x1, y1] = pts[Math.max(0, i - 1)];
      const [x2, y2] = pts[Math.min(pts.length - 1, i + 1)];
      const tl = Math.hypot(x2 - x1, y2 - y1) || 1;
      const tx = (x2 - x1) / tl;
      const ty = (y2 - y1) / tl;
      const [x, y] = pts[i];
      const [a, b] = F(x, y);
      const ft = a * tx + b * ty;
      const L = (ft / pm) * 28;
      if (Math.abs(L) > 1.5)
        ticks.push(<Arrow key={`t${q}`} x1={S.X(x)} y1={S.Y(y)} x2={S.X(x) + tx * L} y2={S.Y(y) - ty * L} color={ft > 0 ? "var(--link-3)" : "var(--bad)"} width={2.5} head={5} />);
      if (flux) {
        const fn = a * ty - b * tx; // outward normal (ty, −tx) for counter-clockwise curves
        const Ln = (fn / pm) * 28;
        if (Math.abs(Ln) > 1.5) ticks.push(<Arrow key={`n${q}`} x1={S.X(x)} y1={S.Y(y)} x2={S.X(x) + ty * Ln} y2={S.Y(y) + tx * Ln} color="var(--link-2)" width={2} head={5} opacity={0.85} />);
      }
    }
    // direction arrow on the path
    const mid = Math.round(pts.length * 0.62);
    const [ax, ay] = pts[mid - 1];
    const [bx, by] = pts[Math.min(pts.length - 1, mid + 3)];
    return (
      <g>
        <polyline points={pts.map(([x, y]) => `${S.X(x).toFixed(1)},${S.Y(y).toFixed(1)}`).join(" ")} fill={isClosed(path) ? "var(--link-4)" : "none"} fillOpacity={0.06} stroke="var(--link-4)" strokeWidth={lPath.on || lWork.on ? 6 : 3.5} strokeLinejoin="round" {...lPath.props} />
        <Arrow x1={S.X(ax)} y1={S.Y(ay)} x2={S.X(bx)} y2={S.Y(by)} color="var(--link-4)" width={3.5} head={11} />
        {ticks}
      </g>
    );
  }, [F, pts, path, S, flux, lPath.on, lPath.props, lWork.on]);

  const cellsOn = lCells.on || lCurl.on;
  const cellLayer = useMemo(() => {
    if (!cellList) return null;
    const mx = Math.max(...cellList.map((c) => Math.abs(c.circ))) || 1;
    return cellList.map((c, i) => {
      const cx = S.X(c.x + c.w / 2);
      const cy = S.Y(c.y + c.h / 2);
      const r = Math.min(c.w * S.sx, c.h * S.sy) * 0.32 * Math.sqrt(Math.abs(c.circ) / mx);
      const ccw = c.circ > 0;
      // a 300° arc with an arrowhead showing the spin direction (SVG y is down)
      const a0 = 0.3;
      const a1 = a0 + 5.2;
      const p = (a: number): Vec2 => [cx + r * Math.cos(a), cy - r * Math.sin(a)];
      const [sx, sy] = p(ccw ? a0 : a1);
      const [ex, ey] = p(ccw ? a1 : a0);
      const tang = ccw ? a1 + Math.PI / 2 : a0 - Math.PI / 2;
      return (
        <g key={i} {...lCells.props}>
          <rect x={S.X(c.x)} y={S.Y(c.y + c.h)} width={c.w * S.sx} height={c.h * S.sy} fill="none" stroke="var(--accent)" strokeOpacity={0.45} strokeDasharray="4 3" />
          {r > 2 && (
            <>
              <path d={`M${sx} ${sy}A${r} ${r} 0 1 ${ccw ? 0 : 1} ${ex} ${ey}`} fill="none" stroke="var(--accent)" strokeWidth={cellsOn ? 3.5 : 2} />
              <Arrow x1={ex - Math.cos(tang) * 4} y1={ey + Math.sin(tang) * 4} x2={ex} y2={ey} color="var(--accent)" width={cellsOn ? 3.5 : 2} head={6} />
            </>
          )}
        </g>
      );
    });
  }, [cellList, S, cellsOn, lCells.props]);

  // ---------- animation: particles + probe ring/paddle + bead ----------
  const box = useRef<HTMLDivElement>(null);
  const trail = useRef<HTMLCanvasElement>(null);
  const fx = useRef<HTMLCanvasElement>(null);
  const sim = useRef<{ p: Vec2[]; age: number[]; ring: Vec2[]; ringT: number; angle: number }>({ p: [], age: [], ring: [], ringT: 0, angle: 0 });
  const nParticles = reduced ? 0 : (particles ?? (slope ? 0 : 140));
  const ringR = (view.x[1] - view.x[0]) * 0.06;
  const resetRing = () => {
    sim.current.ring = Array.from({ length: 24 }, (_, i) => [probe[0] + ringR * Math.cos((i / 24) * 2 * Math.PI), probe[1] + ringR * Math.sin((i / 24) * 2 * Math.PI)] as Vec2);
    sim.current.ringT = 0;
  };
  const rand = (): Vec2 => [view.x[0] + Math.random() * (view.x[1] - view.x[0]), view.y[0] + Math.random() * (view.y[1] - view.y[0])];

  const draw = (dtReal: number) => {
    const cv = trail.current;
    const ov = fx.current;
    const el = box.current;
    if (!cv || !ov || !el || !F) return;
    const wpx = el.clientWidth;
    const hpx = el.clientHeight;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    for (const c of [cv, ov])
      if (c.width !== Math.round(wpx * dpr)) {
        c.width = Math.round(wpx * dpr);
        c.height = Math.round(hpx * dpr);
      }
    const css = getComputedStyle(el);
    const col = (v: string) => css.getPropertyValue(v).trim() || "#888";
    const toPx = (x: number, y: number): Vec2 => [((x - view.x[0]) / (view.x[1] - view.x[0])) * wpx, hpx - ((y - view.y[0]) / (view.y[1] - view.y[0])) * hpx];
    const h = dtReal * timeScale;
    const st = sim.current;

    // particles with fading trails
    const c = cv.getContext("2d");
    if (c) {
      c.setTransform(dpr, 0, 0, dpr, 0, 0);
      c.globalCompositeOperation = "destination-out";
      c.fillStyle = "rgba(0,0,0,0.12)";
      c.fillRect(0, 0, wpx, hpx);
      c.globalCompositeOperation = "source-over";
      if (st.p.length !== nParticles) {
        st.p = Array.from({ length: nParticles }, rand);
        st.age = st.p.map(() => Math.random() * 4);
      }
      c.strokeStyle = col("--ink");
      c.globalAlpha = 0.75;
      c.lineWidth = 1.6;
      c.beginPath();
      for (let i = 0; i < st.p.length; i++) {
        const a = st.p[i];
        const b = rk4(F, a, h);
        st.age[i] += dtReal;
        const out = !Number.isFinite(b[0] + b[1]) || b[0] < view.x[0] || b[0] > view.x[1] || b[1] < view.y[0] || b[1] > view.y[1];
        if (out || st.age[i] > 4 + (i % 7) * 0.4) {
          st.p[i] = rand();
          st.age[i] = 0;
          continue;
        }
        const [x1, y1] = toPx(a[0], a[1]);
        const [x2, y2] = toPx(b[0], b[1]);
        c.moveTo(x1, y1);
        c.lineTo(x2 + 0.01, y2);
        st.p[i] = b;
      }
      c.stroke();
      c.globalAlpha = 1;
    }

    // overlay: probe ring & paddle wheel, bead
    const o = ov.getContext("2d");
    if (!o) return;
    o.setTransform(dpr, 0, 0, dpr, 0, 0);
    o.clearRect(0, 0, wpx, hpx);
    if (hasProbe && probeShow !== "none") {
      const [px, py] = toPx(probe[0], probe[1]);
      const rpx = (ringR / (view.x[1] - view.x[0])) * wpx;
      if (probeShow !== "curl") {
        if (!st.ring.length || st.ringT > 1.6) resetRing();
        if (reduced) {
          resetRing();
          for (let q = 0; q < 20; q++) st.ring = st.ring.map((p) => rk4(F, p, (0.8 * timeScale) / 20));
        } else {
          st.ring = st.ring.map((p) => rk4(F, p, h));
          st.ringT += dtReal;
        }
        o.setLineDash([4, 4]);
        o.strokeStyle = col("--muted");
        o.lineWidth = 1;
        o.beginPath();
        o.arc(px, py, rpx, 0, 2 * Math.PI);
        o.stroke();
        o.setLineDash([]);
        o.beginPath();
        st.ring.forEach(([x, y], i) => {
          const [a, b] = toPx(x, y);
          if (i) o.lineTo(a, b);
          else o.moveTo(a, b);
        });
        o.closePath();
        o.fillStyle = col("--link-2");
        o.globalAlpha = 0.25;
        o.fill();
        o.globalAlpha = 1;
        o.strokeStyle = col("--link-2");
        o.lineWidth = lDiv.on ? 4 : 2.5;
        o.stroke();
      }
      if (probeShow !== "div") {
        if (!reduced) st.angle += (curlAt(F, probe[0], probe[1]) / 2) * h;
        const ang = reduced ? 0.4 : st.angle;
        o.strokeStyle = col("--accent");
        o.lineWidth = lCurl.on ? 4 : 2.5;
        o.beginPath();
        for (let q = 0; q < 4; q++) {
          const a = ang + (q * Math.PI) / 2;
          const ex = px + Math.cos(a) * rpx * 0.8;
          const ey = py - Math.sin(a) * rpx * 0.8;
          o.moveTo(px, py);
          o.lineTo(ex, ey);
          // paddle blade
          o.moveTo(ex - Math.sin(a) * 5, ey - Math.cos(a) * 5);
          o.lineTo(ex + Math.sin(a) * 5, ey + Math.cos(a) * 5);
        }
        o.stroke();
      }
    }
    if (bead && pts) {
      const [bx, by] = pts[Math.round(s * (pts.length - 1))];
      const [x, y] = toPx(bx, by);
      const [a, b] = F(bx, by);
      const m = Math.hypot(a, b) || 1;
      const L = 34 * Math.min(1, m / maxMag) + 6;
      o.strokeStyle = col("--link-1");
      o.lineWidth = 3;
      o.beginPath();
      o.moveTo(x, y);
      o.lineTo(x + (a / m) * L, y - (b / m) * L);
      o.stroke();
      o.fillStyle = col("--link-3");
      o.beginPath();
      o.arc(x, y, 7, 0, 2 * Math.PI);
      o.fill();
    }
  };

  const running = !!F && (flowing || beadPlay) && !reduced;
  useRaf(running, (d) => {
    draw(flowing ? d : 0);
    if (beadPlay && pts) setS((v) => (v + d * 0.12) % 1);
  });
  // static frame when paused / reduced motion / after any change
  useEffect(() => {
    if (!running) requestAnimationFrame(() => draw(0));
  });
  useEffect(() => {
    sim.current.ring = [];
  }, [probe, F]);

  // ---------- interaction ----------
  const svg = useRef<SVGSVGElement>(null);
  const dragging = useRef<null | "probe" | "a" | "b" | "c">(null);
  const snap = (v: number) => Math.round(v * 4) / 4;
  const at = (e: React.PointerEvent): Vec2 => {
    const [px, py] = svgPoint(svg.current!, e);
    return [clamp(S.invX(px), view.x), clamp(S.invY(py), view.y)];
  };
  const movePath = (which: "a" | "b" | "c", p: Vec2) => {
    setPath((cur) => {
      if (!cur) return cur;
      if (which === "c" && (cur.kind === "circle" || cur.kind === "arc")) return { ...cur, c: p };
      if (which === "c" && cur.kind === "rect") return { ...cur, c: [p[0] - cur.w / 2, p[1] - cur.h / 2] };
      if (cur.kind === "line") return which === "a" ? { ...cur, a: p } : which === "b" ? { ...cur, b: p } : cur;
      return cur;
    });
  };
  const moveProbe = (p: Vec2) => setProbe([clamp(Math.round(p[0] * 20) / 20, view.x), clamp(Math.round(p[1] * 20) / 20, view.y)]);
  const addSeed = (p: Vec2) => {
    setSeeds((ss) => [...ss.slice(-(MAX_SEEDS - 1)), p]);
    announce(`Trajectory started at (${fmt(p[0])}, ${fmt(p[1])}).`);
  };

  const handles: { id: "a" | "b" | "c"; p: Vec2; label: string }[] = [];
  if (path && pathHandles) {
    if (path.kind === "line") handles.push({ id: "a", p: path.a, label: "Path start" }, { id: "b", p: path.b, label: "Path end" });
    else if (path.kind === "rect") handles.push({ id: "c", p: [path.c[0] + path.w / 2, path.c[1] + path.h / 2], label: "Loop centre" });
    else handles.push({ id: "c", p: path.c, label: path.kind === "circle" ? "Loop centre" : "Arc centre" });
  }

  const closed = path ? isClosed(path) : false;
  const desc = bad
    ? "Could not read the field."
    : `${slope ? `Slope field dy/dx = ${slope}` : `Vector field F = (${P}, ${Q})`}.` +
      (hasProbe && probeShow !== "none" ? ` At the probe (${fmt(probe[0])}, ${fmt(probe[1])}): divergence ${fmt(div)}, curl ${fmt(cur)}.` : "") +
      (li ? ` ${closed ? "Circulation" : "Work"} along the path: ${fmt(li.work, 3)}.` : "") +
      (seeds.length ? ` ${seeds.length} trajectories drawn.` : "");

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <ParamSliders params={params} values={vals} onChange={(n, v) => setVals((o) => ({ ...o, [n]: v }))} />
          {nParticles > 0 && <PlayButton playing={flowing} onToggle={() => setFlowing((f) => !f)} />}
          {path && pathHandles && (path.kind === "circle" || path.kind === "arc") && (
            <Slider label="radius" value={path.r} min={0.25} max={(view.x[1] - view.x[0]) / 2} step={0.05} onChange={(r) => setPath({ ...path, r })} format={(v) => fmt(v)} color="var(--link-4)" />
          )}
          {cells0 !== undefined && path?.kind === "rect" && (
            <Slider label="cells k×k" value={k} min={1} max={8} onChange={(v) => { setK(v); announce(`${v * v} cells`); }} color="var(--accent)" />
          )}
          {bead && pts && (
            <>
              <Slider label="bead" value={s} min={0} max={1} step={0.005} onChange={(v) => { setBeadPlay(false); setS(v); }} format={(v) => `${Math.round(v * 100)}%`} color="var(--link-3)" />
              {!reduced && <PlayButton playing={beadPlay} onToggle={() => setBeadPlay((b) => !b)} />}
            </>
          )}
          {(seedOnClick || seeds0.length > 0) && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Trajectories">
              {seedOnClick && <Button onClick={() => addSeed(probe)}>＋ Seed here</Button>}
              <Button onClick={() => { setSeeds([]); announce("Trajectories cleared."); }}>Clear</Button>
            </div>
          )}
          <p className="flex w-full flex-wrap gap-x-4 gap-y-1 font-mono text-sm tabular-nums">
            {hasProbe && (
              <span className="text-muted">
                at ({fmt(probe[0])}, {fmt(probe[1])}){!slope && <span style={{ color: "var(--link-1)" }} className={lF.on ? "underline" : ""}> F = ({fmt(Fp[0])}, {fmt(Fp[1])})</span>}
              </span>
            )}
            {hasProbe && probeShow !== "none" && probeShow !== "curl" && <span style={{ color: "var(--link-2)" }} className={lDiv.on ? "underline" : ""}>div F = {fmt(div, 3)}</span>}
            {hasProbe && probeShow !== "none" && probeShow !== "div" && <span style={{ color: "var(--accent)" }} className={lCurl.on ? "underline" : ""}>curl F = {fmt(cur, 3)}</span>}
            {li && <span style={{ color: "var(--link-3)" }} className={lWork.on ? "underline" : ""}>{closed ? "∮" : "∫"} F·dr = {fmt(li.work, 3)}</span>}
            {li && bead && <span style={{ color: "var(--link-3)" }}>so far {fmt(beadWork, 3)}</span>}
            {li && flux && <span style={{ color: "var(--link-2)" }} className={lFlux.on ? "underline" : ""}>∮ F·n ds = {fmt(li.flux, 3)}</span>}
            {reg && <span style={{ color: "var(--accent)" }} className={lCurl.on ? "underline" : ""}>∬ curl F dA = {fmt(reg.curl, 3)}</span>}
            {reg && flux && <span style={{ color: "var(--link-2)" }} className={lDiv.on ? "underline" : ""}>∬ div F dA = {fmt(reg.div, 3)}</span>}
            {cellList && <span style={{ color: "var(--accent)" }} className={lCells.on ? "underline" : ""}>Σ {k * k} cells = {fmt(cellSum, 3)}</span>}
            {seedOnClick && <span className="text-muted">{seeds.length} {seeds.length === 1 ? "trajectory" : "trajectories"}</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {bad && <p className="mb-2 text-sm text-bad">Could not read: {slope ?? `${P}, ${Q}`}</p>}
      <div ref={box} className="relative mx-auto w-full max-w-[560px] overflow-hidden rounded-xl border border-line" style={{ aspectRatio: `${W} / ${H}` }}>
        <svg
          ref={svg}
          viewBox={`0 0 ${W} ${H}`}
          className={`absolute inset-0 h-full w-full select-none ${seedOnClick || handles.length || hasProbe ? "touch-none" : ""}`}
          onPointerDown={(e) => {
            const p = at(e);
            if (seedOnClick) addSeed(p);
            else if (hasProbe) {
              dragging.current = "probe";
              (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
              moveProbe(p);
            }
          }}
          onPointerMove={(e) => {
            const d = dragging.current;
            if (!d) return;
            const p = at(e);
            if (d === "probe") moveProbe(p);
            else movePath(d, [snap(p[0]), snap(p[1])]);
          }}
          onPointerUp={() => {
            if (dragging.current && dragging.current !== "probe" && li) announce(`${closed ? "Circulation" : "Work"} ${fmt(li.work, 2)}`);
            dragging.current = null;
          }}
          role="group"
          aria-label={slope ? "Slope field" : "Vector field"}
        >
          {view.y[0] < 0 && view.y[1] > 0 && <line x1={0} x2={W} y1={S.Y(0)} y2={S.Y(0)} stroke="var(--line)" strokeWidth={1.2} />}
          {view.x[0] < 0 && view.x[1] > 0 && <line y1={0} y2={H} x1={S.X(0)} x2={S.X(0)} stroke="var(--line)" strokeWidth={1.2} />}
          <g {...lF.props} opacity={lF.on ? 1 : 0.9}>{arrowLayer}</g>
          {cellLayer}
          {pathLayer}
          {trajLayer}
          {handles.map((h) => (
            <circle
              key={h.id}
              cx={S.X(h.p[0])}
              cy={S.Y(h.p[1])}
              r={9}
              fill="var(--link-4)"
              stroke="var(--surface)"
              strokeWidth={2}
              tabIndex={0}
              role="slider"
              aria-label={`${h.label} — arrow keys move it`}
              aria-valuemin={view.x[0]}
              aria-valuemax={view.x[1]}
              aria-valuenow={h.p[0]}
              aria-valuetext={`(${fmt(h.p[0])}, ${fmt(h.p[1])})`}
              className="cursor-grab outline-none focus-visible:stroke-[var(--ink)]"
              onPointerDown={(e) => {
                e.stopPropagation();
                dragging.current = h.id;
                svg.current?.setPointerCapture?.(e.pointerId);
              }}
              onKeyDown={arrowKeys(0.25, (dx, dy) => movePath(h.id, [clamp(h.p[0] + dx, view.x), clamp(h.p[1] + dy, view.y)]))}
            />
          ))}
          {hasProbe && (
            <circle
              cx={S.X(probe[0])}
              cy={S.Y(probe[1])}
              r={6}
              fill="var(--ink)"
              stroke="var(--surface)"
              strokeWidth={2}
              tabIndex={0}
              role="slider"
              aria-label="Probe — drag or use arrow keys"
              aria-valuemin={view.x[0]}
              aria-valuemax={view.x[1]}
              aria-valuenow={probe[0]}
              aria-valuetext={`(${fmt(probe[0])}, ${fmt(probe[1])}); divergence ${fmt(div)}, curl ${fmt(cur)}`}
              className="cursor-grab outline-none focus-visible:stroke-[var(--accent)]"
              onPointerDown={(e) => {
                e.stopPropagation();
                dragging.current = "probe";
                svg.current?.setPointerCapture?.(e.pointerId);
              }}
              onKeyDown={arrowKeys(0.1, (dx, dy) => moveProbe([probe[0] + dx, probe[1] + dy]))}
            />
          )}
        </svg>
        {/* axis hints in CSS px so they stay readable when the figure shrinks on phones */}
        <span aria-hidden className="pointer-events-none absolute right-1.5 bottom-1 text-xs italic text-muted">x →</span>
        <span aria-hidden className="pointer-events-none absolute top-1 left-1.5 text-xs italic text-muted">↑ y</span>
        <canvas ref={trail} aria-hidden className="pointer-events-none absolute inset-0 h-full w-full" />
        <canvas ref={fx} aria-hidden className="pointer-events-none absolute inset-0 h-full w-full" />
      </div>
    </Frame>
  );
}

export const demo: VectorFieldProps = {
  P: "-y + a*x",
  Q: "x + a*y",
  params: [{ name: "a", min: -1, max: 1, value: 0.3, step: 0.05 }],
  probe: [1, 0.5],
  path: { kind: "circle", c: [0, 0], r: 1.5 },
  green: true,
};
