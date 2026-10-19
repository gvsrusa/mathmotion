"use client";
// @visual view
// @height 700
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow, HEX, ParamSliders, arrowKeys, clamp, heat, svgPoint, svgScale, useCoarsePointer, useWebGL, type Param } from "./common";
import { useExprFns2 } from "@/lib/math/useExpr2";
import {
  contourLevels,
  contourSegments,
  descentPath,
  directional,
  gradient,
  integrate2,
  riemann2,
  sampleGrid,
  type Column,
  type Fn2,
  type Range,
  type Vec2,
} from "@/lib/math/multivar";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Dom = { x: Range; y: Range };
const DOMAIN: Dom = { x: [-2, 2], y: [-2, 2] };
const NO_PARAMS: Param[] = [];
const POINT: Vec2 = [1, 0.5];
type ViewName = "angled" | "top" | "front" | "side";
const CAMS: Record<ViewName, [number, number, number]> = {
  angled: [5.3, 4.2, 6.5],
  top: [0, 9.8, 0.001],
  front: [0, 0.4, 9.8],
  side: [9.8, 0.4, 0],
};
const VIEW_LABEL: Record<ViewName, string> = { angled: "Angled", top: "Top → map", front: "Front (x–z)", side: "Side (y–z)" };

export type Surface3DProps = {
  /** z = f(x, y) in mathjs syntax; may use the names in `params` (e.g. "a*x^2 - y^2", "sin(x)*cos(y)"). */
  expr?: string;
  /** Sliders bound to symbols in `expr`. */
  params?: Param[];
  /** Name of a param to animate with a ▶ button (e.g. "t" for a travelling wave). */
  play?: string;
  /** x/y window. Default [−2, 2]². */
  domain?: Dom;
  /** Vertical window [zmin, zmax]. Default: the range of f at the initial params (kept fixed so sliders visibly change the shape). */
  zRange?: Range;
  /** Grid cells per side (default 48). */
  resolution?: number;
  /** Initial probe point (x₀, y₀) — also the descent start. */
  point?: Vec2;
  /** Cross-section: "x" = plane y = y₀ (curve along x, slope ∂f/∂x); "y" = plane x = x₀ (slope ∂f/∂y). */
  slice?: "none" | "x" | "y";
  /** Show the x/y slice buttons (default true when `slice` is set). */
  sliceToggle?: boolean;
  /** Draw ∇f at the point (uphill arrow) and a field of gradient arrows on the floor/map. */
  gradient?: boolean;
  /** Number of contour levels on the floor and map (default 8 on the map, 0 on the 3D floor unless set). */
  contours?: number;
  /** Direction u at angle φ (degrees): shows u, the slope D_u f along it, and an angle slider. */
  direction?: number;
  /** Rolling-ball gradient descent: p ← p − lr·∇f(p). `lr` learning rate, `maxSteps` cap; `momentum` (β, 0–0.95) adds a momentum slider (v ← βv − lr∇f, p ← p + v). */
  descent?: { lr?: number; maxSteps?: number; momentum?: number };
  /** Riemann columns (double integral) over `region` (default = domain), n×n cells sampled at midpoints or lower-left corners. */
  columns?: { n?: number; region?: Dom; mode?: "mid" | "corner"; max?: number };
  /** Show the 2D side panel (contour map, or the slice curve when slicing). Default true. */
  map?: boolean;
  /** Initial camera preset. */
  view?: ViewName;
  title?: string;
  /**
   * Visual exercise. `on`: "x" | "y" (point), "z" (f at point), "fx" | "fy" (partials), "grad" (|∇f|),
   * "dir" (D_u f), "angle" (φ in degrees, 0–360), "n" | "volume" | "error" (columns),
   * "steps" | "loss" (descent: steps taken, f at the ball), "rolledLoss" (f at the ball, counted only
   * when the ball started from the given `point` — moving the start next to the minimum does not count),
   * or the name of any param.
   */
  task?: TaskSpec & { on?: string };
};

/**
 * Surface3D — z = f(x, y) as a height-coloured 3D surface (orbit + preset views) with a linked 2D
 * contour map (draggable point; also the no-WebGL fallback). Modes stack: `slice` (cross-section
 * curve + tangent, the partial derivative), `gradient` (∇f arrows, uphill arrow), `direction`
 * (directional derivative), `descent` (rolling ball, learning-rate slider, step/play), `columns`
 * (double-integral boxes with Σ f ΔA vs exact volume), `params` + `play` (animate a parameter).
 * Click the surface or the map to move the point. Links: "fx" (1 blue, x-slice & ∂f/∂x),
 * "fy" (2 green, y-slice & ∂f/∂y), "z" (3 yellow, height / dA), "dir" (4 pink, u & D_u f),
 * "grad" (5 accent, ∇f; also the descent ball), "volume" (1 blue, the columns).
 */
export function Surface3D({
  expr = "x^2 - y^2",
  params = NO_PARAMS,
  play,
  domain = DOMAIN,
  zRange,
  resolution = 48,
  point = POINT,
  slice: slice0 = "none",
  sliceToggle,
  gradient: showGrad = false,
  contours,
  direction,
  descent,
  columns,
  map = true,
  view: view0 = "angled",
  title = "A surface z = f(x, y)",
  task,
}: Surface3DProps) {
  const gl = useWebGL();
  const coarse = useCoarsePointer();
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [vals, setVals] = useState<Record<string, number>>(() => Object.fromEntries(params.map((p) => [p.name, p.value])));
  const init = useMemo(() => Object.fromEntries(params.map((p) => [p.name, p.value])), [params]);
  const fns = useExprFns2([expr], ["x", "y"], vals);
  const initFns = useExprFns2([expr], ["x", "y"], init);
  const f: Fn2 | null = fns?.[0] ?? null;
  const bad = fns !== undefined && !f;

  const [pt, setPt] = useState<Vec2>(point);
  const [slice, setSlice] = useState(slice0);
  const [view, setView] = useState<ViewName>(view0);
  const [rotate, setRotate] = useState(false);
  const [phi, setPhi] = useState(direction ?? 0);
  const [lr, setLr] = useState(descent?.lr ?? 0.1);
  const [beta, setBeta] = useState(descent?.momentum ?? 0);
  const [k, setK] = useState(0);
  const [rolling, setRolling] = useState(false);
  const [animating, setAnimating] = useState(false);
  const [n, setN] = useState(columns?.n ?? 4);

  // --- numerics ---
  const grid = useMemo(() => (f ? sampleGrid(f, domain.x, domain.y, resolution) : null), [f, domain.x, domain.y, resolution]);
  const cr: Range = useMemo(() => {
    let r: Range = zRange ?? [-1, 1];
    if (!zRange && initFns?.[0]) {
      const g = sampleGrid(initFns[0], domain.x, domain.y, 40);
      r = g.max - g.min < 1e-9 ? [g.min - 1, g.max + 1] : [g.min, g.max];
    }
    return r;
  }, [zRange, initFns, domain.x, domain.y]);
  // geometry range includes z = 0 when columns stand on the floor; colours keep the surface's own range
  const zr: Range = useMemo(() => (columns ? [Math.min(0, cr[0]), Math.max(0, cr[1])] : cr), [columns, cr]);

  const [x0, y0] = pt;
  const z0 = f ? f(x0, y0) : NaN;
  const [fx, fy] = f ? gradient(f, x0, y0) : [NaN, NaN];
  const gmag = Math.hypot(fx, fy);
  const phiRad = (phi * Math.PI) / 180;
  const du = f && direction !== undefined ? directional(f, x0, y0, phiRad) : NaN;

  const path = useMemo(() => (f && descent ? descentPath(f, pt, lr, descent.maxSteps ?? 60, 1e3, beta) : null), [f, descent, pt, lr, beta]);
  const kMax = path ? path.pts.length - 1 : 0;
  const kk = Math.min(k, kMax);
  const ball: Vec2 | null = path ? lerp2(path.pts[Math.floor(kk)], path.pts[Math.min(kMax, Math.floor(kk) + 1)], kk - Math.floor(kk)) : null;
  const loss = f && ball ? f(ball[0], ball[1]) : NaN;

  const region = columns?.region ?? domain;
  const cols = useMemo(() => (f && columns ? riemann2(f, region.x, region.y, n, columns.mode ?? "mid") : null), [f, columns, region.x, region.y, n]);
  const exact = useMemo(() => (f && columns ? integrate2(f, region.x, region.y, 240) : NaN), [f, columns, region.x, region.y]);

  // --- animation ---
  useRaf(rolling, (dt) => {
    const nk = Math.min(kMax, kk + dt * 3);
    setK(nk);
    if (nk >= kMax && path && f) {
      setRolling(false);
      const [ex, ey] = path.pts[kMax];
      announce(path.diverged ? "The ball flew off: the learning rate is too big." : `Stopped after ${kMax} steps at height ${fmt(f(ex, ey), 3)}.`);
    }
  });
  const pp = params.find((p) => p.name === play);
  useRaf(animating && !!pp, (dt) => {
    if (!pp) return;
    setVals((v) => {
      const span = pp.max - pp.min;
      const nv = v[pp.name] + (span / 6) * dt;
      return { ...v, [pp.name]: nv > pp.max ? pp.min : nv };
    });
  });

  // --- task ---
  const on = task?.on ?? "z";
  const taskValue: Record<string, number> = {
    x: x0,
    y: y0,
    z: z0,
    fx,
    fy,
    grad: gmag,
    dir: du,
    angle: ((phi % 360) + 360) % 360,
    n,
    volume: cols?.sum ?? NaN,
    error: Math.abs((cols?.sum ?? NaN) - exact),
    steps: Math.floor(kk),
    loss,
    rolledLoss: pt[0] === point[0] && pt[1] === point[1] ? loss : NaN,
    ...vals,
  };
  const done = useTask(task, taskValue[on] ?? NaN);

  const movePoint = (p: Vec2) => {
    const q: Vec2 = [clamp(round2(p[0]), domain.x), clamp(round2(p[1]), domain.y)];
    setPt(q);
    setK(0);
    setRolling(false);
  };

  const desc = bad
    ? "Could not read the expression."
    : `Surface z = ${expr}. At (${fmt(x0)}, ${fmt(y0)}) the height is ${fmt(z0)}; ∂f/∂x = ${fmt(fx)}, ∂f/∂y = ${fmt(fy)}.` +
      (cols ? ` ${n}×${n} columns hold volume ${fmt(cols.sum, 3)} (exact ≈ ${fmt(exact, 3)}).` : "") +
      (path ? ` Ball after ${Math.floor(kk)} steps at height ${fmt(loss, 3)}.` : "");

  const showSliceButtons = sliceToggle ?? slice0 !== "none";
  const fxL = useLink("fx");
  const fyL = useLink("fy");
  const zL = useLink("z");
  const gL = useLink("grad");
  const dL = useLink("dir");
  const vL = useLink("volume");

  const controls = (
    <>
      <ParamSliders params={params} values={vals} onChange={(name, v) => setVals((s) => ({ ...s, [name]: v }))} />
      {pp && !reduced && <PlayButton playing={animating} onToggle={() => setAnimating((a) => !a)} />}
      <Slider label={descent ? "start x" : "x₀"} value={x0} min={domain.x[0]} max={domain.x[1]} step={0.05} onChange={(v) => movePoint([v, y0])} format={(v) => fmt(v)} />
      <Slider label={descent ? "start y" : "y₀"} value={y0} min={domain.y[0]} max={domain.y[1]} step={0.05} onChange={(v) => movePoint([x0, v])} format={(v) => fmt(v)} />
      {direction !== undefined && <Slider label="φ" value={phi} min={0} max={360} step={5} onChange={setPhi} format={(v) => `${Math.round(v)}°`} color="var(--link-4)" />}
      {descent && (
        <>
          <Slider label="learning rate" value={lr} min={0.01} max={1.2} step={0.01} onChange={(v) => { setLr(v); setK(0); setRolling(false); }} format={(v) => fmt(v)} />
          {descent.momentum !== undefined && <Slider label="momentum β" value={beta} min={0} max={0.95} step={0.05} onChange={(v) => { setBeta(v); setK(0); setRolling(false); }} format={(v) => fmt(v)} />}
          <div className="flex flex-wrap gap-2" role="group" aria-label="Gradient descent">
            <Button onClick={() => setK((v) => Math.min(kMax, Math.floor(v) + 1))}>Step</Button>
            <PlayButton playing={rolling} onToggle={() => { if (reduced) setK(kMax); else { if (kk >= kMax) setK(0); setRolling((r) => !r); } }} />
            <Button onClick={() => { setK(0); setRolling(false); }}>Reset</Button>
          </div>
        </>
      )}
      {columns && <Slider label="n × n" value={n} min={1} max={columns.max ?? 30} onChange={(v) => { setN(v); if (f) announce(`${v} by ${v} columns: volume ${fmt(riemann2(f, region.x, region.y, v, columns.mode ?? "mid").sum, 3)}`); }} />}
      {showSliceButtons && (
        <div className="flex flex-wrap gap-2" role="group" aria-label="Slice">
          {(["none", "x", "y"] as const).map((s) => (
            <Button key={s} pressed={slice === s} onClick={() => { setSlice(s); announce(s === "none" ? "No slice" : s === "x" ? "Slicing along x: y is frozen" : "Slicing along y: x is frozen"); }}>
              {s === "none" ? "No slice" : s === "x" ? "Slice along x" : "Slice along y"}
            </Button>
          ))}
        </div>
      )}
      {gl && (
        <div className="flex flex-wrap gap-2" role="group" aria-label="Camera view">
          {(Object.keys(CAMS) as ViewName[]).map((v) => (
            <Button key={v} pressed={view === v} onClick={() => setView(v)}>
              {VIEW_LABEL[v]}
            </Button>
          ))}
          {coarse && <Button pressed={rotate} onClick={() => setRotate((r) => !r)}>✋ Rotate</Button>}
        </div>
      )}
      <p className="flex w-full flex-wrap gap-x-4 gap-y-1 font-mono text-sm tabular-nums">
        <span style={{ color: "var(--link-3)" }} className={zL.on ? "underline" : ""}>{path ? "start f" : "f"} = {fmt(z0, 3)}</span>
        {(slice !== "none" || showGrad || direction !== undefined) && (
          <>
            <span style={{ color: "var(--link-1)" }} className={fxL.on ? "underline" : ""}>∂f/∂x = {fmt(fx, 3)}</span>
            <span style={{ color: "var(--link-2)" }} className={fyL.on ? "underline" : ""}>∂f/∂y = {fmt(fy, 3)}</span>
          </>
        )}
        {showGrad && <><span style={{ color: "var(--accent)" }} className={gL.on ? "underline" : ""}>|∇f| = {fmt(gmag, 3)}</span></>}
        {direction !== undefined && <><span style={{ color: "var(--link-4)" }} className={dL.on ? "underline" : ""}>D_u f = {fmt(du, 3)}</span></>}
        {cols && (
          <>
            <span style={{ color: "var(--link-1)" }} className={vL.on ? "underline" : ""}>Σ f ΔA = {fmt(cols.sum, 4)}</span>
            <span className="text-muted"> · exact ≈ {fmt(exact, 4)}</span>
          </>
        )}
        {path && (
          <>
            <span style={{ color: "var(--accent)" }}>step {Math.floor(kk)} · f = {fmt(loss, 3)}</span>
            {path.diverged && kk >= kMax && <span className="text-bad"> · diverged!</span>}
          </>
        )}
      </p>
    </>
  );

  // map/scene props
  const mapLevels = useMemo(() => (grid ? contourLevels(zr[0], zr[1], contours ?? 8) : []), [grid, zr, contours]);

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      {bad && <p className="mb-2 text-sm text-bad">Could not read: {expr}</p>}
      <div className={map && gl !== false ? "grid gap-3 md:grid-cols-[3fr_2fr]" : ""}>
        {gl !== false && (
          <div className="h-72 w-full overflow-hidden rounded-xl bg-black sm:h-96">
            {gl && grid && f && (
              <Canvas camera={{ position: CAMS[view0], fov: 40 }} dpr={[1, 2]} aria-hidden>
                <Scene
                  f={f}
                  grid={grid}
                  domain={domain}
                  zr={zr}
                  cr={cr}
                  pt={pt}
                  slice={slice}
                  showGrad={showGrad}
                  floorContours={contours ? contourLevels(zr[0], zr[1], contours) : []}
                  phi={direction !== undefined ? phiRad : null}
                  path={path ? path.pts.slice(0, Math.floor(kk) + 1) : null}
                  ball={ball}
                  cols={cols?.cells ?? null}
                  links={{ fx: fxL.on, fy: fyL.on, grad: gL.on, dir: dL.on, vol: vL.on }}
                  onPick={movePoint}
                />
                <Rig view={view} />
                {(!coarse || rotate) && <OrbitControls makeDefault enableZoom={false} enablePan={false} />}
              </Canvas>
            )}
          </div>
        )}
        {(map || gl === false) && grid && f && (
          <div className="flex flex-col gap-2">
            {slice !== "none" && <SlicePlot f={f} domain={domain} zr={zr} pt={pt} axis={slice} on={slice === "x" ? fxL : fyL} />}
            {(slice === "none" || gl === false) && (
              <MapPanel
                f={f}
                grid={grid}
                domain={domain}
                cr={cr}
                levels={mapLevels}
                pt={pt}
                onMove={movePoint}
                slice={slice}
                showGrad={showGrad}
                phi={direction !== undefined ? phiRad : null}
                path={path ? path.pts.slice(0, Math.floor(kk) + 1) : null}
                ball={ball}
                cols={cols?.cells ?? null}
                gradOn={gL.on}
                dirOn={dL.on}
                gradProps={gL.props}
                dirProps={dL.props}
                label={descent ? "Start point" : "Point"}
              />
            )}
          </div>
        )}
      </div>
    </Frame>
  );
}

const tone = (v: number, cr: Range) => heat((v - cr[0]) / (cr[1] - cr[0] || 1));
const round2 = (v: number) => Math.round(v * 100) / 100;
const lerp2 = (a: Vec2, b: Vec2, t: number): Vec2 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];

// ---------------------------------------------------------------- 3D scene
type V3 = [number, number, number];
function useXform(domain: Dom, zr: Range) {
  return useMemo(() => {
    const s = 4 / Math.max(domain.x[1] - domain.x[0], domain.y[1] - domain.y[0]);
    const cx = (domain.x[0] + domain.x[1]) / 2;
    const cy = (domain.y[0] + domain.y[1]) / 2;
    const span = zr[1] - zr[0] || 1;
    const zs = 2.6 / span;
    const zm = (zr[0] + zr[1]) / 2;
    const lo = zr[0] - 0.35 * span;
    const hi = zr[1] + 0.35 * span;
    const T = (x: number, y: number, z: number): V3 => [(x - cx) * s, (Math.min(hi, Math.max(lo, Number.isFinite(z) ? z : lo)) - zm) * zs, -(y - cy) * s];
    const floor = (zr[0] - zm) * zs - 0.25;
    const inv = (p: THREE.Vector3): Vec2 => [p.x / s + cx, -p.z / s + cy];
    return { T, floor, s, zs, inv };
  }, [domain, zr]);
}

function Rig({ view }: { view: ViewName }) {
  const { camera, controls } = useThree();
  const reduced = useReducedMotion();
  const target = useMemo(() => new THREE.Vector3(...CAMS[view]), [view]);
  const moving = useRef(false);
  useEffect(() => {
    moving.current = true;
  }, [view]);
  useFrame(() => {
    if (!moving.current) return;
    camera.position.lerp(target, reduced ? 1 : 0.08);
    camera.lookAt(0, 0, 0);
    (controls as unknown as { update?: () => void } | null)?.update?.();
    if (camera.position.distanceTo(target) < 0.01) moving.current = false;
  });
  return null;
}

type SceneProps = {
  f: Fn2;
  grid: ReturnType<typeof sampleGrid>;
  domain: Dom;
  zr: Range;
  cr: Range;
  pt: Vec2;
  slice: "none" | "x" | "y";
  showGrad: boolean;
  floorContours: number[];
  phi: number | null;
  path: Vec2[] | null;
  ball: Vec2 | null;
  cols: Column[] | null;
  links: { fx: boolean; fy: boolean; grad: boolean; dir: boolean; vol: boolean };
  onPick: (p: Vec2) => void;
};

function Scene({ f, grid, domain, zr, cr, pt, slice, showGrad, floorContours, phi, path, ball, cols, links, onPick }: SceneProps) {
  const X = useXform(domain, zr);
  const { T, floor } = X;

  const geo = useMemo(() => {
    const { n, values } = grid;
    const N = (n + 1) * (n + 1);
    const pos = new Float32Array(N * 3);
    const col = new Float32Array(N * 3);
    for (let j = 0; j <= n; j++)
      for (let i = 0; i <= n; i++) {
        const k = j * (n + 1) + i;
        const x = domain.x[0] + ((domain.x[1] - domain.x[0]) * i) / n;
        const y = domain.y[0] + ((domain.y[1] - domain.y[0]) * j) / n;
        const z = values[k];
        pos.set(T(x, y, z), k * 3);
        col.set(tone(z, cr), k * 3);
      }
    const idx: number[] = [];
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        const a = j * (n + 1) + i;
        const b = a + 1;
        const c = a + n + 1;
        const d = c + 1;
        if ([a, b, c, d].some((q) => Number.isNaN(values[q]))) continue;
        idx.push(a, c, b, b, c, d);
      }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    // wire lines every few cells
    const every = Math.max(1, Math.round(n / 12));
    const lines: number[] = [];
    for (let j = 0; j <= n; j += every)
      for (let i = 0; i < n; i++) lines.push(...pos.slice((j * (n + 1) + i) * 3, (j * (n + 1) + i) * 3 + 3), ...pos.slice((j * (n + 1) + i + 1) * 3, (j * (n + 1) + i + 1) * 3 + 3));
    for (let i = 0; i <= n; i += every)
      for (let j = 0; j < n; j++) lines.push(...pos.slice((j * (n + 1) + i) * 3, (j * (n + 1) + i) * 3 + 3), ...pos.slice(((j + 1) * (n + 1) + i) * 3, ((j + 1) * (n + 1) + i) * 3 + 3));
    const lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(lines), 3));
    return { g, lg };
  }, [grid, domain, cr, T]);
  useEffect(() => () => { geo.g.dispose(); geo.lg.dispose(); }, [geo]);

  // floor: outline, axes, contours, gradient arrows
  const floorGeo = useMemo(() => {
    const segs: number[] = [];
    const colors: number[] = [];
    const F = (x: number, y: number): V3 => { const p = T(x, y, 0); return [p[0], floor, p[2]]; };
    const push = (a: V3, b: V3, c: [number, number, number]) => { segs.push(...a, ...b); colors.push(...c, ...c); };
    for (const lv of floorContours) {
      const c = tone(lv, cr);
      for (const [x1, y1, x2, y2] of contourSegments(grid, domain.x, domain.y, lv)) push(F(x1, y1), F(x2, y2), c);
    }
    if (showGrad) {
      const m = 9;
      const gs: [number, number, number, number][] = [];
      let max = 0;
      for (let j = 0; j < m; j++)
        for (let i = 0; i < m; i++) {
          const x = domain.x[0] + ((i + 0.5) * (domain.x[1] - domain.x[0])) / m;
          const y = domain.y[0] + ((j + 0.5) * (domain.y[1] - domain.y[0])) / m;
          const [gx, gy] = gradient(f, x, y);
          if (Number.isFinite(gx) && Number.isFinite(gy)) { gs.push([x, y, gx, gy]); max = Math.max(max, Math.hypot(gx, gy)); }
        }
      const cell = ((domain.x[1] - domain.x[0]) / m) * 0.8;
      const grey: [number, number, number] = [0.55, 0.55, 0.55];
      for (const [x, y, gx, gy] of gs) {
        const L = (Math.hypot(gx, gy) / (max || 1)) * cell;
        if (L < 1e-3) continue;
        const ux = gx / Math.hypot(gx, gy);
        const uy = gy / Math.hypot(gx, gy);
        const ex = x + ux * L;
        const ey = y + uy * L;
        const h = Math.min(L * 0.4, cell * 0.3);
        push(F(x, y), F(ex, ey), grey);
        push(F(ex, ey), F(ex - h * (ux * 0.9 - uy * 0.5), ey - h * (uy * 0.9 + ux * 0.5)), grey);
        push(F(ex, ey), F(ex - h * (ux * 0.9 + uy * 0.5), ey - h * (uy * 0.9 - ux * 0.5)), grey);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(segs), 3));
    g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
    return g;
  }, [floorContours, grid, domain, T, floor, cr, showGrad, f]);
  useEffect(() => () => floorGeo.dispose(), [floorGeo]);

  const [x0, y0] = pt;
  const z0 = f(x0, y0);
  const P = T(x0, y0, z0);
  const lift = (p: V3): V3 => [p[0], p[1] + 0.02, p[2]];
  const [gx, gy] = gradient(f, x0, y0);
  const corners: V3[] = [T(domain.x[0], domain.y[0], 0), T(domain.x[1], domain.y[0], 0), T(domain.x[1], domain.y[1], 0), T(domain.x[0], domain.y[1], 0)].map((p) => [p[0], floor, p[2]]);
  const top = T(0, 0, zr[1])[1] + 0.3;
  const o = T(clamp(0, domain.x), clamp(0, domain.y), 0);
  const ox = T(domain.x[1], clamp(0, domain.y), 0);
  const oy = T(clamp(0, domain.x), domain.y[1], 0);

  // slice
  let sliceEls: React.ReactNode = null;
  if (slice !== "none") {
    const isX = slice === "x";
    const color = isX ? HEX[1] : HEX[2];
    const on = isX ? links.fx : links.fy;
    const pts: V3[] = [];
    for (let i = 0; i <= 120; i++) {
      const t = isX ? domain.x[0] + ((domain.x[1] - domain.x[0]) * i) / 120 : domain.y[0] + ((domain.y[1] - domain.y[0]) * i) / 120;
      pts.push(lift(isX ? T(t, y0, f(t, y0)) : T(x0, t, f(x0, t))));
    }
    const slope = isX ? gx : gy;
    const d = (isX ? domain.x[1] - domain.x[0] : domain.y[1] - domain.y[0]) * 0.18;
    const a = isX ? T(x0 - d, y0, z0 - d * slope) : T(x0, y0 - d, z0 - d * slope);
    const b = isX ? T(x0 + d, y0, z0 + d * slope) : T(x0, y0 + d, z0 + d * slope);
    const c1 = isX ? T(domain.x[0], y0, 0) : T(x0, domain.y[0], 0);
    const c2 = isX ? T(domain.x[1], y0, 0) : T(x0, domain.y[1], 0);
    const w = Math.hypot(c2[0] - c1[0], c2[2] - c1[2]);
    sliceEls = (
      <>
        <mesh position={[(c1[0] + c2[0]) / 2, (floor + top) / 2, (c1[2] + c2[2]) / 2]} rotation={[0, isX ? 0 : Math.PI / 2, 0]}>
          <planeGeometry args={[w, top - floor]} />
          <meshBasicMaterial color={color} transparent opacity={0.16} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
        <Line points={pts} color={color} lineWidth={on ? 5 : 3} />
        <Line points={[a, b]} color={HEX[5]} lineWidth={on ? 5 : 3} />
      </>
    );
  }

  // gradient & direction at the point
  let gradEls: React.ReactNode = null;
  if (showGrad && Math.hypot(gx, gy) > 1e-6) {
    const g = Math.hypot(gx, gy);
    const d = (domain.x[1] - domain.x[0]) * 0.16;
    const ux = gx / g;
    const uy = gy / g;
    const fp = T(x0, y0, 0);
    const fe = T(x0 + ux * d, y0 + uy * d, 0);
    gradEls = (
      <>
        <Line points={[[fp[0], floor + 0.01, fp[2]], [fe[0], floor + 0.01, fe[2]]]} color={HEX[5]} lineWidth={links.grad ? 6 : 4} />
        <Line points={[lift(P), lift(T(x0 + ux * d, y0 + uy * d, z0 + g * d))]} color={HEX[5]} lineWidth={links.grad ? 6 : 4} />
        <mesh position={lift(T(x0 + ux * d, y0 + uy * d, z0 + g * d))}>
          <sphereGeometry args={[0.05, 12, 12]} />
          <meshBasicMaterial color={HEX[5]} />
        </mesh>
      </>
    );
  }
  let dirEls: React.ReactNode = null;
  if (phi !== null) {
    const d = (domain.x[1] - domain.x[0]) * 0.16;
    const ux = Math.cos(phi);
    const uy = Math.sin(phi);
    const D = directional(f, x0, y0, phi);
    const fp = T(x0, y0, 0);
    const fe = T(x0 + ux * d, y0 + uy * d, 0);
    dirEls = (
      <>
        <Line points={[[fp[0], floor + 0.02, fp[2]], [fe[0], floor + 0.02, fe[2]]]} color={HEX[4]} lineWidth={links.dir ? 6 : 4} />
        <Line points={[lift(T(x0 - ux * d, y0 - uy * d, z0 - D * d)), lift(T(x0 + ux * d, y0 + uy * d, z0 + D * d))]} color={HEX[4]} lineWidth={links.dir ? 6 : 3} />
      </>
    );
  }

  return (
    <>
      <ambientLight intensity={0.75} />
      <directionalLight position={[3, 6, 4]} intensity={1.8} />
      <mesh geometry={geo.g} onClick={(e: ThreeEvent<MouseEvent>) => { if (e.delta < 6) { e.stopPropagation(); onPick(X.inv(e.point)); } }}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.85} metalness={0} transparent={!!cols} opacity={cols ? 0.35 : 1} depthWrite={!cols} />
      </mesh>
      <lineSegments geometry={geo.lg}>
        <lineBasicMaterial color="#000000" transparent opacity={cols ? 0.15 : 0.35} />
      </lineSegments>
      <Line points={[...corners, corners[0]]} color={HEX.line} lineWidth={1} />
      <Line points={[[o[0], floor, o[2]], [ox[0], floor, ox[2]]]} color={HEX.muted} lineWidth={1.5} />
      <Line points={[[o[0], floor, o[2]], [oy[0], floor, oy[2]]]} color={HEX.muted} lineWidth={1.5} />
      <Line points={[[o[0], floor, o[2]], [o[0], top, o[2]]]} color={HEX.muted} lineWidth={1.5} />
      <Label at={[ox[0] + 0.2, floor, ox[2]]}>x</Label>
      <Label at={[oy[0], floor, oy[2] - 0.2]}>y</Label>
      <Label at={[o[0], top + 0.15, o[2]]}>z</Label>
      <lineSegments geometry={floorGeo}>
        <lineBasicMaterial vertexColors />
      </lineSegments>
      {sliceEls}
      {gradEls}
      {dirEls}
      {cols && <Columns cells={cols} T={T} cr={cr} on={links.vol} />}
      {path && path.length > 1 && <Line points={path.map(([x, y]) => lift(T(x, y, f(x, y))))} color={HEX[5]} lineWidth={2.5} />}
      {ball ? (
        <mesh position={(() => { const b = T(ball[0], ball[1], f(ball[0], ball[1])); return [b[0], b[1] + 0.09, b[2]] as V3; })()}>
          <sphereGeometry args={[0.09, 20, 20]} />
          <meshStandardMaterial color={HEX[5]} emissive={HEX[5]} emissiveIntensity={0.4} />
        </mesh>
      ) : null}
      <mesh position={lift(P)}>
        <sphereGeometry args={[ball ? 0.05 : 0.07, 20, 20]} />
        <meshBasicMaterial color={HEX.ink} />
      </mesh>
      <Line points={[P, [P[0], floor, P[2]]]} color={HEX.ink} lineWidth={1} dashed dashSize={0.06} gapSize={0.05} transparent opacity={0.6} />
    </>
  );
}

/** Small italic axis label as a canvas-texture sprite (no DOM overlay). */
function Label({ at, children }: { at: V3; children: string }) {
  const tex = useMemo(() => {
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d");
    if (g) {
      g.fillStyle = "#bbbbbb";
      g.font = "italic 44px Georgia, serif";
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillText(children, 32, 34);
    }
    return new THREE.CanvasTexture(c);
  }, [children]);
  useEffect(() => () => tex.dispose(), [tex]);
  return (
    <sprite position={at} scale={[0.3, 0.3, 1]}>
      <spriteMaterial map={tex} transparent depthWrite={false} />
    </sprite>
  );
}

function Columns({ cells, T, cr, on }: { cells: Column[]; T: (x: number, y: number, z: number) => V3; cr: Range; on: boolean }) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const base = T(0, 0, 0)[1];
  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const mat = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const c = new THREE.Color();
    cells.forEach((cell, i) => {
      const a = T(cell.x, cell.y, 0);
      const b = T(cell.x + cell.w, cell.y + cell.h, cell.z);
      const h = b[1] - base;
      const w = Math.abs(b[0] - a[0]);
      const d = Math.abs(b[2] - a[2]);
      mat.compose(new THREE.Vector3((a[0] + b[0]) / 2, base + h / 2, (a[2] + b[2]) / 2), q, new THREE.Vector3(w * 0.94, Math.max(1e-3, Math.abs(h)), d * 0.94));
      m.setMatrixAt(i, mat);
      const [r, g, bl] = tone(cell.z, cr);
      m.setColorAt(i, c.setRGB(r, g, bl));
    });
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
  }, [cells, T, cr, base]);
  return (
    <instancedMesh key={cells.length} ref={ref} args={[undefined, undefined, cells.length]}>
      <boxGeometry />
      <meshStandardMaterial roughness={0.7} emissive={on ? HEX[1] : "#000000"} emissiveIntensity={on ? 0.35 : 0} />
    </instancedMesh>
  );
}

// ---------------------------------------------------------------- 2D panels
const W = 320;

function MapPanel({
  f,
  grid,
  domain,
  cr,
  levels,
  pt,
  onMove,
  slice,
  showGrad,
  phi,
  path,
  ball,
  cols,
  gradOn,
  dirOn,
  gradProps,
  dirProps,
  label,
}: {
  f: Fn2;
  grid: ReturnType<typeof sampleGrid>;
  domain: Dom;
  cr: Range;
  levels: number[];
  pt: Vec2;
  onMove: (p: Vec2) => void;
  slice: "none" | "x" | "y";
  showGrad: boolean;
  phi: number | null;
  path: Vec2[] | null;
  ball: Vec2 | null;
  cols: Column[] | null;
  gradOn: boolean;
  dirOn: boolean;
  gradProps: object;
  dirProps: object;
  label: string;
}) {
  const H = Math.round((W * (domain.y[1] - domain.y[0])) / (domain.x[1] - domain.x[0]));
  const S = svgScale(domain.x, domain.y, W, H);
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef(false);
  const img = useMemo(() => {
    const { n, values } = grid;
    const c = document.createElement("canvas");
    c.width = n + 1;
    c.height = n + 1;
    const ctx = c.getContext("2d");
    if (!ctx) return "";
    const id = ctx.createImageData(n + 1, n + 1);
    for (let j = 0; j <= n; j++)
      for (let i = 0; i <= n; i++) {
        const [r, g, b] = tone(values[j * (n + 1) + i], cr);
        const o = ((n - j) * (n + 1) + i) * 4;
        id.data.set([r * 255, g * 255, b * 255, Number.isNaN(values[j * (n + 1) + i]) ? 0 : 255], o);
      }
    ctx.putImageData(id, 0, 0);
    return c.toDataURL();
  }, [grid, cr]);
  const segs = useMemo(() => levels.map((lv) => ({ lv, s: contourSegments(grid, domain.x, domain.y, lv) })), [levels, grid, domain]);
  const arrows = useMemo(() => {
    if (!showGrad) return [];
    const m = 9;
    const out: [number, number, number, number][] = [];
    let max = 0;
    for (let j = 0; j < m; j++)
      for (let i = 0; i < m; i++) {
        const x = domain.x[0] + ((i + 0.5) * (domain.x[1] - domain.x[0])) / m;
        const y = domain.y[0] + ((j + 0.5) * (domain.y[1] - domain.y[0])) / m;
        const [gx, gy] = gradient(f, x, y);
        if (Number.isFinite(gx + gy)) { out.push([x, y, gx, gy]); max = Math.max(max, Math.hypot(gx, gy)); }
      }
    const cell = (W / m) * 0.8;
    return out.map(([x, y, gx, gy]) => {
      const L = (Math.hypot(gx, gy) / (max || 1)) * cell;
      const g = Math.hypot(gx, gy) || 1;
      return [S.X(x), S.Y(y), S.X(x) + (gx / g) * L, S.Y(y) - (gy / g) * L] as const;
    });
  }, [showGrad, f, domain, S]);

  const at = (e: React.PointerEvent) => {
    if (!svg.current) return;
    const [px, py] = svgPoint(svg.current, e);
    onMove([S.invX(px), S.invY(py)]);
  };
  const [x0, y0] = pt;
  const [gx, gy] = gradient(f, x0, y0);
  const g = Math.hypot(gx, gy);
  const R = 46;
  return (
    <svg
      ref={svg}
      viewBox={`0 0 ${W} ${H}`}
      className="w-full touch-none select-none rounded-xl border border-line"
      onPointerDown={(e) => { drag.current = true; (e.target as Element).setPointerCapture?.(e.pointerId); at(e); }}
      onPointerMove={(e) => drag.current && at(e)}
      onPointerUp={() => (drag.current = false)}
      role="group"
      aria-label="Contour map seen from above"
    >
      {img && <image href={img} x={0} y={0} width={W} height={H} preserveAspectRatio="none" opacity={0.5} />}
      {cols?.map((c, i) => (
        <rect key={i} x={S.X(c.x)} y={S.Y(c.y + c.h)} width={c.w * S.sx} height={c.h * S.sy} fill="none" stroke="var(--link-1)" strokeOpacity={0.6} strokeWidth={1} />
      ))}
      {segs.map(({ lv, s }) => (
        <path key={lv} d={s.map(([a, b, c, d]) => `M${S.X(a).toFixed(1)} ${S.Y(b).toFixed(1)}L${S.X(c).toFixed(1)} ${S.Y(d).toFixed(1)}`).join("")} stroke={`rgb(${tone(lv, cr).map((v) => Math.round(v * 200)).join(",")})`} strokeWidth={1.4} fill="none" />
      ))}
      {domain.y[0] < 0 && domain.y[1] > 0 && <line x1={0} x2={W} y1={S.Y(0)} y2={S.Y(0)} stroke="var(--muted)" strokeWidth={0.8} />}
      {domain.x[0] < 0 && domain.x[1] > 0 && <line y1={0} y2={H} x1={S.X(0)} x2={S.X(0)} stroke="var(--muted)" strokeWidth={0.8} />}
      {arrows.map(([a, b, c, d], i) => (
        <Arrow key={i} x1={a} y1={b} x2={c} y2={d} color="var(--ink)" width={1.2} head={4} opacity={0.55} />
      ))}
      {slice === "x" && <line x1={0} x2={W} y1={S.Y(y0)} y2={S.Y(y0)} stroke="var(--link-1)" strokeWidth={2} strokeDasharray="6 4" />}
      {slice === "y" && <line y1={0} y2={H} x1={S.X(x0)} x2={S.X(x0)} stroke="var(--link-2)" strokeWidth={2} strokeDasharray="6 4" />}
      {path && path.length > 1 && <polyline points={path.map(([x, y]) => `${S.X(x)},${S.Y(y)}`).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={2} />}
      {path?.map(([x, y], i) => <circle key={i} cx={S.X(x)} cy={S.Y(y)} r={2} fill="var(--accent)" />)}
      {showGrad && g > 1e-6 && (
        <Arrow x1={S.X(x0)} y1={S.Y(y0)} x2={S.X(x0) + (gx / g) * R} y2={S.Y(y0) - (gy / g) * R} color="var(--accent)" width={gradOn ? 5 : 3} {...gradProps} />
      )}
      {phi !== null && (
        <Arrow x1={S.X(x0)} y1={S.Y(y0)} x2={S.X(x0) + Math.cos(phi) * R * 0.8} y2={S.Y(y0) - Math.sin(phi) * R * 0.8} color="var(--link-4)" width={dirOn ? 5 : 3} {...dirProps} />
      )}
      {ball && <circle cx={S.X(ball[0])} cy={S.Y(ball[1])} r={7} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />}
      <circle
        cx={S.X(x0)}
        cy={S.Y(y0)}
        r={8}
        fill="var(--ink)"
        stroke="var(--surface)"
        strokeWidth={2}
        tabIndex={0}
        role="slider"
        aria-label={`${label} (x, y) — arrow keys move it`}
        aria-valuemin={domain.x[0]}
        aria-valuemax={domain.x[1]}
        aria-valuenow={x0}
        aria-valuetext={`x ${fmt(x0)}, y ${fmt(y0)}, height ${fmt(f(x0, y0))}`}
        onKeyDown={arrowKeys(0.1, (dx, dy) => onMove([x0 + dx, y0 + dy]))}
        className="cursor-grab outline-none focus-visible:stroke-[var(--accent)]"
      />
      <text x={W - 6} y={H - 6} textAnchor="end" fontSize={12} fill="var(--muted)" fontStyle="italic">x →</text>
      <text x={6} y={14} fontSize={12} fill="var(--muted)" fontStyle="italic">↑ y</text>
    </svg>
  );
}

function SlicePlot({ f, domain, zr, pt, axis, on }: { f: Fn2; domain: Dom; zr: Range; pt: Vec2; axis: "x" | "y"; on: { on: boolean; props: object } }) {
  const H = 220;
  const clip = useId();
  const span = zr[1] - zr[0] || 1;
  const tr = axis === "x" ? domain.x : domain.y;
  const S = svgScale(tr, [zr[0] - 0.15 * span, zr[1] + 0.15 * span], W, H, 14);
  const [x0, y0] = pt;
  const g = (t: number) => (axis === "x" ? f(t, y0) : f(x0, t));
  const t0 = axis === "x" ? x0 : y0;
  const z0 = g(t0);
  const slope = axis === "x" ? gradient(f, x0, y0)[0] : gradient(f, x0, y0)[1];
  const color = axis === "x" ? "var(--link-1)" : "var(--link-2)";
  const pts: string[] = [];
  for (let i = 0; i <= 160; i++) {
    const t = tr[0] + ((tr[1] - tr[0]) * i) / 160;
    const z = g(t);
    if (Number.isFinite(z)) pts.push(`${S.X(t).toFixed(1)},${S.Y(Math.max(zr[0] - 0.4 * span, Math.min(zr[1] + 0.4 * span, z))).toFixed(1)}`);
  }
  const d = (tr[1] - tr[0]) * 0.22;
  const run = (tr[1] - tr[0]) * 0.15;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl border border-line" role="group" aria-label={`Cross-section z = f(${axis === "x" ? `x, ${fmt(y0)}` : `${fmt(x0)}, y`}); slope ${fmt(slope)} at ${axis} = ${fmt(t0)}`}>
      <defs>
        <clipPath id={clip}>
          <rect x={0} y={0} width={W} height={H} />
        </clipPath>
      </defs>
      {zr[0] < 0 && zr[1] > 0 && <line x1={0} x2={W} y1={S.Y(0)} y2={S.Y(0)} stroke="var(--line)" />}
      {tr[0] < 0 && tr[1] > 0 && <line y1={0} y2={H} x1={S.X(0)} x2={S.X(0)} stroke="var(--line)" />}
      <g clipPath={`url(#${clip})`}>
        <polyline points={pts.join(" ")} fill="none" stroke={color} strokeWidth={on.on ? 4 : 2.5} {...on.props} />
        <line x1={S.X(t0 - d)} y1={S.Y(z0 - d * slope)} x2={S.X(t0 + d)} y2={S.Y(z0 + d * slope)} stroke="var(--accent)" strokeWidth={on.on ? 4 : 2.5} />
        <path d={`M${S.X(t0)} ${S.Y(z0)}H${S.X(t0 + run)}V${S.Y(z0 + run * slope)}`} fill="none" stroke="var(--muted)" strokeDasharray="3 3" />
      </g>
      <circle cx={S.X(t0)} cy={S.Y(z0)} r={6} fill="var(--ink)" stroke="var(--surface)" strokeWidth={2} />
      <text x={10} y={18} fontSize={13} fill={color} fontFamily="ui-monospace, monospace">
        slope ∂f/∂{axis} = {fmt(slope, 2)}
      </text>
      <text x={W - 8} y={H - 8} textAnchor="end" fontSize={12} fill="var(--muted)" fontStyle="italic">
        {axis} → ({axis === "x" ? `y = ${fmt(y0)}` : `x = ${fmt(x0)}`} frozen)
      </text>
    </svg>
  );
}

export const demo: Surface3DProps = {
  expr: "a*x^2 - y^2",
  params: [{ name: "a", min: -1, max: 2, value: 1, step: 0.1 }],
  slice: "x",
  gradient: true,
  contours: 8,
};
