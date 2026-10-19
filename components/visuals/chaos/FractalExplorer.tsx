"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { svgPoint } from "../multivar/common";
import { PALETTES, makeLut, useFractalCanvas, useThemeRGB, type PaletteName } from "./fractalCanvas";
import { escapeCount, orbit, type FractalSpec } from "@/lib/math/chaos";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const W = 400;
const H = 300;
type C = [number, number];
type View = { cx: number; cy: number; scale: number };
type Tool = "pick" | "zoom" | "pan";
const M_HOME: View = { cx: -0.6, cy: 0, scale: 3.2 / W };
const J_HOME: View = { cx: 0, cy: 0, scale: 3.6 / W };
const PRESETS: { label: string; c: C }[] = [
  { label: "Rabbit", c: [-0.123, 0.745] },
  { label: "Basilica", c: [-1, 0] },
  { label: "Dendrite", c: [0, 1] },
  { label: "Siegel disc", c: [-0.391, -0.587] },
  { label: "Dust", c: [0.3, 0.6] },
];

const cstr = ([a, b]: C) => `${fmt(a, 3)} ${b < 0 ? "−" : "+"} ${fmt(Math.abs(b), 3)}i`;
const toPlane = (v: View, px: number, py: number): C => [v.cx + (px - W / 2) * v.scale, v.cy - (py - H / 2) * v.scale];
const toPx = (v: View, [a, b]: C): C => [W / 2 + (a - v.cx) / v.scale, H / 2 - (b - v.cy) / v.scale];
const zoomAt = (v: View, p: C, k: number): View => {
  const [px, py] = toPx(v, p);
  const s = v.scale / k;
  return { cx: p[0] - (px - W / 2) * s, cy: p[1] + (py - H / 2) * s, scale: s };
};
/** Keep a plane point inside the view, panning if it leaves (with a margin). */
const follow = (v: View, p: C): View => {
  const [px, py] = toPx(v, p);
  const m = 20;
  const dx = px < m ? px - m : px > W - m ? px - (W - m) : 0;
  const dy = py < m ? py - m : py > H - m ? py - (H - m) : 0;
  return dx || dy ? { ...v, cx: v.cx + dx * v.scale, cy: v.cy - dy * v.scale } : v;
};

export type FractalExplorerProps = {
  /** Which panels: the Mandelbrot set (pick c), the Julia set of c, or both side by side (default). */
  show?: "both" | "mandelbrot" | "julia";
  /** Initial c = [re, im] (Julia parameter, and the Mandelbrot probe). */
  c?: C;
  /** Initial Julia probe z₀ = [re, im] (start of the drawn orbit). */
  z0?: C;
  /** Initial Mandelbrot view centre [re, im] and magnification (1 = whole set). */
  center?: C;
  zoom?: number;
  /** Iteration cap (20–1000, default 150). */
  maxIter?: number;
  palette?: PaletteName;
  /** Draw the orbits 0, c, c²+c, … (Mandelbrot) and z₀, z₁, … (Julia). Default true. */
  orbits?: boolean;
  /** What a click does on a panel: pick the point (default), zoom in, or pan. */
  tool?: Tool;
  title?: string;
  /**
   * Visual exercise. `on`: "inside" (1 if c's orbit of 0 stays bounded for maxIter steps, else 0),
   * "escape" (steps before c's orbit escapes), "zescape" (same for the Julia probe z₀), "zoom" (Mandelbrot
   * magnification), "re" / "im" (of c), "iter" (iteration cap).
   */
  task?: TaskSpec & { on?: "inside" | "escape" | "zescape" | "zoom" | "re" | "im" | "iter" };
};

/**
 * FractalExplorer — the Mandelbrot set and the Julia set of c, side by side, computed progressively in a
 * Web Worker (coarse blocks first; main-thread fallback). Click (or drag) on the Mandelbrot set to pick c and the
 * Julia panel redraws for that c; on the Julia panel click to place the probe z₀. Tools: pick / zoom (Shift-click
 * zooms out) / pan (drag); double-click always zooms in. Keyboard on a focused panel: arrows move the marker
 * (Shift = faster; the view follows), + / − zoom at the marker, 0 resets. Sliders: iterations, Re c, Im c;
 * palettes use theme colours. Links: "c" (5 accent: c and the Mandelbrot panel), "z" (1 blue: z₀ and its orbit),
 * "orbit" (2 green: the orbit of 0), "escape" (3 yellow: the circle |z| = 2).
 */
export function FractalExplorer({
  show = "both",
  c: c0 = [-0.123, 0.745],
  z0: z00 = [0.3, 0.2],
  center,
  zoom = 1,
  maxIter: it0 = 150,
  palette: pal0 = "ember",
  orbits: orb0 = true,
  tool: tool0 = "pick",
  title = "Mandelbrot & Julia explorer",
  task,
}: FractalExplorerProps) {
  const announce = useAnnounce();
  const theme = useThemeRGB();
  const [c, setC] = useState<C>(c0);
  const [z0, setZ0] = useState<C>(z00);
  const mStart = useMemo<View>(() => (center ? { cx: center[0], cy: center[1], scale: M_HOME.scale / zoom } : { ...M_HOME, scale: M_HOME.scale / zoom }), [center, zoom]);
  const [mView, setMView] = useState<View>(mStart);
  const [jView, setJView] = useState<View>(J_HOME);
  const [maxIter, setMaxIter] = useState(it0);
  const [palette, setPalette] = useState<PaletteName>(pal0);
  const [showOrbits, setShowOrbits] = useState(orb0);
  const [tool, setTool] = useState<Tool>(tool0);
  const lut = useMemo(() => makeLut(palette, theme), [palette, theme]);

  const cEsc = escapeCount(0, 0, c[0], c[1], maxIter);
  const inside = cEsc >= maxIter;
  const zEsc = escapeCount(z0[0], z0[1], c[0], c[1], maxIter);
  const zInside = zEsc >= maxIter;
  const mag = M_HOME.scale / mView.scale;

  const on = task?.on ?? "inside";
  const tv: Record<string, number> = { inside: inside ? 1 : 0, escape: cEsc, zescape: zEsc, zoom: mag, re: c[0], im: c[1], iter: maxIter };
  const done = useTask(task, tv[on] ?? NaN);

  const sayC = (p: C) => {
    const n = escapeCount(0, 0, p[0], p[1], maxIter);
    announce(n >= maxIter ? `c = ${cstr(p)} is in the Mandelbrot set: its Julia set is connected.` : `c = ${cstr(p)} escapes after ${n} steps: its Julia set is dust.`);
  };
  const sayZ = (p: C) => {
    const n = escapeCount(p[0], p[1], c[0], c[1], maxIter);
    announce(n >= maxIter ? `z₀ = ${cstr(p)} stays bounded: it is in the filled Julia set.` : `z₀ = ${cstr(p)} escapes after ${n} steps.`);
  };

  const desc =
    `c = ${cstr(c)}: the orbit of 0 ${inside ? `stays bounded for ${maxIter} steps, so c is in the Mandelbrot set and its Julia set is connected` : `escapes after ${cEsc} steps, so c is outside the Mandelbrot set and its Julia set is disconnected dust`}. ` +
    `Probe z₀ = ${cstr(z0)} ${zInside ? "stays bounded" : `escapes after ${zEsc} steps`}. Mandelbrot zoom ×${fmt(mag, 1)}, ${maxIter} iterations.`;

  const controls = (
    <>
      <div className="flex flex-wrap gap-2" role="group" aria-label="Click tool">
        {(["pick", "zoom", "pan"] as Tool[]).map((t) => (
          <Button key={t} pressed={tool === t} onClick={() => setTool(t)}>
            {t === "pick" ? "Click picks point" : t === "zoom" ? "Click zooms" : "Drag pans"}
          </Button>
        ))}
      </div>
      <Slider label="iterations" value={maxIter} min={20} max={1000} step={10} onChange={setMaxIter} />
      <Slider label="Re c" value={c[0]} min={-2} max={1} step={0.005} onChange={(v) => setC([v, c[1]])} format={(v) => fmt(v, 3)} color="var(--link-5)" />
      <Slider label="Im c" value={c[1]} min={-1.5} max={1.5} step={0.005} onChange={(v) => setC([c[0], v])} format={(v) => fmt(v, 3)} color="var(--link-5)" />
      <div className="flex flex-wrap gap-2" role="group" aria-label="Famous values of c">
        {PRESETS.map((p) => (
          <Button key={p.label} pressed={p.c[0] === c[0] && p.c[1] === c[1]} onClick={() => { setC(p.c); setJView(J_HOME); sayC(p.c); }}>
            {p.label}
          </Button>
        ))}
      </div>
      <div className="flex flex-wrap gap-2" role="group" aria-label="Palette">
        {(Object.keys(PALETTES) as PaletteName[]).map((p) => (
          <Button key={p} pressed={palette === p} onClick={() => setPalette(p)}>
            {PALETTES[p]}
          </Button>
        ))}
        <Button pressed={showOrbits} onClick={() => setShowOrbits((o) => !o)}>
          Orbits
        </Button>
      </div>
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <div className={`grid gap-3 ${show === "both" ? "sm:grid-cols-2" : "mx-auto w-full max-w-xl"}`}>
        {show !== "julia" && (
          <Panel
            kind="mandelbrot"
            label={`Mandelbrot set · c = ${cstr(c)} · ×${fmt(mag, 1)}`}
            view={mView}
            setView={setMView}
            home={mStart}
            spec={{ kind: "mandelbrot", ...mView, w: W, h: H, maxIter, c }}
            lut={lut}
            marker={c}
            markerLink="c"
            markerColor="var(--link-5)"
            orbit={showOrbits ? orbit([0, 0], c, 60) : null}
            orbitLink="orbit"
            orbitColor="var(--link-2)"
            tool={tool}
            onMove={setC}
            onCommit={(p) => { if (show === "both") setJView(J_HOME); sayC(p); }}
            onZoom={(v) => announce(`Mandelbrot zoom ×${fmt(M_HOME.scale / v.scale, 1)}`)}
            status={inside ? `orbit of 0 stays bounded → c is in the set` : `orbit of 0 escapes after ${cEsc} steps`}
          />
        )}
        {show !== "mandelbrot" && (
          <Panel
            kind="julia"
            label={`Julia set of c = ${cstr(c)}`}
            view={jView}
            setView={setJView}
            home={J_HOME}
            spec={{ kind: "julia", ...jView, w: W, h: H, maxIter, c }}
            lut={lut}
            marker={z0}
            markerLink="z"
            markerColor="var(--link-1)"
            orbit={showOrbits ? orbit(z0, c, 60) : null}
            orbitLink="z"
            orbitColor="var(--link-1)"
            tool={tool}
            onMove={setZ0}
            onCommit={sayZ}
            onZoom={(v) => announce(`Julia zoom ×${fmt(J_HOME.scale / v.scale, 1)}`)}
            status={zInside ? `z₀ = ${cstr(z0)} stays bounded` : `z₀ = ${cstr(z0)} escapes after ${zEsc} steps`}
          />
        )}
      </div>
    </Frame>
  );
}

function Panel({
  kind,
  label,
  view,
  setView,
  home,
  spec,
  lut,
  marker,
  markerLink,
  markerColor,
  orbit: orb,
  orbitLink,
  orbitColor,
  tool,
  onMove,
  onCommit,
  onZoom,
  status,
}: {
  kind: "mandelbrot" | "julia";
  label: string;
  view: View;
  setView: (v: View) => void;
  home: View;
  spec: FractalSpec;
  lut: ReturnType<typeof makeLut>;
  marker: C;
  markerLink: string;
  markerColor: string;
  orbit: C[] | null;
  orbitLink: string;
  orbitColor: string;
  tool: Tool;
  onMove: (p: C) => void;
  onCommit: (p: C) => void;
  onZoom: (v: View) => void;
  status: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const progress = useFractalCanvas(canvas, spec, lut);
  const drag = useRef<{ x: number; y: number; moved: boolean; view: View } | null>(null);
  const mL = useLink(markerLink);
  const oL = useLink(orbitLink);
  const eL = useLink("escape");
  const cL = useLink(kind === "mandelbrot" ? "c" : undefined);

  const zoomTo = (v: View) => {
    setView(v);
    onZoom(v);
  };
  const pt = (e: React.PointerEvent<SVGSVGElement> | React.MouseEvent<SVGSVGElement>) => svgPoint(e.currentTarget, e);

  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const [x, y] = pt(e);
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { x, y, moved: false, view };
  };
  const onMoveP = (e: React.PointerEvent<SVGSVGElement>) => {
    const d = drag.current;
    if (!d) return;
    const [x, y] = pt(e);
    if (Math.hypot(x - d.x, y - d.y) > 4) d.moved = true;
    if (!d.moved) return;
    if (tool === "pick") onMove(toPlane(view, x, y));
    else setView({ ...d.view, cx: d.view.cx - (x - d.x) * d.view.scale, cy: d.view.cy + (y - d.y) * d.view.scale });
  };
  const onUp = (e: React.PointerEvent<SVGSVGElement>) => {
    const d = drag.current;
    drag.current = null;
    if (!d) return;
    const [x, y] = pt(e);
    const p = toPlane(view, x, y);
    if (tool === "pick") {
      onMove(p);
      onCommit(p);
    } else if (!d.moved && tool === "zoom") zoomTo(zoomAt(view, p, e.shiftKey ? 0.5 : 2));
  };
  const onKey = (e: React.KeyboardEvent) => {
    const s = (e.shiftKey ? 40 : 8) * view.scale;
    const mv: Record<string, C> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
    if (mv[e.key]) {
      e.preventDefault();
      const p: C = [marker[0] + mv[e.key][0], marker[1] + mv[e.key][1]];
      onMove(p);
      onCommit(p);
      setView(follow(view, p));
    } else if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      zoomTo(zoomAt(view, marker, 2));
    } else if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      zoomTo(zoomAt(view, marker, 0.5));
    } else if (e.key === "0") {
      e.preventDefault();
      zoomTo(home);
    }
  };

  const [mx, my] = toPx(view, marker);
  const [ox, oy] = toPx(view, [0, 0]);
  const r2 = 2 / view.scale;
  const orbitPx = orb?.map((p) => toPx(view, p)).filter(([x, y]) => Math.abs(x) < 4 * W && Math.abs(y) < 4 * H);
  const what = kind === "mandelbrot" ? "c" : "z₀";

  return (
    <div className="min-w-0">
      <p className="mb-1 truncate font-mono text-xs text-muted" aria-hidden>
        {label}
      </p>
      <div
        role="group"
        tabIndex={0}
        aria-label={`${kind === "mandelbrot" ? "Mandelbrot" : "Julia"} panel. Arrow keys move ${what}, plus and minus zoom, 0 resets the view. ${status}.`}
        onKeyDown={onKey}
        className="relative aspect-[4/3] w-full overflow-hidden rounded-xl border border-line"
        {...cL.props}
        style={cL.on ? { outline: "3px solid var(--link-5)" } : undefined}
      >
        <canvas ref={canvas} width={W} height={H} className="absolute inset-0 h-full w-full" aria-hidden />
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className={`absolute inset-0 h-full w-full touch-none select-none ${tool === "pan" ? "cursor-grab" : tool === "zoom" ? "cursor-zoom-in" : "cursor-crosshair"}`}
          aria-hidden
          onPointerDown={onDown}
          onPointerMove={onMoveP}
          onPointerUp={onUp}
          onPointerCancel={() => (drag.current = null)}
          onDoubleClick={(e) => {
            const [x, y] = pt(e);
            zoomTo(zoomAt(view, toPlane(view, x, y), 2));
          }}
        >
          {r2 < 3 * W && <circle cx={ox} cy={oy} r={r2} fill="none" stroke="var(--link-3)" strokeOpacity={eL.on ? 1 : 0.5} strokeWidth={eL.on ? 3 : 1} strokeDasharray="5 5" {...eL.props} />}
          {orbitPx && orbitPx.length > 1 && (
            <g {...oL.props} opacity={0.95}>
              <polyline points={orbitPx.map(([x, y]) => `${x},${y}`).join(" ")} fill="none" stroke={orbitColor} strokeWidth={oL.on ? 3 : 1.5} strokeLinejoin="round" />
              {orbitPx.slice(0, 30).map(([x, y], i) => (
                <circle key={i} cx={x} cy={y} r={i === 0 ? 3.5 : 2.5} fill={orbitColor} />
              ))}
            </g>
          )}
          <g {...mL.props}>
            <circle cx={mx} cy={my} r={mL.on ? 9 : 7} fill="none" stroke={markerColor} strokeWidth={3} />
            <line x1={mx - 12} x2={mx - 4} y1={my} y2={my} stroke={markerColor} strokeWidth={2} />
            <line x1={mx + 4} x2={mx + 12} y1={my} y2={my} stroke={markerColor} strokeWidth={2} />
            <line x1={mx} x2={mx} y1={my - 12} y2={my - 4} stroke={markerColor} strokeWidth={2} />
            <line x1={mx} x2={mx} y1={my + 4} y2={my + 12} stroke={markerColor} strokeWidth={2} />
          </g>
        </svg>
        {progress < 1 && <div className="absolute bottom-0 left-0 h-1 bg-accent" style={{ width: `${Math.round(progress * 100)}%` }} aria-hidden />}
      </div>
      <p className="mt-1 text-sm">
        <span style={{ color: markerColor }}>●</span> {status}
      </p>
    </div>
  );
}

export const demo: FractalExplorerProps = { show: "both", c: [-0.123, 0.745] };
