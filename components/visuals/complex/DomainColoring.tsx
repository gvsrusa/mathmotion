"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, fmt } from "../shared";
import { Axes, ComplexStage, HaloText, ZHandle, boxScale, fmtC, type Box } from "./kit";
import { c, type Complex } from "@/lib/math/complex";
import { cabs, carg, cdiv, csub, hslToRgb, zerosPoles, type CFn } from "@/lib/math/complexfn";
import { useComplexFn } from "@/lib/math/useComplexExpr";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Preset = "square" | "inverse" | "mobius" | "exp" | "sin";
const PRESETS: Record<Preset, { expr: string; label: string; R: number }> = {
  square: { expr: "z^2", label: "z²", R: 2 },
  inverse: { expr: "1/z", label: "1/z", R: 2 },
  mobius: { expr: "(z^2 - 1)/(z^2 + 1)", label: "(z²−1)/(z²+1)", R: 2 },
  exp: { expr: "exp(z)", label: "eᶻ", R: 3.5 },
  sin: { expr: "sin(z)", label: "sin z", R: 3.5 },
};
const W = 400;
const GW = 300;

export type DomainColoringProps = {
  /** Starting function: "square" z², "inverse" 1/z, "mobius" (z²−1)/(z²+1), "exp" eᶻ, "sin" sin z. */
  preset?: Preset;
  /** Any f(z) in mathjs syntax (z, i, pi, e, + − * / ^, exp log sin cos tan sinh cosh sqrt conj); overrides preset. */
  expr?: string;
  /** Half-width of the square view centred at 0 (default from the preset). */
  R?: number;
  /** "color" (domain colouring) or "grid" (a square grid in the z-plane and its image under f). */
  view?: "color" | "grid";
  /** Show the preset buttons and the formula box (default true). */
  editable?: boolean;
  /** Faint bands at each doubling of |f| (default true). */
  contours?: boolean;
  /** Starting probe point z₀. */
  probe?: [number, number];
  title?: string;
  /** `on`: "abs" |f(z₀)|, "arg" arg f(z₀) in degrees, "re" / "im" of f(z₀), "scale" |f′(z₀)|, "rotate" arg f′(z₀) in degrees. */
  task?: TaskSpec & { on?: "abs" | "arg" | "re" | "im" | "scale" | "rotate" };
};

/**
 * Domain colouring of a complex function f. Every point z is painted by its output w = f(z):
 * hue = arg w (red = positive real, then yellow, green, cyan = negative real, blue, magenta),
 * brightness = |w| (black at zeros, white at poles). Zeros (○, with order) and poles (×) are found
 * by the argument principle and listed. The orange probe z₀ reads off f(z₀) and f′(z₀).
 * Grid view: a square grid of horizontal (blue) and vertical (green) lines and its image under f —
 * where f′ ≠ 0 the image lines still cross at right angles (conformal), and the probe's little
 * square maps to a little square turned by arg f′(z₀) and scaled by |f′(z₀)|.
 * Links: "z" (5) the probe, "fz" (1) the value f(z₀), "zero" (2) zero markers, "pole" (4) pole
 * markers, "fprime" (3) the probe square and its image.
 */
export function DomainColoring({ preset = "mobius", expr, R: R0, view: view0 = "color", editable = true, contours: cont0 = true, probe = [0.6, 0.4], title = "Domain colouring", task }: DomainColoringProps) {
  const [pre, setPre] = useState<Preset | "custom">(expr ? "custom" : preset);
  const [src, setSrc] = useState(expr ?? PRESETS[preset].expr);
  const [draft, setDraft] = useState(src);
  const [view, setView] = useState(view0);
  const [contours, setContours] = useState(cont0);
  const [z0, setZ0] = useState<Complex>(c(probe[0], probe[1]));
  const R = R0 ?? (pre === "custom" ? 2 : PRESETS[pre].R);
  const box: Box = useMemo(() => ({ x: [-R, R], y: [-R, R] }), [R]);
  const f = useComplexFn(src);
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef(false);
  const announce = useAnnounce();
  const lk = { z: useLink("z"), fz: useLink("fz"), zero: useLink("zero"), pole: useLink("pole"), fp: useLink("fprime") };

  const sing = useMemo(() => (f ? zerosPoles(f, box, 32) : []), [f, box]);
  const fz = f ? f(z0) : c(NaN, NaN);
  const h = 1e-5;
  const fp = f ? cdiv(csub(f(c(z0.re + h, z0.im)), f(c(z0.re - h, z0.im))), c(2 * h, 0)) : c(NaN, NaN);
  const value =
    task?.on === "arg" ? (carg(fz) * 180) / Math.PI : task?.on === "re" ? fz.re : task?.on === "im" ? fz.im : task?.on === "scale" ? cabs(fp) : task?.on === "rotate" ? (carg(fp) * 180) / Math.PI : cabs(fz);
  const done = useTask(task, value);
  const S = boxScale(box, W, W);

  const choose = (p: Preset) => {
    setPre(p);
    setSrc(PRESETS[p].expr);
    setDraft(PRESETS[p].expr);
    announce(`f(z) = ${PRESETS[p].label}`);
  };
  const apply = () => {
    setPre("custom");
    setSrc(draft);
  };
  const move = (z: Complex) => setZ0(c(Math.max(-R, Math.min(R, z.re)), Math.max(-R, Math.min(R, z.im))));
  const toZ = (e: React.PointerEvent<SVGSVGElement>, size: number, b: Box) => {
    const r = e.currentTarget.getBoundingClientRect();
    return boxScale(b, size, size).toZ(((e.clientX - r.left) / r.width) * size, ((e.clientY - r.top) / r.height) * size);
  };
  const zeros = sing.filter((s) => s.order > 0);
  const poles = sing.filter((s) => s.order < 0);
  const list = (xs: typeof sing) => (xs.length ? xs.map((s) => `${fmtC(s.z, 2)}${Math.abs(s.order) > 1 ? ` (order ${Math.abs(s.order)})` : ""}`).join(", ") : "none in view");
  const label = pre === "custom" ? src : PRESETS[pre].label;

  return (
    <Frame
      title={title}
      desc={`f(z) = ${label}. Zeros: ${list(zeros)}. Poles: ${list(poles)}. Probe z₀ = ${fmtC(z0)}, f(z₀) = ${fmtC(fz)}, |f′(z₀)| = ${fmt(cabs(fp), 3)}.`}
      controls={
        <>
          {editable && (
            <div className="flex w-full flex-wrap gap-2" role="group" aria-label="Choose f(z)">
              {(Object.keys(PRESETS) as Preset[]).map((p) => (
                <Button key={p} onClick={() => choose(p)} pressed={pre === p}>
                  {PRESETS[p].label}
                </Button>
              ))}
            </div>
          )}
          {editable && (
            <form
              className="flex w-full min-w-0 flex-wrap items-center gap-2 text-sm"
              onSubmit={(e) => {
                e.preventDefault();
                apply();
              }}
            >
              <label className="flex min-w-0 flex-1 basis-56 items-center gap-2">
                <span className="shrink-0 font-mono">f(z) =</span>
                <input value={draft} onChange={(e) => setDraft(e.target.value)} className="min-w-0 flex-1 rounded-lg border border-line bg-surface px-2 py-1 font-mono" spellCheck={false} />
              </label>
              <Button onClick={apply}>Draw</Button>
              {f === null && <span className="text-bad">Can’t parse that — try z^3 - 1</span>}
            </form>
          )}
          <Button onClick={() => setView(view === "color" ? "grid" : "color")} pressed={view === "grid"}>
            {view === "color" ? "Show grid image" : "Show colours"}
          </Button>
          {view === "color" && (
            <Button onClick={() => setContours(!contours)} pressed={contours}>
              |f| bands
            </Button>
          )}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            <span className="text-accent" {...lk.z.props}>z₀ = {fmtC(z0, 2)}</span>
            <span className="text-muted"> → </span>
            <span style={{ color: "var(--link-1)" }} {...lk.fz.props}>f(z₀) = {fmtC(fz, 3)}</span>
            <span className="text-muted"> · |f| = {fmt(cabs(fz), 3)} · arg f = {fmt((carg(fz) * 180) / Math.PI, 1)}°</span>
            <br />
            <span style={{ color: "var(--link-3)" }} {...lk.fp.props}>
              f′(z₀) ≈ {fmtC(fp, 3)}: scale ×{fmt(cabs(fp), 3)}, turn {fmt((carg(fp) * 180) / Math.PI, 1)}°
            </span>
          </p>
          <p className="w-full text-sm">
            <span style={{ color: "var(--link-2)" }} {...lk.zero.props}>○ zeros: {list(zeros)}</span>
            <span className="text-muted"> · </span>
            <span style={{ color: "var(--link-4)" }} {...lk.pole.props}>× poles: {list(poles)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {view === "color" ? (
        <div className="flex flex-wrap items-start justify-center gap-4">
          <div className="min-w-0 flex-1 basis-72">
            <ComplexStage
              f={f}
              box={box}
              W={W}
              contours={contours}
              res={300}
              label={`Domain colouring of f(z) = ${label} on the square of half-width ${R}. Drag or use arrow keys on the orange probe.`}
              svgRef={svg}
              onPointerDown={(e) => {
                drag.current = true;
                e.currentTarget.setPointerCapture?.(e.pointerId);
                move(toZ(e, W, box));
              }}
              onPointerMove={(e) => drag.current && e.buttons && move(toZ(e, W, box))}
            >
              <Axes box={box} W={W} H={W} />
              {zeros.map((s, k) => (
                <g key={`z${k}`} {...lk.zero.props}>
                  <circle cx={S.X(s.z.re)} cy={S.Y(s.z.im)} r={lk.zero.on ? 10 : 7} fill="none" stroke="var(--surface)" strokeWidth={5} />
                  <circle cx={S.X(s.z.re)} cy={S.Y(s.z.im)} r={lk.zero.on ? 10 : 7} fill="none" stroke="var(--link-2)" strokeWidth={2.5} />
                  {s.order > 1 && <HaloText x={S.X(s.z.re) + 10} y={S.Y(s.z.im) - 8}>{s.order}</HaloText>}
                </g>
              ))}
              {poles.map((s, k) => {
                const x = S.X(s.z.re);
                const y = S.Y(s.z.im);
                const d = lk.pole.on ? 9 : 6;
                return (
                  <g key={`p${k}`} {...lk.pole.props} strokeLinecap="round">
                    <path d={`M${x - d},${y - d}L${x + d},${y + d}M${x - d},${y + d}L${x + d},${y - d}`} stroke="var(--surface)" strokeWidth={6} />
                    <path d={`M${x - d},${y - d}L${x + d},${y + d}M${x - d},${y + d}L${x + d},${y - d}`} stroke="var(--link-4)" strokeWidth={3} />
                    {s.order < -1 && <HaloText x={x + 10} y={y - 8}>{-s.order}</HaloText>}
                  </g>
                );
              })}
              <g {...lk.z.props}>
                <ZHandle at={z0} X={S.X} Y={S.Y} label="Probe point z₀" r={lk.z.on ? 10 : 7} onMove={move} onDragStart={(e) => {
                  drag.current = true;
                  (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
                }} />
              </g>
              <HaloText x={6} y={W - 8} fontSize={14}>{`−${R}`}</HaloText>
              <HaloText x={W - 6} y={W - 8} fontSize={14} textAnchor="end">{R}</HaloText>
            </ComplexStage>
          </div>
          <ColorWheel />
        </div>
      ) : (
        <GridImage f={f} box={box} z0={z0} fp={fp} move={move} onDragZ={toZ} fpOn={lk.fp.on} fpProps={lk.fp.props} />
      )}
    </Frame>
  );
}

/** Legend: hue = argument, brightness = modulus. */
function ColorWheel() {
  const n = 48;
  const segs = Array.from({ length: n }, (_, k) => {
    const a0 = (k / n) * 2 * Math.PI;
    const a1 = ((k + 1) / n) * 2 * Math.PI + 0.01;
    const [r, g, b] = hslToRgb(k / n, 1, 0.5);
    const p = (a: number, rr: number) => `${60 + rr * Math.cos(a)},${60 - rr * Math.sin(a)}`;
    return <path key={k} d={`M${p(a0, 30)}L${p(a0, 50)}L${p(a1, 50)}L${p(a1, 30)}Z`} fill={`rgb(${r},${g},${b})`} />;
  });
  return (
    <figure className="w-40 shrink-0 text-center text-xs text-muted" aria-label="Colour key">
      <svg viewBox="0 0 120 120" className="mx-auto w-28" aria-hidden>
        {segs}
        <text x={113} y={64} fontSize={12.5} fill="var(--ink)" textAnchor="end">+</text>
        <text x={7} y={64} fontSize={12.5} fill="var(--ink)">−</text>
        <text x={60} y={22} fontSize={12.5} fill="var(--ink)" textAnchor="middle">i</text>
      </svg>
      <div className="mx-auto mt-1 h-3 w-28 rounded" style={{ background: "linear-gradient(90deg, #000, #f00 50%, #fff)" }} aria-hidden />
      <figcaption className="mt-1 leading-snug">
        colour = direction of f(z)
        <br />
        dark = small · bright = big
      </figcaption>
    </figure>
  );
}

function GridImage({
  f,
  box,
  z0,
  fp,
  move,
  onDragZ,
  fpOn,
  fpProps,
}: {
  f: CFn | null | undefined;
  box: Box;
  z0: Complex;
  fp: Complex;
  move: (z: Complex) => void;
  onDragZ: (e: React.PointerEvent<SVGSVGElement>, size: number, b: Box) => Complex;
  fpOn: boolean;
  fpProps: object;
}) {
  const R = box.x[1];
  const [zoom, setZoom] = useState(1);
  const wb: Box = { x: [-R * zoom, R * zoom], y: [-R * zoom, R * zoom] };
  const Sz = boxScale(box, GW, GW);
  const Sw = boxScale(wb, GW, GW);
  const drag = useRef(false);
  const N = 12;
  const lines = useMemo(() => {
    const out: { dir: 0 | 1; pts: Complex[] }[] = [];
    for (let k = 0; k <= N; k++) {
      const v = -R + (2 * R * k) / N + 1e-4;
      const hor: Complex[] = [];
      const ver: Complex[] = [];
      for (let j = 0; j <= 160; j++) {
        const u = -R + (2 * R * j) / 160;
        hor.push(c(u, v));
        ver.push(c(v, u));
      }
      out.push({ dir: 0, pts: hor }, { dir: 1, pts: ver });
    }
    return out;
  }, [R]);
  const big = 40 * R * zoom;
  const path = (pts: Complex[], S: ReturnType<typeof boxScale>) => {
    let d = "";
    let pen = false;
    let prev: Complex | null = null;
    for (const p of pts) {
      const ok = Number.isFinite(p.re) && Number.isFinite(p.im) && cabs(p) < big && !(prev && cabs(csub(p, prev)) > 6 * R * zoom);
      if (!ok) {
        pen = false;
        prev = Number.isFinite(p.re) ? p : null;
        continue;
      }
      d += `${pen ? "L" : "M"}${S.X(p.re).toFixed(1)},${S.Y(p.im).toFixed(1)}`;
      pen = true;
      prev = p;
    }
    return d;
  };
  const images = useMemo(() => (f ? lines.map((l) => ({ dir: l.dir, d: path(l.pts.map(f), Sw) })) : []),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [f, lines, zoom]);
  const sq = 0.15 * R;
  const square = [c(z0.re, z0.im), c(z0.re + sq, z0.im), c(z0.re + sq, z0.im + sq), c(z0.re, z0.im + sq)];
  const fsq = f ? square.map(f) : [];
  const poly = (pts: Complex[], S: ReturnType<typeof boxScale>) => pts.map((p) => `${S.X(p.re).toFixed(1)},${S.Y(p.im).toFixed(1)}`).join(" ");
  const fz = f ? f(z0) : c(NaN, NaN);
  return (
    <div>
      <div className="flex flex-wrap justify-center gap-3">
        <figure className="min-w-0 flex-1 basis-60" style={{ maxWidth: 340 }}>
          <svg
            viewBox={`0 0 ${GW} ${GW}`}
            className="w-full touch-none select-none rounded-xl border border-line"
            role="group"
            aria-label="z-plane: a square grid with the probe square"
            onPointerDown={(e) => {
              drag.current = true;
              e.currentTarget.setPointerCapture?.(e.pointerId);
              move(onDragZ(e, GW, box));
            }}
            onPointerMove={(e) => drag.current && e.buttons && move(onDragZ(e, GW, box))}
          >
            {lines.map((l, k) => (
              <path key={k} d={path(l.pts, Sz)} fill="none" stroke={l.dir ? "var(--link-2)" : "var(--link-1)"} strokeWidth={1.2} strokeOpacity={0.85} />
            ))}
            <polygon points={poly(square, Sz)} fill="var(--link-3)" fillOpacity={fpOn ? 0.7 : 0.45} stroke="var(--link-3)" strokeWidth={fpOn ? 3 : 1.5} {...fpProps} />
            <ZHandle at={z0} X={Sz.X} Y={Sz.Y} label="Probe point z₀" r={6} onMove={move} onDragStart={(e) => {
              drag.current = true;
              (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
            }} />
          </svg>
          <figcaption className="mt-1 text-center font-mono text-xs text-muted">z-plane</figcaption>
        </figure>
        <figure className="min-w-0 flex-1 basis-60" style={{ maxWidth: 340 }}>
          <svg viewBox={`0 0 ${GW} ${GW}`} className="w-full rounded-xl border border-line" role="img" aria-label="w-plane: the image of the grid under f">
            {wb.y[0] < 0 && <line x1={0} x2={GW} y1={Sw.Y(0)} y2={Sw.Y(0)} stroke="var(--muted)" strokeOpacity={0.5} />}
            {wb.x[0] < 0 && <line y1={0} y2={GW} x1={Sw.X(0)} x2={Sw.X(0)} stroke="var(--muted)" strokeOpacity={0.5} />}
            {images.map((l, k) => (
              <path key={k} d={l.d} fill="none" stroke={l.dir ? "var(--link-2)" : "var(--link-1)"} strokeWidth={1.2} strokeOpacity={0.85} />
            ))}
            {fsq.length > 0 && fsq.every((p) => Number.isFinite(p.re)) && (
              <polygon points={poly(fsq, Sw)} fill="var(--link-3)" fillOpacity={fpOn ? 0.7 : 0.45} stroke="var(--link-3)" strokeWidth={fpOn ? 3 : 1.5} {...fpProps} />
            )}
            {Number.isFinite(fz.re) && <circle cx={Sw.X(fz.re)} cy={Sw.Y(fz.im)} r={5} fill="var(--link-1)" stroke="var(--surface)" strokeWidth={2} />}
          </svg>
          <figcaption className="mt-1 text-center font-mono text-xs text-muted">w = f(z) plane · |f′(z₀)| = {fmt(cabs(fp), 2)}</figcaption>
        </figure>
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        {[0.5, 1, 2, 4].map((zm) => (
          <Button key={zm} onClick={() => setZoom(zm)} pressed={zoom === zm}>
            w-view ×{zm}
          </Button>
        ))}
      </div>
    </div>
  );
}

export const demo: DomainColoringProps = { preset: "mobius" };
